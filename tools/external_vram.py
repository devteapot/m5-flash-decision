#!/usr/bin/env python3
"""Execute a command under fail-closed external NVIDIA VRAM sampling.

The sampler queries nvidia-smi once per second, records monotonic timestamps
and GPU identity in the canonical stdout log, and terminates the command's
process group if sampling fails, identity changes, no during-command sample
is obtained, or usage exceeds measured total minus the reserved MiB.
"""

import math
import os
import signal
import subprocess
import threading
import time


QUERY = [
    "nvidia-smi",
    "--query-gpu=uuid,memory.used,memory.total",
    "--format=csv,noheader,nounits",
]


def _wall_ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def _query(reserve_mib):
    result = subprocess.run(
        QUERY, capture_output=True, text=True, errors="replace", timeout=5
    )
    if result.returncode != 0:
        raise ValueError("query_failed")
    lines = result.stdout.strip().splitlines()
    if len(lines) != 1:
        raise ValueError("multi_gpu_or_empty")
    parts = [part.strip() for part in lines[0].split(",")]
    if len(parts) != 3 or not parts[0]:
        raise ValueError("malformed")
    try:
        used = float(parts[1])
        total = float(parts[2])
    except ValueError:
        raise ValueError("invalid_numeric") from None
    if (not math.isfinite(used) or not math.isfinite(total) or used < 0
            or total <= reserve_mib or used > total):
        raise ValueError("invalid_numeric")
    if used > total - reserve_mib:
        raise ValueError("reserve_exceeded")
    return parts[0], used, total


def run_command(command, interval_sec=1.0, reserve_mib=2048.0):
    """Run bash -c COMMAND and return its exit code, or 1 on sampler failure."""
    if not math.isfinite(interval_sec) or interval_sec <= 0:
        raise ValueError("interval_sec must be finite and positive")
    if not math.isfinite(reserve_mib) or reserve_mib <= 0:
        raise ValueError("reserve_mib must be finite and positive")

    lock = threading.Lock()
    stop = threading.Event()
    holder = {"proc": None}
    state = {
        "seq": 0,
        "during": 0,
        "active": False,
        "failed": False,
        "uuid": "",
        "total": None,
        "max_used": 0.0,
    }

    def kill_command(proc):
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def error(message):
        with lock:
            state["failed"] = True
            seq = state["seq"] + 1
            proc = holder["proc"]
        print(f"EXTERNAL_VRAM_ERROR seq={seq} error={message}", flush=True)
        kill_command(proc)

    def sample():
        try:
            uuid, used, total = _query(reserve_mib)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            error(str(exc) or "query_failed")
            return
        mismatch = None
        with lock:
            if state["failed"]:
                return
            if state["uuid"] and state["uuid"] != uuid:
                mismatch = "uuid_changed"
            elif state["total"] is not None and state["total"] != total:
                mismatch = "total_changed"
            else:
                state["seq"] += 1
                seq = state["seq"]
                state["uuid"] = uuid
                state["total"] = total
                state["max_used"] = max(state["max_used"], used)
                if state["active"]:
                    state["during"] += 1
                wall_ns = _wall_ns()
        if mismatch is not None:
            error(mismatch)
            return
        print(f"EXTERNAL_VRAM seq={seq} wall_ns={wall_ns} "
              f"used_mib={used:.3f} total_mib={total:.3f} gpu_uuid={uuid}",
              flush=True)

    def end_marker():
        with lock:
            total = state["total"]
            print(f"EXTERNAL_VRAM_END wall_ns={_wall_ns()} "
                  f"seq={state['seq']} during={state['during']} "
                  f"max_used_mib={state['max_used']:.3f} "
                  f"total_mib={total if total is not None else 'nan'} "
                  f"gpu_uuid={state['uuid'] or 'none'} "
                  f"failed={int(state['failed'])}", flush=True)

    print(f"EXTERNAL_VRAM_BEGIN wall_ns={_wall_ns()} "
          f"interval_sec={interval_sec:.3f} reserve_mib={reserve_mib:.3f}",
          flush=True)
    sample()  # Missing/broken nvidia-smi or an initial reserve violation stops pre-run.
    with lock:
        failed = state["failed"]
    if failed:
        end_marker()
        return 1

    def sampler_loop():
        while not stop.wait(interval_sec):
            sample()

    thread = threading.Thread(target=sampler_loop, daemon=True)
    thread.start()
    with lock:
        state["active"] = True
    try:
        proc = subprocess.Popen(
            ["bash", "-c", command], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, errors="replace",
            start_new_session=True,
        )
    except OSError as exc:
        with lock:
            state["active"] = False
        stop.set()
        thread.join(timeout=10)
        error("command_start_failed:" + str(exc))
        end_marker()
        return 1
    with lock:
        holder["proc"] = proc
        failed = state["failed"]
    if failed:
        kill_command(proc)
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.stdout.close()
    rc = proc.wait()
    with lock:
        state["active"] = False
    stop.set()
    thread.join(timeout=10)
    if thread.is_alive():
        error("sampler_stuck")
    with lock:
        failed = state["failed"]
        no_during_sample = rc == 0 and state["during"] == 0
    if no_during_sample and not failed:
        error("no_during_run_sample")
    with lock:
        failed = state["failed"]
    if not failed:
        sample()  # Final identity/usage sample after the command has exited.
    end_marker()
    with lock:
        failed = state["failed"]
    return 1 if failed else rc
