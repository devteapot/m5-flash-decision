#!/usr/bin/env python3
"""
pool.py — job queue pool for the m5-flash-decision research swarm.

A file-based queue feeds worker slots: one Colab worker (account allows a
single concurrent T4) and N Modal workers (Modal scales horizontally).
Experiments submit once and run on whichever slot frees up first.

Usage:
  python3 pool/pool.py submit --worktree PATH --desc "text" [options]
  python3 pool/pool.py daemon --modal-slots 2     # start workers (background)
  python3 pool/pool.py status                     # queue / claimed / done
  python3 pool/pool.py stop                       # stop the daemon

Job options: --provider any|colab|modal, --gpu T4, --time-budget SECONDS
             (REQUIRED — no default; canonical: 7200), --extra "ARGS"
             (extra args passed to the runner; canonical:
             --extra "--max-steps 38400 --seed 42")

Example (canonical training submission):
  python3 pool/pool.py submit --worktree . --desc "baseline" \
      --time-budget 7200 --extra "--max-steps 38400 --seed 42"

Results land in pool/done/<id>.json with parsed metrics; full logs in
pool/logs/<id>.log. Queue state lives in pool/{queue,claimed,done}.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid

POOL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))
QUEUE = os.path.join(POOL_DIR, "queue")
CLAIMED = os.path.join(POOL_DIR, "claimed")
DONE = os.path.join(POOL_DIR, "done")
LOGS = os.path.join(POOL_DIR, "logs")
DAEMON_PID = os.path.join(POOL_DIR, "daemon.pid")

# Concrete execution providers. A job/worker provider label is only meaningful
# if it resolves to one of these; anything else fails closed.
VALID_PROVIDERS = ("any", "colab", "modal")
CONCRETE_PROVIDERS = ("colab", "modal")


def ensure_dirs():
    """Create the queue state directories on demand.

    Deliberately NOT run at import time, so importing this module (tests,
    inspection) has no side effects on real queue state.
    """
    for d in (QUEUE, CLAIMED, DONE, LOGS):
        os.makedirs(d, exist_ok=True)

# Metric regexes for parsing run logs. The gridworld-era keys (val_action_ce,
# val_all_ce, acc) are kept ONLY as an explicit frozen-log compatibility
# exception (docs/interface-changes.md IC-9): they let status/display parse
# pre-pivot done/*.json records and old logs. They are NOT part of the active
# v2 metric set (val_nll/val_brier/val_kl/val_acc/val_ece/latency_ms/num_steps)
# and must not be used for new runs; display lines prefer v2 metrics with a
# fallback to these keys for old records.
METRIC_RES = {
    "val_nll": re.compile(r"^val_nll:\s+([\d.]+)", re.M),
    "val_brier": re.compile(r"^val_brier:\s+([\d.]+)", re.M),
    "val_kl": re.compile(r"^val_kl:\s+([\d.]+)", re.M),
    "val_ece": re.compile(r"^val_ece:\s+([\d.]+)", re.M),
    "latency_ms": re.compile(r"^latency_ms:\s+([\d.]+)", re.M),
    "val_action_ce": re.compile(r"^val_action_ce:\s+([\d.]+)", re.M),
    "val_all_ce": re.compile(r"^val_all_ce:\s+([\d.]+)", re.M),
    "acc": re.compile(r"^acc:\s+([\d.]+)", re.M),
    "val_acc": re.compile(r"^val_acc:\s+([\d.]+)", re.M),
    "num_steps": re.compile(r"^num_steps:\s+(\d+)", re.M),
    "peak_vram_mb": re.compile(r"^peak_vram_mb:\s+([\d.]+)", re.M),
}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(POOL_DIR, "daemon.log"), "a") as f:
        f.write(line + "\n")


def submit(args):
    ensure_dirs()
    # Fail closed: reject an invalid provider before the job enters the queue.
    if args.provider not in VALID_PROVIDERS:
        raise SystemExit(f"invalid provider {args.provider!r}; "
                         f"expected one of {sorted(VALID_PROVIDERS)}")
    job = {
        "id": uuid.uuid4().hex[:8],
        "worktree": os.path.abspath(args.worktree),
        "provider": args.provider,
        "gpu": args.gpu,
        "time_budget": args.time_budget,
        "extra": args.extra,
        "desc": args.desc,
        "submitted": time.time(),
    }
    path = os.path.join(QUEUE, job["id"] + ".json")
    with open(path, "w") as f:
        json.dump(job, f, indent=2)
    print(f"submitted job {job['id']}: {job['desc']} ({job['provider']})")


def parse_metrics(log_path):
    try:
        with open(log_path, errors="replace") as f:
            text = f.read()
    except OSError:
        return {}
    out = {}
    for key, rx in METRIC_RES.items():
        m = rx.search(text)
        if m:
            out[key] = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
    m = re.search(r"REMOTE_EXIT_CODE=(\d+)", text) or re.search(r"REMOTE EXIT: (\d+)", text)
    out["exit_code"] = int(m.group(1)) if m else None
    return out


def resolve_provider(job_provider, worker_provider):
    """Resolve the CONCRETE execution provider for a job, failing closed.

    An explicit job choice ('colab'/'modal') is pinned and returned as-is; a
    concrete worker label that contradicts the pin is a mismatch and fails
    closed rather than running on the wrong provider. A job marked 'any'
    inherits the claiming worker's concrete provider, so a colab worker label
    never causes Modal execution and a modal label never causes Colab
    execution. Anything invalid or unresolvable raises ValueError before the
    job is submitted to a runner.
    """
    jp = str(job_provider).strip().lower() if job_provider is not None else "any"
    wp = str(worker_provider).strip().lower() if worker_provider is not None else ""
    if jp not in VALID_PROVIDERS:
        raise ValueError(f"invalid job provider: {job_provider!r}")
    if jp in CONCRETE_PROVIDERS:
        # pinned; a concrete, contradictory worker label must not override it
        if wp in CONCRETE_PROVIDERS and wp != jp:
            raise ValueError(f"provider mismatch: job pinned to {jp!r} "
                             f"but claimed by {wp!r} worker")
        return jp
    # jp == "any": inherit the claiming worker's concrete provider
    if wp in CONCRETE_PROVIDERS:
        return wp
    raise ValueError(f"unresolved provider: 'any' job claimed by worker "
                     f"with provider {worker_provider!r}")


# Actual-provider markers emitted by the runner scripts themselves. Worker
# labels are NOT evidence of the provider a job actually ran on; only these
# runner-emitted log markers are. Each marker is unique to one runner:
#   colab_run.py prints "=== REMOTE EXIT: N ===" and "running on Colab session"
#   modal_run.py  prints "REMOTE_EXIT_CODE=N", "[modal] ..." and "running on Modal"
PROVIDER_MARKERS = {
    "colab": [
        re.compile(r"^=== REMOTE EXIT: \d+ ===", re.M),
        re.compile(r"running on Colab session", re.M),
        re.compile(r"Colab session", re.M),
    ],
    "modal": [
        re.compile(r"^REMOTE_EXIT_CODE=\d+", re.M),
        re.compile(r"^\[modal\]", re.M),
        re.compile(r"running on Modal", re.M),
    ],
}


def detect_actual_provider(log_path):
    """Determine the provider a job ACTUALLY ran on from its runner log.

    Parses runner-emitted markers only; worker labels are not evidence.
    Returns 'colab' or 'modal' when exactly one provider's markers are
    present. Returns None (fail closed) when markers are absent or conflict
    (markers from both providers present).
    """
    try:
        with open(log_path, errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    hits = set()
    for provider, rxs in PROVIDER_MARKERS.items():
        if any(rx.search(text) for rx in rxs):
            hits.add(provider)
    if len(hits) == 1:
        return hits.pop()
    return None  # absent (0) or conflicting (>1) -> fail closed


def run_job(job, worker_id, worker_provider=None):
    """Execute one job to completion. Returns the result dict."""
    ensure_dirs()
    jid = job["id"]
    log_path = os.path.join(LOGS, jid + ".log")
    wt = job["worktree"]
    # Resolve the concrete execution provider up front. Explicit job choices
    # stay pinned; an 'any' job inherits the claiming worker's actual provider
    # (a colab worker label never causes Modal execution, and vice versa).
    # Invalid/unresolved providers raise here, before any runner is submitted.
    provider = resolve_provider(job.get("provider", "any"), worker_provider)
    log(f"[{worker_id}] job {jid} start: {job['desc']} on {provider}")

    try:
        commit = subprocess.run(
            ["git", "-C", wt, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:
        commit = "unknown"

    extra = (" " + job["extra"]) if job.get("extra") else ""
    if provider == "colab":
        # Colab allows one concurrent T4 account-wide; serialize with agent-driven
        # runs through the same flock lock the swarm uses.
        # PP-4 fix (reviewer-perf-pipeline): colab_run.py defaults --exec-timeout
        # to 3600 s, killing canonical-length jobs (~4800 s) at 60 min.
        exec_timeout = float(job["time_budget"]) + 1800.0
        cmd = (f"flock /tmp/m5-gpu-lock -c \"cd {wt} && python3 colab_run.py "
               f"--gpu {job['gpu']} --session pool-{jid} "
               f"--exec-timeout {exec_timeout} "
               f"--time-budget {job['time_budget']}{extra} > {log_path} 2>&1\"")
    else:
        cmd = (f"cd {wt} && python3 modal_run.py --gpu {job['gpu']} "
               f"--time-budget {job['time_budget']}{extra} "
               f"> {log_path} 2>&1")

    t0 = time.time()
    rc = subprocess.run(["bash", "-c", cmd]).returncode
    elapsed = time.time() - t0

    result = {
        **job,
        "worker": worker_id,
        "commit": commit,
        "elapsed_sec": round(elapsed, 1),
        "local_exit": rc,
        "log": log_path,
        "finished": time.time(),
        "metrics": parse_metrics(log_path),
    }
    with open(os.path.join(DONE, jid + ".json"), "w") as f:
        json.dump(result, f, indent=2)
    m = result["metrics"]
    log(f"[{worker_id}] job {jid} done in {elapsed:.0f}s: "
        f"val_nll={m.get('val_nll')} val_acc={m.get('val_acc')} "
        f"steps={m.get('num_steps')} exit={m.get('exit_code')}")
    return result


def worker_loop(worker_id, provider, stop_flag):
    """Claim and run jobs until stopped. provider 'any' takes everything."""
    ensure_dirs()
    my_claimed = os.path.join(CLAIMED, worker_id)
    os.makedirs(my_claimed, exist_ok=True)
    while not stop_flag.is_set():
        claimed_one = False
        for fname in sorted(os.listdir(QUEUE)):
            if stop_flag.is_set():
                break
            if not fname.endswith(".json"):
                continue
            src = os.path.join(QUEUE, fname)
            try:
                with open(src) as f:
                    job = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            want = job.get("provider", "any")
            if want != "any" and want != provider:
                continue
            if provider == "any" and want == "any":
                pass
            # atomic claim
            dst = os.path.join(my_claimed, fname)
            try:
                os.rename(src, dst)
            except OSError:
                continue  # another worker got it first
            claimed_one = True
            try:
                run_job(job, worker_id, provider)
            except Exception as e:
                log(f"[{worker_id}] job {job['id']} FAILED: {e}")
                with open(os.path.join(DONE, job["id"] + ".json"), "w") as f:
                    json.dump({**job, "worker": worker_id, "error": str(e),
                               "finished": time.time()}, f, indent=2)
            try:
                os.remove(dst)  # claim consumed; done/ holds the record
            except OSError:
                pass
            break  # rescan queue from the top after each job
        if not claimed_one:
            stop_flag.wait(5.0)


def cmd_daemon(args):
    ensure_dirs()
    with open(DAEMON_PID, "w") as f:
        f.write(str(os.getpid()))
    # requeue stale claims from a previous daemon life
    for worker in os.listdir(CLAIMED):
        wdir = os.path.join(CLAIMED, worker)
        if not os.path.isdir(wdir):
            continue
        for fname in os.listdir(wdir):
            os.rename(os.path.join(wdir, fname), os.path.join(QUEUE, fname))
            log(f"requeued stale job {fname}")

    stop_flag = threading.Event()
    threads = []
    t = threading.Thread(target=worker_loop, args=("colab-1", "colab", stop_flag), daemon=True)
    t.start(); threads.append(t)
    log("colab worker started (1 slot)")
    for i in range(args.modal_slots):
        t = threading.Thread(target=worker_loop, args=(f"modal-{i+1}", "modal", stop_flag), daemon=True)
        t.start(); threads.append(t)
    log(f"modal workers started ({args.modal_slots} slots)")
    log(f"pool daemon running (pid {os.getpid()})")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop_flag.set()


def cmd_add_worker(args):
    """Additive worker process: claims and runs jobs WITHOUT the daemon-startup
    stale-claim requeue (which would duplicate in-flight jobs) and WITHOUT
    writing DAEMON_PID (stop via the process manager). Claiming uses atomic
    os.rename, safe across processes. Grown per the reflect-loop reshape
    mandate when the queue backs up behind the fixed daemon slots."""
    stop_flag = threading.Event()
    log(f"additive worker {args.worker_id} started (provider {args.provider})")
    try:
        worker_loop(args.worker_id, args.provider, stop_flag)
    except KeyboardInterrupt:
        stop_flag.set()


def cmd_status(_args):
    ensure_dirs()

    def show(d, label):
        files = sorted(f for f in os.listdir(d) if f.endswith(".json"))
        print(f"{label} ({len(files)}):")
        for fname in files:
            path = os.path.join(d, fname)
            if d == DONE:
                with open(path) as f:
                    r = json.load(f)
                m = r.get("metrics", {})
                # v2 metrics; fall back to the old gridworld keys so
                # pre-pivot done/ records still display.
                nll = m.get("val_nll", m.get("val_action_ce"))
                acc = m.get("val_acc", m.get("acc"))
                print(f"  {r['id']} [{r.get('worker','?')}] {r.get('desc','')[:60]} "
                      f"-> val_nll={nll} val_acc={acc} "
                      f"steps={m.get('num_steps')} commit={r.get('commit','?')}")
            else:
                with open(path) as f:
                    j = json.load(f)
                print(f"  {j['id']} [{j.get('provider','any')}] {j.get('desc','')[:70]}")
        if not files:
            print("  (empty)")
    show(QUEUE, "QUEUE")
    for worker in sorted(os.listdir(CLAIMED)):
        wdir = os.path.join(CLAIMED, worker)
        if os.path.isdir(wdir):
            show(wdir, f"CLAIMED by {worker}")
    show(DONE, "DONE")


def cmd_stop(_args):
    try:
        with open(DAEMON_PID) as f:
            pid = int(f.read().strip())
        os.kill(pid, 15)
        print(f"stopped daemon pid {pid}")
        os.remove(DAEMON_PID)
    except (OSError, ValueError) as e:
        print(f"no running daemon: {e}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("submit")
    s.add_argument("--worktree", required=True)
    s.add_argument("--desc", required=True)
    s.add_argument("--provider", default="any", choices=["any", "colab", "modal"])
    s.add_argument("--gpu", default="T4")
    s.add_argument("--time-budget", type=float, required=True,
                   help="Training time budget in seconds (REQUIRED, no default; "
                        "canonical: 7200 with --extra \"--max-steps 38400 --seed 42\")")
    s.add_argument("--extra", default="")
    s.set_defaults(fn=submit)

    d = sub.add_parser("daemon")
    d.add_argument("--modal-slots", type=int, default=2)
    d.set_defaults(fn=cmd_daemon)

    aw = sub.add_parser("add-worker")
    aw.add_argument("worker_id")
    aw.add_argument("--provider", default="any", choices=["any", "colab", "modal"])
    aw.set_defaults(fn=cmd_add_worker)

    st = sub.add_parser("status")
    st.set_defaults(fn=cmd_status)

    sp = sub.add_parser("stop")
    sp.set_defaults(fn=cmd_stop)

    return p


def main():
    args = build_parser().parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
