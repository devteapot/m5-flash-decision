#!/usr/bin/env python3
"""
modal_run.py — Build and run the CUDA training stack on a Modal GPU.

Usage:
    python3 modal_run.py --time-budget 7200 --max-steps 38400 --seed 42
        # canonical training run (an explicit --time-budget is REQUIRED for
        # training; there is no silent default)
    python3 modal_run.py --build-only --time-budget 600  # bounded build verification
    python3 modal_run.py --gpu L4 --ssm-scan-test --time-budget 600
    python3 modal_run.py --gpu H100 --time-budget 7200 --max-steps 38400
    python3 modal_run.py --infer --time-budget 600 --num-examples 16 \
        --expect-checkpoint-sha256 SHA256  # exact local checkpoint, bounded infer
    python3 modal_run.py --time-budget 7200 --max-steps 38400 --keep
        # also download checkpoint.bin locally
    python3 modal_run.py --time-budget 600 --max-steps 50   # short diagnostic run
    python3 modal_run.py --fetch-checkpoint ./checkpoint.bin   # download only
    python3 modal_run.py --fetch-checkpoint ./ckpt.bin --remote-path RUN_TAG/checkpoint.bin

The canonical training protocol is --time-budget 7200 --max-steps 38400 with
paired --seed values. Every Modal launch requires a positive integer-second
total wall-clock budget; only --fetch-checkpoint does not launch an app.
Infer requires a local regular non-symlink checkpoint and never falls back to
the volume's latest/checkpoint.bin. --eval-only additionally requires the
exact --expect-checkpoint-sha256 identity.

Checkpoint transfer (ckpt/volume branch):
    Every training run writes checkpoint.bin into the Modal Volume
    "m5-checkpoints" (override with --volume) under <run_tag>/checkpoint.bin
    and latest/checkpoint.bin, plus a meta.json sidecar with size+sha256.
    The remote prints CHECKPOINT_VOLUME_{PATH,SIZE,SHA256} lines.
    --keep additionally downloads the checkpoint to ./checkpoint.bin locally
    and verifies size+sha256 against the remote-reported values.
    --fetch-checkpoint <local-path> downloads from the volume without training.

    This replaces the old base64-through-logs streaming, which truncated
    files (the END marker was printed inside the chunk loop, so only the
    first 100 b64 chars = 75 bytes were ever decoded).

Opt-in periodic checkpoints use --train-args "--save-at N,... --save-dir NAME"
with --keep and a new absolute --periodic-out directory. Trainer markers are
cross-checked against remote and downloaded size/SHA256 values. Valid subsets
are preserved before an incomplete-set failure is returned. This is matched-step
preservation after a completed training subprocess only; the total-job timeout
is a hard stop with no retry, not preemption recovery or a streaming checkpoint system.
Periodic files never use latest/; the final restored-best checkpoint retains
the independent pre-existing checkpoint.bin upload and download path.

How it works: generates a small self-contained Modal app in a temp file.
The app's local entrypoint reads the repo files from disk, gzip+pickles them,
and ships them to a remote GPU function, which writes them to /root/work and
runs the requested shell command (cmake build, training, or inference) with
live-streamed output.

Requires: modal CLI authenticated (modal token set).
"""

import argparse
import decimal
import hashlib
import math
import os
import re
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
POOL_DEADLINE_MONOTONIC_ENV = "M5_POOL_DEADLINE_MONOTONIC"
POOL_DEADLINE_WALL_ENV = "M5_POOL_DEADLINE_WALL"
MODAL_MAX_TIMEOUT_SECONDS = 86400

# Files sent to the remote machine (relative to repo root).
SEND_FILES = [
    "CMakeLists.txt",
    "prepare.py",
    "src/common.h",
    "src/option_roles.h",
    "src/model.h",
    "src/param_init.h",
    "src/temperature.h",
    "src/model.cu",
    "src/train.cpp",
    "src/infer.cpp",
    "tools/ssm_scan_parallel_test.cu",
]

DEFAULT_VOLUME = "m5-checkpoints"
VOLUME_MOUNT = "/mnt/checkpoints"
REMOTE_WORKDIR = "/root/work"


def has_periodic_save_flags(train_args: str) -> bool:
    return re.search(r"(?:^|\s)--save-(?:at|dir)(?=$|[\s=])", train_args) is not None


def periodic_save_spec(train_args: str) -> list[dict]:
    """Parse the opt-in trainer periodic-save contract without running it.

    Avoid a new shlex failure path for legacy argv with no periodic flags.
    Once either periodic flag is present, shell parsing and validation fail
    closed so malformed opt-in argv cannot reach a remote run.
    """
    if not has_periodic_save_flags(train_args):
        return []
    tokens = shlex.split(train_args)
    values = {}
    for flag in ("--save-at", "--save-dir"):
        indices = [index for index, token in enumerate(tokens)
                   if token == flag or token.startswith(flag + "=")]
        if len(indices) > 1:
            raise ValueError(f"duplicate {flag}")
        if not indices:
            continue
        index = indices[0]
        token = tokens[index]
        if token == flag:
            if index + 1 >= len(tokens):
                raise ValueError(f"missing {flag} value")
            values[flag] = tokens[index + 1]
        else:
            values[flag] = token.split("=", 1)[1]
    if not values:
        return []
    if set(values) != {"--save-at", "--save-dir"}:
        raise ValueError("--save-at and --save-dir must be supplied together")
    steps_text = values["--save-at"]
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", steps_text):
        raise ValueError("--save-at must be comma-separated decimal steps")
    steps = [int(value) for value in steps_text.split(",")]
    if any(step <= 0 for step in steps):
        raise ValueError("--save-at steps must be positive")
    if any(later <= earlier for earlier, later in zip(steps, steps[1:])):
        raise ValueError("--save-at steps must be strictly increasing")
    directory = values["--save-dir"]
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", directory)
            or directory in (".", "..", "data")):
        raise ValueError(
            "--save-dir must be one safe relative directory name starting with an alphanumeric")
    return [{"step": step, "name": f"step{step}.bin",
             "directory": directory,
             "relative": f"{directory}/step{step}.bin"}
            for step in steps]


def has_early_stop_flags(train_args: str) -> bool:
    return re.search(r"(?:^|\s)--early-stop-(?:patience|min-step)(?=$|[\s=])",
                     train_args) is not None


def early_stop_spec(train_args: str) -> dict | None:
    """Parse the default-off trainer early-stop contract, failing closed."""
    if not has_early_stop_flags(train_args):
        return None
    tokens = shlex.split(train_args)
    values = {}
    for flag in ("--early-stop-patience", "--early-stop-min-step", "--val-every"):
        indices = [index for index, token in enumerate(tokens)
                   if token == flag or token.startswith(flag + "=")]
        if len(indices) > 1:
            raise ValueError(f"duplicate {flag}")
        if not indices:
            continue
        index = indices[0]
        token = tokens[index]
        if token == flag:
            if index + 1 >= len(tokens):
                raise ValueError(f"missing {flag} value")
            values[flag] = tokens[index + 1]
        else:
            values[flag] = token.split("=", 1)[1]
    if set(values) != {"--early-stop-patience", "--early-stop-min-step", "--val-every"}:
        raise ValueError("early stopping requires patience, min-step, and val-every")
    parsed = {}
    for flag, key in (("--early-stop-patience", "patience"),
                      ("--early-stop-min-step", "min_step"),
                      ("--val-every", "val_every")):
        text = values[flag]
        if not re.fullmatch(r"[0-9]+", text):
            raise ValueError(f"{flag} must be a decimal integer")
        parsed[key] = int(text)
        if parsed[key] <= 0:
            raise ValueError(f"{flag} must be > 0 for early stopping")
    return parsed


APP_TEMPLATE = r'''
import os
import subprocess
import sys

import modal

app = modal.App("m5-flash-decision")

cuda_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "cmake")
)

volume = modal.Volume.from_name(__VOLUME_NAME__, create_if_missing=True)

REPO_ROOT = __REPO_ROOT__
COMMAND = __COMMAND__
WANT_CHECKPOINT = __WANT_CHECKPOINT__
SAVE_TO_VOLUME = __SAVE_TO_VOLUME__
RUN_TAG = __RUN_TAG__
VOLUME_MOUNT = __VOLUME_MOUNT__
REMOTE_WORKDIR = __REMOTE_WORKDIR__
PERIODIC_FILES = __PERIODIC_FILES__
EARLY_STOP_SPEC = __EARLY_STOP_SPEC__
MAX_STEPS = __MAX_STEPS__
BUDGET = __BUDGET__
DEADLINE = __DEADLINE__
EXPECT_CHECKPOINT_SHA256 = __EXPECT_CHECKPOINT_SHA256__


def _run_experiment_impl(command: str, files_blob: bytes, want_checkpoint: bool,
                         save_to_volume: bool, run_tag: str) -> int:
    import gzip
    import hashlib
    import json
    import math
    import pickle
    import re
    import shutil
    import stat
    import time

    def remaining_seconds():
        """Return the shared local/remote wall-clock budget remaining."""
        return max(0.0, DEADLINE - time.time())

    def bounded_argv(argv):
        """Wrap a remote command in a no-grace, process-group hard timeout."""
        remaining = remaining_seconds()
        if remaining <= 0:
            return None
        # GNU timeout accepts fractional seconds and, without --foreground,
        # signals the command's process group. SIGKILL avoids a grace period.
        return ["timeout", "-s", "KILL", f"{remaining:.6f}", *argv]

    if remaining_seconds() <= 0:
        print("[modal] remote exit code: 124", flush=True)
        return 124

    files = pickle.loads(gzip.decompress(files_blob))
    workdir = REMOTE_WORKDIR
    os.makedirs(workdir, exist_ok=True)
    for path, content in files.items():
        full = os.path.join(workdir, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(content)

    print(f"[modal] workdir: {workdir}", flush=True)
    print(f"[modal] command: {command}", flush=True)
    fingerprint_argv = bounded_argv(["nvidia-smi"])
    if fingerprint_argv is None:
        print("[modal] remote exit code: 124", flush=True)
        return 124
    subprocess.run(fingerprint_argv, check=False)
    if remaining_seconds() <= 0:
        print("[modal] remote exit code: 124", flush=True)
        return 124

    # Periodic preservation needs the trainer's markers. Tee its combined
    # output live while retaining an independent copy for validation. The
    # default-off path retains the original inherited-stream subprocess call.
    training_output = ""
    command_argv = bounded_argv(["bash", "-c", command])
    if command_argv is None:
        print("[modal] remote exit code: 124", flush=True)
        return 124
    if PERIODIC_FILES:
        process = subprocess.Popen(
            command_argv, cwd=workdir,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        captured = []
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            captured.append(line)
        process.stdout.close()
        training_returncode = process.wait()
        training_output = "".join(captured)
    else:
        # Inherit stdout/stderr so default-off output streams live as before.
        result = subprocess.run(command_argv, cwd=workdir)
        training_returncode = result.returncode
    if remaining_seconds() <= 0:
        training_returncode = 124
    print(f"[modal] remote exit code: {training_returncode}", flush=True)
    if remaining_seconds() <= 0:
        return 124

    preservation_failed = False

    def copy_final_checkpoint():
        """Keep the pre-existing final/best checkpoint upload independent."""
        nonlocal preservation_failed
        if remaining_seconds() <= 0:
            print("CHECKPOINT_VOLUME_ERROR=deadline exceeded", flush=True)
            preservation_failed = True
            return
        if not save_to_volume:
            return
        ckpt = os.path.join(workdir, "checkpoint.bin")
        if not os.path.exists(ckpt):
            print("CHECKPOINT_VOLUME_ERROR=checkpoint.bin not found in workdir",
                  flush=True)
            preservation_failed = True
            return
        try:
            with open(ckpt, "rb") as f:
                data = f.read()
            size = len(data)
            sha = hashlib.sha256(data).hexdigest()
            meta = {
                "run_tag": run_tag,
                "size": size,
                "sha256": sha,
                "command": command,
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            # The final restored-best checkpoint remains separate from all
            # periodic artifacts. Only this final file is written to latest/.
            for sub in (run_tag, "latest"):
                dest_dir = os.path.join(VOLUME_MOUNT, sub)
                os.makedirs(dest_dir, exist_ok=True)
                shutil.copyfile(ckpt, os.path.join(dest_dir, "checkpoint.bin"))
                with open(os.path.join(dest_dir, "meta.json"), "w") as f:
                    json.dump(meta, f, indent=2)
            volume.commit()
            print(f"CHECKPOINT_VOLUME_PATH={run_tag}/checkpoint.bin", flush=True)
            print(f"CHECKPOINT_VOLUME_SIZE={size}", flush=True)
            print(f"CHECKPOINT_VOLUME_SHA256={sha}", flush=True)
        except Exception as error:
            print(f"CHECKPOINT_VOLUME_ERROR={error}", flush=True)
            preservation_failed = True

    def required_periodic_files():
        """Return saves required by the authenticated actual stop step."""
        if not EARLY_STOP_SPEC:
            return PERIODIC_FILES
        pattern = re.compile(
            r"early_stop: reason=(patience|max_steps) step=(\d+) "
            r"best_step=(\d+) best_val_nll=(\S+) nonimprove_streak=(\d+)")
        lines = [line.strip() for line in training_output.splitlines()
                 if line.strip().startswith("early_stop:")]
        matches = [pattern.fullmatch(line) for line in lines]
        if len(lines) != 1 or matches[0] is None:
            raise RuntimeError("early-stop requires exactly one valid stop marker")
        reason, step_text, best_step_text, best_nll_text, streak_text = matches[0].groups()
        stop_step = int(step_text)
        best_step = int(best_step_text)
        streak = int(streak_text)
        best_nll = float(best_nll_text)
        if best_step < 0 or streak < 0 or not math.isfinite(best_nll):
            raise RuntimeError("early-stop marker has invalid best/streak state")
        num_steps = re.findall(r"^num_steps:\s+(\d+)\s*$", training_output, re.M)
        if len(num_steps) != 1 or int(num_steps[0]) != stop_step:
            raise RuntimeError("early-stop/num_steps marker mismatch")
        minimum = EARLY_STOP_SPEC["min_step"]
        val_every = EARLY_STOP_SPEC["val_every"]
        if (stop_step < minimum or stop_step > MAX_STEPS or
                stop_step % val_every != 0):
            raise RuntimeError("early-stop step is outside the validated schedule")
        if reason == "max_steps":
            if stop_step != MAX_STEPS:
                raise RuntimeError("max_steps stop marker has the wrong step")
        else:
            if not (minimum <= stop_step < MAX_STEPS):
                raise RuntimeError("patience stop marker has the wrong step")
            if streak < EARLY_STOP_SPEC["patience"]:
                raise RuntimeError("patience stop marker has an insufficient streak")
        required = [item for item in PERIODIC_FILES if item["step"] <= stop_step]
        if not any(item["step"] == minimum for item in required):
            raise RuntimeError("early-stop minimum periodic save is not declared")
        if stop_step == MAX_STEPS and not any(
                item["step"] == MAX_STEPS for item in required):
            raise RuntimeError("max-steps periodic save is not declared")
        return required

    def copy_periodic_checkpoints():
        """Commit every valid marker-matching file, including valid subsets."""
        nonlocal preservation_failed
        if remaining_seconds() <= 0:
            print("PERIODIC_CHECKPOINT_VOLUME_ERROR=deadline exceeded", flush=True)
            preservation_failed = True
            return
        periodic_files = required_periodic_files()
        if not periodic_files:
            return
        if not save_to_volume:
            print("PERIODIC_CHECKPOINT_VOLUME_ERROR=volume save disabled", flush=True)
            preservation_failed = True
            return

        errors = []

        def fail(message):
            errors.append(str(message).replace("\n", " "))
            print(f"PERIODIC_CHECKPOINT_VOLUME_ERROR={errors[-1]}", flush=True)

        expected = {item["step"]: item for item in periodic_files}
        marker_pattern = re.compile(
            r"periodic_checkpoint step=(\d+) path=(\S+) "
            r"bytes=(\d+) sha256=([0-9a-f]{64})")
        markers = {}
        invalid_steps = set()
        for raw_line in training_output.splitlines():
            line = raw_line.strip()
            if not (line == "periodic_checkpoint" or
                    line.startswith("periodic_checkpoint ")):
                continue
            match = marker_pattern.fullmatch(line)
            if not match:
                fail(f"malformed trainer marker: {line}")
                step_match = re.match(r"periodic_checkpoint step=(\d+)(?:\s|$)", line)
                if step_match:
                    step = int(step_match.group(1))
                    if step in expected:
                        invalid_steps.add(step)
                        markers.pop(step, None)
                continue
            step_text, path, size_text, sha = match.groups()
            step = int(step_text)
            item = expected.get(step)
            if item is None:
                fail(f"extra trainer marker step={step}")
                continue
            if step in markers or step in invalid_steps:
                invalid_steps.add(step)
                markers.pop(step, None)
                fail(f"duplicate trainer marker step={step}")
                continue
            if path != item["relative"]:
                invalid_steps.add(step)
                fail(f"wrong trainer path step={step} path={path}")
                continue
            markers[step] = {"step": step, "path": path,
                             "bytes": int(size_text), "sha256": sha}
        for step in sorted(expected):
            if step not in markers and step not in invalid_steps:
                fail(f"missing trainer marker step={step}")

        directories = sorted({item["directory"] for item in periodic_files})
        if len(directories) != 1:
            fail("periodic files must share one save directory")
            preservation_failed = True
            return
        directory = directories[0]
        source_dir = os.path.join(workdir, directory)
        try:
            info = os.lstat(source_dir)
            if (not stat.S_ISDIR(info.st_mode) or
                    stat.S_IMODE(info.st_mode) != 0o700):
                raise RuntimeError("periodic save directory is missing, unsafe, or not mode 0700")
            actual_names = set(os.listdir(source_dir))
        except Exception as error:
            fail(str(error))
            preservation_failed = True
            return
        expected_names = {item["name"] for item in periodic_files}
        for name in sorted(actual_names - expected_names):
            fail(f"extra periodic file: {directory}/{name}")

        copied = []
        for item in periodic_files:
            step = item["step"]
            marker = markers.get(step)
            if step in invalid_steps or marker is None:
                continue
            source = os.path.join(source_dir, item["name"])
            try:
                info = os.lstat(source)
                if (not stat.S_ISREG(info.st_mode) or
                        stat.S_IMODE(info.st_mode) != 0o600):
                    raise RuntimeError(f"periodic source mode is not regular 0600: {source}")
                with open(source, "rb") as handle:
                    data = handle.read()
                size = len(data)
                sha = hashlib.sha256(data).hexdigest()
                if size != marker["bytes"]:
                    raise RuntimeError(
                        f"trainer/remote size mismatch step={step}: "
                        f"{marker['bytes']} != {size}")
                if sha != marker["sha256"]:
                    raise RuntimeError(f"trainer/remote SHA256 mismatch step={step}")

                run_dir = os.path.join(VOLUME_MOUNT, run_tag)
                dest_dir = os.path.join(run_dir, directory)
                os.makedirs(dest_dir, exist_ok=True)
                for private_dir in (run_dir, dest_dir):
                    info = os.lstat(private_dir)
                    if not stat.S_ISDIR(info.st_mode):
                        raise RuntimeError(f"unsafe periodic volume directory: {private_dir}")
                    os.chmod(private_dir, 0o700)
                destination = os.path.join(dest_dir, item["name"])
                if os.path.lexists(destination):
                    raise RuntimeError(f"periodic volume target already exists: {destination}")
                descriptor = os.open(
                    destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(descriptor, "wb") as handle:
                    written = handle.write(data)
                    if written != len(data):
                        raise RuntimeError(f"short periodic volume write: {destination}")
                os.chmod(destination, 0o600)
                with open(destination, "rb") as handle:
                    preserved = handle.read()
                info = os.lstat(destination)
                if (not stat.S_ISREG(info.st_mode) or
                        stat.S_IMODE(info.st_mode) != 0o600 or
                        len(preserved) != size or
                        hashlib.sha256(preserved).hexdigest() != sha):
                    raise RuntimeError(f"periodic volume readback mismatch: {destination}")
                copied.append({"step": step,
                               "path": f"{run_tag}/{item['relative']}",
                               "bytes": size, "sha256": sha})
            except Exception as error:
                # Keep other valid artifacts eligible for preservation. No
                # failed source or destination artifact is deleted or retried.
                fail(str(error))

        if copied:
            try:
                volume.commit()
            except Exception as error:
                fail(f"periodic volume commit failed: {error}")
                copied = []
        if copied:
            total = sum(record["bytes"] for record in copied)
            print(f"PERIODIC_CHECKPOINT_VOLUME_COMMIT files={len(copied)} "
                  f"bytes={total}", flush=True)
            for record in copied:
                print(f"PERIODIC_CHECKPOINT_VOLUME step={record['step']} "
                      f"path={record['path']} bytes={record['bytes']} "
                      f"sha256={record['sha256']}", flush=True)
        if errors:
            preservation_failed = True
        else:
            total = sum(record["bytes"] for record in copied)
            print(f"PERIODIC_CHECKPOINT_VOLUME_PASS files={len(copied)} "
                  f"bytes={total}", flush=True)

    # Final preservation is always attempted first and is never gated on a
    # periodic error. Periodic preservation is independently attempted next.
    copy_final_checkpoint()
    try:
        copy_periodic_checkpoints()
    except Exception as error:
        print(f"PERIODIC_CHECKPOINT_VOLUME_ERROR={error}", flush=True)
        preservation_failed = True

    if remaining_seconds() <= 0:
        return 124
    if preservation_failed and training_returncode == 0:
        return 2
    return training_returncode


@app.function(image=cuda_image, gpu=__GPU__, timeout=BUDGET, cpu=8.0, memory=32768,
              volumes={VOLUME_MOUNT: volume})
def run_experiment(command: str, files_blob: bytes, want_checkpoint: bool,
                   save_to_volume: bool, run_tag: str) -> int:
    """Independent remote backstop for the shared absolute wall-clock deadline."""
    import threading
    import time

    remaining = DEADLINE - time.time()
    if remaining <= 0:
        print("modal_remote_timeout: deadline already exhausted", flush=True)
        return 124
    if remaining > BUDGET:
        print("modal_remote_timeout: remote clock skew would extend the budget",
              flush=True)
        return 124

    def expire():
        # Timer is cancelable on every normal return. If any remote operation
        # (including a volume commit) stalls, this kills the function process
        # at the same absolute deadline as the local client and pool.
        print("modal_remote_timeout: absolute deadline exhausted", flush=True)
        os._exit(124)

    watchdog = threading.Timer(remaining, expire)
    watchdog.daemon = True
    watchdog.start()
    try:
        return _run_experiment_impl(
            command, files_blob, want_checkpoint, save_to_volume, run_tag)
    finally:
        watchdog.cancel()


@app.local_entrypoint()
def main():
    import gzip
    import hashlib
    import pickle
    import stat

    files = {}
    for rel in __SEND_FILES__:
        full = os.path.join(REPO_ROOT, rel)
        if os.path.exists(full):
            with open(full, "rb") as f:
                files[rel] = f.read()
    data_dir = os.path.join(REPO_ROOT, "data")
    if os.path.isdir(data_dir):
        for fname in sorted(os.listdir(data_dir)):
            with open(os.path.join(data_dir, fname), "rb") as f:
                files[f"data/{fname}"] = f.read()

    # Ship only the verified local regular file. There is deliberately no
    # volume latest/ fallback: eval identity must fail closed before launch.
    ckpt_rel = __CHECKPOINT_FILE__
    if ckpt_rel:
        full = os.path.join(REPO_ROOT, ckpt_rel)
        info = os.lstat(full)
        if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
            raise RuntimeError(f"checkpoint is not a regular non-symlink file: {full}")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(full, flags)
        with os.fdopen(descriptor, "rb") as f:
            opened = os.fstat(f.fileno())
            if not stat.S_ISREG(opened.st_mode):
                raise RuntimeError(f"checkpoint changed type while shipping: {full}")
            payload = f.read()
        actual_sha = hashlib.sha256(payload).hexdigest()
        if EXPECT_CHECKPOINT_SHA256 is not None and actual_sha != EXPECT_CHECKPOINT_SHA256:
            raise RuntimeError(
                f"checkpoint SHA256 mismatch while shipping: {actual_sha} != "
                f"{EXPECT_CHECKPOINT_SHA256}")
        files["checkpoint.bin"] = payload
        print(f"[modal] shipping checkpoint {ckpt_rel} -> checkpoint.bin "
              f"sha256={actual_sha}", flush=True)

    print(f"[modal] shipping {len(files)} files "
          f"({sum(len(v) for v in files.values()) / 1e6:.1f} MB raw)", flush=True)
    blob = gzip.compress(pickle.dumps(files))
    code = run_experiment.remote(COMMAND, blob, WANT_CHECKPOINT, SAVE_TO_VOLUME, RUN_TAG)
    print(f"REMOTE_EXIT_CODE={code}", flush=True)
    if isinstance(code, int) and code != 0:
        sys.exit(code)
'''


def read_local_checkpoint(args):
    """Read and authenticate the exact local checkpoint or raise ValueError.

    The final component must be a regular file and must not be a symlink.
    O_NOFOLLOW and fstat close the check/open race where the platform offers
    it. Eval-only callers must additionally pin --expect-checkpoint-sha256.
    """
    local = os.path.join(REPO_ROOT, args.checkpoint)
    expected = getattr(args, "expect_checkpoint_sha256", None)
    if expected is not None and not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("--expect-checkpoint-sha256 must be 64 lowercase hex characters")
    try:
        info = os.lstat(local)
    except OSError as error:
        raise ValueError(f"local checkpoint is required for --infer: {local}: {error}") from error
    if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise ValueError(f"local checkpoint must be a regular non-symlink file: {local}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(local, flags)
        with os.fdopen(descriptor, "rb") as handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode):
                raise ValueError(f"local checkpoint changed type while opening: {local}")
            payload = handle.read()
    except ValueError:
        raise
    except OSError as error:
        raise ValueError(f"local checkpoint cannot be opened safely: {local}: {error}") from error
    actual = hashlib.sha256(payload).hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(
            f"local checkpoint SHA256 mismatch: {actual} != {expected}")
    return local, payload, actual


def infer_checkpoint(args):
    """Return (remote --checkpoint argument, local file to ship).

    Every infer uses the authenticated local file shipped as checkpoint.bin.
    Volume latest/checkpoint.bin fallback is intentionally removed.
    """
    read_local_checkpoint(args)
    return "checkpoint.bin", args.checkpoint


def positive_integer_budget(value) -> int:
    """Return an exact positive integer-second budget or raise ValueError."""
    if isinstance(value, bool):
        raise ValueError("time budget must be a positive integer number of seconds")
    try:
        number = decimal.Decimal(str(value).strip())
    except (decimal.InvalidOperation, TypeError, ValueError) as error:
        raise ValueError("time budget must be a positive integer number of seconds") from error
    if (not number.is_finite() or number <= 0 or
            number != number.to_integral_value()):
        raise ValueError("time budget must be a finite positive integer number of seconds")
    seconds = int(number)
    if seconds > MODAL_MAX_TIMEOUT_SECONDS:
        raise ValueError(
            f"time budget must be <= Modal's {MODAL_MAX_TIMEOUT_SECONDS}-second maximum")
    return seconds


def job_deadlines(budget: int):
    """Return one aligned local/remote deadline using the earliest time source.

    Pool exports both timestamps. A single remaining duration is derived from
    the budget and both values so inconsistent clocks/environment cannot give
    the remote a later deadline than the local client. Either value may shorten
    the budget; neither can extend it. Exactly one supplied value is invalid.
    """
    raw_monotonic = os.environ.get(POOL_DEADLINE_MONOTONIC_ENV)
    raw_wall = os.environ.get(POOL_DEADLINE_WALL_ENV)
    if (raw_monotonic is None) != (raw_wall is None):
        raise ValueError(
            f"{POOL_DEADLINE_MONOTONIC_ENV} and {POOL_DEADLINE_WALL_ENV} "
            "must be supplied together")
    remaining = float(budget)
    if raw_monotonic is not None:
        try:
            pool_monotonic = float(raw_monotonic)
            pool_wall = float(raw_wall)
        except ValueError as error:
            raise ValueError("pool deadline timestamps must be finite") from error
        if not math.isfinite(pool_monotonic) or not math.isfinite(pool_wall):
            raise ValueError("pool deadline timestamps must be finite")
        remaining = min(remaining,
                        pool_monotonic - time.monotonic(),
                        pool_wall - time.time())
    return time.monotonic() + remaining, time.time() + remaining

def build_command(args) -> str:
    arch = {"T4": "75", "L4": "89", "A100": "80", "H100": "90"}.get(args.gpu.upper())
    arch_arg = f" -DCMAKE_CUDA_ARCHITECTURES={arch}" if arch else ""
    compute_dtype = getattr(args, "compute_dtype", None)
    dtype_arg = f"--compute-dtype {compute_dtype}" if compute_dtype else ""
    build = (f"cmake -B build -S . -DCMAKE_BUILD_TYPE=Release{arch_arg} "
             "&& cmake --build build -j8")
    if getattr(args, "ssm_scan_test", False):
        return (build + " --target ssm_scan_parallel_test"
                " && ./build/ssm_scan_parallel_test")
    if args.build_only:
        return build
    if args.infer:
        ckpt_arg, _ship = infer_checkpoint(args)
        return (build + " && "
                f"./build/infer --data data --checkpoint {ckpt_arg} "
                f"--split {args.split} --num-examples {args.num_examples} "
                f"--seq-len {args.seq_len} "
                + ("--eval-only " if getattr(args, "eval_only", False) else "")
                + ("--strict-seq-len " if args.strict_seq_len else "")
                + ("--role-row-fallback " if args.role_row_fallback else "")
                + f"--d-model {args.d_model} --n-heads {args.n_heads} "
                f"--n-layers {args.n_layers} --d-ff {args.d_ff} "
                f"--seed {args.seed}"
                + (f" {dtype_arg}" if dtype_arg else "")
                + (" --a1-pool" if args.a1_pool else "")
                + (f" --a1-iterative {args.a1_iterative}"
                   if getattr(args, "a1_iterative", None) else "")
                + (f" --temperature {args.temperature}"
                   if getattr(args, "temperature", None) is not None else "")
                + (" --probs-full" if getattr(args, "probs_full", False) else ""))
    train = (f"./build/train --data data --time-budget {args.time_budget} "
             f"--batch-size {args.batch_size} --seq-len {args.seq_len} "
             f"--d-model {args.d_model} --n-heads {args.n_heads} "
             f"--n-layers {args.n_layers} --d-ff {args.d_ff} "
             f"--lr {args.lr} --seed {args.seed} --eval-every {args.eval_every} "
                        + (f"--max-steps {args.max_steps} " if args.max_steps > 0 else "")
                        + ("--strict-seq-len " if args.strict_seq_len else "")
                        + ("--a1-pool " if args.a1_pool else "")
                        + (f"{dtype_arg} " if dtype_arg else "")
                        + args.train_args + " "
             f"--output checkpoint.bin")
    return build + " && " + train


def _find_downloaded_file(tmpdir: str, basename: str):
    """Locate a downloaded file inside tmpdir (modal volume get may nest dirs)."""
    matches = []
    for root, _dirs, files in os.walk(tmpdir):
        for fn in files:
            if fn == basename:
                matches.append(os.path.join(root, fn))
    if matches:
        return matches[0]
    all_files = []
    for root, _dirs, files in os.walk(tmpdir):
        for fn in files:
            all_files.append(os.path.join(root, fn))
    return all_files[0] if all_files else None


def _kill_process_group(proc):
    """Kill a start_new_session child and its descendants, then reap it."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _run_volume_get(argv, deadline):
    """Run one volume-get with an optional process-group hard deadline."""
    if deadline is None:
        # Manual fetch-only compatibility path; pooled train/eval always passes
        # a deadline and therefore always takes the group-scoped branch below.
        return subprocess.run(argv, capture_output=True, text=True)
    if time.monotonic() >= deadline:
        raise subprocess.TimeoutExpired(cmd=argv, timeout=0)
    proc = subprocess.Popen(
        argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True)
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(cmd=argv, timeout=0)
        stdout, stderr = proc.communicate(timeout=remaining)
        if time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(cmd=argv, timeout=remaining)
        return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        proc.communicate()
        raise


def fetch_from_volume(volume_name: str, remote_path: str, local_path: str,
                      expect_size: int = None, expect_sha256: str = None,
                      exclusive: bool = False, deadline: float = None) -> bool:
    """Download remote_path from a Modal Volume to local_path via the modal CLI.

    Verifies the downloaded file's size and sha256 against the sidecar
    meta.json in the volume (when present) and against expect_* values
    (when given). Returns True iff all available checks pass.
    """
    import hashlib
    import json
    import shutil

    basename = os.path.basename(remote_path.rstrip("/"))
    tmpdir = tempfile.mkdtemp(prefix="m5-ckpt-fetch-")
    meta_tmpdir = tempfile.mkdtemp(prefix="m5-ckpt-meta-")
    try:
        get_argv = ["modal", "volume", "get", volume_name, remote_path, tmpdir]
        proc = _run_volume_get(get_argv, deadline)
        if proc.returncode != 0:
            print(f"error: modal volume get failed for {remote_path}:\n"
                  f"{proc.stdout}{proc.stderr}", file=sys.stderr)
            return False
        src = _find_downloaded_file(tmpdir, basename)
        if src is None:
            print(f"error: download produced no file for {remote_path}",
                  file=sys.stderr)
            return False

        # Best-effort sidecar meta.json from the same remote directory.
        remote_dir = os.path.dirname(remote_path.rstrip("/"))
        sidecar = f"{remote_dir}/meta.json" if remote_dir else "meta.json"
        meta = None
        meta_argv = ["modal", "volume", "get", volume_name, sidecar, meta_tmpdir]
        mproc = _run_volume_get(meta_argv, deadline)
        if mproc.returncode == 0:
            msrc = _find_downloaded_file(meta_tmpdir, "meta.json")
            if msrc:
                try:
                    with open(msrc) as f:
                        meta = json.load(f)
                except (OSError, json.JSONDecodeError):
                    meta = None

        dest_dir = os.path.dirname(os.path.abspath(local_path))
        os.makedirs(dest_dir, exist_ok=True)
        if exclusive:
            descriptor = os.open(
                local_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with open(src, "rb") as source, os.fdopen(descriptor, "wb") as target:
                shutil.copyfileobj(source, target)
        else:
            shutil.copyfile(src, local_path)
        os.chmod(dest_dir, 0o700)
        os.chmod(local_path, 0o600)

        with open(local_path, "rb") as f:
            data = f.read()
        size = len(data)
        sha = hashlib.sha256(data).hexdigest()

        ok = True
        mode = os.stat(local_path).st_mode & 0o777
        print(f"downloaded {remote_path} -> {local_path}")
        print(f"local  size={size} sha256={sha} mode={mode:04o}")
        if mode != 0o600:
            print(f"CHECKPOINT MODE MISMATCH: {mode:04o} != 0600",
                  file=sys.stderr)
            ok = False
        if meta:
            print(f"remote size={meta.get('size')} sha256={meta.get('sha256')}"
                  f" (sidecar meta.json, run_tag={meta.get('run_tag')})")
            if meta.get("size") is not None and meta["size"] != size:
                print("SIZE MISMATCH vs sidecar meta.json", file=sys.stderr)
                ok = False
            if meta.get("sha256") and meta["sha256"] != sha:
                print("SHA256 MISMATCH vs sidecar meta.json", file=sys.stderr)
                ok = False
        if expect_size is not None:
            print(f"remote size={expect_size} (reported by training run)")
            if expect_size != size:
                print("SIZE MISMATCH vs training-run report", file=sys.stderr)
                ok = False
        if expect_sha256:
            if expect_sha256 != sha:
                print("SHA256 MISMATCH vs training-run report", file=sys.stderr)
                ok = False
        if ok:
            print(f"VERIFY OK: {local_path} ({size} bytes, sha256={sha})")
        return ok
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        shutil.rmtree(meta_tmpdir, ignore_errors=True)


def periodic_spec_for_output(output: str, spec: list[dict],
                             early_stop: dict | None) -> list[dict]:
    """Filter scheduled saves to the authenticated actual early-stop step."""
    if not early_stop:
        return spec
    pattern = re.compile(
        r"early_stop: reason=(patience|max_steps) step=(\d+) "
        r"best_step=(\d+) best_val_nll=(\S+) nonimprove_streak=(\d+)")
    lines = [line.strip() for line in output.splitlines()
             if line.strip().startswith("early_stop:")]
    matches = [pattern.fullmatch(line) for line in lines]
    if len(lines) != 1 or matches[0] is None:
        raise RuntimeError("early-stop requires exactly one valid stop marker")
    reason, step_text, best_step_text, best_nll_text, streak_text = matches[0].groups()
    stop_step = int(step_text)
    best_step = int(best_step_text)
    streak = int(streak_text)
    import math
    if best_step < 0 or streak < 0 or not math.isfinite(float(best_nll_text)):
        raise RuntimeError("early-stop marker has invalid best/streak state")
    num_steps = re.findall(r"^num_steps:\s+(\d+)\s*$", output, re.M)
    if len(num_steps) != 1 or int(num_steps[0]) != stop_step:
        raise RuntimeError("early-stop/num_steps marker mismatch")
    minimum = early_stop["min_step"]
    maximum = early_stop["max_steps"]
    val_every = early_stop["val_every"]
    if (stop_step < minimum or stop_step > maximum or
            stop_step % val_every != 0):
        raise RuntimeError("early-stop step is outside the validated schedule")
    if reason == "max_steps":
        if stop_step != maximum:
            raise RuntimeError("max_steps stop marker has the wrong step")
    else:
        if not (minimum <= stop_step < maximum):
            raise RuntimeError("patience stop marker has the wrong step")
        if streak < early_stop["patience"]:
            raise RuntimeError("patience stop marker has an insufficient streak")
    required = [item for item in spec if item["step"] <= stop_step]
    if not any(item["step"] == minimum for item in required):
        raise RuntimeError("early-stop minimum periodic save is not declared")
    if stop_step == maximum and not any(item["step"] == maximum for item in required):
        raise RuntimeError("max-steps periodic save is not declared")
    return required



def _periodic_trainer_plan(output: str, spec: list[dict]):
    """Parse trainer markers without trusting their claimed file identity."""
    expected = {item["step"]: item for item in spec}
    pattern = re.compile(
        r"periodic_checkpoint step=(\d+) path=(\S+) "
        r"bytes=(\d+) sha256=([0-9a-f]{64})")
    records = {}
    invalid = set()
    errors = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not (line == "periodic_checkpoint" or
                line.startswith("periodic_checkpoint ")):
            continue
        match = pattern.fullmatch(line)
        if not match:
            errors.append(f"malformed trainer marker: {line}")
            step_match = re.match(r"periodic_checkpoint step=(\d+)(?:\s|$)", line)
            if step_match:
                step = int(step_match.group(1))
                if step in expected:
                    invalid.add(step)
                    records.pop(step, None)
            continue
        step_text, path, size_text, sha = match.groups()
        step = int(step_text)
        item = expected.get(step)
        if item is None:
            errors.append(f"extra trainer marker step={step}")
            continue
        if step in records or step in invalid:
            invalid.add(step)
            records.pop(step, None)
            errors.append(f"duplicate trainer marker step={step}")
            continue
        if path != item["relative"]:
            invalid.add(step)
            errors.append(f"wrong trainer path step={step} path={path}")
            continue
        size = int(size_text)
        if size <= 0:
            invalid.add(step)
            errors.append(f"wrong trainer size step={step} bytes={size}")
            continue
        records[step] = {"step": step, "path": path,
                         "bytes": size, "sha256": sha}
    for item in spec:
        step = item["step"]
        if step not in records and step not in invalid:
            errors.append(f"missing trainer marker step={step}")
    return records, errors



def periodic_preservation_plan(output: str, spec: list[dict], run_tag: str,
                               early_stop: dict | None = None):
    """Return locally downloadable records and all chain/consistency errors.

    Valid records remain usable when another artifact is bad or the scheduled
    set is incomplete. Callers must finish those downloads before failing.
    """
    spec = periodic_spec_for_output(output, spec, early_stop)
    if not spec:
        return [], []
    trainer, errors = _periodic_trainer_plan(output, spec)
    expected = {item["step"]: item for item in spec}
    pattern = re.compile(
        r"PERIODIC_CHECKPOINT_VOLUME step=(\d+) path=(\S+) "
        r"bytes=(\d+) sha256=([0-9a-f]{64})")
    volume = {}
    invalid = set()
    pass_markers = []
    commit_markers = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.startswith("PERIODIC_CHECKPOINT_VOLUME_ERROR"):
            errors.append(line.split("=", 1)[1] if "=" in line else line)
            continue
        if line.startswith("PERIODIC_CHECKPOINT_VOLUME_PASS"):
            pass_markers.append(line)
            continue
        if line.startswith("PERIODIC_CHECKPOINT_VOLUME_COMMIT"):
            commit_markers.append(line)
            continue
        if not (line == "PERIODIC_CHECKPOINT_VOLUME" or
                line.startswith("PERIODIC_CHECKPOINT_VOLUME ")):
            continue
        match = pattern.fullmatch(line)
        if not match:
            errors.append(f"malformed volume marker: {line}")
            continue
        step_text, path, size_text, sha = match.groups()
        step = int(step_text)
        item = expected.get(step)
        if item is None:
            errors.append(f"extra volume marker step={step}")
            continue
        if step in volume or step in invalid:
            invalid.add(step)
            volume.pop(step, None)
            errors.append(f"duplicate volume marker step={step}")
            continue
        expected_path = f"{run_tag}/{item['relative']}"
        if path != expected_path:
            invalid.add(step)
            errors.append(f"wrong volume path step={step} path={path}")
            continue
        size = int(size_text)
        reported = trainer.get(step)
        if reported is None:
            invalid.add(step)
            errors.append(f"volume marker lacks a valid trainer marker step={step}")
            continue
        if size <= 0 or size != reported["bytes"]:
            invalid.add(step)
            errors.append(f"trainer/volume size mismatch step={step}")
            continue
        if sha != reported["sha256"]:
            invalid.add(step)
            errors.append(f"trainer/volume SHA256 mismatch step={step}")
            continue
        volume[step] = {"step": step, "path": path,
                        "bytes": size, "sha256": sha}

    for item in spec:
        step = item["step"]
        if step in trainer and step not in volume and step not in invalid:
            errors.append(f"missing volume marker step={step}")
    records = [volume[item["step"]] for item in spec
               if item["step"] in volume and item["step"] not in invalid]
    total = sum(record["bytes"] for record in records)
    expected_commit = (f"PERIODIC_CHECKPOINT_VOLUME_COMMIT files={len(records)} "
                       f"bytes={total}")
    if records:
        if commit_markers != [expected_commit]:
            errors.append("periodic remote COMMIT marker mismatch")
    elif commit_markers:
        errors.append("extra periodic remote COMMIT marker")

    expected_pass = (f"PERIODIC_CHECKPOINT_VOLUME_PASS files={len(spec)} "
                     f"bytes={total}")
    if pass_markers:
        if len(records) != len(spec) or pass_markers != [expected_pass]:
            errors.append("periodic remote PASS marker mismatch")
        if errors:
            errors.append("periodic remote PASS accompanies failure markers")
    elif not errors and len(records) == len(spec):
        errors.append("missing periodic remote PASS marker")
    return records, errors



def periodic_volume_records(output: str, spec: list[dict], run_tag: str,
                            early_stop: dict | None = None) -> list[dict]:
    """Return records only for a complete, fully verified remote chain."""
    spec = periodic_spec_for_output(output, spec, early_stop)
    records, errors = periodic_preservation_plan(output, spec, run_tag)
    if errors:
        raise RuntimeError("; ".join(dict.fromkeys(errors)))
    if len(records) != len(spec):
        raise RuntimeError("periodic remote marker count mismatch")
    return records



def _first_symlink_component(path: str):
    absolute = os.path.abspath(path)
    drive, tail = os.path.splitdrive(absolute)
    current = drive + os.sep
    for component in tail.split(os.sep):
        if not component:
            continue
        current = os.path.join(current, component)
        if os.path.islink(current):
            return current
    return None



def resolve_periodic_output(path: str) -> str:
    """Resolve a new output path while rejecting every symlink component."""
    absolute = os.path.abspath(path)
    link = _first_symlink_component(absolute)
    if link:
        raise ValueError(f"--periodic-out contains a symlink component: {link}")
    normalized = os.path.realpath(absolute)
    repo_root = os.path.realpath(REPO_ROOT)
    try:
        inside_repo = os.path.commonpath((repo_root, normalized)) == repo_root
    except ValueError:
        inside_repo = False
    if inside_repo:
        raise ValueError("--periodic-out must be outside the repository worktree")
    # Check both the lexical and resolved paths; neither may already exist.
    if os.path.lexists(absolute) or os.path.lexists(normalized):
        raise ValueError("--periodic-out must not already exist")
    return normalized



def download_periodic_checkpoints(args, spec: list[dict], run_tag: str,
                                  output: str, deadline: float = None) -> list[dict]:
    """Download every valid record, then report any incomplete/failed chain."""
    import hashlib
    import stat

    try:
        output_dir = resolve_periodic_output(args.periodic_out)
    except ValueError as error:
        raise RuntimeError(str(error)) from error
    spec = periodic_spec_for_output(
        output, spec, getattr(args, "early_stop_spec", None))
    records, errors = periodic_preservation_plan(output, spec, run_tag)
    if not records:
        detail = "; ".join(dict.fromkeys(errors)) or "no valid periodic markers"
        raise RuntimeError(detail)
    os.makedirs(output_dir, mode=0o700, exist_ok=False)
    os.chmod(output_dir, 0o700)
    by_step = {record["step"]: record for record in records}
    completed = []
    for item in spec:
        record = by_step.get(item["step"])
        if record is None:
            continue
        local_path = os.path.join(output_dir, item["name"])
        try:
            ok = fetch_from_volume(
                args.volume, record["path"], local_path,
                expect_size=record["bytes"], expect_sha256=record["sha256"],
                exclusive=True, deadline=deadline)
            if not ok:
                raise RuntimeError("download verification failed")
            info = os.lstat(local_path)
            if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
                raise RuntimeError("local mode is not regular 0600")
            with open(local_path, "rb") as handle:
                payload = handle.read()
            size = len(payload)
            sha = hashlib.sha256(payload).hexdigest()
            if size != record["bytes"] or sha != record["sha256"]:
                raise RuntimeError("local identity mismatch")
        except Exception as error:
            # Preserve partial downloads for diagnosis and continue with other
            # valid artifacts; no retry or silent cleanup is permitted.
            errors.append(f"{item['name']}: {error}")
            continue
        print(f"PERIODIC_CHECKPOINT_DOWNLOAD_PASS step={item['step']} "
              f"path={local_path} bytes={size} sha256={sha} mode=0600", flush=True)
        completed.append({**record, "local_path": local_path, "mode": "0600"})

    info = os.lstat(output_dir)
    if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700:
        errors.append("periodic output directory mode mismatch")
    actual_names = set(os.listdir(output_dir))
    declared_names = {item["name"] for item in spec}
    for name in sorted(actual_names - declared_names):
        errors.append(f"extra periodic local file: {name}")
    for record in completed:
        name = os.path.basename(record["local_path"])
        if name not in actual_names:
            errors.append(f"missing periodic local file: {name}")
    if errors:
        raise RuntimeError(
            "periodic checkpoint retrieval incomplete: " +
            "; ".join(dict.fromkeys(errors)))
    return completed


def checkpoint_to_ship(args):
    """Local checkpoint file to ship to the remote, or None.

    Only --infer loads a checkpoint, so only infer renders may ship one.
    Build-only, training, and fetch-checkpoint renders must pass None so the
    multi-MB checkpoint is never transferred unnecessarily (mode isolation);
    the template ships the file only when this value is truthy.
    """
    if not args.infer:
        return None
    return infer_checkpoint(args)[1]


def render_app_source(args, command, run_tag, save_to_volume,
                      deadline_wall: float = None) -> str:
    """Render the self-contained Modal app source for this run."""
    budget = positive_integer_budget(getattr(args, "time_budget", None))
    if deadline_wall is None:
        deadline_wall = time.time() + budget
    if not math.isfinite(deadline_wall):
        raise ValueError("Modal deadline must be finite")
    ship = checkpoint_to_ship(args)
    periodic_spec = getattr(args, "periodic_spec", None)
    if periodic_spec is None:
        periodic_spec = periodic_save_spec(args.train_args)
    early_stop = getattr(args, "early_stop_spec", None)
    if early_stop is None:
        early_stop = early_stop_spec(args.train_args)
    return (APP_TEMPLATE
            .replace("__REPO_ROOT__", repr(REPO_ROOT))
            .replace("__COMMAND__", repr(command))
            .replace("__GPU__", repr(args.gpu))
            .replace("__WANT_CHECKPOINT__", repr(bool(args.keep)))
            .replace("__SAVE_TO_VOLUME__", repr(bool(save_to_volume)))
            .replace("__RUN_TAG__", repr(run_tag))
            .replace("__VOLUME_NAME__", repr(args.volume))
            .replace("__VOLUME_MOUNT__", repr(VOLUME_MOUNT))
            .replace("__REMOTE_WORKDIR__", repr(REMOTE_WORKDIR))
            .replace("__PERIODIC_FILES__", repr(periodic_spec))
            .replace("__EARLY_STOP_SPEC__", repr(early_stop))
            .replace("__MAX_STEPS__", repr(int(args.max_steps)))
            .replace("__BUDGET__", repr(budget))
            .replace("__DEADLINE__", repr(float(deadline_wall)))
            .replace("__EXPECT_CHECKPOINT_SHA256__",
                     repr(getattr(args, "expect_checkpoint_sha256", None)))
            .replace("__SEND_FILES__", repr(SEND_FILES))
            .replace("__CHECKPOINT_FILE__", repr(ship)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run m5-flash-decision on Modal GPU")
    parser.add_argument("--gpu", default="T4", help="GPU type (T4, L4, A100, H100)")
    parser.add_argument("--build-only", action="store_true", help="Only build, don't train")
    parser.add_argument("--ssm-scan-test", action="store_true",
                        help="Build and run the same-process SSM scan CUDA A/B test")
    parser.add_argument("--infer", action="store_true", help="Run v2 inference instead of training")
    parser.add_argument("--time-budget", type=str, default=None,
                        help="Total Modal job wall-clock budget in positive integer "
                             "seconds, including build/upload/remote/download; "
                             "REQUIRED for every Modal launch (not fetch-only)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--eval-only", action="store_true",
                        help="Forward --eval-only to ./build/infer; requires unlabeled tokens/len/K data")
    parser.add_argument("--strict-seq-len", action="store_true",
                        help="Forward --strict-seq-len to ./build/train and "
                             "./build/infer: reject any runtime row truncation, "
                             "T above meta, or missing final [DECIDE] before "
                             "model init (required for the T=1024 no-P1 "
                             "real-NL launch shape and strict eval probes)")
    parser.add_argument("--role-row-fallback", action="store_true",
                        help="Forward --role-row-fallback to ./build/infer ONLY: "
                             "infer-only opt-in (od-review-2 ruling 2026-12-22) for "
                             "the pinned one-row recovery splits odrec_rg_a/"
                             "odrec_rg_b; skips just the host span-guard header "
                             "exit and hard-requires device pool_ok=0 per row. "
                             "Rejected for training runs; any other split exits 1 "
                             "in the infer binary")
    parser.add_argument("--a1-pool", action="store_true",
                        help="Forward --a1-pool to ./build/train|infer: opt-in A1 "
                             "post-SEP option-line pooling readout (O-arm runtime "
                             "flag; not checkpoint-bound; must match train/eval)")
    parser.add_argument("--a1-iterative", type=int, default=None, metavar="R",
                        help="Forward --a1-iterative R to ./build/infer ONLY: "
                             "Arm E iterative pooled-readout refinement "
                             "(checkpoint-bound via the versioned v2 layout; "
                             "accepted values 0 and 3; nonzero requires "
                             "--a1-pool; default 0 is byte-identical)")
    parser.add_argument("--train-args", default="")
    parser.add_argument("--compute-dtype", choices=("fp32", "bf16"), default=None,
                        help="Compute dtype for train or infer; default preserves the FP32 path")
    parser.add_argument("--eval-every", type=int, default=50, help="Print train metrics every N steps")
    parser.add_argument("--keep", action="store_true",
                        help="Download checkpoint.bin locally after the run (via Modal Volume)")
    parser.add_argument("--periodic-out", default=None, metavar="LOCAL_DIR",
                        help="Download declared periodic checkpoints to a new job-unique directory")
    parser.add_argument("--volume", default=DEFAULT_VOLUME,
                        help=f"Modal Volume for checkpoints (default {DEFAULT_VOLUME})")
    parser.add_argument("--no-volume-save", action="store_true",
                        help="Do not write the checkpoint to the Modal Volume")
    parser.add_argument("--fetch-checkpoint", metavar="LOCAL_PATH", default=None,
                        help="Skip training; download a checkpoint from the volume to LOCAL_PATH")
    parser.add_argument("--remote-path", default="latest/checkpoint.bin",
                        help="Path inside the volume for --fetch-checkpoint "
                             "(default latest/checkpoint.bin)")
    parser.add_argument("--checkpoint", default="checkpoint.bin",
                        help="Local regular non-symlink checkpoint file to ship and "
                             "use for --infer (default checkpoint.bin; no volume fallback)")
    parser.add_argument("--expect-checkpoint-sha256", default=None,
                        help="Exact lowercase SHA-256 of the local infer checkpoint; "
                             "REQUIRED for --eval-only and verified before render/shipping")
    parser.add_argument("--split", default="val",
                        help="Dataset split for --infer (default val)")
    parser.add_argument("--num-examples", type=int, default=16,
                        help="Examples to run for --infer (default 16; 0 = whole split)")
    parser.add_argument("--temperature", default=None, metavar="T",
                        help="Forward --temperature T to ./build/infer ONLY: global "
                             "inference temperature, finite and > 0 (default 1 = "
                             "bit-identical); applied inside inference before "
                             "probabilities are emitted")
    parser.add_argument("--probs-full", action="store_true",
                        help="Forward --probs-full to ./build/infer ONLY: option-indexed "
                             "full-precision probability emission for non-OD fit arms; "
                             "rejected with --eval-only (official eval output format "
                             "must stay unchanged)")
    return parser


def validate_args(parser, args) -> None:
    """Reject accidental bare training submissions.

    Every Modal launch requires an explicit finite positive integer-second
    --time-budget. The budget covers local build/upload/remote/download scope;
    fetch-only mode does not launch a Modal app.
    """
    ssm_scan_test = getattr(args, "ssm_scan_test", False)
    if ssm_scan_test and (args.build_only or args.infer or args.fetch_checkpoint):
        parser.error("--ssm-scan-test is mutually exclusive with other run modes")
    if ssm_scan_test and args.keep:
        parser.error("--ssm-scan-test does not produce a checkpoint; --keep is invalid")
    compute_dtype = getattr(args, "compute_dtype", None)
    try:
        legacy_tokens = shlex.split(args.train_args)
    except ValueError as error:
        if has_periodic_save_flags(args.train_args) or has_early_stop_flags(args.train_args):
            parser.error(f"malformed periodic/early-stop --train-args: {error}")
        raise  # Preserve the pre-existing legacy no-periodic failure path.
    legacy_dtype = any(token == "--compute-dtype" or
                       token.startswith("--compute-dtype=")
                       for token in legacy_tokens)
    if args.infer and legacy_dtype:
        parser.error("infer dtype uses --compute-dtype, not --train-args")
    if compute_dtype and legacy_dtype:
        parser.error("dtype specified twice; use only --compute-dtype or --train-args")
    training = (not args.build_only and not ssm_scan_test and not args.infer
                and not args.fetch_checkpoint)
    if not args.fetch_checkpoint and args.time_budget is None:
        parser.error("--time-budget is required for every Modal launch and must "
                     "cover build/upload/remote/download wall time")
    if args.time_budget is not None:
        try:
            args.time_budget = positive_integer_budget(args.time_budget)
        except ValueError as error:
            parser.error(str(error))
    expected_checkpoint_sha = getattr(args, "expect_checkpoint_sha256", None)
    if expected_checkpoint_sha is not None:
        if not args.infer:
            parser.error("--expect-checkpoint-sha256 requires --infer")
        if not re.fullmatch(r"[0-9a-f]{64}", expected_checkpoint_sha):
            parser.error("--expect-checkpoint-sha256 must be 64 lowercase hex characters")
    if getattr(args, "eval_only", False) and expected_checkpoint_sha is None:
        parser.error("--eval-only requires --expect-checkpoint-sha256 for exact final identity")
    if args.infer:
        try:
            infer_checkpoint(args)
        except ValueError as error:
            parser.error(str(error))
    if args.num_examples < 0:
        parser.error("--num-examples must be >= 0")
    if getattr(args, "eval_only", False) and not args.infer:
        parser.error("--eval-only requires --infer and unlabeled tokens/len/K data")
    if args.role_row_fallback and not args.infer:
        parser.error("--role-row-fallback is infer-only (od-review-2 ruling); "
                     "training runs hard-reject it")
    temperature = getattr(args, "temperature", None)
    if temperature is not None:
        if not args.infer:
            parser.error("--temperature is infer-only; training runs hard-reject it")
        token = str(temperature)
        if not re.fullmatch(r"\+?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?", token):
            parser.error("--temperature must be a plain finite decimal number > 0")
        try:
            value = float(token)
        except (ValueError, OverflowError):
            parser.error("--temperature must be a finite number > 0")
        if not math.isfinite(value) or value <= 0.0:
            parser.error("--temperature must be finite and > 0")
    if getattr(args, "probs_full", False):
        if not args.infer:
            parser.error("--probs-full is infer-only; training runs hard-reject it")
        if getattr(args, "eval_only", False):
            parser.error("--probs-full is for non-OD fit arms only and is rejected "
                         "with --eval-only; the official eval output format must "
                         "stay unchanged")
    a1_iterative = getattr(args, "a1_iterative", None)
    if a1_iterative is not None:
        if not args.infer:
            parser.error("--a1-iterative is infer-only; training runs hard-reject it")
        if a1_iterative not in (0, 3):
            parser.error("--a1-iterative must be exactly 0 (incumbent) or 3 "
                         "(the designed Arm E value)")
        if a1_iterative != 0 and not args.a1_pool:
            parser.error("--a1-iterative requires --a1-pool (pooled option-vector "
                         "refinement only)")
    try:
        periodic_spec = periodic_save_spec(args.train_args)
    except ValueError as error:
        parser.error(str(error))
    args.periodic_spec = periodic_spec
    try:
        early_stop = early_stop_spec(args.train_args)
    except ValueError as error:
        parser.error(str(error))
    args.early_stop_spec = early_stop
    if early_stop:
        if not training:
            parser.error("early stopping requires a training run")
        if not periodic_spec:
            parser.error("early stopping requires --save-at and --save-dir")
        maximum = args.max_steps
        minimum = early_stop["min_step"]
        val_every = early_stop["val_every"]
        if maximum <= 0:
            parser.error("early stopping requires --max-steps > 0")
        if minimum > maximum:
            parser.error("early-stop min-step must be <= --max-steps")
        if minimum % val_every or maximum % val_every:
            parser.error("early-stop min/max steps must be validation steps")
        steps = {item["step"] for item in periodic_spec}
        if minimum not in steps or maximum not in steps:
            parser.error("early stopping requires periodic saves at min-step and max-steps")
        if early_stop["patience"] > maximum // val_every:
            parser.error("early-stop patience exceeds the validation count")
        if not any(token == "--best-output" or token.startswith("--best-output=")
                   for token in legacy_tokens):
            parser.error("early stopping requires --best-output")
        early_stop["max_steps"] = maximum
    periodic_out = getattr(args, "periodic_out", None)
    if periodic_spec:
        if not training:
            parser.error("periodic checkpoint saves require a training run")
        if not periodic_out:
            parser.error("--save-at and --save-dir require --periodic-out")
        if args.max_steps <= 0:
            parser.error("periodic checkpoint saves require --max-steps > 0")
        if any(item["step"] > args.max_steps for item in periodic_spec):
            parser.error("periodic checkpoint steps must be within --max-steps")
    if periodic_out:
        if not training:
            parser.error("--periodic-out requires a training run")
        if not periodic_spec:
            parser.error("--periodic-out requires --save-at and --save-dir")
        if not args.keep:
            parser.error("--periodic-out requires --keep")
        if args.no_volume_save:
            parser.error("--periodic-out requires volume save")
        if not os.path.isabs(periodic_out):
            parser.error("--periodic-out must be an absolute job-unique path")
        try:
            args.periodic_out = resolve_periodic_output(periodic_out)
        except ValueError as error:
            parser.error(str(error))



def run_modal_process(app_file: str, deadline: float, argv=None):
    """Run the Modal CLI until the absolute local deadline.

    Returns (exit_code, captured_output, timed_out). A reader thread keeps the
    pipe drained while wait(timeout=...) enforces the deadline; timeout kills
    the whole local process group and returns the conventional exit code 124.
    Optional argv is a hermetic test seam; production always uses modal run.
    """
    argv = list(argv) if argv is not None else ["modal", "run", app_file]
    if time.monotonic() >= deadline:
        print("modal_local_timeout: deadline expired before provider launch",
              flush=True)
        return 124, "", True
    proc = subprocess.Popen(
        argv,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    captured = []

    def pump():
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            captured.append(line)
        proc.stdout.close()

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    timed_out = False
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(cmd=argv, timeout=0)
        rc = proc.wait(timeout=remaining)
        if time.monotonic() >= deadline:
            timed_out = True
            _kill_process_group(proc)
            proc.wait()
            rc = 124
    except subprocess.TimeoutExpired:
        timed_out = True
        print("modal_local_timeout: total job wall-clock budget exhausted; "
              "killing local process group (remote has the same absolute deadline)",
              flush=True)
        _kill_process_group(proc)
        proc.wait()
        rc = 124
    reader.join(timeout=1.0)
    return rc, "".join(captured), timed_out


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)

    # Standalone fetch mode: no build, no GPU run.
    if args.fetch_checkpoint:
        ok = fetch_from_volume(args.volume, args.remote_path, args.fetch_checkpoint)
        sys.exit(0 if ok else 1)

    # One absolute deadline covers local preparation, Modal build/upload,
    # remote execution, and all requested downloads. The remote app receives
    # the corresponding wall-clock deadline plus a full-budget function backstop.
    budget = args.time_budget
    try:
        deadline, deadline_wall = job_deadlines(budget)
        command = build_command(args)
        import uuid
        run_tag = (time.strftime("%Y%m%d-%H%M%S", time.gmtime())
                   + "-" + uuid.uuid4().hex[:6])
        save_to_volume = ((not args.build_only) and (not args.ssm_scan_test)
                          and (not args.infer) and (not args.no_volume_save))
        app_source = render_app_source(
            args, command, run_tag, save_to_volume, deadline_wall=deadline_wall)
    except ValueError as error:
        parser.error(str(error))

    if time.monotonic() >= deadline:
        print("modal_local_timeout: budget exhausted before provider launch", flush=True)
        sys.exit(124)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(app_source)
        app_file = f.name

    try:
        print(f"GPU: {args.gpu}")
        print(f"command: {command}")
        print(f"run_tag: {run_tag}")
        print(f"time_budget_seconds: {budget} (total job wall clock)")
        print(f"checkpoint volume: {args.volume} "
              f"({'saving to volume' if save_to_volume else 'volume save disabled'})")
        print("running on Modal (first run builds the CUDA image, may take a few minutes)...")

        rc, output, timed_out = run_modal_process(app_file, deadline)
        print(f"MODAL_LOCAL_EXIT_CODE={rc}", flush=True)

        # No preservation download may start or continue after the deadline.
        preservation_failed = False
        if not timed_out and args.keep:
            try:
                vol_path = vol_size = vol_sha = None
                for line in output.splitlines():
                    line = line.strip()
                    if line.startswith("CHECKPOINT_VOLUME_PATH="):
                        vol_path = line.split("=", 1)[1]
                    elif line.startswith("CHECKPOINT_VOLUME_SIZE="):
                        vol_size = int(line.split("=", 1)[1])
                    elif line.startswith("CHECKPOINT_VOLUME_SHA256="):
                        vol_sha = line.split("=", 1)[1]
                if (not vol_path or vol_size is None or
                        not vol_sha or not re.fullmatch(r"[0-9a-f]{64}", vol_sha)):
                    raise RuntimeError("no complete CHECKPOINT_VOLUME marker set")
                ckpt_path = os.path.join(REPO_ROOT, "checkpoint.bin")
                ok = fetch_from_volume(args.volume, vol_path, ckpt_path,
                                       expect_size=vol_size, expect_sha256=vol_sha,
                                       deadline=deadline)
                if not ok:
                    raise RuntimeError("checkpoint download verification failed")
            except Exception as error:
                preservation_failed = True
                print(f"warning: final checkpoint retrieval FAILED: {error}",
                      file=sys.stderr)

        if not timed_out and getattr(args, "periodic_out", None):
            try:
                download_periodic_checkpoints(
                    args, args.periodic_spec, run_tag, output, deadline=deadline)
            except Exception as error:
                preservation_failed = True
                print(f"warning: periodic checkpoint retrieval FAILED: {error}",
                      file=sys.stderr)

        if timed_out or time.monotonic() >= deadline:
            sys.exit(124)
        if preservation_failed and rc == 0:
            sys.exit(1)
        sys.exit(rc)
    finally:
        os.unlink(app_file)


if __name__ == "__main__":
    main()
