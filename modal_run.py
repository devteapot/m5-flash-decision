#!/usr/bin/env python3
"""
modal_run.py — Build and run the CUDA training stack on a Modal GPU.

Usage:
    python3 modal_run.py --time-budget 7200 --max-steps 38400 --seed 42
        # canonical training run (an explicit --time-budget is REQUIRED for
        # training; there is no silent default)
    python3 modal_run.py --build-only         # just verify the build (no budget needed)
    python3 modal_run.py --gpu L4 --ssm-scan-test  # same-process CUDA A/B test
    python3 modal_run.py --gpu H100 --time-budget 7200 --max-steps 38400
    python3 modal_run.py --infer --num-examples 16   # v2 inference (no budget needed)
    python3 modal_run.py --time-budget 7200 --max-steps 38400 --keep
        # also download checkpoint.bin locally
    python3 modal_run.py --time-budget 600 --max-steps 50   # short diagnostic run
    python3 modal_run.py --fetch-checkpoint ./checkpoint.bin   # download only
    python3 modal_run.py --fetch-checkpoint ./ckpt.bin --remote-path RUN_TAG/checkpoint.bin

The canonical training protocol is --time-budget 7200 --max-steps 38400 with
paired --seed values. --build-only, --ssm-scan-test, --infer and
--fetch-checkpoint do not require a budget.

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

How it works: generates a small self-contained Modal app in a temp file.
The app's local entrypoint reads the repo files from disk, gzip+pickles them,
and ships them to a remote GPU function, which writes them to /root/work and
runs the requested shell command (cmake build, training, or inference) with
live-streamed output.

Requires: modal CLI authenticated (modal token set).
"""

import argparse
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# Files sent to the remote machine (relative to repo root).
SEND_FILES = [
    "CMakeLists.txt",
    "prepare.py",
    "src/common.h",
    "src/causal_mask.h",
    "src/option_roles.h",
    "src/model.h",
    "src/lm_head.h",
    "src/lm_data.h",
    "src/lm_emit.h",
    "src/param_init.h",
    "src/ab_plan.h",
    "src/ab_loop.h",
    "src/temperature.h",
    "src/model.cu",
    "src/train.cpp",
    "src/infer.cpp",
    "src/lm_gold_eval.cpp",
    "tools/ssm_scan_parallel_test.cu",
    "tools/causal_attn_device_probe.cu",
]

DEFAULT_VOLUME = "m5-checkpoints"
VOLUME_MOUNT = "/mnt/checkpoints"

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


@app.function(image=cuda_image, gpu=__GPU__, timeout=__REMOTE_TIMEOUT__, cpu=8.0, memory=32768,
              volumes={VOLUME_MOUNT: volume})
def run_experiment(command: str, files_blob: bytes, want_checkpoint: bool,
                   save_to_volume: bool, run_tag: str) -> int:
    import gzip
    import pickle

    files = pickle.loads(gzip.decompress(files_blob))
    workdir = "/root/work"
    os.makedirs(workdir, exist_ok=True)
    for path, content in files.items():
        full = os.path.join(workdir, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(content)

    print(f"[modal] workdir: {workdir}", flush=True)
    print(f"[modal] command: {command}", flush=True)
    subprocess.run(["nvidia-smi"], check=False)

    # Inherit stdout/stderr so output streams live back to the local terminal.
    result = subprocess.run(["bash", "-c", command], cwd=workdir)
    print(f"[modal] remote exit code: {result.returncode}", flush=True)

    if save_to_volume:
        ckpt = os.path.join(workdir, "checkpoint.bin")
        if os.path.exists(ckpt):
            import hashlib
            import json
            import shutil
            import time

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
            # Write to a per-run directory and to latest/ (overwritten each run).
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
        else:
            print("CHECKPOINT_VOLUME_ERROR=checkpoint.bin not found in workdir",
                  flush=True)

    if save_to_volume and __LM_GOLD_EVAL__:
        # Opt-in lm-gold-eval mode: also collect the emission file (the
        # driver's per-position gold-logprob output) under run_tag/ with its
        # own size/sha256 meta + markers, so the host aggregation can replay
        # it locally after download.
        emit = os.path.join(workdir, __EMIT_OUT_NAME__)
        if os.path.exists(emit):
            import hashlib
            import json
            import shutil
            import time

            with open(emit, "rb") as f:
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
            dest_dir = os.path.join(VOLUME_MOUNT, run_tag)
            os.makedirs(dest_dir, exist_ok=True)
            shutil.copyfile(emit, os.path.join(dest_dir, __EMIT_OUT_NAME__))
            with open(os.path.join(dest_dir, "emit_meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
            volume.commit()
            print(f"EMIT_VOLUME_PATH={run_tag}/{__EMIT_OUT_NAME__}", flush=True)
            print(f"EMIT_VOLUME_SIZE={size}", flush=True)
            print(f"EMIT_VOLUME_SHA256={sha}", flush=True)
        else:
            print("EMIT_VOLUME_ERROR=emission file not found in workdir",
                  flush=True)

    return result.returncode


@app.local_entrypoint()
def main():
    import gzip
    import pickle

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

    # Ship the local checkpoint for --infer (remote command uses
    # --checkpoint checkpoint.bin); when absent, the command falls back to
    # the volume's latest/checkpoint.bin mounted at VOLUME_MOUNT.
    ckpt_rel = __CHECKPOINT_FILE__
    if ckpt_rel:
        full = os.path.join(REPO_ROOT, ckpt_rel)
        if os.path.isfile(full):
            with open(full, "rb") as f:
                files["checkpoint.bin"] = f.read()
            print(f"[modal] shipping checkpoint {ckpt_rel} -> checkpoint.bin",
                  flush=True)
        else:
            print(f"[modal] warning: local checkpoint {ckpt_rel} not found",
                  flush=True)

    print(f"[modal] shipping {len(files)} files "
          f"({sum(len(v) for v in files.values()) / 1e6:.1f} MB raw)", flush=True)
    blob = gzip.compress(pickle.dumps(files))
    code = run_experiment.remote(COMMAND, blob, WANT_CHECKPOINT, SAVE_TO_VOLUME, RUN_TAG)
    print(f"REMOTE_EXIT_CODE={code}", flush=True)
    if isinstance(code, int) and code != 0:
        sys.exit(code)
'''


def infer_checkpoint(args):
    """Return (remote --checkpoint argument, local file to ship or None).

    Prefers the local checkpoint file (shipped into the remote workdir as
    checkpoint.bin); falls back to the volume's latest/checkpoint.bin, which
    is mounted in the remote function at VOLUME_MOUNT.
    """
    local = os.path.join(REPO_ROOT, args.checkpoint)
    if os.path.isfile(local):
        return "checkpoint.bin", args.checkpoint
    return f"{VOLUME_MOUNT}/latest/checkpoint.bin", None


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
                + (f" --temperature {args.temperature}"
                   if getattr(args, "temperature", None) is not None else "")
                + (" --probs-full" if getattr(args, "probs_full", False) else ""))
    train_tb = (args.train_time_budget
                if getattr(args, "train_time_budget", None) is not None
                else args.time_budget)
    if getattr(args, "lm_gold_eval", False):
        # Dedicated opt-in LM gold-logprob eval driver (integration GO
        # 8c083bf9…). Eval-only; strict T (no --seq-len: the batch width is
        # always the pack max_seq_len). Pins are opt-in and fail closed.
        ckpt_arg, _ship = infer_checkpoint(args)
        cmd = (build + " && "
               f"./build/lm_gold_eval --data data --split {args.split} "
               f"--checkpoint {ckpt_arg} --out {args.emit_out} "
               f"--d-model {args.d_model} --n-heads {args.n_heads} "
               f"--n-layers {args.n_layers} --d-ff {args.d_ff} "
               f"--seed {args.seed} --batch-size {args.batch_size}")
        if dtype_arg:
            cmd += f" {dtype_arg}"
        if args.max_rows > 0:
            cmd += f" --max-rows {args.max_rows}"
        if args.max_seconds > 0:
            cmd += f" --max-seconds {args.max_seconds}"
        if args.expect_vocab_sha:
            cmd += f" --expect-vocab-sha {args.expect_vocab_sha}"
        if args.expect_role_sha:
            cmd += f" --expect-role-sha {args.expect_role_sha}"
        if args.expect_unk != -2:
            cmd += f" --expect-unk {args.expect_unk}"
        if args.expect_rows != -1:
            cmd += f" --expect-rows {args.expect_rows}"
        return cmd
    train = (f"./build/train --data data --time-budget {train_tb} "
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


def fetch_from_volume(volume_name: str, remote_path: str, local_path: str,
                      expect_size: int = None, expect_sha256: str = None) -> bool:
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
        proc = subprocess.run(
            ["modal", "volume", "get", volume_name, remote_path, tmpdir],
            capture_output=True, text=True)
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
        mproc = subprocess.run(
            ["modal", "volume", "get", volume_name, sidecar, meta_tmpdir],
            capture_output=True, text=True)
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


def checkpoint_to_ship(args):
    """Local checkpoint file to ship to the remote, or None.

    Only --infer and --lm-gold-eval load a checkpoint, so only those renders
    may ship one. Build-only, training, and fetch-checkpoint renders must
    pass None so the multi-MB checkpoint is never transferred unnecessarily
    (mode isolation); the template ships the file only when this value is
    truthy.
    """
    if not (args.infer or getattr(args, "lm_gold_eval", False)):
        return None
    return infer_checkpoint(args)[1]


def render_app_source(args, command, run_tag, save_to_volume) -> str:
    """Render the self-contained Modal app source for this run."""
    ship = checkpoint_to_ship(args)
    return (APP_TEMPLATE
            .replace("__REPO_ROOT__", repr(REPO_ROOT))
            .replace("__COMMAND__", repr(command))
            .replace("__GPU__", repr(args.gpu))
            .replace("__REMOTE_TIMEOUT__", repr(int(args.remote_timeout)))
            .replace("__LM_GOLD_EVAL__", repr(bool(getattr(args, "lm_gold_eval", False))))
            .replace("__EMIT_OUT_NAME__", repr(getattr(args, "emit_out", "emission.bin")))
            .replace("__WANT_CHECKPOINT__", repr(bool(args.keep)))
            .replace("__SAVE_TO_VOLUME__", repr(bool(save_to_volume)))
            .replace("__RUN_TAG__", repr(run_tag))
            .replace("__VOLUME_NAME__", repr(args.volume))
            .replace("__VOLUME_MOUNT__", repr(VOLUME_MOUNT))
            .replace("__SEND_FILES__", repr(SEND_FILES))
            .replace("__CHECKPOINT_FILE__", repr(ship)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run m5-flash-decision on Modal GPU")
    parser.add_argument("--gpu", default="T4", help="GPU type (T4, L4, A100, H100)")
    parser.add_argument("--build-only", action="store_true", help="Only build, don't train")
    parser.add_argument("--ssm-scan-test", action="store_true",
                        help="Build and run the same-process SSM scan CUDA A/B test")
    parser.add_argument("--infer", action="store_true", help="Run v2 inference instead of training")
    parser.add_argument("--time-budget", type=float, default=None,
                        help="Training time budget in seconds. REQUIRED for training "
                             "runs (canonical: 7200 with --max-steps 38400); not needed "
                             "for --build-only/--infer/--fetch-checkpoint")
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
    parser.add_argument("--train-args", default="")
    parser.add_argument("--lm-gold-eval", action="store_true",
                        help="Run the dedicated opt-in LM gold-logprob eval driver "
                             "(./build/lm_gold_eval) instead of train/infer; eval-only, "
                             "strict pack T (no truncation); requires the LM pack "
                             "staged in data/ and a checkpoint (lead integration GO "
                             "8c083bf9…; device runs need a separate exact-argv GO)")
    parser.add_argument("--emit-out", default="emission.bin",
                        help="--lm-gold-eval only: remote emission output filename "
                             "(collected to the Modal Volume under run_tag/)")
    parser.add_argument("--max-rows", type=int, default=0,
                        help="--lm-gold-eval only: deterministic first-N row prefix "
                             "(0 = all rows; used for the device probe)")
    parser.add_argument("--max-seconds", type=float, default=0.0,
                        help="--lm-gold-eval only: driver self-abort cap in seconds "
                             "(0 = none; prints EMIT_ABORT and exits rc=3)")
    parser.add_argument("--expect-vocab-sha", default="",
                        help="--lm-gold-eval only: fail closed unless the pack "
                             "vocab_sha256 matches")
    parser.add_argument("--expect-role-sha", default="",
                        help="--lm-gold-eval only: fail closed unless the pack "
                             "role_image_sha256 matches")
    parser.add_argument("--expect-unk", type=int, default=-2,
                        help="--lm-gold-eval only: fail closed unless the pack "
                             "unk_token matches (-2 = not provided)")
    parser.add_argument("--expect-rows", type=int, default=-1,
                        help="--lm-gold-eval only: fail closed unless the pack row "
                             "count matches (-1 = not provided)")
    parser.add_argument("--compute-dtype", choices=("fp32", "bf16", "fp16"), default=None,
                        help="Compute dtype for train or infer; default preserves the FP32 path")
    parser.add_argument("--eval-every", type=int, default=50, help="Print train metrics every N steps")
    parser.add_argument("--remote-timeout", type=int, default=9000,
                        help="Hard Modal function timeout in seconds (default 9000, incumbent). "
                             "Caps the maximum billed duration: max cost = remote-timeout x "
                             "all-in per-second rate. Cost-capped runs (e.g. pod-throughput AB "
                             "under addendum 4708b0dd) pass a small value.")
    parser.add_argument("--train-time-budget", type=float, default=None,
                        help="Budget forwarded to ./build/train --time-budget (train self-abort); "
                             "default falls back to --time-budget. Lets the train cap be smaller "
                             "than the pool/remote caps.")
    parser.add_argument("--keep", action="store_true",
                        help="Download checkpoint.bin locally after the run (via Modal Volume)")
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
                        help="Local checkpoint file to ship and use for --infer "
                             "(default checkpoint.bin; falls back to the volume's "
                             "latest/checkpoint.bin when missing locally)")
    parser.add_argument("--split", default="val",
                        help="Dataset split for --infer (default val)")
    parser.add_argument("--num-examples", type=int, default=16,
                        help="Examples to run for --infer (default 16; 0 = whole split)")
    return parser


def validate_args(parser, args) -> None:
    """Reject accidental bare training submissions.

    Training runs require an explicit --time-budget (no silent default);
    --build-only, --ssm-scan-test, --infer and --fetch-checkpoint do not need one.
    """
    ssm_scan_test = getattr(args, "ssm_scan_test", False)
    if ssm_scan_test and (args.build_only or args.infer or args.fetch_checkpoint):
        parser.error("--ssm-scan-test is mutually exclusive with other run modes")
    if ssm_scan_test and args.keep:
        parser.error("--ssm-scan-test does not produce a checkpoint; --keep is invalid")
    if getattr(args, "remote_timeout", 9000) <= 0:
        parser.error("--remote-timeout must be > 0")
    if (getattr(args, "train_time_budget", None) is not None
            and args.train_time_budget <= 0):
        parser.error("--train-time-budget must be > 0")
    compute_dtype = getattr(args, "compute_dtype", None)
    legacy_dtype = any(token == "--compute-dtype" or
                       token.startswith("--compute-dtype=")
                       for token in shlex.split(args.train_args))
    if args.infer and legacy_dtype:
        parser.error("infer dtype uses --compute-dtype, not --train-args")
    if compute_dtype and legacy_dtype:
        parser.error("dtype specified twice; use only --compute-dtype or --train-args")
    training = (not args.build_only and not ssm_scan_test and not args.infer
                and not args.fetch_checkpoint)
    if training and args.time_budget is None:
        parser.error("--time-budget is required for training runs "
                     "(canonical: --time-budget 7200 --max-steps 38400); "
                     "--build-only, --ssm-scan-test, --infer and "
                     "--fetch-checkpoint do not need one")
    if args.time_budget is not None and args.time_budget <= 0:
        parser.error("--time-budget must be > 0")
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


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)

    # Standalone fetch mode: no build, no GPU run.
    if args.fetch_checkpoint:
        ok = fetch_from_volume(args.volume, args.remote_path, args.fetch_checkpoint)
        sys.exit(0 if ok else 1)

    command = build_command(args)

    import time
    import uuid
    run_tag = (time.strftime("%Y%m%d-%H%M%S", time.gmtime())
               + "-" + uuid.uuid4().hex[:6])
    save_to_volume = ((not args.build_only) and (not args.ssm_scan_test)
                      and ((not args.infer) or getattr(args, "lm_gold_eval", False))
                      and (not args.no_volume_save))

    app_source = render_app_source(args, command, run_tag, save_to_volume)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(app_source)
        app_file = f.name

    try:
        print(f"GPU: {args.gpu}")
        print(f"command: {command}")
        print(f"run_tag: {run_tag}")
        print(f"checkpoint volume: {args.volume} "
              f"({'saving to volume' if save_to_volume else 'volume save disabled'})")
        print("running on Modal (first run builds the CUDA image, may take a few minutes)...")

        # Tee modal's output: stream live to our stdout while capturing a copy.
        proc = subprocess.Popen(
            ["modal", "run", app_file],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        captured = []
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            captured.append(line)
        proc.wait()
        output = "".join(captured)

        if args.keep:
            vol_path = vol_size = vol_sha = None
            for line in output.splitlines():
                line = line.strip()
                if line.startswith("CHECKPOINT_VOLUME_PATH="):
                    vol_path = line.split("=", 1)[1]
                elif line.startswith("CHECKPOINT_VOLUME_SIZE="):
                    vol_size = int(line.split("=", 1)[1])
                elif line.startswith("CHECKPOINT_VOLUME_SHA256="):
                    vol_sha = line.split("=", 1)[1]
            if vol_path:
                ckpt_path = os.path.join(REPO_ROOT, "checkpoint.bin")
                ok = fetch_from_volume(args.volume, vol_path, ckpt_path,
                                       expect_size=vol_size, expect_sha256=vol_sha)
                if not ok:
                    print("warning: checkpoint downloaded but verification FAILED",
                          file=sys.stderr)
                    sys.exit(1)
            else:
                print("warning: --keep requested but no CHECKPOINT_VOLUME_PATH "
                      "in run output (training may have failed)", file=sys.stderr)

        sys.exit(proc.returncode)
    finally:
        os.unlink(app_file)


if __name__ == "__main__":
    main()
