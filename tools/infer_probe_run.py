#!/usr/bin/env python3
"""infer_probe_run.py - inference-only Colab probe runner with sampled nvidia-smi peak VRAM.

pod-perf seq-coverage probes (rig/pod-perf-seq, base 30fdb76). Unlike
colab_run.py at this base (build+train only, no --infer yet), this runner:
  1. packs a tarball of the repo build files + a chosen DATA DIR (arcname
     data/) + a local checkpoint (arcname checkpoint.bin),
  2. creates/uses a Colab GPU session via colab_run helpers,
  3. runs ./build/infer ONLY (never train) with --strict-seq-len,
  4. samples `nvidia-smi --query-gpu=memory.used` every SMI_INTERVAL seconds
     during the run and prints `nvidia_smi_peak_mb: <max>` (true sampled peak,
     cross-checkable against infer's own point-in-time peak_vram_mb line).

Constraints honored: inference only (no train-based VRAM probes); the caller
must pass a synthetic/local data dir (no raw OD); nothing is committed or
published; GPU spend happens only under lead insertion GO.
"""
import argparse
import os
import re
import subprocess
import sys
import tarfile
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import colab_run  # repo root (this file lives in tools/); importable, __main__-guarded

SPLIT_RE = re.compile(r"[A-Za-z0-9_.-]+")  # same fail-closed charset as fb78fd0
SMI_INTERVAL = 0.5

RUNNER_TEMPLATE = '''
import os, shutil, subprocess, sys, tarfile, threading

WORKDIR = {workdir!r}
TARBALL = {tarball!r}
RUN_CMD = {run_cmd!r}
SMI_INTERVAL = {smi_interval!r}

# 1. Extract the repo
if os.path.isdir(WORKDIR):
    shutil.rmtree(WORKDIR)
os.makedirs(WORKDIR, exist_ok=True)
with tarfile.open(TARBALL) as t:
    t.extractall(WORKDIR, filter="data")
os.remove(TARBALL)
os.chdir(WORKDIR)
print("extracted repo to", WORKDIR, flush=True)

# 2. Toolchain (Colab images ship cmake/g++; install only if missing)
missing = [t for t in ("cmake", "g++", "make") if shutil.which(t) is None]
if missing:
    print("installing missing build tools:", missing, flush=True)
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "cmake", "build-essential"], check=False)

# 3. Sampled nvidia-smi peak VRAM during the run
peak = [0.0]
stop = threading.Event()

def sampler():
    while not stop.is_set():
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines():
                line = line.strip()
                if line:
                    try:
                        peak[0] = max(peak[0], float(line))
                    except ValueError:
                        pass
        except Exception:
            pass
        stop.wait(SMI_INTERVAL)

t = threading.Thread(target=sampler, daemon=True)
t.start()

# 4. Build + inference ONLY (never train)
print("running:", RUN_CMD, flush=True)
proc = subprocess.Popen(["bash", "-c", RUN_CMD],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, errors="replace")
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
stop.set()
t.join(timeout=5)
print(f"nvidia_smi_peak_mb: {{peak[0]:.1f}}", flush=True)
print(f"=== REMOTE EXIT: {{rc}} ===", flush=True)
sys.exit(rc)
'''


def build_infer_cmd(seq_len, split, num_examples, seed=42):
    """Remote command: cmake build + ./build/infer ONLY (never train)."""
    build_cmd = ("cmake -B build -S . -DCMAKE_BUILD_TYPE=Release && "
                 "cmake --build build -j$(nproc)")
    return (
        build_cmd + " && "
        f"./build/infer --data data --checkpoint checkpoint.bin "
        f"--split {split} --num-examples {num_examples} "
        f"--seq-len {seq_len} --strict-seq-len "
        f"--d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 --seed {seed}"
    )


def parse_smi_csv(text):
    """Parse nvidia-smi csv,noheader,nounits output into a list of floats."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(float(line))
        except ValueError:
            continue  # ignore headers/garbage
    return out


def pack_tarball(dest, data_dir, checkpoint):
    """Pack build files (colab_run.FILE_PATHS) + data_dir (arcname data/) +
    checkpoint (arcname checkpoint.bin). Returns file count."""
    count = 0
    with tarfile.open(dest, "w:gz") as tar:
        for rel in colab_run.FILE_PATHS:
            full = os.path.join(colab_run.REPO_ROOT, rel)
            if os.path.isfile(full):
                tar.add(full, arcname=rel)
                count += 1
        for fname in sorted(os.listdir(data_dir)):
            full = os.path.join(data_dir, fname)
            if os.path.isfile(full):
                tar.add(full, arcname=f"data/{fname}")
                count += 1
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        tar.add(checkpoint, arcname="checkpoint.bin")
        count += 1
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True,
                   help="synthetic/local dataset dir packed at arcname data/ (no raw OD)")
    p.add_argument("--checkpoint", required=True, help="local checkpoint file")
    p.add_argument("--split", default="val")
    p.add_argument("--num-examples", type=int, default=0, help="0 = whole split")
    p.add_argument("--seq-len", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--session", required=True)
    p.add_argument("--gpu", default="T4")
    p.add_argument("--auth", default="adc")
    p.add_argument("--exec-timeout", type=int, default=3600)
    p.add_argument("--keep-session", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="print plan + tarball listing; create no session")
    args = p.parse_args()

    if not SPLIT_RE.fullmatch(args.split or ""):
        p.error(f"--split {args.split!r} outside [A-Za-z0-9_.-] (interpolated into remote bash -c)")
    if args.seq_len < 1:
        p.error("--seq-len must be >= 1")
    if args.num_examples < 0:
        p.error("--num-examples must be >= 0 (0 = whole split)")
    if not os.path.isdir(args.data_dir):
        p.error(f"--data-dir not a directory: {args.data_dir}")
    if not os.path.isfile(args.checkpoint):
        p.error(f"checkpoint not found: {args.checkpoint} (fail fast, pre-session)")

    run_cmd = build_infer_cmd(args.seq_len, args.split, args.num_examples, args.seed)
    tmpdir = tempfile.mkdtemp(prefix="infer_probe_")
    tarball_path = os.path.join(tmpdir, "repo.tar.gz")
    n = pack_tarball(tarball_path, args.data_dir, args.checkpoint)
    print(f"packed {n} files into tarball ({os.path.getsize(tarball_path)/1024:.0f} KB)")
    with tarfile.open(tarball_path) as t:
        names = t.getnames()
    print("tarball arcnames:", ", ".join(sorted(names)[:8]), "..." if len(names) > 8 else "")
    assert "checkpoint.bin" in names and any(n.startswith("data/") for n in names)
    print("run cmd:", run_cmd)

    if args.dry_run:
        print("DRY-RUN: no session created, nothing submitted")
        return 0

    colab_run.ensure_session(args.auth, args.session, args.gpu)
    print("uploading repo tarball...")
    colab_run.upload_tarball(args.auth, args.session, tarball_path)
    runner_path = os.path.join(tmpdir, "runner.py")
    with open(runner_path, "w") as f:
        f.write(RUNNER_TEMPLATE.format(
            workdir=colab_run.REMOTE_WORKDIR, tarball=colab_run.REMOTE_TARBALL,
            run_cmd=run_cmd, smi_interval=SMI_INTERVAL))
    print(f"running on Colab session '{args.session}' (inference only, sampled nvidia-smi peak)...")
    result = colab_run.run_colab(
        args.auth,
        ["exec", "-s", args.session, "-f", runner_path, "--timeout", "0"],
        timeout=args.exec_timeout)
    sys.stdout.write(result.stdout or "")
    sys.stderr.write(result.stderr or "")
    if not args.keep_session:
        colab_run.run_colab(args.auth, ["stop", "-s", args.session], timeout=120)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
