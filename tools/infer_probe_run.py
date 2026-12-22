#!/usr/bin/env python3
"""infer_probe_run.py - inference-only Colab probe runner with sampled nvidia-smi peak VRAM.

pod-perf seq-coverage probes (rig/pod-perf-seq, base 30fdb76). Unlike
colab_run.py at this base (build+train only, no --infer yet), this runner:
  1. packs a tarball of the repo build files + a chosen DATA DIR (arcname
     data/) + a local checkpoint (arcname checkpoint.bin),
  2. creates/uses a Colab GPU session via colab_run helpers,
  3. runs ./build/infer ONLY (never train) with --strict-seq-len, wrapped in
     a remote `timeout` so the VM job self-terminates (no orphan billing if
     the local process dies),
  4. samples `nvidia-smi --query-gpu=memory.used` every SMI_INTERVAL seconds
     during the run plus one final sample after the run, and prints
     `nvidia_smi_peak_mb: <max> (samples=N errors=M)`; if ZERO samples were
     collected it exits 3 with an error instead of printing a misleading 0.0.

Local exec is wrapped in try/except/finally: the session is always stopped
(unless --keep-session) even on local timeout (rc=124) or error, and the
temp dir is always removed.

Constraints honored: inference only (no train-based VRAM probes); the caller
must pass a synthetic/local data dir (no raw OD); nothing is committed or
published; GPU spend happens only under lead insertion GO.
"""
import argparse
import os
import re
import shutil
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
REMOTE_TIMEOUT = {remote_timeout!r}

# 1. Extract the repo
if os.path.isdir(WORKDIR):
    shutil.rmtree(WORKDIR)
os.makedirs(WORKDIR, exist_ok=True)
with tarfile.open(TARBALL) as t:
    for m in t.getmembers():
        if m.name.startswith("/") or ".." in m.name.split("/"):
            raise SystemExit(f"unsafe tar member rejected: {{m.name}}")
    try:
        t.extractall(WORKDIR, filter="data")  # py>=3.12 + backports
    except TypeError:
        t.extractall(WORKDIR)  # older python: members pre-validated above
os.remove(TARBALL)
os.chdir(WORKDIR)
print("extracted repo to", WORKDIR, flush=True)

# 2. Toolchain (Colab images ship cmake/g++; install only if missing)
missing = [t for t in ("cmake", "g++", "make") if shutil.which(t) is None]
if missing:
    print("installing missing build tools:", missing, flush=True)
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "cmake", "build-essential"], check=False)

# 3. Sampled nvidia-smi peak VRAM during the run (errors counted, never silent)
peak = [0.0]
samples = [0]
errors = [0]
stop = threading.Event()

def sample_once():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=10)
    vals = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if line:
            try:
                vals.append(float(line))
            except ValueError:
                pass
    return vals

def sampler():
    while not stop.is_set():
        try:
            vals = sample_once()
            if vals:
                samples[0] += len(vals)
                peak[0] = max(peak[0], max(vals))
            else:
                errors[0] += 1
        except Exception:
            errors[0] += 1
        stop.wait(SMI_INTERVAL)

t = threading.Thread(target=sampler, daemon=True)
t.start()

# 4. Build + inference ONLY (never train), wrapped in remote `timeout` so the
#    VM job self-terminates even if the local process dies (no orphan billing)
print("running:", RUN_CMD, flush=True)
proc = subprocess.Popen(["timeout", "-k", "30", str(REMOTE_TIMEOUT), "bash", "-c", RUN_CMD],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, errors="replace")
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()

# 5. Stop and join the sampler FIRST (no concurrent nvidia-smi calls or counter
#    races), then take one final synchronous sample so the last moment is kept
stop.set()
t.join()
# final sample (single-threaded, after join)
try:
    vals = sample_once()
    if vals:
        samples[0] += len(vals)
        peak[0] = max(peak[0], max(vals))
    else:
        errors[0] += 1
except Exception:
    errors[0] += 1

if samples[0] == 0:
    print(f"ERROR: no nvidia-smi samples collected (errors={{errors[0]}}); "
          "VRAM peak unavailable", file=sys.stderr, flush=True)
    print(f"=== REMOTE EXIT: {{rc}} ===", flush=True)
    sys.exit(3)
print(f"nvidia_smi_peak_mb: {{peak[0]:.1f}} (samples={{samples[0]}} errors={{errors[0]}})", flush=True)
print(f"=== REMOTE EXIT: {{rc}} ===", flush=True)
sys.exit(rc)
'''


def build_infer_cmd(seq_len, split, num_examples, seed=42,
                   d_model=128, n_heads=4, n_layers=4, d_ff=512):
    """Remote command: cmake build + ./build/infer ONLY (never train)."""
    build_cmd = ("cmake -B build -S . -DCMAKE_BUILD_TYPE=Release && "
                 "cmake --build build -j$(nproc)")
    return (
        build_cmd + " && "
        f"./build/infer --data data --checkpoint checkpoint.bin "
        f"--split {split} --num-examples {num_examples} "
        f"--seq-len {seq_len} --strict-seq-len "
        f"--d-model {d_model} --n-heads {n_heads} --n-layers {n_layers} "
        f"--d-ff {d_ff} --seed {seed}"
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


def _emit_partial(stream, data):
    """Write partial captured output from a TimeoutExpired (bytes or str)."""
    if not data:
        return
    if isinstance(data, bytes):
        data = data.decode("utf-8", "replace")
    stream.write(data)
    stream.flush()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True,
                   help="synthetic/local dataset dir packed at arcname data/ (no raw OD)")
    p.add_argument("--checkpoint", required=True, help="local checkpoint file")
    p.add_argument("--split", default="val")
    p.add_argument("--num-examples", type=int, default=0, help="0 = whole split")
    p.add_argument("--seq-len", type=int, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=512)
    p.add_argument("--session", required=True)
    p.add_argument("--gpu", default="T4")
    p.add_argument("--auth", default="adc")
    p.add_argument("--exec-timeout", type=int, default=3600,
                   help="local bound on the colab exec call (seconds)")
    p.add_argument("--remote-timeout", type=int, default=3300,
                   help="remote `timeout` wrapper seconds; VM job self-kills at this "
                        "bound (default = exec-timeout 3600 minus 300s margin, D5)")
    p.add_argument("--keep-session", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="print plan + tarball listing; create no session")
    args = p.parse_args(argv)

    if not args.gpu or args.gpu.strip().lower() in ("cpu", "none", ""):
        p.error("--gpu must be a GPU type (e.g. T4); CPU sessions are refused "
                "(CUDA required)")  # D3
    if not SPLIT_RE.fullmatch(args.split or ""):
        p.error(f"--split {args.split!r} outside [A-Za-z0-9_.-] (interpolated into remote bash -c)")
    if args.seq_len < 1:
        p.error("--seq-len must be >= 1")
    if args.num_examples < 0:
        p.error("--num-examples must be >= 0 (0 = whole split)")
    if args.remote_timeout < 30:
        p.error("--remote-timeout must be >= 30 seconds")
    if args.remote_timeout >= args.exec_timeout:
        # D5: remote must self-kill BEFORE the local bound so its output
        # (REMOTE EXIT line + metrics) is capturable instead of discarded
        p.error("--remote-timeout must be < --exec-timeout (margin) so the remote "
                "self-kill returns capturable output")
    if not os.path.isdir(args.data_dir):
        p.error(f"--data-dir not a directory: {args.data_dir}")
    if not os.path.isfile(args.checkpoint):
        p.error(f"checkpoint not found: {args.checkpoint} (fail fast, pre-session)")

    run_cmd = build_infer_cmd(args.seq_len, args.split, args.num_examples, args.seed,
                              args.d_model, args.n_heads, args.n_layers, args.d_ff)
    tmpdir = tempfile.mkdtemp(prefix="infer_probe_")
    tarball_path = os.path.join(tmpdir, "repo.tar.gz")
    n = pack_tarball(tarball_path, args.data_dir, args.checkpoint)
    print(f"packed {n} files into tarball ({os.path.getsize(tarball_path)/1024:.0f} KB)")
    with tarfile.open(tarball_path) as t:
        names = t.getnames()
    print("tarball arcnames:", ", ".join(sorted(names)[:8]), "..." if len(names) > 8 else "")
    assert "checkpoint.bin" in names and any(n.startswith("data/") for n in names)
    print("run cmd:", run_cmd)
    print(f"remote timeout: {args.remote_timeout}s (VM self-terminates; no orphan billing)")

    if args.dry_run:
        print("DRY-RUN: no session created, nothing submitted")
        shutil.rmtree(tmpdir, ignore_errors=True)
        return 0

    rc = 1
    created = False  # L1: only stop sessions THIS run created
    try:
        # session creation + upload INSIDE the try: the finally below must cover
        # post-creation failures (upload error after ensure_session) so no
        # orphaned session is left billing (reviewer residual on ce279e00)
        created = colab_run.ensure_session(args.auth, args.session, args.gpu)
        print("uploading repo tarball...")
        colab_run.upload_tarball(args.auth, args.session, tarball_path)
        runner_path = os.path.join(tmpdir, "runner.py")
        with open(runner_path, "w") as f:
            f.write(RUNNER_TEMPLATE.format(
                workdir=colab_run.REMOTE_WORKDIR, tarball=colab_run.REMOTE_TARBALL,
                run_cmd=run_cmd, smi_interval=SMI_INTERVAL,
                remote_timeout=args.remote_timeout))
        print(f"running on Colab session '{args.session}' (inference only, sampled nvidia-smi peak)...")
        result = colab_run.run_colab(
            args.auth,
            ["exec", "-s", args.session, "-f", runner_path, "--timeout", "0"],
            timeout=args.exec_timeout)
        sys.stdout.write(result.stdout or "")
        sys.stderr.write(result.stderr or "")
        rc = result.returncode
    except subprocess.TimeoutExpired as e:
        # D5: surface partial remote output so metrics / REMOTE EXIT are not lost
        _emit_partial(sys.stdout, getattr(e, "stdout", None) or getattr(e, "output", None))
        _emit_partial(sys.stderr, getattr(e, "stderr", None))
        print(f"ERROR: local exec timeout after {args.exec_timeout}s; remote job "
              f"self-terminates via remote timeout {args.remote_timeout}s",
              file=sys.stderr)
        rc = 124
    finally:
        # L1: cleanup only sessions this run created; a pre-existing session is
        # left running (it was not ours to stop)
        if created and not args.keep_session:
            try:
                colab_run.run_colab(args.auth, ["stop", "-s", args.session], timeout=60)
            except Exception as e:
                print(f"WARNING: session stop failed: {e}", file=sys.stderr)
        shutil.rmtree(tmpdir, ignore_errors=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
