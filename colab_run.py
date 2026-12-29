#!/usr/bin/env python3
"""
colab_run.py — Build and run the m5-flash-decision training stack on Google Colab
via the colab CLI.

Usage:
    python3 colab_run.py --build-only --session m5-colabtest  # build on an existing session (no budget needed)
    python3 colab_run.py --gpu T4 --time-budget 7200 --max-steps 38400 --seed 42
        # canonical training run (an explicit --time-budget is REQUIRED for training)
    python3 colab_run.py --gpu T4 --time-budget 600 --max-steps 50 ...   # short diagnostic run
    python3 colab_run.py --gpu T4 --time-budget 600 --infer --split odreal \
        --num-examples 0 --seq-len 1024 --checkpoint checkpoint.bin
        # batch-1 eval_probs inference over a whole split (ships checkpoint.bin)
    python3 colab_run.py --gpu T4 --time-budget 900 --lm-gold-eval \
        --split odreal --checkpoint checkpoint.bin --compute-dtype fp32 \
        --batch-size 1 --max-rows 32 --max-seconds 600 \
        --emit-out emission.bin --emit-out-local ./emission.bin \
        --expect-vocab-sha <sha> --expect-role-sha <sha> \
        --expect-unk <id> --expect-rows 2311
        # opt-in LM gold-logprob eval driver (mirrors modal_run.py
        # --lm-gold-eval at 9700b8d): ships the LM pack in data/ + the local
        # checkpoint, runs ./build/lm_gold_eval, and downloads the emission
        # with size+sha256 verification before the session stops

Auth:
    Every colab CLI invocation passes --auth=adc (Application Default Credentials)
    before the subcommand. See .agents/skills/colab-operator/SKILL.md.
    Verify with: colab --auth=adc whoami

File transfer:
    The repo files (CMakeLists.txt, prepare.py, src/, data/) are packed into one
    tar.gz locally, sent with `colab upload`, and extracted on the VM. (The old
    approach embedded every file — including 11MB of binary data — as a Python
    repr inside the exec payload, which was fragile and huge; the tarball is ~600KB.)

Notes:
    - The build is CUDA-only: --gpu cpu is rejected, and CMake fails clearly
      when nvcc is absent (see docs/legacy-policy.md).
    - Training runs require an explicit --time-budget (canonical: 7200 with
      --max-steps 38400); --build-only needs no budget.
    - The session is stopped afterwards unless --keep-session is passed.
    - --checkpoint-out LOCAL_PATH downloads the remote checkpoint.bin after a
      successful run and verifies its size+sha256 against the remote-reported
      CHECKPOINT_REMOTE_SIZE/CHECKPOINT_REMOTE_SHA256 markers BEFORE the
      session is stopped, so a pilot checkpoint survives for later evaluation.
      Without it the checkpoint exists only on the VM and is lost at stop.
"""

import argparse
import hashlib
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
REMOTE_WORKDIR = "/content/m5-flash-decision"
REMOTE_TARBALL = "/content/m5-flash-decision.tar.gz"
REMOTE_CHECKPOINT = REMOTE_WORKDIR + "/checkpoint.bin"

# Repo files needed for the remote build (data/ is added separately).
FILE_PATHS = [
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


def colab_argv(auth, *args):
    """Build a colab CLI argv with the auth flag before the subcommand."""
    return ["colab", f"--auth={auth}", *args]


def run_colab(auth, args, timeout=120):
    return subprocess.run(
        colab_argv(auth, *args), capture_output=True, text=True, timeout=timeout
    )


def make_tarball(dest, include_checkpoint=False):
    """Pack the repo files needed for the remote build into a single tar.gz.

    With include_checkpoint=True (infer runs) the local checkpoint file is
    shipped as checkpoint.bin at the tarball root, mirroring modal_run.py.
    """
    count = 0
    with tarfile.open(dest, "w:gz") as tar:
        for rel in FILE_PATHS:
            full = os.path.join(REPO_ROOT, rel)
            if os.path.isfile(full):
                tar.add(full, arcname=rel)
                count += 1
        data_dir = os.path.join(REPO_ROOT, "data")
        if os.path.isdir(data_dir):
            for fname in sorted(os.listdir(data_dir)):
                full = os.path.join(data_dir, fname)
                if os.path.isfile(full):
                    tar.add(full, arcname=f"data/{fname}")
                    count += 1
        if include_checkpoint:
            full = os.path.join(REPO_ROOT, "checkpoint.bin")
            if os.path.isfile(full):
                tar.add(full, arcname="checkpoint.bin")
                count += 1
    return count


def ensure_session(auth, session, gpu):
    """Return True if the session already exists, else create it.

    CPU sessions are refused: the build requires CUDA (CMake needs nvcc).
    The GPU check runs first, before any status/create call, so no caller
    can bypass the refusal via an existing session.
    """
    if not gpu or gpu.strip().lower() in ("cpu", "none", ""):
        sys.exit("error: CUDA is required — refusing to use or create a session "
                 "without a GPU (CMake requires nvcc); pass --gpu T4 or another "
                 "GPU type")
    st = run_colab(auth, ["status", "-s", session], timeout=60)
    if st.returncode == 0:
        print(f"using existing Colab session '{session}'")
        print(st.stdout.strip())
        return False
    cmd = ["new", "-s", session, "--gpu", gpu]
    print(f"creating Colab session '{session}' (GPU {gpu})...")
    cr = run_colab(auth, cmd, timeout=300)
    if cr.returncode != 0:
        print(cr.stdout)
        print(cr.stderr, file=sys.stderr)
        sys.exit(f"error: failed to create session '{session}' "
                 f"(GPU allocation is tier-gated; try a different GPU type "
                 f"such as --gpu T4, or check quota)")
    print(cr.stdout.strip())
    return True


def upload_tarball(auth, session, local_path):
    """Upload the tarball to the VM; retry once on failure."""
    for attempt in (1, 2):
        up = run_colab(
            auth, ["upload", "-s", session, local_path, REMOTE_TARBALL],
            timeout=600,
        )
        if up.returncode == 0:
            print(up.stdout.strip())
            return
        print(f"upload attempt {attempt} failed: {up.stderr.strip()}",
              file=sys.stderr)
    sys.exit("error: failed to upload repo tarball to the Colab session")


def parse_remote_checkpoint(text):
    """Extract (size, sha256) from the remote runner's checkpoint markers.

    Returns (None, None) when the markers are absent (e.g. the save failed or
    --checkpoint-out was not requested, so the runner did not report them).
    """
    size = sha = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("CHECKPOINT_REMOTE_SIZE="):
            try:
                size = int(line.split("=", 1)[1])
            except ValueError:
                size = None
        elif line.startswith("CHECKPOINT_REMOTE_SHA256="):
            sha = line.split("=", 1)[1]
    return size, sha


def download_checkpoint(auth, session, local_path):
    """Download the remote checkpoint to local_path; retry once on failure."""
    for attempt in (1, 2):
        dl = run_colab(
            auth,
            ["download", "-s", session, REMOTE_CHECKPOINT, local_path],
            timeout=600,
        )
        if dl.returncode == 0:
            os.chmod(os.path.dirname(os.path.abspath(local_path)), 0o700)
            os.chmod(local_path, 0o600)
            print(dl.stdout.strip())
            return
        print(f"download attempt {attempt} failed: {dl.stderr.strip()}",
              file=sys.stderr)
    sys.exit("error: failed to download checkpoint from the Colab session")


def verify_checkpoint(local_path, expect_size, expect_sha256):
    """Verify the downloaded checkpoint's bytes against the remote report."""
    try:
        with open(local_path, "rb") as f:
            data = f.read()
    except OSError as e:
        print(f"CHECKPOINT VERIFY FAILED: cannot read {local_path}: {e}",
              file=sys.stderr)
        return False
    size = len(data)
    sha = hashlib.sha256(data).hexdigest()
    mode = os.stat(local_path).st_mode & 0o777
    print(f"local  size={size} sha256={sha} mode={mode:04o}")
    print(f"remote size={expect_size} sha256={expect_sha256}")
    if mode != 0o600:
        print(f"CHECKPOINT VERIFY FAILED: mode {mode:04o} != 0600",
              file=sys.stderr)
        return False
    if size == expect_size and sha == expect_sha256:
        print("VERIFY OK: checkpoint bytes match the remote report")
        return True
    print("CHECKPOINT VERIFY FAILED: size/sha256 mismatch", file=sys.stderr)
    return False


# Runner executed on the VM via `colab exec`. Small and self-contained: it
# extracts the uploaded tarball, checks the toolchain, and runs the build/train.
RUNNER_TEMPLATE = '''
import hashlib, os, shutil, subprocess, sys, tarfile, threading, time

WORKDIR = {workdir!r}
TARBALL = {tarball!r}
RUN_CMD = {run_cmd!r}
WANT_CHECKPOINT = __WANT_CHECKPOINT__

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
    subprocess.run(["apt-get", "install", "-y", "-qq",
                    "cmake", "build-essential"], check=False)

# 3. GPU info (printed when nvidia-smi is available; the CUDA-only build
#    below fails clearly if no GPU is present).
#    Capture and re-print: raw subprocess fd writes are not forwarded by the kernel.
if shutil.which("nvidia-smi"):
    r = subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                       errors="replace")
    print(r.stdout or r.stderr, flush=True)
else:
    print("nvidia-smi not found; no GPU visible", flush=True)

# 3b. pod-t4-fp16: nvidia-smi-measured VRAM markers. VRAM_BEFORE brackets the
#     build+run, a background sampler emits VRAM_SAMPLE lines every 5s during
#     it, and VRAM_AFTER closes the window. Used to gate any higher-batch
#     probe on measured (not estimated) VRAM. String concatenation only: this
#     template is str.format()-ed, so no single braces may appear here.
def vram_sample(tag):
    if shutil.which("nvidia-smi"):
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, errors="replace")
        print("VRAM_" + tag + " " + r.stdout.strip().replace(chr(10), " "),
              flush=True)

vram_sample("BEFORE")
_stop_sampler = threading.Event()

def _vram_sampler():
    while not _stop_sampler.is_set():
        vram_sample("SAMPLE")
        _stop_sampler.wait(5.0)

# 4. Build (+ train). Stream through Python prints: raw subprocess fd writes
#    are NOT forwarded by the IPython kernel over the exec websocket.
print("running:", RUN_CMD, flush=True)
_sampler_thread = threading.Thread(target=_vram_sampler, daemon=True)
_sampler_thread.start()
proc = subprocess.Popen(["bash", "-c", RUN_CMD],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, errors="replace")
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
_stop_sampler.set()
_sampler_thread.join(timeout=10)
vram_sample("AFTER")
print(f"=== REMOTE EXIT: {{rc}} ===", flush=True)
# Optional checkpoint retention (local --checkpoint-out): report the remote
# checkpoint's size+sha256 so the local side can verify the download BEFORE
# the session is stopped. String concatenation only: this template is
# str.format()-ed, so no single braces may appear here.
if WANT_CHECKPOINT and rc == 0:
    ckpt = os.path.join(WORKDIR, "checkpoint.bin")
    if os.path.isfile(ckpt):
        with open(ckpt, "rb") as f:
            data = f.read()
        print("CHECKPOINT_REMOTE_SIZE=" + str(len(data)), flush=True)
        print("CHECKPOINT_REMOTE_SHA256=" + hashlib.sha256(data).hexdigest(),
              flush=True)
    else:
        print("CHECKPOINT_REMOTE_ERROR=checkpoint.bin missing after run",
              flush=True)
sys.exit(rc)
'''

# Opt-in lm-gold-eval emission markers, injected into the rendered VM runner
# ONLY in --lm-gold-eval mode (string-inserted before the final sys.exit(rc)
# after str.format(); the default runner render never contains this block, so
# default-off renders stay byte-identical to the incumbent template). Colab
# has no persistent volume (unlike Modal's EMIT_VOLUME_* collection), so the
# runner reports the emission file's size+sha256 as EMIT_REMOTE_* markers and
# the local side downloads + verifies the file BEFORE the session stops.
# String concatenation only, mirroring the checkpoint block above.
EMIT_MARKERS_BLOCK = '''
# Opt-in lm-gold-eval emission markers (injected only in --lm-gold-eval mode).
if rc == 0:
    emit_path = os.path.join(WORKDIR, __EMIT_OUT_NAME__)
    if os.path.isfile(emit_path):
        with open(emit_path, "rb") as f:
            emit_data = f.read()
        print("EMIT_REMOTE_SIZE=" + str(len(emit_data)), flush=True)
        print("EMIT_REMOTE_SHA256=" + hashlib.sha256(emit_data).hexdigest(),
              flush=True)
    else:
        print("EMIT_REMOTE_ERROR=emission file missing after run", flush=True)
'''


def parse_remote_emission(text):
    """Extract (size, sha256) from the runner's EMIT_REMOTE_* markers.

    Returns (None, None) when the markers are absent (e.g. the run failed
    before the emission was written, or --emit-out-local was not requested
    so no download is attempted).
    """
    size = sha = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("EMIT_REMOTE_SIZE="):
            try:
                size = int(line.split("=", 1)[1])
            except ValueError:
                size = None
        elif line.startswith("EMIT_REMOTE_SHA256="):
            sha = line.split("=", 1)[1]
    return size, sha


def parse_emit_ok(text):
    """Extract (bytes, sha256) from the driver's EMIT_OK line.

    The driver prints `EMIT_OK rows=<N> positions=<P> bytes=<B> sha256=<hex>
    out=<path>` on success; the local side cross-checks these against the
    runner's EMIT_REMOTE_* markers (fail-closed on mismatch), mirroring the
    Modal plan's EMIT_VOLUME_SHA256 == EMIT_OK sha256 requirement.
    Returns (None, None) when the line is absent.
    """
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("EMIT_OK "):
            fields = dict(
                token.split("=", 1) for token in line.split()[1:]
                if "=" in token)
            try:
                return int(fields["bytes"]), fields["sha256"]
            except (KeyError, ValueError):
                return None, None
    return None, None


def download_emission(auth, session, emit_out_name, local_path):
    """Download the remote emission file to local_path; retry once."""
    remote_path = REMOTE_WORKDIR + "/" + emit_out_name
    for attempt in (1, 2):
        dl = run_colab(
            auth,
            ["download", "-s", session, remote_path, local_path],
            timeout=600,
        )
        if dl.returncode == 0:
            os.chmod(os.path.dirname(os.path.abspath(local_path)), 0o700)
            os.chmod(local_path, 0o600)
            print(dl.stdout.strip())
            return
        print(f"download attempt {attempt} failed: {dl.stderr.strip()}",
              file=sys.stderr)
    sys.exit("error: failed to download the emission file from the Colab "
             "session")


def verify_emission(local_path, expect_size, expect_sha256):
    """Verify the downloaded emission's bytes against the remote report."""
    try:
        with open(local_path, "rb") as f:
            data = f.read()
    except OSError as e:
        print(f"EMISSION VERIFY FAILED: cannot read {local_path}: {e}",
              file=sys.stderr)
        return False
    size = len(data)
    sha = hashlib.sha256(data).hexdigest()
    mode = os.stat(local_path).st_mode & 0o777
    print(f"local  size={size} sha256={sha} mode={mode:04o}")
    print(f"remote size={expect_size} sha256={expect_sha256}")
    if mode != 0o600:
        print(f"EMISSION VERIFY FAILED: mode {mode:04o} != 0600",
              file=sys.stderr)
        return False
    if size == expect_size and sha == expect_sha256:
        print("VERIFY OK: emission bytes match the remote report")
        return True
    print("EMISSION VERIFY FAILED: size/sha256 mismatch", file=sys.stderr)
    return False


def render_runner_source(args, run_cmd) -> str:
    """Render the VM runner source for this run.

    Default modes: byte-identical to the incumbent inline render
    (RUNNER_TEMPLATE.format + __WANT_CHECKPOINT__ replace). Opt-in
    --lm-gold-eval additionally injects the EMIT_REMOTE_* marker block
    before the runner's final sys.exit(rc); default renders never contain
    that block.
    """
    runner_src = RUNNER_TEMPLATE.format(
        workdir=REMOTE_WORKDIR, tarball=REMOTE_TARBALL, run_cmd=run_cmd)
    runner_src = runner_src.replace(
        "__WANT_CHECKPOINT__", repr(bool(args.checkpoint_out)))
    if getattr(args, "lm_gold_eval", False):
        block = EMIT_MARKERS_BLOCK.replace(
            "__EMIT_OUT_NAME__", repr(args.emit_out))
        anchor = "sys.exit(rc)\n"
        if runner_src.count(anchor) != 1:
            sys.exit("error: runner template anchor changed; refusing to "
                     "inject the lm-gold-eval emission markers")
        runner_src = runner_src.replace(anchor, block + anchor)
    return runner_src


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build/run m5-flash-decision on Colab (ADC auth)")
    parser.add_argument("--gpu", default="T4",
                        help="GPU type (T4, L4, A100, H100). Sessions without a "
                             "GPU are refused because the build requires CUDA; "
                             "only used when creating a new session")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--infer", action="store_true",
                        help="Run ./build/infer (batch-1 eval_probs) instead of "
                             "training; ships the local --checkpoint file as "
                             "checkpoint.bin in the tarball (mirrors modal_run.py)")
    parser.add_argument("--split", default="val",
                        help="Dataset split name for --infer (default: val)")
    parser.add_argument("--num-examples", type=int, default=16,
                        help="Examples to run for --infer (0 = whole split)")
    parser.add_argument("--checkpoint", default="checkpoint.bin",
                        help="Local checkpoint file shipped for --infer")
    parser.add_argument("--time-budget", type=float, default=None,
                        help="Training time budget in seconds. REQUIRED for "
                             "training runs (canonical: 7200 with --max-steps "
                             "38400); not needed for --build-only")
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
                        help="Forward --a1-pool to ./build/train and ./build/infer: "
                             "opt-in A1 post-SEP option-line pooling readout "
                             "(O-arm runtime flag; not checkpoint-bound; must "
                             "match train/eval)")
    parser.add_argument("--train-args", default="")
    parser.add_argument("--compute-dtype", choices=("fp32", "bf16", "fp16"), default=None,
                        help="Compute dtype for train or infer; default preserves the FP32 path")
    parser.add_argument("--session", default="m5-train", help="Colab session name")
    parser.add_argument("--keep-session", action="store_true",
                        help="Don't stop the session after the run")
    parser.add_argument("--checkpoint-out", default=None, metavar="LOCAL_PATH",
                        help="After a successful training run, download the remote "
                             "checkpoint.bin to LOCAL_PATH and verify its size+sha256 "
                             "against the remote-reported values BEFORE the session is "
                             "stopped (pilot checkpoint retention). Default: no "
                             "download — the checkpoint stays remote and is lost "
                             "when the session stops")
    parser.add_argument("--auth", default="adc",
                        help="colab CLI auth provider (default: adc)")
    parser.add_argument("--exec-timeout", type=float, default=3600.0,
                        help="Local timeout (s) for the remote exec call")
    parser.add_argument("--lm-device-probe", action="store_true",
                        help="Opt-in test-only LM device probe mode (delegate: "
                             "tools/lm_device_probe_run.py). Compiles and runs "
                             "the LM device probe package on the Colab VM and "
                             "downloads the result artifact to --probe-out. "
                             "Default runs are unchanged and never ship or "
                             "download probe artifacts")
    parser.add_argument("--probe-out", default=None, metavar="LOCAL_DIR",
                        help="Probe mode only: local directory (0700) for the "
                             "downloaded probe result artifact (0600), "
                             "verified against the remote size/sha256 markers "
                             "before the session stops")
    parser.add_argument("--lm-full-corpus-stage", default=None,
                        metavar="PACK_BUILD_DIR",
                        help="Opt-in deterministic full-shard staging mode "
                             "(delegate: tools/nl1_fullcorpus_stage_run.py). "
                             "Verifies an approved sharded LM pack build dir "
                             "fail-closed, uploads EACH shard as its own "
                             "deterministic tarball within the 768MiB "
                             "per-upload cap, remotely assembles the complete "
                             "train/val data in exact deterministic order "
                             "(train shard-000 then shard-001..., row order "
                             "within each shard unchanged; val is shard-000) "
                             "by byte-exact concatenation, and runs the "
                             "canonical build+train against the assembled "
                             "data/. Default runs are unchanged and never "
                             "stage shards")
    parser.add_argument("--stage-manifest-only", default=None,
                        metavar="OUT_JSON",
                        help="With --lm-full-corpus-stage: only verify the "
                             "pack and write the deterministic staging "
                             "manifest (0600) to OUT_JSON, printing its "
                             "SHA256 and all staging SHAs; no session, no "
                             "upload, no GPU")
    parser.add_argument("--causal-attn-probe", action="store_true",
                        help="Opt-in causal-attention device probe. Standalone "
                             "mode is synthetic and ships no data/checkpoint. "
                             "With --lm-full-corpus-stage it builds and runs "
                             "the reviewed causal_attn_device_probe target "
                             "before real-data training; that combined mode "
                             "requires --lm-sanity-probe 1 in --train-args and "
                             "fails closed on device/NLL/identity/counter/"
                             "envelope marker failures. Default runs unchanged")
    parser.add_argument("--lm-gold-eval", action="store_true",
                        help="Run the dedicated opt-in LM gold-logprob eval "
                             "driver (./build/lm_gold_eval) instead of "
                             "train/infer; eval-only, strict pack T (no "
                             "truncation); requires the LM pack staged in "
                             "data/ and the local --checkpoint file shipped "
                             "as checkpoint.bin (mirrors modal_run.py "
                             "--lm-gold-eval at 9700b8d, lead integration GO "
                             "8c083bf9…; device runs need a separate "
                             "exact-argv GO)")
    parser.add_argument("--emit-out", default="emission.bin",
                        help="--lm-gold-eval only: remote emission output "
                             "filename (bare name, no path separators); "
                             "reported via EMIT_REMOTE_* markers and "
                             "downloadable via --emit-out-local")
    parser.add_argument("--emit-out-local", default=None, metavar="LOCAL_PATH",
                        help="--lm-gold-eval only: download the remote "
                             "emission file to LOCAL_PATH (0600) and verify "
                             "its size+sha256 against the remote-reported "
                             "EMIT_REMOTE_* markers (cross-checked against "
                             "the driver's EMIT_OK line) BEFORE the session "
                             "is stopped. Default: no download — the emission "
                             "stays remote and is lost when the session stops "
                             "(Colab has no persistent volume)")
    parser.add_argument("--max-rows", type=int, default=0,
                        help="--lm-gold-eval only: deterministic first-N row "
                             "prefix (0 = all rows; used for the device probe)")
    parser.add_argument("--max-seconds", type=float, default=0.0,
                        help="--lm-gold-eval only: driver self-abort cap in "
                             "seconds (0 = none; prints EMIT_ABORT and exits "
                             "rc=3)")
    parser.add_argument("--expect-vocab-sha", default="",
                        help="--lm-gold-eval only: fail closed unless the "
                             "pack vocab_sha256 matches")
    parser.add_argument("--expect-role-sha", default="",
                        help="--lm-gold-eval only: fail closed unless the "
                             "pack role_image_sha256 matches")
    parser.add_argument("--expect-unk", type=int, default=-2,
                        help="--lm-gold-eval only: fail closed unless the "
                             "pack unk_token matches (-2 = not provided)")
    parser.add_argument("--expect-rows", type=int, default=-1,
                        help="--lm-gold-eval only: fail closed unless the "
                             "pack row count matches (-1 = not provided)")
    return parser


def lm_gold_eval_pack_files(split):
    """The exact four LM pack files that may be staged in data/ for
    --lm-gold-eval (lead canonical LINE2-COLAB-ARGV.md: staged data/ must
    contain exactly these; the aggregate-only row map stays in the private
    evidence root, outside data/, and no decision-file suffix may ship)."""
    return {"meta.json", "vocab.json",
            f"{split}_tokens.bin", f"{split}_len.bin"}


def validate_args(parser, args) -> None:
    """Reject CPU sessions and accidental bare training submissions."""
    compute_dtype = getattr(args, "compute_dtype", None)
    legacy_dtype = any(token == "--compute-dtype" or
                       token.startswith("--compute-dtype=")
                       for token in shlex.split(args.train_args))
    if args.infer and legacy_dtype:
        parser.error("infer dtype uses --compute-dtype, not --train-args")
    if compute_dtype and legacy_dtype:
        parser.error("dtype specified twice; use only --compute-dtype or --train-args")
    if not args.gpu or args.gpu.strip().lower() in ("cpu", "none", ""):
        parser.error("CUDA is required: --gpu cpu is not supported (CMake "
                     "requires nvcc and fails clearly without it). Choose a "
                     "GPU, e.g. --gpu T4")
    if not args.build_only and args.time_budget is None:
        parser.error("--time-budget is required for training and infer runs "
                     "(canonical training: --time-budget 7200 --max-steps 38400); "
                     "--build-only does not need one")
    if args.time_budget is not None and args.time_budget <= 0:
        parser.error("--time-budget must be > 0")
    if args.build_only and args.checkpoint_out:
        parser.error("--checkpoint-out requires a training run (--build-only "
                     "produces no checkpoint)")
    if args.infer and args.build_only:
        parser.error("--infer and --build-only are mutually exclusive")
    if args.infer and args.checkpoint_out:
        parser.error("--checkpoint-out is for training runs; --infer ships the "
                     "local --checkpoint file and produces no new checkpoint")
    if args.infer and not os.path.isfile(os.path.join(REPO_ROOT, args.checkpoint)):
        parser.error(f"--infer requires the local checkpoint file "
                     f"{args.checkpoint!r} (no volume fallback on Colab)")
    if getattr(args, "eval_only", False) and not args.infer:
        parser.error("--eval-only requires --infer and unlabeled tokens/len/K data")
    if args.role_row_fallback and not args.infer:
        parser.error("--role-row-fallback is infer-only (od-review-2 ruling); "
                     "training runs hard-reject it")
    lm_gold_eval = getattr(args, "lm_gold_eval", False)
    if lm_gold_eval:
        if args.build_only:
            parser.error("--lm-gold-eval and --build-only are mutually "
                         "exclusive")
        if args.infer:
            parser.error("--lm-gold-eval and --infer are mutually exclusive")
        if args.checkpoint_out:
            parser.error("--checkpoint-out is for training runs; --lm-gold-eval "
                         "produces an emission file, not a checkpoint (use "
                         "--emit-out-local)")
        if not os.path.isfile(os.path.join(REPO_ROOT, args.checkpoint)):
            parser.error(f"--lm-gold-eval requires the local checkpoint file "
                         f"{args.checkpoint!r} (no volume fallback on Colab)")
        if (not args.emit_out
                or os.path.basename(args.emit_out) != args.emit_out
                or args.emit_out in (".", "..")):
            parser.error("--emit-out must be a bare filename (no path "
                         "separators)")
        # Fail-closed data/ purity (lead canonical LINE2-COLAB-ARGV.md):
        # staged data/ must contain EXACTLY the four LM pack files. The
        # aggregate-only row map stays in the private evidence root, outside
        # data/; no decision-file suffix may ship with the pack (OD
        # containment). Opt-in: default modes never reach this check.
        data_dir = os.path.join(REPO_ROOT, "data")
        expected = lm_gold_eval_pack_files(args.split)
        if not os.path.isdir(data_dir):
            parser.error("--lm-gold-eval requires the LM pack staged in data/ "
                         f"(exactly: {sorted(expected)}); data/ not found")
        present = set(os.listdir(data_dir))
        unexpected = sorted(present - expected)
        missing = sorted(expected - present)
        if unexpected or missing:
            parser.error("--lm-gold-eval data/ purity: expected exactly "
                         f"{sorted(expected)}; unexpected={unexpected} "
                         f"missing={missing}. Keep the row map in the private "
                         "evidence root, outside data/; do not ship the map "
                         "or any decision-file suffix with the pack "
                         "(LINE2-COLAB-ARGV.md)")
    if getattr(args, "emit_out_local", None) and not lm_gold_eval:
        parser.error("--emit-out-local requires --lm-gold-eval")


def build_run_command(args) -> str:
    """Build (+ train/infer) command executed on the VM (cwd = REMOTE_WORKDIR)."""
    arch = {"T4": "75", "L4": "89", "A100": "80", "H100": "90"}.get(args.gpu.upper())
    arch_arg = f" -DCMAKE_CUDA_ARCHITECTURES={arch}" if arch else ""
    compute_dtype = getattr(args, "compute_dtype", None)
    dtype_arg = f"--compute-dtype {compute_dtype}" if compute_dtype else ""
    build_cmd = (f"cmake -B build -S . -DCMAKE_BUILD_TYPE=Release{arch_arg} && "
                 "cmake --build build -j$(nproc)")
    integrated_causal_probe = (getattr(args, "causal_attn_probe", False) and
                               getattr(args, "lm_full_corpus_stage", None))
    if integrated_causal_probe:
        build_cmd += (" && cmake --build build --target causal_attn_device_probe "
                      "-j$(nproc) && ./build/causal_attn_device_probe")
    if args.build_only:
        return build_cmd
    if args.infer:
        # Mirrors modal_run.py build_command(): the local checkpoint is shipped
        # as checkpoint.bin at the workdir root (see make_tarball).
        return (
            build_cmd + " && "
            f"./build/infer --data data --checkpoint checkpoint.bin "
            f"--split {args.split} --num-examples {args.num_examples} "
            f"--seq-len {args.seq_len} "
            + ("--eval-only " if getattr(args, "eval_only", False) else "")
            + ("--strict-seq-len " if args.strict_seq_len else "")
            + ("--role-row-fallback " if args.role_row_fallback else "")
            + ("--a1-pool " if args.a1_pool else "")
            + f"--d-model {args.d_model} --n-heads {args.n_heads} "
            f"--n-layers {args.n_layers} --d-ff {args.d_ff} "
            f"--seed {args.seed}"
            + (f" {dtype_arg}" if dtype_arg else "")
        )
    if getattr(args, "lm_gold_eval", False):
        # Dedicated opt-in LM gold-logprob eval driver (mirrors modal_run.py
        # --lm-gold-eval at 9700b8d; lead integration GO 8c083bf9…). Eval-only;
        # strict T (no --seq-len: the batch width is always the pack
        # max_seq_len, so truncation is impossible). Pins are opt-in and fail
        # closed. The local checkpoint is shipped as checkpoint.bin at the
        # workdir root (see make_tarball); Colab has no volume fallback.
        cmd = (build_cmd + " && "
               f"./build/lm_gold_eval --data data --split {args.split} "
               f"--checkpoint checkpoint.bin --out {args.emit_out} "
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
    return (
        build_cmd + " && "
        f"./build/train --data data --time-budget {args.time_budget} "
        f"--batch-size {args.batch_size} --seq-len {args.seq_len} "
        f"--d-model {args.d_model} --n-heads {args.n_heads} "
        f"--n-layers {args.n_layers} --d-ff {args.d_ff} "
        f"--lr {args.lr} --seed {args.seed} "
        + (f"--max-steps {args.max_steps} " if args.max_steps > 0 else "")
        + ("--strict-seq-len " if args.strict_seq_len else "")
        + ("--a1-pool " if args.a1_pool else "")
        + (f"{dtype_arg} " if dtype_arg else "")
        + args.train_args + " --output checkpoint.bin"
    )


def main():
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, "lm_gold_eval", False) and (
            getattr(args, "lm_full_corpus_stage", None)
            or getattr(args, "causal_attn_probe", False)
            or getattr(args, "stage_manifest_only", None)
            or getattr(args, "lm_device_probe", False)):
        parser.error("--lm-gold-eval is mutually exclusive with the delegate "
                     "probe/staging modes")
    if getattr(args, "lm_full_corpus_stage", None):
        # Opt-in deterministic full-shard staging (tools/nl1_fullcorpus_stage_run.py
        # delegate). When --causal-attn-probe is also present, this delegate
        # owns the combined real-data NLL + device-invariance path; standalone
        # synthetic probe mode still dispatches below and rejects combinations.
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))
        import nl1_fullcorpus_stage_run
        sys.exit(nl1_fullcorpus_stage_run.main(args))
    if getattr(args, "causal_attn_probe", False):
        # Standalone opt-in test-only synthetic causal-attention device probe
        # (tools/causal_attn_probe_run.py delegate). The delegate rejects
        # combinations with other mode flags; default paths are unchanged.
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))
        import causal_attn_probe_run
        sys.exit(causal_attn_probe_run.main(args))
    if getattr(args, "stage_manifest_only", None):
        parser.error("--stage-manifest-only requires --lm-full-corpus-stage")
    if getattr(args, "lm_device_probe", False):
        # Opt-in test-only LM device probe (tools/lm_device_probe_run.py
        # delegate). Default runs never reach this branch; every default code
        # path below is unchanged.
        sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))
        import lm_device_probe_run
        sys.exit(lm_device_probe_run.main(args))
    validate_args(parser, args)

    auth = args.auth
    session = args.session

    run_cmd = build_run_command(args)

    tmpdir = tempfile.mkdtemp(prefix="colab_run_")
    tarball_path = os.path.join(tmpdir, "repo.tar.gz")
    runner_path = os.path.join(tmpdir, "runner.py")
    try:
        # 1. Pack the repo
        n = make_tarball(
            tarball_path,
            include_checkpoint=(args.infer
                                or getattr(args, "lm_gold_eval", False)))
        size_kb = os.path.getsize(tarball_path) / 1024
        print(f"packed {n} files into tarball ({size_kb:.0f} KB)")

        # 2. Session
        ensure_session(auth, session, args.gpu)

        # 3. Transfer
        print("uploading repo tarball...")
        upload_tarball(auth, session, tarball_path)

        # 4. Runner script
        runner_src = render_runner_source(args, run_cmd)
        with open(runner_path, "w") as f:
            f.write(runner_src)

        # 5. Execute on the VM (--timeout 0: no idle-output limit; the local
        #    --exec-timeout bounds the whole call)
        print(f"running on Colab session '{session}'...")
        result = run_colab(
            auth,
            ["exec", "-s", session, "-f", runner_path, "--timeout", "0"],
            timeout=args.exec_timeout,
        )
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        rc = result.returncode

        # 5b. Optional checkpoint retention: download + verify BEFORE the
        #     session is stopped in the finally block below, so a pilot
        #     checkpoint survives for later evaluation.
        if rc == 0 and args.checkpoint_out:
            size, sha = parse_remote_checkpoint(result.stdout)
            if size is None or sha is None:
                print("error: --checkpoint-out requested but the remote run "
                      "reported no checkpoint markers (the save may have "
                      "failed)", file=sys.stderr)
                rc = 1
            else:
                out_dir = os.path.dirname(os.path.abspath(args.checkpoint_out))
                os.makedirs(out_dir, exist_ok=True)
                print(f"downloading checkpoint to {args.checkpoint_out} "
                      "before stopping the session...")
                download_checkpoint(auth, session, args.checkpoint_out)
                if verify_checkpoint(args.checkpoint_out, size, sha):
                    print(f"checkpoint retained at {args.checkpoint_out} "
                          f"(size={size} sha256={sha})")
                else:
                    rc = 1

        # 5c. Optional emission retention (--lm-gold-eval --emit-out-local):
        #     download + verify BEFORE the session is stopped in the finally
        #     block below (Colab has no persistent volume, so the emission
        #     is lost at stop otherwise). Fail-closed: the runner's
        #     EMIT_REMOTE_* markers must exist AND match the driver's EMIT_OK
        #     bytes/sha256 line before any download is attempted.
        if (rc == 0 and getattr(args, "lm_gold_eval", False)
                and args.emit_out_local):
            size, sha = parse_remote_emission(result.stdout)
            ok_bytes, ok_sha = parse_emit_ok(result.stdout)
            if size is None or sha is None:
                print("error: --emit-out-local requested but the remote run "
                      "reported no EMIT_REMOTE_* markers (the emission save "
                      "may have failed)", file=sys.stderr)
                rc = 1
            elif ok_bytes is None or ok_sha is None:
                print("error: --emit-out-local requested but the driver "
                      "printed no EMIT_OK line; refusing to download an "
                      "unverified emission", file=sys.stderr)
                rc = 1
            elif ok_bytes != size or ok_sha != sha:
                print("error: EMIT_OK bytes/sha256 do not match the "
                      "EMIT_REMOTE_* markers; refusing to download a "
                      "mismatched emission", file=sys.stderr)
                rc = 1
            else:
                out_dir = os.path.dirname(os.path.abspath(args.emit_out_local))
                os.makedirs(out_dir, exist_ok=True)
                print(f"downloading emission to {args.emit_out_local} "
                      "before stopping the session...")
                download_emission(auth, session, args.emit_out,
                                  args.emit_out_local)
                if verify_emission(args.emit_out_local, size, sha):
                    print(f"emission retained at {args.emit_out_local} "
                          f"(size={size} sha256={sha})")
                else:
                    rc = 1
    finally:
        # 6. Cleanup: stop the session (unless kept) and remove temp files
        if not args.keep_session:
            print(f"stopping session '{session}'...")
            run_colab(auth, ["stop", "-s", session], timeout=60)
        subprocess.run(["rm", "-rf", tmpdir], check=False)

    sys.exit(rc)


if __name__ == "__main__":
    main()
