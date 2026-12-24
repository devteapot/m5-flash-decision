#!/usr/bin/env python3
"""Run the pinned L4 sm_89 T2304 inference-only shape probe.

The default is a CPU dry-run. --execute is intended only after lead's explicit
GPU GO and requires a clean exact-SHA worktree. The runner always performs the
host C++ preflight and verifies the data manifest before creating a Colab
session. It builds only the infer target for sm_89, starts the nvidia-smi
sampler after the build, holds the post-init allocation for three direct
nvidia-smi samples, and reports sampled inference VRAM plus end-to-end
infer-process timing excluding that deliberate hold. Per-example
predictions stay in a remote private log and are not emitted locally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import colab_run  # noqa: E402

SPLIT_RE = re.compile(r"[A-Za-z0-9_.-]+")
SMI_INTERVAL = 0.25
PROBE_T = 2304
PROBE_GPU = "L4"
PROBE_ARCH = "89"


RUNNER_TEMPLATE = r'''
import os, re, shlex, shutil, signal, subprocess, sys, tarfile, threading, time

WORKDIR = {workdir!r}
TARBALL = {tarball!r}
BUILD_CMD = {build_cmd!r}
INFER_CMD = {infer_cmd!r}
SMI_INTERVAL = {smi_interval!r}
REMOTE_TIMEOUT = {remote_timeout!r}

if os.path.isdir(WORKDIR):
    shutil.rmtree(WORKDIR)
os.makedirs(WORKDIR, exist_ok=True)
with tarfile.open(TARBALL) as archive:
    for member in archive.getmembers():
        if member.name.startswith("/") or ".." in member.name.split("/"):
            raise SystemExit(f"unsafe tar member rejected: {{member.name}}")
        if not member.isfile():
            raise SystemExit(f"non-file tar member rejected: {{member.name}}")
    try:
        archive.extractall(WORKDIR, filter="data")
    except TypeError:
        archive.extractall(WORKDIR)
os.remove(TARBALL)
os.chdir(WORKDIR)
print("extracted repo to", WORKDIR, flush=True)

missing = [tool for tool in ("cmake", "g++", "make", "nvcc", "stdbuf")
           if shutil.which(tool) is None]
if missing:
    print("missing required build tools:", missing, flush=True)
    sys.exit(4)

# Fingerprint the physical device before building. Never substitute a T4 or
# another compute capability for the assigned L4 sm_89 probe.
fingerprint = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total",
     "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
print("gpu_fingerprint:", fingerprint.stdout.strip(), flush=True)
if fingerprint.returncode != 0:
    print(fingerprint.stderr, file=sys.stderr, flush=True)
    sys.exit(4)
lines = [line.strip() for line in fingerprint.stdout.splitlines() if line.strip()]
if len(lines) != 1 or "L4" not in lines[0] or "8.9" not in lines[0]:
    print("ERROR: expected exactly one NVIDIA L4 with compute capability 8.9",
          file=sys.stderr, flush=True)
    sys.exit(4)
print("cuda_arch_flag: -DCMAKE_CUDA_ARCHITECTURES=89", flush=True)

# Build only the infer target. No training binary is built or run, and the
# sampler is not active during this CPU-only stage.
print("running build:", BUILD_CMD, flush=True)
build = subprocess.Popen(
    ["timeout", "-k", "30", str(REMOTE_TIMEOUT), "bash", "-c", BUILD_CMD],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
for line in build.stdout:
    print(line, end="", flush=True)
build_rc = build.wait()
if build_rc != 0:
    print(f"=== REMOTE EXIT: {{build_rc}} ===", flush=True)
    sys.exit(build_rc)

# nvidia-smi is sampled only around the inference process. The baseline and
# peak are absolute MiB; the dedicated-probe gate uses their delta.
def sample_once(hold=False):
    env = dict(os.environ)
    if hold:
        env["M5_SM89_SAMPLE_KIND"] = "hold"
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, env=env)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "nvidia-smi failed")
    values = []
    for line in result.stdout.splitlines():
        try:
            values.append(float(line.strip()))
        except ValueError:
            pass
    if len(values) != 1:
        raise RuntimeError(f"expected one visible GPU memory value, got {{len(values)}}")
    return values[0]

MAX_BASELINE_MIB = 512.0
try:
    baseline = sample_once()
except Exception as exc:
    print(f"ERROR: no baseline nvidia-smi sample: {{exc}}", file=sys.stderr, flush=True)
    sys.exit(3)
if baseline > MAX_BASELINE_MIB:
    print(f"ERROR: GPU baseline {{baseline:.1f}} MiB exceeds dedicated-probe limit "
          f"{{MAX_BASELINE_MIB:.1f}} MiB", file=sys.stderr, flush=True)
    sys.exit(3)
peak = [baseline]
samples = [0]
errors = [0]
hold_samples = [0]
hold_errors = [0]
hold_peak = [baseline]
hold_attempted = [False]
hold_seconds = [0.0]
sample_lock = threading.Lock()
stop = threading.Event()
HOLD_SAMPLES = 3
HOLD_INTERVAL = 0.20
HOLD_SETTLE = 0.20
# At this pinned HEAD, infer requests init_batch=1. The four score buffers
# each allocate B*H*T*T FP32 elements with B=1, H=4, T=2304.
MIN_POST_INIT_MIB = 4 * 1 * 4 * 2304 * 2304 * 4 / (1024 * 1024)

def record_sample(value, hold=False):
    with sample_lock:
        samples[0] += 1
        peak[0] = max(peak[0], value)
        if hold:
            hold_samples[0] += 1
            hold_peak[0] = max(hold_peak[0], value)

def record_error(hold=False):
    with sample_lock:
        errors[0] += 1
        if hold:
            hold_errors[0] += 1

def process_table():
    table = dict()
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{{name}}/stat", encoding="utf-8") as handle:
                stat = handle.read()
            fields = stat[stat.rfind(")") + 2:].split()
            table[int(name)] = (int(fields[1]), fields[0])
        except (OSError, ValueError, IndexError):
            pass
    return table

def descendant_pids(root):
    table = process_table()
    children = dict()
    for pid, (ppid, state) in table.items():
        children.setdefault(ppid, []).append(pid)
    result = []
    stack = list(children.get(root, []))
    while stack:
        pid = stack.pop()
        result.append(pid)
        stack.extend(children.get(pid, []))
    return result

def stop_process_tree(root):
    pids = descendant_pids(root)
    if not pids:
        raise RuntimeError("no infer descendants found")
    # Signal only infer descendants, never the timeout root. The external
    # deadline backstop therefore remains alive even if this runner dies.
    for pid in pids:
        os.kill(pid, signal.SIGSTOP)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        table = process_table()
        if any(pid not in table for pid in pids):
            raise RuntimeError("infer descendant exited during hold setup")
        if all(table[pid][1] in ("T", "t") for pid in pids):
            return
        time.sleep(0.02)
    raise RuntimeError("infer process tree did not enter stopped state")

def resume_process_tree(root):
    for pid in descendant_pids(root):
        try:
            os.kill(pid, signal.SIGCONT)
        except OSError:
            pass

def sampler():
    while not stop.is_set():
        try:
            with sample_lock:
                value = sample_once()
            record_sample(value)
        except Exception:
            record_error()
        stop.wait(SMI_INTERVAL)

thread = threading.Thread(target=sampler, daemon=True)
thread.start()

# Only aggregate/status lines leave the VM. The full stream, including
# per-example predictions, stays in this remote private log.
SAFE_PREFIXES = (
    "meta:", "loaded split", "eval_only_mode:", "role_row_fallback:",
    "role_image_sha256:", "vocab_sha256:", "model:", "loaded checkpoint:",
    "running eval_probs", "infer_split:", "infer_examples:", "infer_metrics:",
    "infer_nll:", "infer_acc:", "checkpoint:", "device:",
    "model diagnostic:", "model warning:",
)
META_FIELDS = (("vocab_size", "16374"), ("max_seq_len", "2304"), ("k_max", "8"))
MODEL_FIELDS = (("d_model", "128"), ("n_heads", "4"), ("n_layers", "4"),
                ("d_ff", "512"), ("k_max", "8"), ("params", "3016576"),
                ("a1_pool", "1"))
EXPECTED_VOCAB_SHA = "655e7d9c533da5c62dd4f8ecb80b103c750fbfc36322d76786463fbf92ae0d45"
EXPECTED_ROLE_SHA = "515b681a487fef0fa1f47c606f528b117a8ae39fe5d804593f9d9bb2b1a36216"
markers = [0]
marker_errors = [0]
def check_fields(line, prefix, expected, bit):
    if not line.startswith(prefix):
        return
    markers[0] |= bit
    actual = dict(re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", line))
    for key, value in expected:
        if actual.get(key) != value:
            marker_errors[0] += 1
def check_identity(line):
    check_fields(line, "meta:", META_FIELDS, 1)
    check_fields(line, "model:", MODEL_FIELDS, 2)
    if line.startswith("vocab_sha256:"):
        markers[0] |= 4
        if line.strip() != "vocab_sha256: " + EXPECTED_VOCAB_SHA:
            marker_errors[0] += 1
    if line.startswith("role_image_sha256:"):
        markers[0] |= 8
        if line.strip() != "role_image_sha256: " + EXPECTED_ROLE_SHA:
            marker_errors[0] += 1
examples = [0]
full_log_path = os.path.join(WORKDIR, "infer-full-private.log")
print("running infer:", INFER_CMD, flush=True)
start = time.monotonic()
proc = subprocess.Popen(
    ["timeout", "-k", "30", str(REMOTE_TIMEOUT), *shlex.split(INFER_CMD)],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    text=True, errors="replace", start_new_session=True)
with open(full_log_path, "w", encoding="utf-8") as full_log:
    for line in proc.stdout:
        full_log.write(line)
        check_identity(line)
        match = re.match(r"infer_examples:\s*(\d+)", line)
        if match:
            examples[0] = int(match.group(1))
        if line.startswith(SAFE_PREFIXES):
            print(line, end="", flush=True)
        # model: is emitted immediately after CudaModel::init has allocated all
        # capacity buffers. stdbuf makes this marker observable before exit.
        # Stop only infer descendants so nvidia-smi sees the held allocation;
        # the external timeout root remains active as an orphan-safe backstop.
        if line.startswith("model:") and not hold_attempted[0]:
            hold_attempted[0] = True
            hold_start = None
            try:
                stop_process_tree(proc.pid)
                hold_start = time.monotonic()
                time.sleep(HOLD_SETTLE)
                for index in range(HOLD_SAMPLES):
                    try:
                        with sample_lock:
                            value = sample_once(hold=True)
                        record_sample(value, hold=True)
                        print(f"nvidia_smi_hold_mb: {{value:.1f}} "
                              f"(sample={{index + 1}})", flush=True)
                    except Exception:
                        record_error(hold=True)
                    if index + 1 < HOLD_SAMPLES:
                        time.sleep(HOLD_INTERVAL)
            except Exception as exc:
                record_error(hold=True)
                print(f"allocation_hold_error: {{type(exc).__name__}}", flush=True)
            finally:
                if hold_start is not None:
                    hold_seconds[0] += time.monotonic() - hold_start
                resume_process_tree(proc.pid)
rc = proc.wait()
if rc != 0:
    print("infer_error: remote infer failed; details remain in the private log",
          flush=True)
wall_seconds = time.monotonic() - start

stop.set()
thread.join()
try:
    with sample_lock:
        value = sample_once()
    record_sample(value)
except Exception:
    record_error()
if samples[0] == 0:
    print(f"ERROR: no inference nvidia-smi samples (errors={{errors[0]}})",
          file=sys.stderr, flush=True)
    print(f"=== REMOTE EXIT: {{rc}} ===", flush=True)
    sys.exit(3)
if rc == 0 and (markers[0] != 15 or marker_errors[0] != 0):
    print("ERROR: remote shape/identity markers missing or mismatched",
          file=sys.stderr, flush=True)
    print("=== REMOTE EXIT: 3 ===", flush=True)
    sys.exit(3)
print(f"remote_identity_markers: bits={{markers[0]}} errors={{marker_errors[0]}}",
      flush=True)
print(f"allocation_hold: post_model_init_sigstop attempted={{hold_attempted[0]}} "
      f"samples={{hold_samples[0]}} errors={{hold_errors[0]}} "
      f"peak_mb={{hold_peak[0]:.1f}} "
      f"delta_mb={{max(0.0, hold_peak[0] - baseline):.1f}} "
      f"seconds={{hold_seconds[0]:.6f}}", flush=True)
print(f"allocation_floor_mb: {{MIN_POST_INIT_MIB:.1f}} "
      "(four pinned FP32 score buffers only)", flush=True)
if (rc == 0 and (not hold_attempted[0] or hold_samples[0] != HOLD_SAMPLES
                 or hold_errors[0] != 0
                 or hold_peak[0] - baseline < MIN_POST_INIT_MIB)):
    print("ERROR: post-init allocation hold missing, incomplete, or below the "
          "source allocation floor; VRAM evidence is invalid",
          file=sys.stderr, flush=True)
    print("=== REMOTE EXIT: 3 ===", flush=True)
    sys.exit(3)
timed_seconds = max(0.0, wall_seconds - hold_seconds[0])
print(f"infer_wall_seconds: {{wall_seconds:.6f}}", flush=True)
print(f"infer_hold_seconds: {{hold_seconds[0]:.6f}}", flush=True)
print(f"infer_timed_seconds_excluding_hold: {{timed_seconds:.6f}}", flush=True)
print("timing_scope: end_to_end_infer_process_including_startup_and_host_io_excluding_deliberate_hold",
      flush=True)
if examples[0] > 0:
    print(f"infer_e2e_ms_per_example: {{timed_seconds * 1000.0 / examples[0]:.6f}}",
          flush=True)
print(f"nvidia_smi_baseline_mb: {{baseline:.1f}}", flush=True)
print(f"nvidia_smi_peak_mb: {{peak[0]:.1f}} (samples={{samples[0]}} errors={{errors[0]}})",
      flush=True)
print(f"nvidia_smi_delta_mb: {{max(0.0, peak[0] - baseline):.1f}}", flush=True)
print(f"private_full_log: {{full_log_path}} (not emitted locally)", flush=True)
print(f"=== REMOTE EXIT: {{rc}} ===", flush=True)
sys.exit(rc)
'''


def build_commands(split: str, num_examples: int, seed: int = 42,
                   eval_only: bool = False, a1_pool: bool = False,
                   role_row_fallback: bool = False) -> tuple[str, str]:
    build = (
        "cmake -B build -S . -DCMAKE_BUILD_TYPE=Release "
        f"-DCMAKE_CUDA_ARCHITECTURES={PROBE_ARCH} && "
        "cmake --build build --target infer -j$(nproc)"
    )
    infer = (
        "stdbuf -oL -eL ./build/infer --data data --checkpoint checkpoint.bin "
        f"--split {split} --num-examples {num_examples} "
        f"--seq-len {PROBE_T} --strict-seq-len "
        + ("--eval-only " if eval_only else "")
        + ("--a1-pool " if a1_pool else "")
        + ("--role-row-fallback " if role_row_fallback else "")
        + "--d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 "
        f"--seed {seed}"
    )
    return build, infer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_data_policy(data_dir: Path, split: str, eval_only: bool,
                         allow_pinned_eval: bool) -> str:
    """Verify the manifest and refuse unmarked or non-eval-only input."""
    if not eval_only:
        raise ValueError("this inference probe requires --eval-only")
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("data/manifest.json is required before packing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("data manifest has no file hash map")

    entries = list(data_dir.iterdir())
    if any(not entry.is_file() or entry.is_symlink() for entry in entries):
        raise ValueError("data dir must contain only regular files")
    actual = {entry.name for entry in entries}
    expected = set(files) | {"manifest.json"}
    if actual != expected:
        raise ValueError("data files do not exactly match the manifest file map")
    for name, entry in files.items():
        if Path(name).name != name or name == "manifest.json":
            raise ValueError(f"unsafe manifest filename: {name}")
        path = data_dir / name
        if not isinstance(entry, dict) or entry.get("bytes") != path.stat().st_size:
            raise ValueError(f"manifest byte count mismatch: {name}")
        if entry.get("sha256") != sha256_file(path):
            raise ValueError(f"manifest SHA-256 mismatch: {name}")

    if manifest.get("synthetic") is True:
        if (manifest.get("aggregate_only") is not True
                or manifest.get("allocation_stress_only") is not True
                or manifest.get("quality_evidence") is not False):
            raise ValueError("synthetic pack lacks the allocation-stress-only declaration")
        allowed = {"manifest.json", "meta.json", "vocab.json",
                   f"{split}_tokens.bin", f"{split}_len.bin", f"{split}_k.bin"}
        if actual != allowed:
            raise ValueError("synthetic pack contains undeclared data files")
        return "synthetic-allocation-stress"
    if not allow_pinned_eval:
        raise ValueError("unmarked data is refused; use the synthetic pack or "
                         "--allow-pinned-eval after a separate lead route")
    return "pinned-eval-override"


def git_fingerprint() -> tuple[str, bool]:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                          capture_output=True, text=True, timeout=20)
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"],
                            cwd=REPO_ROOT, capture_output=True, text=True, timeout=20)
    if head.returncode != 0 or status.returncode != 0:
        raise RuntimeError("cannot fingerprint the git worktree")
    return head.stdout.strip(), bool(status.stdout.strip())


def run_cpu_preflight(data_dir: Path, checkpoint: Path, split: str,
                      eval_only: bool, workdir: Path) -> None:
    cxx = os.environ.get("CXX", "g++")
    if not shutil.which(cxx):
        raise RuntimeError(f"host C++ compiler not found: {cxx}")
    source = REPO_ROOT / "tools" / "l4_sm89_cpu_tool.cpp"
    executable = workdir / "l4_sm89_cpu_tool"
    compiled = subprocess.run(
        [cxx, "-std=c++17", "-O2", "-I", str(REPO_ROOT), str(source),
         "-o", str(executable)], capture_output=True, text=True, timeout=180)
    if compiled.returncode != 0:
        raise RuntimeError("CPU preflight compile failed:\n" + compiled.stderr)
    result = subprocess.run(
        [str(executable), "preflight", str(data_dir), str(checkpoint), split,
         "1" if eval_only else "0"],
        capture_output=True, text=True, timeout=180)
    if result.returncode == 0:
        sys.stdout.write(result.stdout)
    else:
        sys.stderr.write("CPU preflight failed; detailed diagnostics are not emitted by this runner\n")
        raise RuntimeError("CPU preflight failed; no Colab session was created")


def pack_tarball(dest: Path, data_dir: Path, checkpoint: Path) -> int:
    count = 0
    checkpoint_resolved = checkpoint.resolve()
    with tarfile.open(dest, "w:gz") as archive:
        for rel in colab_run.FILE_PATHS:
            full = REPO_ROOT / rel
            if not full.is_file():
                raise FileNotFoundError(f"required runner input is missing: {rel}")
            archive.add(full, arcname=rel, recursive=False)
            count += 1
        for full in sorted(data_dir.iterdir()):
            if full.is_dir() or full.is_symlink() or not full.is_file():
                raise ValueError(f"data dir must contain only regular files: {full}")
            if full.resolve() == checkpoint_resolved:
                continue
            archive.add(full, arcname=f"data/{full.name}", recursive=False)
            count += 1
        if not checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        archive.add(checkpoint, arcname="checkpoint.bin", recursive=False)
        count += 1
    return count


def emit_partial(stream, data) -> None:
    if not data:
        return
    if isinstance(data, bytes):
        data = data.decode("utf-8", "replace")
    stream.write(data)
    stream.flush()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--num-examples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--allow-pinned-eval", action="store_true",
                        help="allow a hash-verified real eval pack only after a separate lead route")
    parser.add_argument("--a1-pool", action="store_true")
    parser.add_argument("--role-row-fallback", action="store_true")
    parser.add_argument("--session", default="l4-sm89-t2304")
    parser.add_argument("--gpu", default=PROBE_GPU, choices=[PROBE_GPU])
    parser.add_argument("--auth", default="adc")
    parser.add_argument("--exec-timeout", type=int, default=3600)
    parser.add_argument("--remote-timeout", type=int, default=1500)
    parser.add_argument("--keep-session", action="store_true")
    parser.add_argument("--execute", action="store_true",
                        help="create/use a Colab session; default is CPU dry-run")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="permit a dirty tree for CPU dry-run only")
    args = parser.parse_args(argv)

    if args.execute and not args.a1_pool:
        parser.error("this pinned probe requires --a1-pool with --execute")
    if not SPLIT_RE.fullmatch(args.split or ""):
        parser.error("split contains characters outside [A-Za-z0-9_.-]")
    if args.role_row_fallback and args.split not in ("odrec_rg_a", "odrec_rg_b"):
        parser.error("--role-row-fallback is limited to odrec_rg_a and odrec_rg_b")
    if args.num_examples < 0:
        parser.error("--num-examples must be >= 0")
    if args.remote_timeout < 30:
        parser.error("--remote-timeout must be >= 30 seconds")
    if 2 * args.remote_timeout + 60 > args.exec_timeout:
        parser.error("--exec-timeout must exceed both remote stage timeouts plus 60s")
    if not args.data_dir.is_dir():
        parser.error(f"--data-dir is not a directory: {args.data_dir}")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")

    try:
        head, dirty = git_fingerprint()
    except RuntimeError as exc:
        parser.error(str(exc))
    print(f"code_head: {head}")
    print(f"code_dirty: {str(dirty).lower()}")
    print(f"checkpoint_sha256: {sha256_file(args.checkpoint)}")
    manifest = args.data_dir / "manifest.json"
    if manifest.is_file():
        print(f"data_manifest_sha256: {sha256_file(manifest)}")
    if args.execute and dirty and not args.allow_dirty:
        parser.error("GPU execution requires a clean exact-SHA worktree; use rig-exact-wt")
    if args.execute and args.allow_dirty:
        parser.error("--allow-dirty is valid only for CPU dry-run")
    try:
        data_policy = validate_data_policy(
            args.data_dir, args.split, args.eval_only, args.allow_pinned_eval)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(f"data_policy: {data_policy}")

    build_cmd, infer_cmd = build_commands(
        args.split, args.num_examples, args.seed, args.eval_only,
        args.a1_pool, args.role_row_fallback)
    print("build cmd:", build_cmd)
    print("infer cmd:", infer_cmd)

    tmpdir = Path(tempfile.mkdtemp(prefix="l4_sm89_infer_"))
    tarball = tmpdir / "repo.tar.gz"
    try:
        run_cpu_preflight(args.data_dir, args.checkpoint, args.split,
                          args.eval_only, tmpdir)
        count = pack_tarball(tarball, args.data_dir, args.checkpoint)
        print(f"packed {count} files into tarball ({tarball.stat().st_size / 1024:.0f} KB)")
        print(f"tarball_sha256: {sha256_file(tarball)}")
        if not args.execute:
            print("DRY-RUN: CPU preflight PASS; no session created, nothing submitted")
            return 0

        runner_path = tmpdir / "runner.py"
        runner_path.write_text(RUNNER_TEMPLATE.format(
            workdir=colab_run.REMOTE_WORKDIR,
            tarball=colab_run.REMOTE_TARBALL,
            build_cmd=build_cmd, infer_cmd=infer_cmd,
            smi_interval=SMI_INTERVAL, remote_timeout=args.remote_timeout))
        created = False
        rc = 1
        try:
            created = colab_run.ensure_session(args.auth, args.session, args.gpu)
            colab_run.upload_tarball(args.auth, args.session, str(tarball))
            result = colab_run.run_colab(
                args.auth,
                ["exec", "-s", args.session, "-f", str(runner_path), "--timeout", "0"],
                timeout=args.exec_timeout)
            sys.stdout.write(result.stdout or "")
            sys.stderr.write(result.stderr or "")
            rc = result.returncode
        except subprocess.TimeoutExpired as exc:
            emit_partial(sys.stdout, getattr(exc, "stdout", None) or getattr(exc, "output", None))
            emit_partial(sys.stderr, getattr(exc, "stderr", None))
            print(f"ERROR: local exec timeout after {args.exec_timeout}s; "
                  "remote stages have independent timeout wrappers", file=sys.stderr)
            rc = 124
        finally:
            if created and not args.keep_session:
                try:
                    colab_run.run_colab(args.auth, ["stop", "-s", args.session], timeout=60)
                except Exception as exc:
                    print(f"WARNING: session stop failed: {exc}", file=sys.stderr)
        return rc
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
