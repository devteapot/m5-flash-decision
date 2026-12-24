#!/usr/bin/env python3
"""Modal L4 variant of the exact-SHA sm_89 T2304 inference probe.

The default is a CPU dry-run. --execute requires a clean worktree at
--expect-head and is bounded by --budget <= 1800 seconds locally and in the
Modal function. Provider is always modal. A post-init SIGSTOP hold takes three
direct VRAM samples; reported timing excludes that deliberate hold. Timing is
Modal-only and must not be compared with Colab timing. No quality claim or
volume write is made.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))
import modal_run  # noqa: E402
import l4_sm89_infer_run as common  # noqa: E402

PROVIDER = "modal"
PROBE_GPU = "L4"
MAX_BUDGET = 1800
IMAGE_DIGEST = "sha256:14c54fad24b376ab78a70e1ef6595a2b7c8cdbf187e4f9b76de99a926fb62460"
IMAGE_REFERENCE = "docker.io/nvidia/cuda@" + IMAGE_DIGEST
IMAGE_PLATFORM = "linux/amd64"
IMAGE_APT_PACKAGES = ("build-essential", "cmake", "binutils")

APP_TEMPLATE = r'''
import os, re, shlex, shutil, signal, subprocess, sys, threading, time
import modal

APP_NAME = __APP_NAME__
PROVIDER = __PROVIDER__
GPU = __GPU__
BUDGET = __BUDGET__
CODE_HEAD = __CODE_HEAD__
DATA_SHA = __DATA_SHA__
CKPT_SHA = __CKPT_SHA__
RUN_TAG = __RUN_TAG__
REPO_ROOT = __REPO_ROOT__
DATA_DIR = __DATA_DIR__
CHECKPOINT = __CHECKPOINT__
SEND_FILES = __SEND_FILES__
BUILD_CMD = __BUILD_CMD__
INFER_CMD = __INFER_CMD__

app = modal.App(APP_NAME)
cuda_image = (
    modal.Image.from_registry(__IMAGE_REFERENCE__, add_python="3.11", platform=__IMAGE_PLATFORM__)
    .apt_install(*__IMAGE_APT_PACKAGES__)
)

@app.function(image=cuda_image, gpu=GPU, timeout=BUDGET, cpu=8.0, memory=32768)
def run_experiment(files_blob: bytes) -> int:
    import gzip
    import pickle

    started = time.monotonic()
    deadline = started + BUDGET
    print(f"provider: {PROVIDER}", flush=True)
    print(f"provider_gpu: {GPU}", flush=True)
    print(f"run_tag: {RUN_TAG}", flush=True)
    print(f"code_head: {CODE_HEAD}", flush=True)
    print(f"data_manifest_sha256: {DATA_SHA}", flush=True)
    print(f"checkpoint_sha256: {CKPT_SHA}", flush=True)
    print(f"budget_seconds: {BUDGET}", flush=True)
    print("timing_scope: modal_only_no_cross_provider_comparison", flush=True)

    fingerprint = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total",
         "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
    print(f"gpu_fingerprint: {fingerprint.stdout.strip()}", flush=True)
    lines = [line.strip() for line in fingerprint.stdout.splitlines() if line.strip()]
    if (fingerprint.returncode != 0 or len(lines) != 1
            or "L4" not in lines[0] or "8.9" not in lines[0]):
        print("ERROR: expected exactly one NVIDIA L4 with compute capability 8.9",
              file=sys.stderr, flush=True)
        return 4
    print("cuda_arch_flag: -DCMAKE_CUDA_ARCHITECTURES=89", flush=True)
    if shutil.which("stdbuf") is None:
        print("ERROR: stdbuf is required for the post-init allocation marker",
              file=sys.stderr, flush=True)
        return 4

    files = pickle.loads(gzip.decompress(files_blob))
    workdir = "/root/work"
    if os.path.isdir(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir, exist_ok=True)
    for path, content in files.items():
        if path.startswith("/") or ".." in path.split("/"):
            raise ValueError(f"unsafe remote path: {path}")
        full = os.path.join(workdir, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as handle:
            handle.write(content)
    os.chdir(workdir)
    print(f"[modal] workdir: {workdir}", flush=True)

    def remaining():
        return max(1, int(deadline - time.monotonic()))

    print(f"running build: {BUILD_CMD}", flush=True)
    build_start = time.monotonic()
    build = subprocess.Popen(
        ["timeout", "-k", "30", str(remaining()), "bash", "-c", BUILD_CMD],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in build.stdout:
        print(line, end="", flush=True)
    build_rc = build.wait()
    print(f"build_seconds: {time.monotonic() - build_start:.6f}", flush=True)
    if build_rc != 0:
        print(f"[modal] remote exit code: {build_rc}", flush=True)
        return build_rc
    if time.monotonic() >= deadline:
        print("[modal] remote exit code: 124", flush=True)
        return 124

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
            raise RuntimeError(f"expected one visible GPU memory value, got {len(values)}")
        return values[0]

    MAX_BASELINE_MIB = 512.0
    try:
        baseline = sample_once()
    except Exception as exc:
        print(f"ERROR: no baseline nvidia-smi sample: {exc}", file=sys.stderr, flush=True)
        return 3
    if baseline > MAX_BASELINE_MIB:
        print(f"ERROR: GPU baseline {baseline:.1f} MiB exceeds dedicated-probe limit "
              f"{MAX_BASELINE_MIB:.1f} MiB", file=sys.stderr, flush=True)
        return 3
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
    # Four score buffers at infer init_batch=1, H=4, T=2304, FP32; other
    # allocations and CUDA context are additional. Sanity floor, not a peak estimate.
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
                with open(f"/proc/{name}/stat", encoding="utf-8") as handle:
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
        # Leave the external timeout root running as an orphan-safe backstop.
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
            stop.wait(0.25)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    safe_prefixes = (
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
    private_path = os.path.join(workdir, "infer-full-private.log")
    print(f"running infer: {INFER_CMD}", flush=True)
    infer_start = time.monotonic()
    proc = subprocess.Popen(
        ["timeout", "-k", "30", str(remaining()), *shlex.split(INFER_CMD)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", start_new_session=True)
    with open(private_path, "w", encoding="utf-8") as private:
        for line in proc.stdout:
            private.write(line)
            check_identity(line)
            match = re.match(r"infer_examples:\s*(\d+)", line)
            if match:
                examples[0] = int(match.group(1))
            if line.startswith(safe_prefixes):
                print(line, end="", flush=True)
            # model: follows CudaModel::init and therefore includes every
            # capacity allocation. Stop only its descendant PIDs for direct
            # samples; the external timeout root remains active as a backstop.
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
                            print(f"nvidia_smi_hold_mb: {value:.1f} "
                                  f"(sample={index + 1})", flush=True)
                        except Exception:
                            record_error(hold=True)
                        if index + 1 < HOLD_SAMPLES:
                            time.sleep(HOLD_INTERVAL)
                except Exception as exc:
                    record_error(hold=True)
                    print(f"allocation_hold_error: {type(exc).__name__}", flush=True)
                finally:
                    if hold_start is not None:
                        hold_seconds[0] += time.monotonic() - hold_start
                    resume_process_tree(proc.pid)
    rc = proc.wait()
    wall_seconds = time.monotonic() - infer_start
    if rc != 0:
        print("infer_error: remote infer failed; details remain in the private log",
              flush=True)
    stop.set()
    thread.join()
    try:
        with sample_lock:
            value = sample_once()
        record_sample(value)
    except Exception:
        record_error()
    if samples[0] == 0:
        print(f"ERROR: no inference nvidia-smi samples (errors={errors[0]})",
              file=sys.stderr, flush=True)
        return 3
    if rc == 0 and (markers[0] != 15 or marker_errors[0] != 0):
        print("ERROR: remote shape/identity markers missing or mismatched",
              file=sys.stderr, flush=True)
        print("[modal] remote exit code: 3", flush=True)
        return 3
    print(f"remote_identity_markers: bits={markers[0]} errors={marker_errors[0]}",
          flush=True)
    print(f"allocation_hold: post_model_init_sigstop attempted={hold_attempted[0]} "
          f"samples={hold_samples[0]} errors={hold_errors[0]} "
          f"peak_mb={hold_peak[0]:.1f} "
          f"delta_mb={max(0.0, hold_peak[0] - baseline):.1f} "
          f"seconds={hold_seconds[0]:.6f}", flush=True)
    print(f"allocation_floor_mb: {MIN_POST_INIT_MIB:.1f} "
          "(four pinned FP32 score buffers only)", flush=True)
    if (rc == 0 and (not hold_attempted[0] or hold_samples[0] != HOLD_SAMPLES
                     or hold_errors[0] != 0
                     or hold_peak[0] - baseline < MIN_POST_INIT_MIB)):
        print("ERROR: post-init allocation hold missing, incomplete, or below the "
              "source allocation floor; VRAM evidence is invalid",
              file=sys.stderr, flush=True)
        print("[modal] remote exit code: 3", flush=True)
        return 3
    timed_seconds = max(0.0, wall_seconds - hold_seconds[0])
    print(f"infer_wall_seconds: {wall_seconds:.6f}", flush=True)
    print(f"infer_hold_seconds: {hold_seconds[0]:.6f}", flush=True)
    print(f"infer_timed_seconds_excluding_hold: {timed_seconds:.6f}", flush=True)
    print("timing_scope: modal_end_to_end_infer_process_including_startup_and_host_io_excluding_deliberate_hold",
          flush=True)
    if examples[0] > 0:
        print(f"infer_e2e_ms_per_example: {timed_seconds * 1000.0 / examples[0]:.6f}",
              flush=True)
    print(f"nvidia_smi_baseline_mb: {baseline:.1f}", flush=True)
    print(f"nvidia_smi_peak_mb: {peak[0]:.1f} (samples={samples[0]} errors={errors[0]})",
          flush=True)
    print(f"nvidia_smi_delta_mb: {max(0.0, peak[0] - baseline):.1f}", flush=True)
    print(f"private_full_log: {private_path} (not emitted locally)", flush=True)
    print(f"remote_total_seconds: {time.monotonic() - started:.6f}", flush=True)
    print(f"[modal] remote exit code: {rc}", flush=True)
    return rc

@app.local_entrypoint()
def main():
    import gzip
    import pickle

    files = {}
    for rel in SEND_FILES:
        full = os.path.join(REPO_ROOT, rel)
        if not os.path.isfile(full):
            raise FileNotFoundError(full)
        with open(full, "rb") as handle:
            files[rel] = handle.read()
    checkpoint_resolved = os.path.realpath(CHECKPOINT)
    for fname in sorted(os.listdir(DATA_DIR)):
        full = os.path.join(DATA_DIR, fname)
        if not os.path.isfile(full) or os.path.islink(full):
            raise ValueError(f"data dir must contain only regular files: {full}")
        if os.path.realpath(full) == checkpoint_resolved:
            continue
        with open(full, "rb") as handle:
            files[f"data/{fname}"] = handle.read()
    with open(CHECKPOINT, "rb") as handle:
        files["checkpoint.bin"] = handle.read()
    print(f"provider: {PROVIDER}", flush=True)
    print(f"run_tag: {RUN_TAG}", flush=True)
    print(f"code_head: {CODE_HEAD}", flush=True)
    print(f"[modal] shipping {len(files)} files "
          f"({sum(len(value) for value in files.values()) / 1e6:.1f} MB raw)", flush=True)
    blob = gzip.compress(pickle.dumps(files))
    code = run_experiment.remote(blob)
    print(f"REMOTE_EXIT_CODE={code}", flush=True)
    if isinstance(code, int) and code != 0:
        sys.exit(code)
'''


def render_app_source(args, run_tag: str, build_cmd: str, infer_cmd: str,
                      head: str, data_sha: str, ckpt_sha: str) -> str:
    app_name = f"m5-pod-arch-l4-sm89-{run_tag}"
    replacements = {
        "__APP_NAME__": repr(app_name), "__PROVIDER__": repr(PROVIDER),
        "__GPU__": repr(PROBE_GPU), "__BUDGET__": repr(args.budget),
        "__CODE_HEAD__": repr(head), "__DATA_SHA__": repr(data_sha),
        "__CKPT_SHA__": repr(ckpt_sha), "__RUN_TAG__": repr(run_tag),
        "__REPO_ROOT__": repr(str(REPO_ROOT)),
        "__DATA_DIR__": repr(str(args.data_dir.resolve())),
        "__CHECKPOINT__": repr(str(args.checkpoint.resolve())),
        "__SEND_FILES__": repr(modal_run.SEND_FILES),
        "__BUILD_CMD__": repr(build_cmd), "__INFER_CMD__": repr(infer_cmd),
        "__IMAGE_REFERENCE__": repr(IMAGE_REFERENCE),
        "__IMAGE_PLATFORM__": repr(IMAGE_PLATFORM),
        "__IMAGE_APT_PACKAGES__": repr(IMAGE_APT_PACKAGES),
    }
    source = APP_TEMPLATE
    for key, value in replacements.items():
        source = source.replace(key, value)
    return source


def run_modal_app(app_file: Path, budget: int) -> int:
    proc = subprocess.Popen(["modal", "run", str(app_file)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", start_new_session=True)
    def pump():
        for line in proc.stdout:
            print(line, end="", flush=True)
    thread = threading.Thread(target=pump, daemon=True)
    thread.start()
    try:
        rc = proc.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        print(f"modal_local_timeout: budget={budget}s; remote function has the same hard timeout",
              flush=True)
        os.killpg(proc.pid, signal.SIGKILL)
        rc = proc.wait()
        rc = 124
    thread.join(timeout=5)
    return rc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expect-head", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--num-examples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=MAX_BUDGET)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--allow-pinned-eval", action="store_true")
    parser.add_argument("--a1-pool", action="store_true")
    parser.add_argument("--role-row-fallback", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)

    if args.execute and not args.a1_pool:
        parser.error("this pinned probe requires --a1-pool with --execute")
    if not re.fullmatch(r"[0-9a-f]{40}", args.expect_head):
        parser.error("--expect-head must be a full lowercase SHA")
    if not common.SPLIT_RE.fullmatch(args.split or ""):
        parser.error("invalid split")
    if args.role_row_fallback and args.split not in ("odrec_rg_a", "odrec_rg_b"):
        parser.error("invalid role-row-fallback split")
    if args.num_examples < 0:
        parser.error("--num-examples must be >= 0")
    if not 1 <= args.budget <= MAX_BUDGET:
        parser.error(f"--budget must be in [1,{MAX_BUDGET}]")
    if not args.data_dir.is_dir() or not args.checkpoint.is_file():
        parser.error("data dir or checkpoint is missing")
    head, dirty = common.git_fingerprint()
    if dirty:
        parser.error("exact-SHA execution requires a clean worktree")
    if head != args.expect_head:
        parser.error(f"HEAD {head} != --expect-head {args.expect_head}")
    try:
        policy = common.validate_data_policy(
            args.data_dir, args.split, args.eval_only, args.allow_pinned_eval)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    data_sha = common.sha256_file(args.data_dir / "manifest.json")
    ckpt_sha = common.sha256_file(args.checkpoint)
    build_cmd, infer_cmd = common.build_commands(
        args.split, args.num_examples, args.seed, args.eval_only,
        args.a1_pool, args.role_row_fallback)
    run_tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    print(f"provider: {PROVIDER}", flush=True)
    print(f"provider_gpu: {PROBE_GPU}", flush=True)
    print(f"run_tag: {run_tag}", flush=True)
    print(f"code_head: {head}", flush=True)
    print(f"data_policy: {policy}", flush=True)
    print(f"data_manifest_sha256: {data_sha}", flush=True)
    print(f"checkpoint_sha256: {ckpt_sha}", flush=True)
    print(f"budget_seconds: {args.budget}", flush=True)
    print(f"build cmd: {build_cmd}", flush=True)
    print(f"infer cmd: {infer_cmd}", flush=True)
    app_source = render_app_source(args, run_tag, build_cmd, infer_cmd,
                                   head, data_sha, ckpt_sha)
    compile(app_source, "<modal-l4-sm89>", "exec")

    tmpdir = Path(tempfile.mkdtemp(prefix="l4_sm89_modal_"))
    try:
        common.run_cpu_preflight(args.data_dir, args.checkpoint, args.split,
                                 args.eval_only, tmpdir)
        if not args.execute:
            print(f"MODAL_DRY_RUN_OK provider=modal gpu=L4 budget={args.budget}; "
                  "no app submitted", flush=True)
            return 0
        app_file = tmpdir / "modal_app.py"
        app_file.write_text(app_source)
        return run_modal_app(app_file, args.budget)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
