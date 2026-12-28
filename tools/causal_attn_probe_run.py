#!/usr/bin/env python3
"""tools/causal_attn_probe_run.py — opt-in test-only WS-A causal-attention
device probe delegate.

Seat pod-nl1-causal-probe (seats/pod-nl1-causal-probe.md), base
ddd784b71e9df6d966daf806d75df11712793a11 — the reviewed WS-A causal-fix HEAD
(reviewer PASS, lead replay PASS). CPU/host implementation only: this module
adds the Colab execution path; no GPU/pool submit happens until lead verifies
the diff and issues the exact one-submit GO.

Dispatched ONLY from colab_run.py's opt-in --causal-attn-probe parser/dispatch
path (the canonical pool invokes only colab_run.py). Default colab_run.py runs
never reach this module: they neither ship nor download probe artifacts.

What the delegate does (probe mode only):
  - packs a PROBE tarball of exactly colab_run.FILE_PATHS (which already
    contains tools/causal_attn_device_probe.cu and src/causal_mask.h from the
    reviewed WS-A fix). No data/ directory, no PMC/OD, no checkpoint, no
    quarantined artifact — the probe is fully synthetic and builds its own
    fixtures on the VM. Fail-closed if any ship-list file is missing.
  - uploads it (single attempt), then execs a generated VM runner that builds
    the EXISTING reviewed CMake target `causal_attn_device_probe` for sm_75
    (T4) — `cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_CUDA_ARCHITECTURES=75` then
    `cmake --build build --target causal_attn_device_probe -j <vm cpus>` —
    and runs ./build/causal_attn_device_probe. The target carries the
    production flags (-O3 --use_fast_math, separable compilation, device-link
    against production src/model.cu). Every step is an exact argv list (no
    shell, no bash -c); any nonzero step aborts the run.
  - success requires remote rc==0 AND the binary's CAUSAL_ATTN_DEVICE_PROBE_OK
    marker in the exec output (the host-sim marker
    CAUSAL_ATTN_PROBE_HOST_SIM_OK does NOT satisfy this); a missing marker,
    build failure, or run failure returns nonzero, fail-closed.
  - stops the Colab session afterwards (unless --keep-session). No retry, no
    fallback, no Modal, no artifact download; the pool's single --time-budget
    remains authoritative.

This module is import-only (no side effects at import); main(args) takes the
parsed colab_run.py argument namespace and returns the process exit code.
"""

import os
import subprocess
import sys
import tarfile
import tempfile

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import colab_run  # reuses run_colab / ensure_session / FILE_PATHS / REMOTE_*

# T4/sm_75 is the intended (and only) probe target for this sanity run.
PROBE_GPU = "T4"
PROBE_ARCH = "75"  # CMake CMAKE_CUDA_ARCHITECTURES value for sm_75
PROBE_TARGET = "causal_attn_device_probe"
PROBE_BINARY_REL = "build/" + PROBE_TARGET

PASS_MARKER = "CAUSAL_ATTN_DEVICE_PROBE_OK"
HOST_SIM_MARKER = "CAUSAL_ATTN_PROBE_HOST_SIM_OK"

# Placeholder for the build step's -j value: the VM runner replaces it with
# the VM's own CPU count (the local renderer cannot know the remote cores).
VM_JOBS_TOKEN = "@VM_CPU_COUNT@"


def validate_probe_args(args):
    """Probe-mode validation. Returns an error string, or None when OK."""
    if (args.gpu or "").strip().upper() != PROBE_GPU:
        return (f"probe mode targets {PROBE_GPU}/sm_{PROBE_ARCH} only (the "
                f"intended first probe target); pass --gpu {PROBE_GPU}")
    if args.time_budget is None or args.time_budget <= 0:
        return ("--time-budget is required in probe mode (the pool's single "
                "time budget remains authoritative)")
    for flag in ("infer", "build_only", "checkpoint_out", "eval_only",
                 "role_row_fallback", "a1_pool", "strict_seq_len",
                 "compute_dtype", "lm_device_probe", "probe_out",
                 "lm_full_corpus_stage", "stage_manifest_only"):
        if getattr(args, flag, None):
            return (f"--{flag.replace('_', '-')} is not allowed in "
                    f"--causal-attn-probe mode")
    if (args.train_args or "").strip():
        return ("--train-args is not allowed in probe mode (exact argv only; "
                "no shell-injection-style extras)")
    return None


def make_probe_tarball(dest):
    """Pack exactly colab_run.FILE_PATHS into one tar.gz (probe tarball).

    No data/ directory and no checkpoint: the probe is fully synthetic and
    builds its own fixtures on the VM. Default tarballs (built by
    colab_run.make_tarball) are unchanged and never come from this function.
    """
    count = 0
    with tarfile.open(dest, "w:gz") as tar:
        for rel in colab_run.FILE_PATHS:
            full = os.path.join(REPO_ROOT, rel)
            if os.path.isfile(full):
                tar.add(full, arcname=rel)
                count += 1
            else:
                raise SystemExit(f"error: probe ship-list file missing: {rel}")
    return count


def probe_configure_step():
    """Exact cmake configure argv (cwd = the extracted workdir)."""
    return ["cmake", "-B", "build", "-S", ".",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_ARCHITECTURES={PROBE_ARCH}"]


def probe_build_step(jobs):
    """Exact cmake build argv for the existing reviewed probe target."""
    return ["cmake", "--build", "build", "--target", PROBE_TARGET,
            "-j", str(jobs)]


def probe_run_step():
    """Exact probe binary argv (device mode; no arguments)."""
    return ["./" + PROBE_BINARY_REL]


def probe_build_steps(jobs):
    """Exact argv lists executed on the VM, in order (no shell anywhere)."""
    return [probe_configure_step(), probe_build_step(jobs), probe_run_step()]


# VM runner executed via `colab exec -f`. Extracts the probe tarball, checks
# the toolchain, runs every build/run step as an exact argv list (no shell),
# and streams all output so the binary's CAUSAL_ATTN_DEVICE_PROBE_OK marker
# reaches the local side. String concatenation only where format braces would
# collide.
VM_RUNNER_TEMPLATE = '''
import os, shutil, subprocess, sys, tarfile

WORKDIR = {workdir!r}
TARBALL = {tarball!r}
STEPS = {steps!r}

# Resolve the build parallelism on the VM itself.
STEPS = [[(str(os.cpu_count() or 2) if tok == {jobs_token!r} else tok)
          for tok in step] for step in STEPS]

if os.path.isdir(WORKDIR):
    shutil.rmtree(WORKDIR)
os.makedirs(WORKDIR, exist_ok=True)
with tarfile.open(TARBALL) as t:
    t.extractall(WORKDIR, filter="data")
os.remove(TARBALL)
os.chdir(WORKDIR)
print("extracted probe package to", WORKDIR, flush=True)

for tool in ("cmake", "nvcc", "g++", "make"):
    if shutil.which(tool) is None:
        print("PROBE_TOOLCHAIN_ERROR=" + tool + " missing on the VM", flush=True)
        sys.exit(1)
r = subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
print(r.stdout.strip().splitlines()[-1] if r.stdout else "nvcc ?", flush=True)

for step in STEPS:
    print("running:", " ".join(step), flush=True)
    proc = subprocess.run(step, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True,
                          errors="replace")
    sys.stdout.write(proc.stdout)
    sys.stdout.flush()
    if proc.returncode != 0:
        print("=== PROBE STEP FAILED rc=" + str(proc.returncode) + ": " +
              " ".join(step) + " ===", flush=True)
        sys.exit(proc.returncode)
sys.exit(0)
'''


def build_vm_runner_source():
    """Render the VM runner script (exact argv steps embedded as reprs)."""
    return VM_RUNNER_TEMPLATE.format(
        workdir=colab_run.REMOTE_WORKDIR,
        tarball=colab_run.REMOTE_TARBALL,
        steps=probe_build_steps(VM_JOBS_TOKEN),
        jobs_token=VM_JOBS_TOKEN,
    )


def _single_attempt(auth, argv, timeout, what):
    """One colab CLI call, no retry (probe mode: no retry, no fallback)."""
    res = colab_run.run_colab(auth, argv, timeout=timeout)
    if res.returncode != 0:
        print(f"error: {what} failed: {res.stderr.strip()}", file=sys.stderr)
        return None
    return res


def main(args):
    """Probe-mode entry (dispatched from colab_run.py). Returns exit code."""
    err = validate_probe_args(args)
    if err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    auth = args.auth
    session = args.session
    tmpdir = tempfile.mkdtemp(prefix="causal_probe_run_")
    tarball_path = os.path.join(tmpdir, "probe_repo.tar.gz")
    runner_path = os.path.join(tmpdir, "probe_vm_runner.py")
    try:
        # 1. Probe tarball (exactly FILE_PATHS; no data/, no checkpoint).
        n = make_probe_tarball(tarball_path)
        size_kb = os.path.getsize(tarball_path) / 1024
        print(f"packed {n} probe files into tarball ({size_kb:.0f} KB)")

        # 2. Session (T4 only; ensure_session refuses CPU sessions).
        colab_run.ensure_session(auth, session, args.gpu)

        # 3. Upload (single attempt).
        print("uploading probe tarball...")
        if _single_attempt(auth, ["upload", "-s", session, tarball_path,
                                  colab_run.REMOTE_TARBALL], 600,
                           "probe tarball upload") is None:
            return 1

        # 4. VM runner: build the existing CMake probe target for sm75 + run.
        with open(runner_path, "w") as f:
            f.write(build_vm_runner_source())
        print(f"running causal-attention device probe on Colab session "
              f"'{session}'...")
        result = colab_run.run_colab(
            auth, ["exec", "-s", session, "-f", runner_path, "--timeout", "0"],
            timeout=args.exec_timeout)
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        rc = result.returncode

        # 5. Fail-closed success gate: remote rc==0 AND the device PASS
        #    marker (the host-sim marker does not count).
        if rc == 0:
            if PASS_MARKER not in result.stdout:
                print("error: remote run exited 0 but the "
                      f"{PASS_MARKER} marker is absent (fail closed; "
                      f"{HOST_SIM_MARKER} is not device execution)",
                      file=sys.stderr)
                rc = 1
            else:
                print("CAUSAL_ATTN_PROBE_RUN_OK marker=" + PASS_MARKER)
        return rc
    finally:
        if not args.keep_session:
            print(f"stopping session '{session}'...")
            colab_run.run_colab(auth, ["stop", "-s", session], timeout=60)
        subprocess.run(["rm", "-rf", tmpdir], check=False)


if __name__ == "__main__":
    print("error: this delegate is dispatched from colab_run.py "
          "--causal-attn-probe (the canonical pool invokes only colab_run.py)",
          file=sys.stderr)
    sys.exit(2)
