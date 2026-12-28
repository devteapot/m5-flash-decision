#!/usr/bin/env python3
"""tools/lm_device_probe_run.py — opt-in test-only NL1 LM device probe delegate.

Seat pod-nl1-lm-probe-prep, lead assignment
private/lead-nl1-lm-probe-prep-v1/ASSIGNMENT.md, base
142a908282753beca60e74be446b4606c334c748.

Dispatched ONLY from colab_run.py's opt-in --lm-device-probe parser/dispatch
path (the canonical pool invokes only colab_run.py). Default colab_run.py runs
never reach this module: they neither ship nor download probe artifacts.

What the delegate does (probe mode only):
  - packs a PROBE tarball: colab_run.FILE_PATHS + the probe-only sources
    (PROBE_FILE_PATHS). No data/ directory, no checkpoint — the probe builds
    its own deterministic synthetic fixtures on the VM.
  - uploads it, then execs a generated VM runner that compiles the probe with
    the PRODUCTION flags (-O3 --use_fast_math, separable compilation -dc +
    -dlink) for sm_75 (T4, the intended first probe target) and runs it:
    device probe first, then the host reference comparison inside the same
    binary. Every step is an exact argv list (no shell, no bash -c, no
    injection-style extras); any nonzero step aborts the run.
  - on success only (remote rc==0 AND the binary's LM_DEVICE_PROBE_PASS
    marker present), downloads the result artifact BEFORE the session stops
    and verifies local size+SHA256 against the remote markers, with 0700/0600
    local permissions. Returns nonzero on any failure. No retry, no fallback;
    the pool's single --time-budget remains authoritative.

This module is import-only (no side effects at import); main(args) takes the
parsed colab_run.py argument namespace and returns the process exit code.
"""

import hashlib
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

# Probe-only sources shipped ONLY in probe tarballs (default tarballs never
# include these). Everything else they include is already in FILE_PATHS.
PROBE_FILE_PATHS = [
    "tools/lm_device_probe.cu",
    "tools/lm_device_probe_host.cpp",
    "tools/lm_device_probe_common.h",
    "tools/lm_fixture_builder.h",
]

# T4/sm_75 is the intended first probe target; other architectures are out of
# scope for this package.
PROBE_GPU = "T4"
PROBE_ARCH = "sm_75"

ARTIFACT_NAME = "lm_device_probe_results.bin"
REMOTE_BUILD_DIR = "probe_build"
REMOTE_ARTIFACT_REL = REMOTE_BUILD_DIR + "/" + ARTIFACT_NAME
REMOTE_ARTIFACT_ABS = colab_run.REMOTE_WORKDIR + "/" + REMOTE_ARTIFACT_REL

PASS_MARKER = "LM_DEVICE_PROBE_PASS"


def validate_probe_args(args):
    """Probe-mode validation. Returns an error string, or None when OK."""
    if (args.gpu or "").strip().upper() != PROBE_GPU:
        return (f"probe mode targets {PROBE_GPU}/{PROBE_ARCH} only (the "
                f"intended first probe target); pass --gpu {PROBE_GPU}")
    if args.time_budget is None or args.time_budget <= 0:
        return ("--time-budget is required in probe mode (the pool's single "
                "time budget remains authoritative)")
    if not args.probe_out:
        return "--probe-out LOCAL_DIR is required in probe mode"
    for flag in ("infer", "build_only", "checkpoint_out", "eval_only",
                 "role_row_fallback", "a1_pool", "strict_seq_len",
                 "compute_dtype"):
        if getattr(args, flag, None):
            return f"--{flag.replace('_', '-')} is a train/infer-only flag; not allowed in probe mode"
    if (args.train_args or "").strip():
        return ("--train-args is not allowed in probe mode (exact argv only; "
                "no shell-injection-style extras)")
    return None


def make_probe_tarball(dest):
    """Pack FILE_PATHS + PROBE_FILE_PATHS into one tar.gz (probe tarball).

    No data/ directory and no checkpoint: the probe generates its own
    deterministic synthetic fixtures on the VM. Default tarballs (built by
    colab_run.make_tarball) never include the probe sources.
    """
    count = 0
    with tarfile.open(dest, "w:gz") as tar:
        for rel in list(colab_run.FILE_PATHS) + list(PROBE_FILE_PATHS):
            full = os.path.join(REPO_ROOT, rel)
            if os.path.isfile(full):
                tar.add(full, arcname=rel)
                count += 1
            else:
                raise SystemExit(f"error: probe ship-list file missing: {rel}")
    return count


def probe_build_steps():
    """Exact argv lists executed on the VM (cwd = the extracted workdir).

    Production flags for the CUDA TUs (-O3 --use_fast_math) and separable
    compilation (-dc + -dlink), mirroring the CMake model_impl target; the
    host reference TU is plain g++ (no fast math). No shell anywhere.
    """
    nvcc_cuda = ['nvcc', '-std=c++17', '-O3', '--use_fast_math',
                 f'-arch={PROBE_ARCH}', '-dc', '-I.']
    return [
        nvcc_cuda + ['-c', 'src/model.cu', '-o', f'{REMOTE_BUILD_DIR}/model.o'],
        nvcc_cuda + ['-c', 'tools/lm_device_probe.cu',
                     '-o', f'{REMOTE_BUILD_DIR}/probe.o'],
        ['g++', '-std=c++17', '-O2', '-fPIE', '-I.', '-c',
         'tools/lm_device_probe_host.cpp', '-o', f'{REMOTE_BUILD_DIR}/host.o'],
        ['nvcc', f'-arch={PROBE_ARCH}', '-dlink',
         f'{REMOTE_BUILD_DIR}/model.o', f'{REMOTE_BUILD_DIR}/probe.o',
         '-o', f'{REMOTE_BUILD_DIR}/dlink.o'],
        ['nvcc', f'-arch={PROBE_ARCH}',
         f'{REMOTE_BUILD_DIR}/model.o', f'{REMOTE_BUILD_DIR}/probe.o',
         f'{REMOTE_BUILD_DIR}/dlink.o', f'{REMOTE_BUILD_DIR}/host.o',
         '-o', f'{REMOTE_BUILD_DIR}/lm_device_probe'],
        [f'./{REMOTE_BUILD_DIR}/lm_device_probe', '--artifact',
         REMOTE_ARTIFACT_REL],
    ]


# VM runner executed via `colab exec -f`. Extracts the probe tarball, checks
# the toolchain, runs every build/run step as an exact argv list (no shell),
# and prints the artifact size/sha256 markers only after the probe binary
# exited 0. String concatenation only where format braces would collide.
VM_RUNNER_TEMPLATE = '''
import hashlib, os, shutil, subprocess, sys, tarfile

WORKDIR = {workdir!r}
TARBALL = {tarball!r}
STEPS = {steps!r}
ARTIFACT_REL = {artifact_rel!r}

if os.path.isdir(WORKDIR):
    shutil.rmtree(WORKDIR)
os.makedirs(WORKDIR, exist_ok=True)
with tarfile.open(TARBALL) as t:
    t.extractall(WORKDIR, filter="data")
os.remove(TARBALL)
os.chdir(WORKDIR)
print("extracted probe package to", WORKDIR, flush=True)

for tool in ("nvcc", "g++"):
    if shutil.which(tool) is None:
        print("PROBE_TOOLCHAIN_ERROR=" + tool + " missing on the VM", flush=True)
        sys.exit(1)
r = subprocess.run(["nvcc", "--version"], capture_output=True, text=True)
print(r.stdout.strip().splitlines()[-1] if r.stdout else "nvcc ?", flush=True)

os.makedirs({build_dir!r}, exist_ok=True)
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

if not os.path.isfile(ARTIFACT_REL):
    print("LM_PROBE_ARTIFACT_ERROR=artifact missing after a zero-exit probe run",
          flush=True)
    sys.exit(1)
with open(ARTIFACT_REL, "rb") as f:
    data = f.read()
print("LM_PROBE_ARTIFACT_NAME=" + os.path.basename(ARTIFACT_REL), flush=True)
print("LM_PROBE_ARTIFACT_SIZE=" + str(len(data)), flush=True)
print("LM_PROBE_ARTIFACT_SHA256=" + hashlib.sha256(data).hexdigest(), flush=True)
sys.exit(0)
'''


def build_vm_runner_source():
    """Render the VM runner script (exact argv steps embedded as reprs)."""
    return VM_RUNNER_TEMPLATE.format(
        workdir=colab_run.REMOTE_WORKDIR,
        tarball=colab_run.REMOTE_TARBALL,
        steps=probe_build_steps(),
        artifact_rel=REMOTE_ARTIFACT_REL,
        build_dir=REMOTE_BUILD_DIR,
    )


def parse_probe_markers(text):
    """Extract the remote artifact markers from the exec output."""
    markers = {"name": None, "size": None, "sha256": None}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("LM_PROBE_ARTIFACT_NAME="):
            markers["name"] = line.split("=", 1)[1]
        elif line.startswith("LM_PROBE_ARTIFACT_SIZE="):
            try:
                markers["size"] = int(line.split("=", 1)[1])
            except ValueError:
                markers["size"] = None
        elif line.startswith("LM_PROBE_ARTIFACT_SHA256="):
            markers["sha256"] = line.split("=", 1)[1]
    return markers


def markers_complete(markers):
    return (markers.get("name") == ARTIFACT_NAME and
            isinstance(markers.get("size"), int) and
            isinstance(markers.get("sha256"), str) and
            len(markers["sha256"]) == 64)


def verify_probe_artifact(local_path, expect_size, expect_sha256):
    """Verify the downloaded artifact against the remote size/sha256 markers.

    Also enforces the 0600 local permission (the delegate chmods after the
    download; a wrong mode fails verification).
    """
    try:
        with open(local_path, "rb") as f:
            data = f.read()
    except OSError as e:
        print(f"PROBE ARTIFACT VERIFY FAILED: cannot read {local_path}: {e}",
              file=sys.stderr)
        return False
    size = len(data)
    sha = hashlib.sha256(data).hexdigest()
    mode = os.stat(local_path).st_mode & 0o777
    print(f"local  size={size} sha256={sha} mode={mode:04o}")
    print(f"remote size={expect_size} sha256={expect_sha256}")
    if mode != 0o600:
        print(f"PROBE ARTIFACT VERIFY FAILED: mode {mode:04o} != 0600",
              file=sys.stderr)
        return False
    if size == expect_size and sha == expect_sha256:
        print("VERIFY OK: probe artifact bytes match the remote report")
        return True
    print("PROBE ARTIFACT VERIFY FAILED: size/sha256 mismatch", file=sys.stderr)
    return False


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
    tmpdir = tempfile.mkdtemp(prefix="lm_probe_run_")
    tarball_path = os.path.join(tmpdir, "probe_repo.tar.gz")
    runner_path = os.path.join(tmpdir, "probe_vm_runner.py")
    try:
        # 1. Probe tarball (FILE_PATHS + probe-only sources; no data/, no
        #    checkpoint).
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

        # 4. VM runner: compile with production flags + run the probe.
        with open(runner_path, "w") as f:
            f.write(build_vm_runner_source())
        print(f"running LM device probe on Colab session '{session}'...")
        result = colab_run.run_colab(
            auth, ["exec", "-s", session, "-f", runner_path, "--timeout", "0"],
            timeout=args.exec_timeout)
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        rc = result.returncode

        # 5. Download + verify the artifact BEFORE the session stops — only
        #    on remote success AND the binary's own PASS marker.
        if rc == 0:
            if PASS_MARKER not in result.stdout:
                print("error: remote run exited 0 but the "
                      f"{PASS_MARKER} marker is absent (fail closed)",
                      file=sys.stderr)
                rc = 1
            else:
                markers = parse_probe_markers(result.stdout)
                if not markers_complete(markers):
                    print("error: remote run passed but the artifact "
                          "size/sha256 markers are missing or malformed",
                          file=sys.stderr)
                    rc = 1
                else:
                    out_dir = os.path.abspath(args.probe_out)
                    os.makedirs(out_dir, exist_ok=True)
                    os.chmod(out_dir, 0o700)
                    local_path = os.path.join(out_dir, ARTIFACT_NAME)
                    print(f"downloading probe artifact to {local_path} "
                          "before stopping the session...")
                    if _single_attempt(auth, ["download", "-s", session,
                                              REMOTE_ARTIFACT_ABS, local_path],
                                       600, "probe artifact download") is None:
                        rc = 1
                    else:
                        os.chmod(local_path, 0o600)
                        if verify_probe_artifact(local_path, markers["size"],
                                                 markers["sha256"]):
                            print(f"LM_DEVICE_PROBE_RUN_OK artifact={local_path} "
                                  f"size={markers['size']} "
                                  f"sha256={markers['sha256']}")
                        else:
                            rc = 1
        return rc
    finally:
        if not args.keep_session:
            print(f"stopping session '{session}'...")
            colab_run.run_colab(auth, ["stop", "-s", session], timeout=60)
        subprocess.run(["rm", "-rf", tmpdir], check=False)


if __name__ == "__main__":
    print("error: this delegate is dispatched from colab_run.py "
          "--lm-device-probe (the canonical pool invokes only colab_run.py)",
          file=sys.stderr)
    sys.exit(2)
