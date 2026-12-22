#!/usr/bin/env python3
"""
colab_run.py — Build and run the m5-flash-decision training stack on Google Colab
via the colab CLI.

Usage:
    python3 colab_run.py --build-only --session m5-colabtest  # build on an existing session (no budget needed)
    python3 colab_run.py --gpu T4 --time-budget 7200 --max-steps 38400 --seed 42
        # canonical training run (an explicit --time-budget is REQUIRED for training)
    python3 colab_run.py --gpu T4 --time-budget 600 --max-steps 50 ...   # short diagnostic run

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
"""

import argparse
import os
import subprocess
import sys
import tarfile
import tempfile

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
REMOTE_WORKDIR = "/content/m5-flash-decision"
REMOTE_TARBALL = "/content/m5-flash-decision.tar.gz"

# Repo files needed for the remote build (data/ is added separately).
FILE_PATHS = [
    "CMakeLists.txt",
    "prepare.py",
    "src/common.h",
    "src/option_roles.h",
    "src/model.h",
    "src/model.cu",
    "src/train.cpp",
    "src/infer.cpp",
]


def colab_argv(auth, *args):
    """Build a colab CLI argv with the auth flag before the subcommand."""
    return ["colab", f"--auth={auth}", *args]


def run_colab(auth, args, timeout=120):
    return subprocess.run(
        colab_argv(auth, *args), capture_output=True, text=True, timeout=timeout
    )


def make_tarball(dest):
    """Pack the repo files needed for the remote build into a single tar.gz."""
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
    return count


def ensure_session(auth, session, gpu):
    """Return True if THIS call created the session, False if it already existed
    (callers use the return value to decide cleanup ownership, L1: only the
    creator stops the session).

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


# Runner executed on the VM via `colab exec`. Small and self-contained: it
# extracts the uploaded tarball, checks the toolchain, and runs the build/train.
RUNNER_TEMPLATE = '''
import os, shutil, subprocess, sys, tarfile

WORKDIR = {workdir!r}
TARBALL = {tarball!r}
RUN_CMD = {run_cmd!r}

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

# 4. Build (+ train). Stream through Python prints: raw subprocess fd writes
#    are NOT forwarded by the IPython kernel over the exec websocket.
print("running:", RUN_CMD, flush=True)
proc = subprocess.Popen(["bash", "-c", RUN_CMD],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, errors="replace")
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
print(f"=== REMOTE EXIT: {{rc}} ===", flush=True)
sys.exit(rc)
'''


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build/run m5-flash-decision on Colab (ADC auth)")
    parser.add_argument("--gpu", default="T4",
                        help="GPU type (T4, L4, A100, H100). Sessions without a "
                             "GPU are refused because the build requires CUDA; "
                             "only used when creating a new session")
    parser.add_argument("--build-only", action="store_true")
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
    parser.add_argument("--train-args", default="")
    parser.add_argument("--session", default="m5-train", help="Colab session name")
    parser.add_argument("--keep-session", action="store_true",
                        help="Don't stop the session after the run")
    parser.add_argument("--auth", default="adc",
                        help="colab CLI auth provider (default: adc)")
    parser.add_argument("--exec-timeout", type=float, default=3600.0,
                        help="Local timeout (s) for the remote exec call")
    # --- v2 inference delegation args (used only with --infer) ---
    parser.add_argument("--infer", action="store_true",
                        help="inference-only run: delegate to tools/infer_probe_run.py "
                             "(sampled nvidia-smi peak); never trains")
    parser.add_argument("--checkpoint", default="checkpoint.bin",
                        help="local checkpoint file, shipped as checkpoint.bin (--infer)")
    parser.add_argument("--split", default="val",
                        help="dataset split name (--infer; charset validated downstream)")
    parser.add_argument("--num-examples", type=int, default=0,
                        help="examples to run, 0 = whole split (--infer)")
    parser.add_argument("--data-dir", default="data",
                        help="dataset dir packed at arcname data/ (--infer)")
    return parser


def validate_args(parser, args) -> None:
    """Reject CPU sessions and accidental bare training submissions."""
    if not args.gpu or args.gpu.strip().lower() in ("cpu", "none", ""):
        parser.error("CUDA is required: --gpu cpu is not supported (CMake "
                     "requires nvcc and fails clearly without it). Choose a "
                     "GPU, e.g. --gpu T4")
    if not args.build_only and args.time_budget is None:
        parser.error("--time-budget is required for training runs "
                     "(canonical: --time-budget 7200 --max-steps 38400); "
                     "--build-only does not need one")
    if args.time_budget is not None and args.time_budget <= 0:
        parser.error("--time-budget must be > 0")


def build_run_command(args) -> str:
    """Build (+ train) command executed on the VM (cwd = REMOTE_WORKDIR)."""
    build_cmd = ("cmake -B build -S . -DCMAKE_BUILD_TYPE=Release && "
                 "cmake --build build -j$(nproc)")
    if args.build_only:
        return build_cmd
    return (
        build_cmd + " && "
        f"./build/train --data data --time-budget {args.time_budget} "
        f"--batch-size {args.batch_size} --seq-len {args.seq_len} "
        f"--d-model {args.d_model} --n-heads {args.n_heads} "
        f"--n-layers {args.n_layers} --d-ff {args.d_ff} "
        f"--lr {args.lr} --seed {args.seed} "
        + (f"--max-steps {args.max_steps} " if args.max_steps > 0 else "")
        + args.train_args + " --output checkpoint.bin"
    )


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.infer:
        # v2 inference delegation (lead directive): pool run_job executes
        # `cd <wt> && python3 colab_run.py ... <extra>` under its EXISTING flock
        # (/tmp/m5-gpu-lock); this branch adds no lock of its own and must not be
        # used for direct unlocked runs. Forwards to tools/infer_probe_run.py
        # (sampled nvidia-smi peak runner), which re-validates split/seq-len/
        # num-examples/remote-timeout/checkpoint/data-dir fail-closed.
        if args.build_only:
            parser.error("--build-only and --infer are mutually exclusive")
        if not args.gpu or args.gpu.strip().lower() in ("cpu", "none", ""):
            # D3: infer branch returns before validate_args, which holds this check
            parser.error("--infer requires a GPU (--gpu T4 ...); CPU sessions are "
                         "refused (CMake requires nvcc)")
        if (args.batch_size != 16 or args.lr != 3e-4 or args.max_steps > 0
                or args.train_args):
            # D4: never silently drop training-only args in infer mode
            parser.error("--infer accepts no training-only args; unset --batch-size/"
                         "--lr/--max-steps/--train-args (dims are forwarded)")
        import os as _os
        import sys as _sys
        _tools = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "tools")
        if _tools not in _sys.path:
            _sys.path.insert(0, _tools)
        import infer_probe_run
        _fwd = ["--data-dir", args.data_dir,
                "--checkpoint", args.checkpoint,
                "--split", args.split,
                "--num-examples", str(args.num_examples),
                "--seq-len", str(args.seq_len),
                "--seed", str(args.seed),
                "--session", args.session,
                "--gpu", args.gpu,
                "--auth", args.auth,
                "--d-model", str(args.d_model),
                "--n-heads", str(args.n_heads),
                "--n-layers", str(args.n_layers),
                "--d-ff", str(args.d_ff),
                "--exec-timeout", str(int(args.exec_timeout)),
                # D5: remote self-kill strictly before the local bound (300s margin)
                # so its output (REMOTE EXIT + metrics) is capturable
                "--remote-timeout", str(max(30, int(args.exec_timeout) - 300))]
        if args.keep_session:
            _fwd.append("--keep-session")
        return infer_probe_run.main(_fwd)
    validate_args(parser, args)

    auth = args.auth
    session = args.session

    run_cmd = build_run_command(args)

    tmpdir = tempfile.mkdtemp(prefix="colab_run_")
    tarball_path = os.path.join(tmpdir, "repo.tar.gz")
    runner_path = os.path.join(tmpdir, "runner.py")
    created = False  # L1: only stop sessions this run created
    try:
        # 1. Pack the repo
        n = make_tarball(tarball_path)
        size_kb = os.path.getsize(tarball_path) / 1024
        print(f"packed {n} files into tarball ({size_kb:.0f} KB)")

        # 2. Session
        created = ensure_session(auth, session, args.gpu)  # L1: track ownership

        # 3. Transfer
        print("uploading repo tarball...")
        upload_tarball(auth, session, tarball_path)

        # 4. Runner script
        with open(runner_path, "w") as f:
            f.write(RUNNER_TEMPLATE.format(
                workdir=REMOTE_WORKDIR, tarball=REMOTE_TARBALL, run_cmd=run_cmd))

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
    finally:
        # 6. Cleanup: stop the session only if THIS run created it (L1) and it is
        # not kept; pre-existing sessions are left running; remove temp files
        if created and not args.keep_session:
            print(f"stopping session '{session}'...")
            run_colab(auth, ["stop", "-s", session], timeout=60)
        subprocess.run(["rm", "-rf", tmpdir], check=False)

    sys.exit(rc)


if __name__ == "__main__":
    sys.exit(main())  # D2: propagate runner rc so pool records real local_exit
