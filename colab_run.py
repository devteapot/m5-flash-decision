#!/usr/bin/env python3
"""
colab_run.py — Build and run the m5-flash-decision training stack on Google Colab
via the colab CLI.

Usage:
    python3 colab_run.py --build-only --session m5-colabtest  # build on an existing session
    python3 colab_run.py --gpu T4                             # create a GPU session, build + train
    python3 colab_run.py --gpu cpu --session m5-cpu           # create a CPU session, build + train
    python3 colab_run.py --time-budget 600 --d-model 64 ...   # custom training config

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
    - On CPU runtimes cmake falls back to the verified CPU reference (src/model_cpu.cpp).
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
    "src/model.h",
    "src/model.cu",
    "src/model_cpu.cpp",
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
    """Return True if the session already exists, else create it."""
    st = run_colab(auth, ["status", "-s", session], timeout=60)
    if st.returncode == 0:
        print(f"using existing Colab session '{session}'")
        print(st.stdout.strip())
        return False
    cmd = ["new", "-s", session]
    want_gpu = gpu and gpu.lower() not in ("cpu", "none", "")
    if want_gpu:
        cmd += ["--gpu", gpu]
    print(f"creating Colab session '{session}' "
          f"({'GPU ' + gpu if want_gpu else 'CPU'})...")
    cr = run_colab(auth, cmd, timeout=300)
    if cr.returncode != 0:
        print(cr.stdout)
        print(cr.stderr, file=sys.stderr)
        sys.exit(f"error: failed to create session '{session}' "
                 f"(GPU allocation is tier-gated; try --gpu cpu)")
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

# 3. GPU info (nvidia-smi is absent on CPU runtimes — do not crash on that).
#    Capture and re-print: raw subprocess fd writes are not forwarded by the kernel.
if shutil.which("nvidia-smi"):
    r = subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                       errors="replace")
    print(r.stdout or r.stderr, flush=True)
else:
    print("nvidia-smi not found (CPU runtime)", flush=True)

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


def main():
    parser = argparse.ArgumentParser(
        description="Build/run m5-flash-decision on Colab (ADC auth)")
    parser.add_argument("--gpu", default="T4",
                        help="GPU type (T4, L4, A100, H100) or 'cpu' for a CPU "
                             "session; only used when creating a new session")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--time-budget", type=float, default=300.0)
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
    args = parser.parse_args()

    auth = args.auth
    session = args.session

    # Build / train command executed on the VM (cwd = REMOTE_WORKDIR)
    build_cmd = ("cmake -B build -S . -DCMAKE_BUILD_TYPE=Release && "
                 "cmake --build build -j$(nproc)")
    if args.build_only:
        run_cmd = build_cmd
    else:
        run_cmd = (
            build_cmd + " && "
            f"./build/train --data data --time-budget {args.time_budget} "
            f"--batch-size {args.batch_size} --seq-len {args.seq_len} "
            f"--d-model {args.d_model} --n-heads {args.n_heads} "
            f"--n-layers {args.n_layers} --d-ff {args.d_ff} "
            f"--lr {args.lr} --seed {args.seed} "
            + (f"--max-steps {args.max_steps} " if args.max_steps > 0 else "")
            + args.train_args + " --output checkpoint.bin"
        )

    tmpdir = tempfile.mkdtemp(prefix="colab_run_")
    tarball_path = os.path.join(tmpdir, "repo.tar.gz")
    runner_path = os.path.join(tmpdir, "runner.py")
    try:
        # 1. Pack the repo
        n = make_tarball(tarball_path)
        size_kb = os.path.getsize(tarball_path) / 1024
        print(f"packed {n} files into tarball ({size_kb:.0f} KB)")

        # 2. Session
        ensure_session(auth, session, args.gpu)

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
        # 6. Cleanup: stop the session (unless kept) and remove temp files
        if not args.keep_session:
            print(f"stopping session '{session}'...")
            run_colab(auth, ["stop", "-s", session], timeout=60)
        subprocess.run(["rm", "-rf", tmpdir], check=False)

    sys.exit(rc)


if __name__ == "__main__":
    main()
