#!/usr/bin/env python3
"""
colab_run.py — Build and run the m5-flash-decision training stack on Google Colab
via the colab CLI.

Usage:
    python3 colab_run.py --build-only --session m5-colabtest  # build on an existing session (no budget needed)
    python3 colab_run.py --gpu T4 --time-budget 7200 --max-steps 38400 --seed 42
        # canonical training run (an explicit --time-budget is REQUIRED for training)
    python3 colab_run.py --gpu T4 --time-budget 600 --max-steps 50 ...   # short diagnostic run
    python3 colab_run.py --infer --checkpoint checkpoint.bin --split val --num-examples 60
        # v2 inference (no budget needed): ships the local checkpoint in the
        # tarball and runs ./build/infer on the VM (mirrors modal_run.py --infer)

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
      --max-steps 38400); --build-only and --infer need no budget.
    - --infer ships the local --checkpoint file inside the tarball (remote
      name checkpoint.bin) and runs ./build/infer instead of ./build/train;
      the checkpoint must exist locally or the run fails fast before any
      session is created.
    - The session is stopped afterwards unless --keep-session is passed.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
REMOTE_WORKDIR = "/content/m5-flash-decision"
REMOTE_TARBALL = "/content/m5-flash-decision.tar.gz"

# --split is interpolated into the remote `bash -c` run command; restrict it
# to a safe charset so no shell metacharacters can reach the remote shell
# (pod-perf review finding on 1cd8fed).
SPLIT_RE = re.compile(r"[A-Za-z0-9_.-]+")

# H1 hardening (reviewer-2): local fail-closed constants mirroring the remote
# decoder (src/option_roles.h decode_checkpoint) and dataset loader.
SPLIT_FILE_SUFFIXES = ("tokens", "len", "k", "target", "outcome")
CHECKPOINT_MAGIC = b"M5CKPT1\x00"
CHECKPOINT_HEADER_LEN = 92  # 8 magic + 4 fp_len + 64 fingerprint + 8 num_params + 8 payload_size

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


def make_tarball(dest, checkpoint=None):
    """Pack the repo files needed for the remote build into a single tar.gz.

    With checkpoint=<local path>, also packs that file at arcname
    "checkpoint.bin" (the fixed remote name --infer uses); used by --infer.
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
        if checkpoint is not None:
            if not os.path.isfile(checkpoint):
                raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
            tar.add(checkpoint, arcname="checkpoint.bin")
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
    parser.add_argument("--infer", action="store_true",
                        help="Run v2 inference instead of training: ships the "
                             "local --checkpoint in the tarball and runs "
                             "./build/infer (mirrors modal_run.py --infer)")
    parser.add_argument("--checkpoint", default="checkpoint.bin",
                        help="Local checkpoint file to ship for --infer "
                             "(default: checkpoint.bin; packed at remote name "
                             "checkpoint.bin)")
    parser.add_argument("--split", default="val",
                        help="Dataset split for --infer (default: val)")
    parser.add_argument("--num-examples", type=int, default=16,
                        help="Examples to run for --infer (default 16; "
                             "0 = whole split)")
    parser.add_argument("--time-budget", type=float, default=None,
                        help="Training time budget in seconds. REQUIRED for "
                             "training runs (canonical: 7200 with --max-steps "
                             "38400); not needed for --build-only or --infer")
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
    return parser


def validate_args(parser, args) -> None:
    """Reject CPU sessions and accidental bare training submissions."""
    if not args.gpu or args.gpu.strip().lower() in ("cpu", "none", ""):
        parser.error("CUDA is required: --gpu cpu is not supported (CMake "
                     "requires nvcc and fails clearly without it). Choose a "
                     "GPU, e.g. --gpu T4")
    if args.build_only and args.infer:
        parser.error("--build-only and --infer are mutually exclusive "
                     "(build-only returns before any infer command)")
    if not args.build_only and not args.infer and args.time_budget is None:
        parser.error("--time-budget is required for training runs "
                     "(canonical: --time-budget 7200 --max-steps 38400); "
                     "--build-only and --infer do not need one")
    if args.time_budget is not None and args.time_budget <= 0:
        parser.error("--time-budget must be > 0")
    if args.infer and args.num_examples < 0:
        parser.error("--num-examples must be >= 0 (0 = whole split)")
    if args.infer and not SPLIT_RE.fullmatch(args.split or ""):
        parser.error(f"--split {args.split!r} contains characters outside "
                     f"[A-Za-z0-9_.-]; it is interpolated into the remote "
                     f"bash -c command and must be a plain split name")
    # H1 hardening (reviewer-2): mirror the remote fail-closed checks locally
    # (src/infer.cpp arg parsing, src/model.cu init) so invalid parameters are
    # rejected BEFORE any session is created (otherwise a billable doomed run).
    if args.seq_len < 0:
        parser.error("--seq-len must be >= 0 (0 = use meta.max_seq_len)")
    for flag, value in (("--d-model", args.d_model), ("--n-heads", args.n_heads),
                        ("--n-layers", args.n_layers), ("--d-ff", args.d_ff),
                        ("--batch-size", args.batch_size)):
        if value < 1:
            parser.error(f"{flag} must be >= 1 (got {value}); the remote "
                         f"rejects this only after session creation + build")
    if args.max_steps < 0:
        parser.error("--max-steps must be >= 0")
    if args.d_model % args.n_heads != 0:
        parser.error(f"--d-model {args.d_model} must be divisible by "
                     f"--n-heads {args.n_heads} (remote model init check)")
    head_dim = args.d_model // args.n_heads
    if head_dim % 2 != 0:
        parser.error(f"head dim {head_dim} must be even for RoPE "
                     f"(remote model init check)")
    if args.d_model > 4096:
        parser.error("--d-model > 4096 exceeds shared-memory kernel limits "
                     "(remote model init check)")
    if head_dim > 380:
        parser.error(f"head dim {head_dim} > 380 exceeds attn tile shared "
                     f"memory (remote model init check)")


def require_local_data(args) -> None:
    """H1 hardening (reviewer-2): fail closed LOCALLY before any Colab session
    is created. The remote requires data/meta.json, data/vocab.json and the
    five per-split binaries; missing files used to surface only after session
    creation + build (a billable doomed run)."""
    if args.build_only:
        return  # the remote build step does not read data/
    data_dir = os.path.join(REPO_ROOT, "data")
    required = ["meta.json", "vocab.json"]
    if args.infer:
        splits = [args.split]
    else:
        splits = ["train", "val"]
        if "fit-temperature" in (args.train_args or ""):
            splits.append("cal")
    for split in splits:
        required.extend(f"{split}_{s}.bin" for s in SPLIT_FILE_SUFFIXES)
    missing = [name for name in required
               if not os.path.isfile(os.path.join(data_dir, name))]
    if missing:
        sys.exit(f"error: missing local data files under {data_dir}: "
                 f"{', '.join(missing)}; the remote would fail only after "
                 f"session creation + build (billable doomed run)")


def validate_local_checkpoint(path: str) -> None:
    """H1 hardening (reviewer-2): validate the M5CKPT1 header LOCALLY before
    upload. The remote decoder fail-closes on magic/fingerprint/num_params/
    payload size, but only after session creation + build. Also cross-checks
    the role fingerprint against data/meta.json when available."""
    if not os.path.isfile(path):
        sys.exit(f"error: --infer requires a local checkpoint at "
                 f"{path} (train with --keep or fetch one first); "
                 f"failing before any session is created")
    with open(path, "rb") as f:
        header = f.read(CHECKPOINT_HEADER_LEN)
    if len(header) < CHECKPOINT_HEADER_LEN or header[:8] != CHECKPOINT_MAGIC:
        sys.exit(f"error: checkpoint {path} lacks the M5CKPT1 header "
                 f"(raw loads are pinned-V162 only); failing before any session")
    fp_len = int.from_bytes(header[8:12], "little")
    fingerprint = header[12:76].decode("ascii", errors="replace")
    if fp_len != 64 or len(fingerprint) != 64 or any(
            c not in "0123456789abcdef" for c in fingerprint):
        sys.exit(f"error: checkpoint {path} has a malformed role fingerprint "
                 f"header; failing before any session")
    num_params = int.from_bytes(header[76:84], "little")
    payload_size = int.from_bytes(header[84:92], "little")
    if num_params < 1 or payload_size != num_params * 4:
        sys.exit(f"error: checkpoint {path} parameter/payload mismatch "
                 f"(num_params={num_params}, payload_size={payload_size}); "
                 f"failing before any session")
    actual = os.path.getsize(path)
    if actual != CHECKPOINT_HEADER_LEN + payload_size:
        sys.exit(f"error: checkpoint {path} is {actual} bytes but the header "
                 f"declares {CHECKPOINT_HEADER_LEN}+{payload_size}; truncated "
                 f"or trailing bytes; failing before any session")
    meta_path = os.path.join(REPO_ROOT, "data", "meta.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            meta = {}
        role_image = (meta.get("option_roles") or {}).get("role_image_sha256")
        if role_image and fingerprint != role_image:
            sys.exit(f"error: checkpoint role fingerprint {fingerprint[:12]}... "
                     f"!= data/meta.json role_image_sha256 {role_image[:12]}...; "
                     f"failing before any session")


def build_run_command(args) -> str:
    """Build (+ train/infer) command executed on the VM (cwd = REMOTE_WORKDIR)."""
    build_cmd = ("cmake -B build -S . -DCMAKE_BUILD_TYPE=Release && "
                 "cmake --build build -j$(nproc)")
    if args.build_only:
        return build_cmd
    if args.infer:
        # Remote checkpoint name is fixed: make_tarball packs the local file
        # at arcname "checkpoint.bin" (mirrors modal_run.py --infer).
        return (
            build_cmd + " && "
            f"./build/infer --data data --checkpoint checkpoint.bin "
            f"--split {args.split} --num-examples {args.num_examples} "
            f"--seq-len {args.seq_len} "
            f"--d-model {args.d_model} --n-heads {args.n_heads} "
            f"--n-layers {args.n_layers} --d-ff {args.d_ff} "
            f"--seed {args.seed}"
        )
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
    validate_args(parser, args)

    auth = args.auth
    session = args.session

    run_cmd = build_run_command(args)

    require_local_data(args)  # H1: local data presence, fail closed pre-session

    checkpoint = None
    if args.infer:
        checkpoint = os.path.join(REPO_ROOT, args.checkpoint)
        validate_local_checkpoint(checkpoint)  # H1: local header validation

    tmpdir = tempfile.mkdtemp(prefix="colab_run_")
    tarball_path = os.path.join(tmpdir, "repo.tar.gz")
    runner_path = os.path.join(tmpdir, "runner.py")
    try:
        # 1. Pack the repo
        n = make_tarball(tarball_path, checkpoint=checkpoint)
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
