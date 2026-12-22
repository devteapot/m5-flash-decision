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
import hashlib
import json
import math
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
# Pinned legacy V=162 image (src/option_roles.h:25-28). The remote decoder
# accepts raw (headerless) payloads ONLY for this exact legacy contract.
LEGACY_V162_VOCAB_SHA256 = "6694770a6dc46ea67fb407b25598acbf9bf65e2e48755c7da209eda9d036ab9a"
LEGACY_V162_ROLE_IMAGE_SHA256 = "95b408ac11581e3bce3416ae2b1f02c5f29ce1d3ef87d9073e809e9bbd4066e4"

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
    # Remote gridDim.z parity (verified first-hand against src/model.cu):
    # init() sets max_B_=32 and fails if 32*n_heads > 65535. This init runs
    # for BOTH train and infer (single create_model()->init() path), so
    # n_heads >= 2048 is rejected in both modes regardless of batch size.
    if 32 * args.n_heads > 65535:
        parser.error(f"32 * n_heads {args.n_heads} exceeds gridDim.z limit "
                     f"65535 (remote model init check, train and infer)")
    # forward()->ensure_capacity(B,T) grows max_B_ to max(32,B) and fails if
    # max_B_*n_heads > 65535. infer.cpp is batch-1 only and never parses
    # --batch-size, so the batch-dependent check applies to train only.
    if not args.infer and max(32, args.batch_size) * args.n_heads > 65535:
        parser.error(f"max(32, batch {args.batch_size}) * n_heads "
                     f"{args.n_heads} exceeds gridDim.z limit 65535 "
                     f"(remote ensure_capacity check)")


def _preflight_fail(msg: str) -> None:
    sys.exit(f"error: {msg}; failing before any session is created")


def _json_no_dupes(pairs):
    """object_pairs_hook mirroring validate_unique_keys (src/common.h)."""
    out = {}
    for k, v in pairs:
        if k in out:
            _preflight_fail(f"duplicate key {k!r} in JSON")
        out[k] = v
    return out


def _strict_int(value, field: str) -> int:
    """Mirror src/option_roles.h strict_int: JSON numbers must be finite,
    integral, and within int32 range (integral floats like 1.0 accepted)."""
    if isinstance(value, bool):
        _preflight_fail(f"field '{field}' must be a 32-bit integer")
    if isinstance(value, int):
        if not -(2 ** 31) <= value <= 2 ** 31 - 1:
            _preflight_fail(f"field '{field}' must be a 32-bit integer")
        return value
    if isinstance(value, float):
        if (not math.isfinite(value) or value != int(value)
                or not -(2 ** 31) <= value <= 2 ** 31 - 1):
            _preflight_fail(f"field '{field}' must be a 32-bit integer")
        return int(value)
    _preflight_fail(f"field '{field}' must be a 32-bit integer "
                    f"(got {type(value).__name__})")


def _get_int(root: dict, keys, name: str, required: bool, default: int) -> int:
    """Mirror common.h meta_detail::get_int (:336-366): root keys match the
    alias list case-insensitively (to_lower on both sides); a second root key
    matching any alias of this field is a duplicate-key error (the remote
    check is pointer-based, so even a null first value counts); a missing
    required field fails, optional fields fall back to the default; the value
    is validated by _strict_int (NUM / integral / int32 mirror). The root
    option_roles key stays exact-case via member() (option_roles.h:188-196),
    as do the nested option_roles fields via required_member."""
    aliases = {k.lower() for k in keys}
    sentinel = object()
    found = sentinel
    for key, value in root.items():
        if key.lower() in aliases:
            if found is not sentinel:
                _preflight_fail(f"meta.json duplicate key {name!r} "
                                f"(case-insensitive alias match)")
            found = value
    if found is sentinel:
        if required:
            _preflight_fail(f"meta.json missing required field {name!r}")
        return default
    return _strict_int(found, f"meta.json {name}")


def _reject_json_constant(name):
    _preflight_fail(f"invalid JSON constant {name!r}")


def _required(mapping: dict, key: str):
    if key not in mapping:
        _preflight_fail(f"missing required field '{key}'")
    return mapping[key]


def _strict_int_list(value, field: str) -> list:
    """Mirror src/option_roles.h strict_int_list."""
    if not isinstance(value, list):
        _preflight_fail(f"field '{field}' must be an array")
    return [_strict_int(v, f"{field}[{i}]") for i, v in enumerate(value)]


def _strict_int_map(value, field: str) -> dict:
    """Mirror src/option_roles.h strict_int_map."""
    if not isinstance(value, dict):
        _preflight_fail(f"field '{field}' must be an object")
    out = {}
    for k, v in value.items():
        if k in out:
            _preflight_fail(f"duplicate key in '{field}'")
        out[k] = _strict_int(v, f"{field}.{k}")
    return out


def _numeric_spelling(token: str) -> bool:
    """Mirror src/option_roles.h:255 numeric_spelling."""
    if token in ("-", "."):
        return True
    if not token:
        return False
    return all("0" <= c <= "9" for c in token)


def _vocab_id(vocab: dict, token: str, role: str) -> int:
    """Mirror src/option_roles.h vocab_id."""
    if token not in vocab:
        _preflight_fail(f"required token {token!r} missing for {role}")
    return vocab[token]


def canonical_role_json(roles: dict) -> str:
    """Port of src/option_roles.h:410 canonical_role_json, which documents
    itself as byte-compatible with Python json.dumps(payload, sort_keys=True,
    separators=(",", ":")) for the version-1 integer-only contract."""
    payload = {
        "colon_ids": roles["colon_ids"],
        "decide_id": roles["decide_id"],
        "numeric_value_ids": roles["numeric_value_ids"],
        "option_keyword_ids": roles["option_keyword_ids"],
        "option_number_ids": roles["option_number_ids"],
        "option_number_values": roles["option_number_values"],
        "sep_id": roles["sep_id"],
        "version": roles["version"],
        "vocab_size": roles["vocab_size"],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def derive_roles(vocab: dict, k_max: int) -> dict:
    """Port of src/option_roles.h:511 derive_roles: derive the expected
    option-roles contract from vocab.json."""
    if not 1 <= k_max <= 4096:
        _preflight_fail(f"invalid k_max for role derivation: {k_max}")
    roles = {
        "version": 1,
        "vocab_size": len(vocab),
        "sep_id": _vocab_id(vocab, "[SEP]", "sep_id"),
        "decide_id": _vocab_id(vocab, "[DECIDE]", "decide_id"),
        "option_keyword_ids": [_vocab_id(vocab, "option", "option_keyword_ids")],
        "colon_ids": [_vocab_id(vocab, ":", "colon_ids")],
        "option_number_ids": {},
        "option_number_values": {},
        "numeric_value_ids": [],
    }
    for k in range(1, k_max + 1):
        token = str(k)
        tid = _vocab_id(vocab, token, f"option_number_ids.{token}")
        roles["option_number_ids"][token] = tid
        roles["option_number_values"][str(tid)] = k
    for token, tid in vocab.items():
        if _numeric_spelling(token):
            roles["numeric_value_ids"].append(tid)
    roles["numeric_value_ids"].sort()
    roles["role_image_sha256"] = hashlib.sha256(
        canonical_role_json(roles).encode("utf-8")).hexdigest()
    return roles


def _lowercase_sha256(fp) -> bool:
    """Mirror src/option_roles.h:424 lowercase_sha256."""
    return (isinstance(fp, str) and len(fp) == 64
            and all(c in "0123456789abcdef" for c in fp))


def _validate_id(tid, vocab_size: int, field: str) -> None:
    """Mirror src/option_roles.h:432 validate_id."""
    if isinstance(tid, bool) or not isinstance(tid, int) or not 0 <= tid < vocab_size:
        _preflight_fail(f"{field}={tid} out of range [0, {vocab_size})")


def validate_roles(roles: dict, expected_vocab: int = 0, expected_k_max: int = 0,
                   expected_sep: int = -2, expected_decide: int = -2) -> None:
    """Port of src/option_roles.h:438 validate_roles."""
    vocab_size = expected_vocab if expected_vocab > 0 else roles["vocab_size"]
    if not 1 <= vocab_size <= 65536:
        _preflight_fail(f"vocab_size outside uint16 interface [1, 65536]: {vocab_size}")
    if roles["version"] != 1:
        _preflight_fail("unsupported or missing version (expected 1)")
    if roles["vocab_size"] != vocab_size:
        _preflight_fail("vocab_size mismatch")
    _validate_id(roles["sep_id"], vocab_size, "sep_id")
    _validate_id(roles["decide_id"], vocab_size, "decide_id")
    if expected_sep >= 0 and roles["sep_id"] != expected_sep:
        _preflight_fail("sep_id/root mismatch")
    if expected_decide >= 0 and roles["decide_id"] != expected_decide:
        _preflight_fail("decide_id/root mismatch")
    if len(roles["option_keyword_ids"]) != 1:
        _preflight_fail("option_keyword_ids must contain exactly one ID in contract v1")
    if len(roles["colon_ids"]) != 1:
        _preflight_fail("colon_ids must contain exactly one ID in contract v1")
    _validate_id(roles["option_keyword_ids"][0], vocab_size, "option_keyword_ids[0]")
    _validate_id(roles["colon_ids"][0], vocab_size, "colon_ids[0]")
    k_max = expected_k_max if expected_k_max > 0 else len(roles["option_number_ids"])
    if not 1 <= k_max <= 4096:
        _preflight_fail(f"invalid option-number count: {k_max}")
    if (len(roles["option_number_ids"]) != k_max
            or len(roles["option_number_values"]) != k_max):
        _preflight_fail(f"option-number count does not match k_max={k_max}")
    number_ids, number_values = set(), set()
    for k in range(1, k_max + 1):
        key = str(k)
        if key not in roles["option_number_ids"]:
            _preflight_fail(f"missing or noncanonical option_number_ids key '{key}'")
        tid = roles["option_number_ids"][key]
        _validate_id(tid, vocab_size, f"option_number_ids.{key}")
        if tid in number_ids:
            _preflight_fail("duplicate option-number token ID")
        number_ids.add(tid)
        inv = str(tid)
        if (inv not in roles["option_number_values"]
                or roles["option_number_values"][inv] != k):
            _preflight_fail(f"option_number_values is not the exact inverse "
                            f"for option {key}")
        if roles["option_number_values"][inv] in number_values:
            _preflight_fail("duplicate option-number numeric value")
        number_values.add(roles["option_number_values"][inv])
    if not roles["numeric_value_ids"]:
        _preflight_fail("numeric_value_ids is empty")
    previous = -1
    for i, tid in enumerate(roles["numeric_value_ids"]):
        _validate_id(tid, vocab_size, f"numeric_value_ids[{i}]")
        if tid <= previous:
            _preflight_fail("numeric_value_ids must be sorted and duplicate-free")
        previous = tid
    if not _lowercase_sha256(roles["role_image_sha256"]):
        _preflight_fail("role_image_sha256 missing or malformed")
    computed = hashlib.sha256(
        canonical_role_json(roles).encode("utf-8")).hexdigest()
    if computed != roles["role_image_sha256"]:
        _preflight_fail(f"role_image_sha256 mismatch: expected {computed}")
    if roles.get("legacy_pinned") and (
            vocab_size != 162
            or roles["role_image_sha256"] != LEGACY_V162_ROLE_IMAGE_SHA256):
        _preflight_fail("legacy_pinned requires the exact pinned V=162 role image")


_ROLE_FIELDS = ("version", "vocab_size", "sep_id", "decide_id",
                "option_keyword_ids", "colon_ids", "option_number_ids",
                "option_number_values", "numeric_value_ids", "role_image_sha256")


def parse_roles(value) -> dict:
    """Port of src/option_roles.h:533 parse_roles: strict types, required
    fields, and unknown-field rejection (lead 14:17:24Z residual)."""
    if not isinstance(value, dict):
        _preflight_fail("option_roles must be an object")
    for k in value:
        if k not in _ROLE_FIELDS:
            _preflight_fail(f"unknown field '{k}'")
    roles = {
        "version": _strict_int(_required(value, "version"), "version"),
        "vocab_size": _strict_int(_required(value, "vocab_size"), "vocab_size"),
        "sep_id": _strict_int(_required(value, "sep_id"), "sep_id"),
        "decide_id": _strict_int(_required(value, "decide_id"), "decide_id"),
        "option_keyword_ids": _strict_int_list(
            _required(value, "option_keyword_ids"), "option_keyword_ids"),
        "colon_ids": _strict_int_list(_required(value, "colon_ids"), "colon_ids"),
        "option_number_ids": _strict_int_map(
            _required(value, "option_number_ids"), "option_number_ids"),
        "option_number_values": _strict_int_map(
            _required(value, "option_number_values"), "option_number_values"),
        "numeric_value_ids": _strict_int_list(
            _required(value, "numeric_value_ids"), "numeric_value_ids"),
    }
    if "role_image_sha256" not in value:
        _preflight_fail("missing required field 'role_image_sha256'")
    fp = value["role_image_sha256"]
    if not isinstance(fp, str):
        _preflight_fail("role_image_sha256 must be a string")
    roles["role_image_sha256"] = fp
    return roles


def load_and_validate_meta(data_dir: str) -> dict:
    """Mirror src/common.h load_meta + src/option_roles.h load_roles/parse_vocab
    fail-closed behavior LOCALLY (reviewer-2 findings 2 and 4): parse and
    schema/type/range-validate meta.json and vocab.json before any session.
    Returns derived expectations used by validate_local_checkpoint.
    Full parity (reviewer-2 finding 4 + lead 14:17:24Z residual): derive_roles,
    parse_roles, validate_roles and the field-by-field expect_same contract are
    ported from src/option_roles.h, so the vocab-derived roles contract is
    enforced locally for both roles-present and roles-absent (pinned legacy)
    metas.
    """
    meta_path = os.path.join(data_dir, "meta.json")
    vocab_path = os.path.join(data_dir, "vocab.json")
    try:
        with open(meta_path, "rb") as f:
            meta = json.loads(f.read().decode("utf-8"),
                              object_pairs_hook=_json_no_dupes,
                              parse_constant=_reject_json_constant)
    except SystemExit:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        _preflight_fail(f"meta.json unreadable or malformed JSON: {e}")
    if not isinstance(meta, dict):
        _preflight_fail("meta.json root must be an object")

    vocab_size = _get_int(meta, ["vocab_size"], "vocab_size", True, 0)
    if not 1 <= vocab_size <= 65536:
        _preflight_fail(f"meta.json vocab_size out of range [1, 65536]: {vocab_size}")
    max_seq_len = _get_int(meta, ["max_seq_len"], "max_seq_len", True, 0)
    # common.h permits 65536 but model init (src/model.cu:1652) rejects > 65535;
    # enforce the stricter model-init limit locally (reviewer-2 finding 2).
    if not 1 <= max_seq_len <= 65535:
        _preflight_fail(f"meta.json max_seq_len out of range [1, 65535] "
                        f"(model init limit): {max_seq_len}")
    k_max = _get_int(meta, ["k_max"], "k_max", True, 0)
    # meta parser allows up to 4096 but model init caps k_max at 16
    # (kOptionPoolMaxK, src/model.cu:1646-1647); enforce the stricter limit.
    if not 1 <= k_max <= 16:
        _preflight_fail(f"meta.json k_max out of range [1, 16] "
                        f"(model init limit): {k_max}")
    sep_id = _get_int(meta, ["sep_token", "sep_id", "sep"], "sep_token", True, -1)
    decide_id = _get_int(meta, ["decide_token", "decide_id", "decide"],
                         "decide_token", True, -1)
    pad_id = _get_int(meta, ["pad_token", "pad_id", "pad"], "pad_token", True, -1)
    cls_id = _get_int(meta, ["cls_token", "cls_id", "cls"], "cls_token", False, -1)
    unk_id = _get_int(meta, ["unk_token", "unk_id", "unk"], "unk_token", False, -1)
    for name, tid in (("pad", pad_id), ("sep", sep_id), ("decide", decide_id)):
        if not 0 <= tid < vocab_size:
            _preflight_fail(f"meta.json {name} token id out of range "
                            f"[0, vocab_size): {tid}")
    for name, tid in (("cls", cls_id), ("unk", unk_id)):
        if not -1 <= tid < vocab_size:
            _preflight_fail(f"meta.json optional {name} token id out of range: {tid}")
    _get_int(meta, ["num_train"], "num_train", False, 0)
    _get_int(meta, ["num_val"], "num_val", False, 0)

    try:
        with open(vocab_path, "rb") as f:
            vocab_bytes = f.read()
        vocab = json.loads(vocab_bytes.decode("utf-8"),
                           object_pairs_hook=_json_no_dupes,
                           parse_constant=_reject_json_constant)
    except SystemExit:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        _preflight_fail(f"vocab.json unreadable or malformed JSON: {e}")
    if not isinstance(vocab, dict):
        _preflight_fail("vocab.json root must be an object")
    ids = []
    for tok, tid in vocab.items():
        tid = _strict_int(tid, f"vocab.json {tok!r}")
        if tid < 0:
            _preflight_fail(f"vocab.json negative token ID for {tok!r}")
        ids.append(tid)
    if not vocab:
        _preflight_fail("vocab.json is empty")
    if len(vocab) > 65536:
        _preflight_fail("vocab.json vocab_size exceeds uint16 token interface")
    if len(set(ids)) != len(ids):
        _preflight_fail("vocab.json duplicate token ID")
    if sorted(ids) != list(range(len(ids))):
        _preflight_fail("vocab.json token IDs are not contiguous from 0")
    if len(vocab) != vocab_size:
        _preflight_fail(f"vocab.json/root vocab_size mismatch "
                        f"({len(vocab)} != {vocab_size})")
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()

    # Full vocab-derived role parity (reviewer-2 finding 4 + lead 14:17:24Z
    # residual): derive the expected contract from vocab.json and require the
    # meta's option_roles to match it field-by-field (expect_same), exactly as
    # src/option_roles.h load_roles does.
    expected = derive_roles(vocab, k_max)
    if "option_roles" not in meta:
        # Pinned legacy path only (src/option_roles.h:576-584). Key absence is
        # distinguished from an explicit JSON null: remote member()
        # (option_roles.h:188-196) returns the null-valued key, so a present
        # value routes to parse_roles, which fails non-objects with
        # "option_roles must be an object" (:534). A present-but-null
        # option_roles must NOT take this legacy path (reviewer-od corner D).
        if (vocab_sha != LEGACY_V162_VOCAB_SHA256
                or expected["role_image_sha256"] != LEGACY_V162_ROLE_IMAGE_SHA256):
            _preflight_fail("missing option_roles and vocab is not the pinned "
                            "V=162 legacy image")
        actual = dict(expected)
        actual["legacy_pinned"] = True
        validate_roles(actual, vocab_size, k_max, sep_id, decide_id)
        expected_fingerprint = actual["role_image_sha256"]
        legacy_pinned = True
    else:
        actual = parse_roles(meta["option_roles"])
        validate_roles(actual, vocab_size, k_max, sep_id, decide_id)
        for field in _ROLE_FIELDS:
            if actual[field] != expected[field]:
                _preflight_fail(f"option_roles.{field} does not match "
                                f"vocab.json-derived contract")
        expected_fingerprint = actual["role_image_sha256"]
        legacy_pinned = False

    return {
        "vocab_size": vocab_size, "max_seq_len": max_seq_len, "k_max": k_max,
        "pad_id": pad_id, "sep_id": sep_id, "decide_id": decide_id,
        "cls_id": cls_id, "unk_id": unk_id, "vocab_sha256": vocab_sha,
        "expected_fingerprint": expected_fingerprint, "legacy_pinned": legacy_pinned,
    }


def expected_num_params(meta_info: dict, args) -> int:
    """Mirror the src/model.cu:1664-1695 parameter layout exactly:
    tok_emb [V,d] + per layer (ln1[d] + q/k/v/out [d,d]x4 + ln2[d] +
    gate/up [d,ff] + down [ff,d]) + ln_final[d] + head [d,k_max] + mu[d] + tau[d].
    Verified: V180/d128/L4/ff512/k8 -> 1,074,048; V162 same arch -> 1,071,744."""
    V = meta_info["vocab_size"]
    d, L, ff = args.d_model, args.n_layers, args.d_ff
    k_max = meta_info["k_max"]
    per_layer = 4 * d * d + 2 * d + 3 * d * ff
    return V * d + L * per_layer + d * (3 + k_max)


def require_local_data(args) -> None:
    """H1 hardening (reviewer-2): fail closed LOCALLY before any Colab session
    is created. Verifies the per-split binaries exist (meta.json/vocab.json are
    parsed and schema-validated by load_and_validate_meta)."""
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


def validate_local_checkpoint(path: str, meta_info: dict, args) -> None:
    """Mirror src/option_roles.h decode_checkpoint + src/model.cu load LOCALLY
    (reviewer-2 findings 1, 3, 4): the raw pinned-V162 exception, the
    architecture-derived num_params check, and the fingerprint check against
    the resolved (explicit or pinned-legacy) role image — all before any
    session exists."""
    if not os.path.isfile(path):
        sys.exit(f"error: --infer requires a local checkpoint at "
                 f"{path} (train with --keep or fetch one first); "
                 f"failing before any session is created")
    size = os.path.getsize(path)
    expected_params = expected_num_params(meta_info, args)
    expected_payload = expected_params * 4
    with open(path, "rb") as f:
        head = f.read(CHECKPOINT_HEADER_LEN)
    has_magic = len(head) >= 8 and head[:8] == CHECKPOINT_MAGIC
    if not has_magic:
        # Raw path — mirror src/option_roles.h decode_checkpoint :767-777.
        allow_pinned_raw = (meta_info["vocab_size"] == 162
                            and meta_info["expected_fingerprint"]
                            == LEGACY_V162_ROLE_IMAGE_SHA256)
        if size == expected_payload and allow_pinned_raw:
            return  # pinned legacy raw load accepted by the remote decoder
        if size == expected_payload:
            _preflight_fail(f"checkpoint {path} lacks role_image_sha256 "
                            f"(raw load is pinned-V162 only)")
        _preflight_fail(f"checkpoint {path} size mismatch or invalid header "
                        f"({size} bytes; expected raw payload {expected_payload} "
                        f"for the current architecture)")
    if len(head) < CHECKPOINT_HEADER_LEN:
        _preflight_fail(f"checkpoint {path} truncated header")
    fp_len = int.from_bytes(head[8:12], "little")
    fingerprint = head[12:76].decode("ascii", errors="replace")
    if fp_len != 64 or len(fingerprint) != 64 or any(
            c not in "0123456789abcdef" for c in fingerprint):
        _preflight_fail(f"checkpoint {path} has a malformed role fingerprint header")
    num_params = int.from_bytes(head[76:84], "little")
    payload_size = int.from_bytes(head[84:92], "little")
    if num_params < 1 or payload_size != num_params * 4:
        _preflight_fail(f"checkpoint {path} parameter/payload mismatch "
                        f"(num_params={num_params}, payload_size={payload_size})")
    if size != CHECKPOINT_HEADER_LEN + payload_size:
        _preflight_fail(f"checkpoint {path} is {size} bytes but the header declares "
                        f"{CHECKPOINT_HEADER_LEN}+{payload_size}; truncated or "
                        f"trailing bytes")
    if num_params != expected_params:
        _preflight_fail(f"checkpoint {path} num_params {num_params} != current "
                        f"architecture count {expected_params} (meta V"
                        f"{meta_info['vocab_size']}/k_max={meta_info['k_max']} + "
                        f"CLI arch); the remote decoder rejects this at load")
    if fingerprint != meta_info["expected_fingerprint"]:
        _preflight_fail(f"checkpoint role fingerprint {fingerprint[:12]}... != "
                        f"current role image "
                        f"{meta_info['expected_fingerprint'][:12]}...")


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

    meta_info = None
    if not args.build_only:
        require_local_data(args)  # H1: split-binary presence, fail closed pre-session
        meta_info = load_and_validate_meta(os.path.join(REPO_ROOT, "data"))

    checkpoint = None
    if args.infer:
        checkpoint = os.path.join(REPO_ROOT, args.checkpoint)
        # H1: full local decode mirror (raw-V162 path, arch num_params, fingerprint)
        validate_local_checkpoint(checkpoint, meta_info, args)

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
