#!/usr/bin/env python3
"""Fail-closed local adapter for one bounded Modal L4 BF16/FP32 probe.

CPU preparation is separate from execution. Execution requires the exact review,
launch record, flock, idle Modal budget, one persistent GPU Sandbox, local
preflight rehash/replay/admission, and one same-Sandbox training exec. No retry,
fallback, volume write, raw-data report, or quality/timing/readiness claim.
"""
from __future__ import annotations
import argparse
import copy
import datetime as dt
import fcntl
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import threading
import time
import uuid

sys.dont_write_bytecode = True
import bf16_modal_accounting as accounting_rule
ROOT = Path(__file__).resolve().parent.parent
EXPECTED_ROOT = Path("/home/carlid/dev/m5-rig/wt/pod-arch-modal-l4-dd710594")
REPO = Path("/home/carlid/dev/m5-rig")
LOG_ROOT = REPO / "logs"
LOCK_PATH = "/tmp/m5-gpu-lock"
POOL_ROOT = Path("/home/carlid/dev/m5-flash-decision/pool")
DATA_DIR = REPO / "wt-archive/pod-oov-arm1-ev/arm1-package/data_control"
PLAN_PATH = LOG_ROOT / "bf16-nvcc-sass-provider-plan-20261223.json"
RULING_PATH = LOG_ROOT / "lead-bf16-modal-l4-ruling-20261223.json"
ACCOUNTING_RULING_PATH = LOG_ROOT / "lead-bf16-accounting-simplification-20261223.json"
ACCOUNTING_RULING_SHA = accounting_rule.ACCOUNTING_RULING_SHA
ADMISSION_AMENDMENT_PATH = LOG_ROOT / "lead-bf16-admission-240-amendment-20261223.json"
ADMISSION_AMENDMENT_SHA = "466339a80c403928f369873e8d5d290d94001f22babffd99356ff3158e22f92e"
ADMISSION_AMENDMENT_BASE_HEAD = "5fa91bc3af04de528e4625b60e61f5b6c9a5c6cd"
STAGE0_RECORD_PATH = LOG_ROOT / "bf16-stage0-record-20261223.json"
MANIFEST_PATH = LOG_ROOT / "arm1-control-probe-data-manifest-88ce685.json"
MATCHER_PROPOSAL_PATH = LOG_ROOT / "bf16-matcher-proposal-a6e7f17-20261223.json"
MATCHER_REVIEW_PATH = LOG_ROOT / "bf16-matcher-independent-review-a6e7f17-20261223.json"
PROPOSAL_DOC_REL = "docs/research/bf16-exact-mangled-matcher-proposal-ab63c0c4.md"
DRIVER_REL = "tools/bf16_matched_driver.py"
MATCHER_REL = "tools/bf16_exact_mangled_matcher.py"
MATCHER_TEST_REL = "tools/test_bf16_exact_mangled_matcher.py"
REMOTE_REL = "tools/bf16_modal_remote.py"
LOCAL_REL = "tools/bf16_modal_l4_run.py"
LOCAL_TEST_REL = "tools/test_bf16_modal_l4_run.py"
ACCOUNTING_REL = "tools/bf16_modal_accounting.py"
ACCOUNTING_TEST_REL = "tools/test_bf16_modal_accounting.py"
PINNED_REL = "tools/bf16_capped_modal_run.pinned-794a365c.py"
PACKAGE_TOOL_RELS = (DRIVER_REL, MATCHER_REL, ACCOUNTING_REL, REMOTE_REL, PINNED_REL)
INTEGRATION_RELS = (PROPOSAL_DOC_REL, DRIVER_REL, MATCHER_REL, MATCHER_TEST_REL,
                    ACCOUNTING_REL, ACCOUNTING_TEST_REL, REMOTE_REL, LOCAL_REL,
                    LOCAL_TEST_REL, PINNED_REL)
FP32_COMMIT = "88ce68521db2c60346a045fc7cc9e22a4d2d7467"
BF16_COMMIT = "66634434c434ffceb19a155c37d7e84f05f3c338"
STAGE0_COMMIT = BF16_COMMIT
ACCEPTED_MATCHER_HEAD = "a6e7f1788eb5d9c83084d12705954d0fce6e86df"
PROPOSAL_COMMIT = "66ce015fc5b6bc14570caa46644833efa878f14e"
RULING_SHA = "dd710594b23ffdc0e65d22a856a403925f8cd3541562c98955d40aed4b726499"
PLAN_SHA = "7350b7db500c4cd460405a4965dada1bd963c3587f02bcf0596dc67aa7e941d5"
STAGE0_RECORD_SHA = "c675dc5cd8f268d7b5b27f5a79ce8bf8ceeffa164fb4297da8e4de41adb7a0bf"
MANIFEST_SHA = "1a47cc513673d09305b8996566efbc14f13b251caa5c94847c302296d4a82523"
MATCHER_PROPOSAL_SHA = "fd525753c52d9b72902cfcfcb3d56249ea35b4bbc85f1f0241f39157166c25bc"
MATCHER_REVIEW_SHA = "ab8ff7e6cddc9e0fcc9ef6ce4b53a61f072fce5f960a533f8d64afbadde1dd3a"
PROPOSAL_DOC_SHA = "45faf65ef62856473c585a129487be51b06ff89759a8b98f8add33848cd60d26"
DRIVER_SHA = "dda007f191e3b6b0a83f459bdd087a318ec7038bff591e345a9b6d45bf7d8d5b"
MATCHER_SHA = "fcaf39d1f5fa3cd27122dfad65348bacb6e1249dbaffb3f3e697240c48ba12a6"
MATCHER_TEST_SHA = "ad1a8b3cb43c3dda1eb78684068df71a22faae69b0bb661056bcb235af7458ca"
PINNED_RUNNER_SHA = "794a365ce7d3cb18b199fcc28e8a9a60c55cd2b84ed35fa9ea19e02c2443cf51"
CHECKPOINT_IDENTITY = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874"
INIT_SHA = "3bcea5cf23a5ebd23ab4d527be64649c39e90a4366aa2f37d6461dff0f36c329"
NUM_PARAMS = 3017856
VAL_EXAMPLES = 2513
CHECKPOINT_BYTES = 12071516
CAPS = {"per_process_seconds": 90, "local_seconds": 900,
        "function_seconds": 600, "internal_seconds": 540}
USD_CAP = 1.0
PHASE_USD_RESERVE = 0.50
CLEANUP_POLL_TIMEOUT_SECONDS = 30.0
CLEANUP_POLL_INTERVAL_SECONDS = 1.0
EXPECTED_SECTIONS = {"fp32": 42, "bf16": 46}
HELPER_SCOPE = {
    "lead_review_sha256": "ab63c0c49852acfe3a9438393ee1ee3b96af731a3b73ed212d834f876f37378b",
    "original_result_sha256": "6f3893962f0ca3b5b6db999155650f5b75b9f70e5091c38ad8b2667f52ab4155",
}
POLICY = "private 0700/0600; external train only; OD eval-only; no raw rows/IDs/tokens/predictions/checkpoints in reports"
IMAGE_DIGEST = "sha256:14c54fad24b376ab78a70e1ef6595a2b7c8cdbf187e4f9b76de99a926fb62460"
IMAGE_REFERENCE = "docker.io/nvidia/cuda@" + IMAGE_DIGEST
IMAGE_PLATFORM = "linux/amd64"
IMAGE_APT_PACKAGES = ("build-essential", "cmake", "binutils")
MODAL_PYTHON = Path("/home/carlid/.local/share/uv/tools/modal/bin/python")
MODAL_PYTHON_SHA = "ce7402fee6629ce791aeb871cd4d1a1e21ad2e90ca4b3236611484053a7e06ac"
MODAL_SDK_VERSION = "1.7.1"
ADMISSION_FORMULA = accounting_rule.FORMULA
BOUND_MARGIN_RULE = accounting_rule.MARGIN_RULE
ADMISSION_C_MEASUREMENT = "MEASURED_TIMER_RESIDUAL_BOUND_PLUS_30S_FLOOR__NO_KNOWN_WORK"
MODAL_C_FORMULA = "30 + ceil(remote_timer_residual_bound)"
TRANSPORT_ACCOUNTING_CLASS = "LOCAL_WRAPPER_SDK_COPY_API__LOCAL_900_ONLY__NOT_C"
PHASE_ACCOUNTING_BOUNDARY = "OUTER_EXEC_ENVELOPE__TAIL_ONCE_O_MAY_INCLUDE_SDK_WAIT__NO_FIXED_CLAMP"
REVIEW_SCHEMA = "bf16-modal-integrated-runner-review-v1"
EVIDENCE_SCHEMA = "bf16-integrated-modal-evidence-v1"
RESULT_SCHEMA = "bf16-integrated-modal-local-result-v1"
RUNTIME_FINGERPRINT_SCHEMA = "bf16-modal-runtime-fingerprint-v1"
PENDING_TRAIN_VERDICT = "PASS_PENDING_RECONCILIATION"
REMOTE_ROOT = "/root/work"
REMOTE_BOOTSTRAP = "/root/bf16-modal-bootstrap"
REMOTE_PACKAGE = "/root/bf16-modal-package.tar.gz"
REMOTE_EVIDENCE = "/root/bf16-modal-evidence.json"
REMOTE_PREFLIGHT = "/root/bf16-modal-preflight.tar.gz"
REMOTE_FINAL = "/root/bf16-modal-final.tar.gz"
REMOTE_PREFLIGHT_ACCOUNTING = "/root/bf16-modal-preflight-accounting.json"
REMOTE_FINAL_ACCOUNTING = "/root/bf16-modal-final-accounting.json"
REMOTE_ADMISSION = "/root/bf16-modal-stage-b-admission.json"
EXECUTABLE_BUNDLE_PATHS = {"fp32-build/train", "bf16-build/train"}
EXECUTABLE_REMOTE_MODES = {"0700", "0755"}
REMOTE_PATHS = {
    "workdir": REMOTE_ROOT, "bootstrap": REMOTE_BOOTSTRAP,
    "runner": REMOTE_BOOTSTRAP + "/bf16_modal_remote.py",
    "evidence": REMOTE_EVIDENCE, "package": REMOTE_PACKAGE,
    "pretraining": REMOTE_ADMISSION, "preflight_bundle": REMOTE_PREFLIGHT,
    "final_bundle": REMOTE_FINAL,
    "preflight_accounting": REMOTE_PREFLIGHT_ACCOUNTING,
    "final_accounting": REMOTE_FINAL_ACCOUNTING,
}

class Fail(Exception):
    def __init__(self, verdict, code, message):
        super().__init__(message)
        self.verdict = verdict
        self.code = code
        self.message = message

def blocked(code, message):
    raise Fail("BLOCKED", code, message)

def issues(code, message):
    raise Fail("ISSUES", code, message)

def require(condition, code, message, verdict="BLOCKED"):
    if not condition:
        raise Fail(verdict, code, message)

def full_shell_argv(script_args=None):
    """Construct interpreter + resolved script + args from script-only sys.argv."""
    args = sys.argv[1:] if script_args is None else list(script_args)
    return [sys.executable, str(Path(sys.argv[0]).resolve()), *args]

def authenticate_full_shell_argv(recorded):
    """Authenticate the prepare-form full shell argv, not script-only sys.argv."""
    require(recorded == full_shell_argv(), "EXECUTE_ARGV_MISMATCH",
            "execute exactly the recorded interpreter/script/args")

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def combined_sha(value):
    return sha256_bytes(canonical(value))


def _nonfinite_text(value):
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NONFINITE_NAN"
        return "NONFINITE_POSITIVE_INFINITY" if value > 0 else "NONFINITE_NEGATIVE_INFINITY"
    return value


def _sanitize_nonfinite_evidence(value, path="$"):
    """Return JSON-safe evidence and paths whose non-finite numbers were marked."""
    if isinstance(value, float) and not math.isfinite(value):
        return _nonfinite_text(value), [path]
    if isinstance(value, dict):
        sanitized = {}
        paths = []
        for key, item in value.items():
            clean_key = _nonfinite_text(key)
            child, child_paths = _sanitize_nonfinite_evidence(item, f"{path}.{key}")
            sanitized[clean_key] = child
            paths.extend(child_paths)
        return sanitized, paths
    if isinstance(value, (list, tuple)):
        sanitized = []
        paths = []
        for index, item in enumerate(value):
            child, child_paths = _sanitize_nonfinite_evidence(item, f"{path}[{index}]")
            sanitized.append(child)
            paths.extend(child_paths)
        return sanitized, paths
    return value, []


def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError) as exc:
        blocked("JSON_INVALID", f"{path}: {type(exc).__name__}")
    require(isinstance(value, dict), "JSON_ROOT", str(path))
    return value

def mode_string(path):
    return f"{stat.S_IMODE(Path(path).stat().st_mode):04o}"

def private_dir(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        require(path.is_dir() and not path.is_symlink(), "PRIVATE_DIR_INVALID", str(path))
        require(mode_string(path) == "0700", "PRIVATE_DIR_MODE", str(path))
    else:
        path.mkdir(parents=True, mode=0o700)
        os.chmod(path, 0o700)
    return path

def private_file(path, data):
    path = Path(path)
    private_dir(path.parent)
    require(not path.exists() and not path.is_symlink(), "PRIVATE_FILE_EXISTS", str(path))
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(path, 0o600)
    return path

def atomic_json(path, value):
    path = Path(path)
    private_dir(path.parent)
    require(not path.exists() and not path.is_symlink(), "RESULT_EXISTS", str(path))
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        os.chmod(path, 0o600)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path

def copy_private(source, destination):
    source = Path(source)
    require(source.is_file() and not source.is_symlink(), "SOURCE_FILE_MISSING", str(source))
    return private_file(destination, source.read_bytes())

def file_map(root):
    root = Path(root)
    result = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "SYMLINK_IN_PACKAGE", str(path))
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            result[relative] = sha256_file(path)
    return result

def file_metadata(root):
    root = Path(root)
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            result[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size, "sha256": sha256_file(path),
                "mode": mode_string(path),
            }
    return result

def run_process(argv, *, timeout, cwd=None, env=None):
    argv = [str(part) for part in argv]
    require(timeout > 0 and math.isfinite(float(timeout)), "TIMEOUT_INVALID", argv[0])
    started = time.monotonic()
    try:
        process = subprocess.Popen(argv, cwd=str(cwd) if cwd else None, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   start_new_session=True)
    except OSError as exc:
        blocked("SPAWN_OSERROR", f"{argv[0]}: {type(exc).__name__}")
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=float(timeout))
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
    return {"argv": argv, "returncode": process.returncode, "stdout": stdout,
            "stderr": stderr, "timed_out": timed_out,
            "seconds": time.monotonic() - started}

def run_checked(argv, *, timeout, cwd=None):
    result = run_process(argv, timeout=timeout, cwd=cwd)
    require(not result["timed_out"] and result["returncode"] == 0,
            "LOCAL_COMMAND_FAILED", f"{argv[0]} rc={result['returncode']} timeout={result['timed_out']}")
    return result

def git_output(argv, *, timeout=60):
    return run_checked(["git", "-C", str(ROOT), *argv], timeout=timeout)["stdout"].decode().strip()

def null_paths(value, path=""):
    found = []
    if value is None:
        return [path]
    if isinstance(value, dict):
        for key, item in value.items():
            found.extend(null_paths(item, f"{path}.{key}" if path else key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(null_paths(item, f"{path}[{index}]"))
    return found

def export_source(commit, files, destination):
    require(re.fullmatch(r"[0-9a-f]{40}", commit) is not None, "COMMIT_SHA", commit)
    resolved = git_output(["rev-parse", f"{commit}^{{commit}}"])
    require(resolved == commit, "COMMIT_RESOLUTION", commit)
    argv = ["archive", "--format=tar", commit, "--", *sorted(files)]
    archived = run_checked(["git", "-C", str(ROOT), *argv], timeout=60)
    destination = Path(destination)
    private_dir(destination)
    actual = {}
    seen = set()
    with tarfile.open(fileobj=io.BytesIO(archived["stdout"]), mode="r:") as bundle:
        for member in bundle.getmembers():
            name = member.name
            path = Path(name)
            require(not path.is_absolute() and ".." not in path.parts and
                    not member.issym() and not member.islnk(), "ARCHIVE_UNSAFE", name)
            if member.isdir():
                continue
            require(member.isfile() and name in files and name not in seen,
                    "ARCHIVE_MEMBER", name)
            seen.add(name)
            content = bundle.extractfile(member).read()
            require(sha256_bytes(content) == files[name], "ARCHIVE_SHA", name)
            private_file(destination / name, content)
            actual[name] = sha256_bytes(content)
    require(actual == files and seen == set(files), "SOURCE_MAP_MISMATCH", commit)
    require(file_map(destination) == files, "SOURCE_FILE_SET", commit)
    return {"commit": commit, "argv": ["git", "-C", str(ROOT), *argv],
            "tar_sha256": sha256_bytes(archived["stdout"]), "tar_bytes": len(archived["stdout"]),
            "files": actual}

def private_tar_filter(member):
    """Keep evidence archives private without changing remote source files."""
    if member.isfile():
        member.mode = 0o600
    elif member.isdir():
        member.mode = 0o700
    return member


def safe_extract(bundle_path, destination):
    bundle_path = Path(bundle_path)
    destination = Path(destination)
    require(bundle_path.is_file() and not bundle_path.is_symlink(),
            "BUNDLE_MISSING", str(bundle_path))
    require(not destination.exists() and not destination.is_symlink(),
            "VERIFY_DIR_EXISTS", str(destination))
    private_dir(destination)
    seen = set()
    with tarfile.open(bundle_path, "r:gz") as bundle:
        members = bundle.getmembers()
        for member in members:
            name = member.name
            path = Path(name)
            require(name and not path.is_absolute() and ".." not in path.parts and
                    name not in seen and not member.issym() and not member.islnk() and
                    (member.isfile() or member.isdir()),
                    "BUNDLE_UNSAFE_MEMBER", name)
            if member.isfile():
                require(member.mode == 0o600, "BUNDLE_MEMBER_MODE", name)
            else:
                require(member.mode == 0o700, "BUNDLE_MEMBER_MODE", name)
            seen.add(name)
        bundle.extractall(destination, members=members, filter="data")
    for path in [destination, *destination.rglob("*")]:
        require(not path.is_symlink(), "BUNDLE_SYMLINK", str(path))
        os.chmod(path, 0o700 if path.is_dir() else 0o600)
    return destination

def one_marker(process_result, name):
    text = (process_result["stdout"] + process_result["stderr"]).decode("utf-8", "replace")
    prefix = name + "="
    values = [line.strip()[len(prefix):].strip() for line in text.splitlines()
              if line.strip().startswith(prefix)]
    require(len(values) == 1 and values[0], "REMOTE_MARKER", name)
    return values[0]

def verify_bundle_files(bundle_path, destination, result_name, result_sha, bundle_sha):
    require(sha256_file(bundle_path) == bundle_sha, "BUNDLE_SHA_MISMATCH", str(bundle_path))
    root = safe_extract(bundle_path, destination)
    result_path = root / result_name
    require(result_path.is_file() and not result_path.is_symlink() and
            mode_string(result_path) == "0600" and sha256_file(result_path) == result_sha,
            "RESULT_SHA_MISMATCH", result_name)
    record = load_json(result_path)
    manifest = record.get("bundle_files")
    require(isinstance(manifest, dict), "BUNDLE_MANIFEST", result_name)
    actual = file_map(root)
    require(set(actual) == set(manifest) | {result_name},
            "BUNDLE_FILE_SET", f"actual={len(actual)} manifest={len(manifest)}")
    expected_contents = {
        "private_evidence_bundle": True, "aggregate_json_raw_content_included": False,
        "raw_tool_logs_included": bool(record.get("raw_files", [])),
        "output_checkpoint_bytes_included": any(name.startswith("output/") for name in actual),
        "dataset_rows_included": False, "training_stdout_included": False,
    }
    require(record.get("bundle_contents") == expected_contents,
            "BUNDLE_CONTENT_SCOPE", "private evidence/content declaration mismatch")
    with tarfile.open(bundle_path, "r:gz") as archive:
        result_member = archive.getmember(result_name)
        require(result_member.isfile() and result_member.mode == 0o600,
                "RESULT_MODE_MISMATCH", result_name)
        for relative, pin in manifest.items():
            path = root / relative
            require(isinstance(pin, dict) and pin.get("mode") == "0600",
                    "BUNDLE_MODE_MISMATCH", relative)
            executable = relative in EXECUTABLE_BUNDLE_PATHS
            remote_mode = pin.get("remote_mode")
            require(isinstance(remote_mode, str) and
                    re.fullmatch(r"[0-7]{4}", remote_mode) is not None and
                    pin.get("executable") is executable,
                    "BUNDLE_MODE_MISMATCH", relative)
            if executable:
                require(remote_mode in EXECUTABLE_REMOTE_MODES,
                        "BUNDLE_MODE_MISMATCH", relative)
            else:
                require(remote_mode == "0600", "BUNDLE_MODE_MISMATCH", relative)
            require(path.is_file() and not path.is_symlink() and
                    mode_string(path) == "0600" and path.stat().st_size == pin.get("bytes") and
                    actual[relative] == pin.get("sha256"),
                    "BUNDLE_FILE_MISMATCH", relative)
            member = archive.getmember(relative)
            require(member.isfile() and member.mode == 0o600,
                    "BUNDLE_MODE_MISMATCH", relative)
    return record, root

def raw_row(record, precision, name):
    relative = f"{precision}/{name}.log"
    rows = [row for row in record.get("raw_files", []) if row.get("path") == relative]
    require(len(rows) == 1, "RAW_FILE_RECORD", relative)
    return rows[0]

def replay_sass(record, root, evidence, authority, matcher):
    reports = {}
    for precision in ("fp32", "bf16"):
        def read_raw(name):
            row = raw_row(record, precision, name)
            path = root / "raw" / row["path"]
            require(path.is_file() and sha256_file(path) == row["sha256"],
                    "RAW_FILE_SHA", row["path"])
            return path.read_bytes()
        sass_bytes = read_raw("train.sass")
        symbols_bytes = read_raw("cuobjdump-symbols")
        nm_bytes = read_raw("nm-defined")
        nm_demangled_bytes = read_raw("nm-demangled")
        demangled_bytes = read_raw("cxxfilt")
        try:
            sass_text = sass_bytes.decode("utf-8")
            symbols_text = symbols_bytes.decode("utf-8")
            nm_text = nm_bytes.decode("utf-8")
            nm_demangled_text = nm_demangled_bytes.decode("utf-8")
            demangled = demangled_bytes.decode("utf-8").splitlines()
        except UnicodeDecodeError:
            blocked("SASS_DECODE", precision)
        parsed = matcher.parse_sass(sass_text)
        context = dict(evidence["helper_scope"])
        context["raw_sass_sha256"] = sha256_bytes(sass_bytes)
        dispositions = (matcher.make_runtime_helper_disposition("__cuda_sm70_warpsync", **context)
                        if precision == "bf16" else {})
        report = matcher.match_census(
            precision, parsed, symbols_text, demangled,
            authority["plan"]["function_inventory"], artifact_context=context,
            helper_dispositions=dispositions, nm_defined_text=nm_text,
            nm_demangled_text=nm_demangled_text)
        require(canonical(report) == canonical(record.get("sass", {}).get(precision)),
                "SASS_REPLAY_MISMATCH", precision)
        require(report["pass"] and report["section_count"] == EXPECTED_SECTIONS[precision] and
                report["original_kernel_count"] == 42 and
                report["allowed_instantiation_count"] == (3 if precision == "bf16" else 0),
                "SASS_REPLAY_GATE", precision)
        if precision == "bf16":
            require(report["runtime_helper_dispositions_applied"] == ["__cuda_sm70_warpsync"],
                    "SASS_HELPER_REPLAY", "scoped helper")
        reports[precision] = report
    return reports

def admission_number(value, code, label):
    require(isinstance(value, (int, float)) and not isinstance(value, bool) and
            math.isfinite(float(value)) and float(value) >= 0,
            code, label)
    return float(value)

def accounting_call(function, *args):
    try:
        return function(*args)
    except accounting_rule.AccountingError as exc:
        blocked(exc.code, exc.message)


def post_sidecar_actual(evidence_row, phase, sidecar, write_seconds):
    require(isinstance(evidence_row, dict), "EXTERNAL_EXEC_UNMEASURED", phase)
    # Sandbox.exec is measured outside the remote process.  Subtracting the
    # validated remote phase wall and sidecar write captures every final marker,
    # flush, and exit path without a self-measurement gap or fixed tail estimate.
    return accounting_call(accounting_rule.external_post_sidecar,
                           evidence_row.get("exec_seconds"), sidecar, phase, write_seconds)


def load_verified_sidecar(evidence_row, phase, result_sha, bundle_sha):
    require(isinstance(evidence_row, dict), "ACCOUNTING_SIDECAR_MISSING", phase)
    path = Path(evidence_row.get("path", ""))
    require(path.is_file() and not path.is_symlink() and mode_string(path) == "0600" and
            sha256_file(path) == evidence_row.get("file_sha256"),
            "ACCOUNTING_SIDECAR_FILE_SHA", str(path))
    sidecar = load_json(path)
    payload_sha = combined_sha(sidecar)
    require(payload_sha == evidence_row.get("payload_sha256") and
            sidecar.get("result_sha256") == result_sha and
            sidecar.get("bundle_sha256") == bundle_sha,
            "ACCOUNTING_SIDECAR_BINDING", "payload/result/bundle hash mismatch")
    write = admission_number(evidence_row.get("write_seconds"),
                             "ACCOUNTING_WRITE_UNMEASURED", "sidecar write")
    require(combined_sha({"payload_sha256": payload_sha, "write_seconds": write}) ==
            evidence_row.get("write_binding"),
            "ACCOUNTING_WRITE_BINDING", "sidecar write marker mismatch")
    accounting_call(accounting_rule.validate_sidecar, sidecar, phase)
    return sidecar, write

def verify_final_admission_binding(record, preflight):
    require(record.get("accounting_bound_sha256") == preflight["accounting_bound_sha256"] and
            record.get("admission_sha256") == preflight["admission_upload_sha256"] and
            canonical(record.get("local_admission")) ==
            canonical(preflight["admission_upload_record"]),
            "FINAL_PREFLIGHT_BINDING", "final result is not bound to verified preflight/admission/bound")


def inclusive_class_seconds(components, kind):
    return accounting_rule.deterministic_sum(
        float(row["inclusive_seconds"]) for row in components if row["class"] == kind)


def provider_call_seconds_total(provider_calls):
    return accounting_rule.deterministic_sum(
        float(row.get("seconds", 0.0)) for row in provider_calls)


def append_deterministic_seconds(owner, total_attribute, values_attribute, value):
    values = getattr(owner, values_attribute)
    values.append(value)
    total = accounting_rule.deterministic_sum(values)
    setattr(owner, total_attribute, total)
    return total


def remote_bound_mismatch_from_bundle(bundle_path, result_sha):
    """Read only aggregate mismatch diagnostics from a remote result bundle."""
    with tarfile.open(bundle_path, "r:gz") as bundle:
        members = [member for member in bundle.getmembers() if member.name == "result.json"]
        require(len(members) == 1 and members[0].isfile() and
                not members[0].issym() and not members[0].islnk() and
                0 < members[0].size <= 4 * 1024 * 1024,
                "REMOTE_DIAGNOSTICS_BUNDLE", "exactly one bounded regular result.json required")
        raw = bundle.extractfile(members[0]).read()
    require(sha256_bytes(raw) == result_sha,
            "REMOTE_DIAGNOSTICS_RESULT_SHA", "remote result hash mismatch")
    try:
        record = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise Fail("BLOCKED", "REMOTE_DIAGNOSTICS_JSON", type(exc).__name__)
    require(isinstance(record, dict), "REMOTE_DIAGNOSTICS_JSON", "remote result root")
    if "admission_bound_mismatch" not in record:
        return None
    return accounting_call(accounting_rule.validate_bound_mismatch_diagnostics,
                           record["admission_bound_mismatch"])


def pool_entries():
    entries = []
    ignored = 0
    for name in ("queue", "claimed"):
        root = POOL_ROOT / name
        require(root.is_dir() and not root.is_symlink(),
                "POOL_DIR_MISSING", str(root))
        for path in sorted(root.iterdir()):
            if path.is_symlink() or not path.is_dir():
                entries.append(str(path))
                continue
            descendants = sorted(path.rglob("*"))
            if descendants:
                entries.extend(str(child) for child in descendants)
            else:
                ignored += 1
    require(not entries, "POOL_NOT_IDLE", json.dumps(entries))
    return {"queue": 0, "claimed": 0, "ignored": ignored}

def check_rig_status(log_dir):
    result = run_process([str(REPO / "rig-status")], timeout=60)
    private_file(log_dir / "00-rig-status.log", result["stdout"] + result["stderr"])
    text = (result["stdout"] + result["stderr"]).decode("utf-8", "replace")
    require(not result["timed_out"] and result["returncode"] == 0 and
            "permission_issues=0" in text and "queue=0" in text and
            "claimed=0" in text and "Live=0 containers" in text and "active=0" in text,
            "RIG_STATUS_GATE", "rig-status is not idle/clean")
    return {"permission_issues": 0, "queue": 0, "claimed": 0,
            "modal_live_containers": 0, "modal_active": 0}

def load_remote_module():
    tools = str(ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    remote = importlib.import_module("bf16_modal_remote")
    matcher = importlib.import_module("bf16_exact_mangled_matcher")
    require(Path(remote.__file__).resolve() == (ROOT / REMOTE_REL).resolve() and
            sha256_file(ROOT / REMOTE_REL) == sha256_file(Path(remote.__file__).resolve()),
            "REMOTE_IMPORT_SHA", "remote import identity")
    require(Path(matcher.__file__).resolve() == (ROOT / MATCHER_REL).resolve() and
            sha256_file(ROOT / MATCHER_REL) == sha256_file(Path(matcher.__file__).resolve()),
            "MATCHER_IMPORT_SHA", "matcher import identity")
    return remote, matcher


def validate_worktree():
    require(ROOT == EXPECTED_ROOT, "WORKTREE_PATH", str(ROOT))
    head = git_output(["rev-parse", "HEAD"])
    require(re.fullmatch(r"[0-9a-f]{40}", head) is not None, "HEAD_SHA", head)
    status = git_output(["status", "--porcelain", "--untracked-files=all"])
    require(not status, "WORKTREE_DIRTY", "integration worktree must be clean")
    ancestor = run_process(["git", "-C", str(ROOT), "merge-base", "--is-ancestor",
                            STAGE0_COMMIT, head], timeout=30)
    require(ancestor["returncode"] == 0 and not ancestor["timed_out"],
            "STAGE0_ANCESTOR", "stage0 preservation commit is not an ancestor")
    diff = git_output(["diff", "--name-status", f"{STAGE0_COMMIT}..{head}"])
    rows = [line.split("\t") for line in diff.splitlines() if line]
    actual = {row[1]: row[0] for row in rows if len(row) == 2}
    expected = {rel: "A" for rel in INTEGRATION_RELS if rel != DRIVER_REL}
    require(actual == expected, "INTEGRATION_DELTA_SCOPE", json.dumps(actual, sort_keys=True))
    pins = {
        MATCHER_REL: MATCHER_SHA, MATCHER_TEST_REL: MATCHER_TEST_SHA,
        PINNED_REL: PINNED_RUNNER_SHA, DRIVER_REL: DRIVER_SHA,
        PROPOSAL_DOC_REL: PROPOSAL_DOC_SHA,
    }
    for relative, expected_sha in pins.items():
        require(sha256_file(ROOT / relative) == expected_sha, "INTEGRATION_FILE_SHA", relative)
    return {"head": head, "local_runner_sha256": sha256_file(ROOT / LOCAL_REL),
            "remote_runner_sha256": sha256_file(ROOT / REMOTE_REL),
            "local_test_sha256": sha256_file(ROOT / LOCAL_TEST_REL),
            "accounting_module_sha256": sha256_file(ROOT / ACCOUNTING_REL),
            "accounting_test_sha256": sha256_file(ROOT / ACCOUNTING_TEST_REL)}


def validate_authority():
    for path, expected in ((PLAN_PATH, PLAN_SHA), (RULING_PATH, RULING_SHA),
                           (ACCOUNTING_RULING_PATH, ACCOUNTING_RULING_SHA),
                           (ADMISSION_AMENDMENT_PATH, ADMISSION_AMENDMENT_SHA),
                           (STAGE0_RECORD_PATH, STAGE0_RECORD_SHA),
                           (MANIFEST_PATH, MANIFEST_SHA),
                           (MATCHER_PROPOSAL_PATH, MATCHER_PROPOSAL_SHA),
                           (MATCHER_REVIEW_PATH, MATCHER_REVIEW_SHA)):
        require(path.is_file() and not path.is_symlink() and sha256_file(path) == expected,
                "AUTHORITY_SHA", str(path))
    plan = load_json(PLAN_PATH)
    ruling = load_json(RULING_PATH)
    accounting_ruling = load_json(ACCOUNTING_RULING_PATH)
    admission_amendment = load_json(ADMISSION_AMENDMENT_PATH)
    manifest = load_json(MANIFEST_PATH)
    simplified = accounting_ruling.get("simplified_outer_accounting", {})
    unchanged = accounting_ruling.get("unchanged_hard_gates", {})
    require(accounting_ruling.get("schema") == "lead-bf16-modal-accounting-simplification-v1" and
            accounting_ruling.get("status") ==
            "CPU_CONSOLIDATED_REVISION_GO__PROVIDER_EXEC_REMAINS_BLOCKED_PENDING_EXACT_INDEPENDENT_PASS_AND_LEAD_VERIFY" and
            accounting_ruling.get("authority", {}).get("governing_ruling_sha256") == RULING_SHA and
            re.fullmatch(r"[0-9a-f]{64}", accounting_ruling.get("authority", {}).get(
                "superseded_accounting_amendment_sha256", "")) is not None and
            accounting_ruling.get("decision", {}).get("remote_supervisor") ==
            "NOT_AUTHORIZED; do not add a supervisor, watchdog, or new provenance machinery." and
            "Charge post exactly once to O" in simplified.get("classification", "") and
            "SDK-wait" in simplified.get("classification", "") and
            "Remove the candidate POST_SIDECAR_CAP" in simplified.get("fixed_clamp", "") and
            "conservative_bound(preflight_post)" in simplified.get("train_bound", "") and
            unchanged.get("admission", "").startswith(
                "B_all + D_all + O_all + C <= 180 seconds") and
            unchanged.get("caps", {}).get("combined_internal_seconds") == 540 and
            unchanged.get("caps", {}).get("combined_local_seconds") == 900 and
            unchanged.get("caps", {}).get("combined_remote_function_seconds") == 600 and
            unchanged.get("caps", {}).get("per_process_seconds") == 90 and
            unchanged.get("caps", {}).get("usd_total") == 1.0 and
            "Lead must verify" in accounting_ruling.get("provider_gate", ""),
            "ACCOUNTING_RULING_SCOPE", "active accounting simplification ruling differs")
    # Original 180 authority stays byte-pinned; this supplement changes only
    # the prospective ceiling and never rewrites historical evidence.
    require(admission_amendment.get("schema") == "lead-bf16-admission-amendment-v1" and
            admission_amendment.get("status") ==
            "ORIGINAL_180_MISS_PRESERVED__PROSPECTIVE_240_CPU_AMENDMENT_AUTHORIZED__PROVIDER_HELD" and
            admission_amendment.get("authority", {}).get("integration_head") ==
            ADMISSION_AMENDMENT_BASE_HEAD and
            admission_amendment.get("prospective_amendment", {}).get("new_admission_formula") ==
            "B_all + D_all + O_all + C <= 240 seconds" == ADMISSION_FORMULA == accounting_rule.FORMULA and
            admission_amendment.get("prospective_amendment", {}).get("integer_C_minimum") == 30 and
            admission_amendment.get("cpu_only_authorization", {}).get("provider_gate", "").startswith(
                "NO provider execute") and
            "retroactive PASS" in admission_amendment.get("not_authorized", []) and
            admission_amendment.get("preservation", "").startswith("The 180s FAIL"),
            "ADMISSION_AMENDMENT_SCOPE", "prospective 240 amendment differs")
    require(ADMISSION_C_MEASUREMENT == "MEASURED_TIMER_RESIDUAL_BOUND_PLUS_30S_FLOOR__NO_KNOWN_WORK" and
            MODAL_C_FORMULA == "30 + ceil(remote_timer_residual_bound)",
            "ACCOUNTING_C_SCOPE", "latest lead residual-only C clarification required")
    require(plan["pins"]["fp32_source_commit"] == FP32_COMMIT and
            plan["pins"]["bf16_source_commit"] == BF16_COMMIT and
            plan["pins"]["proposal_commit"] == PROPOSAL_COMMIT and
            plan["pins"]["shared_driver"]["sha256"] == DRIVER_SHA and
            plan["pins"]["data_manifest_sha256"] == MANIFEST_SHA and
            plan["pins"]["init_checkpoint_sha256"] == INIT_SHA and
            plan["pins"]["checkpoint_identity_sha256"] == CHECKPOINT_IDENTITY,
            "PLAN_PINS", "stage0 source/driver/data pins differ")
    require(plan["pins"]["source_file_maps"].keys() == {"fp32", "bf16"} and
            all(len(plan["pins"]["source_file_maps"][p]) == 12 for p in ("fp32", "bf16")),
            "PLAN_SOURCE_MAPS", "exact 12-file maps required")
    require(plan["function_inventory"]["original_kernel_count"] == 42 and
            plan["function_inventory"]["allowed_bf16_instantiation_count"] == 3 and
            plan["stage_a"]["cuda_architectures"] == 89,
            "PLAN_INVENTORY", "42/3/sm89 inventory required")
    require(plan["go_template"]["caps"] == CAPS and plan["stage_b"]["caps"] == CAPS,
            "PLAN_CAPS", "frozen caps differ")
    require(ruling.get("status") ==
            "CONDITIONAL_GO_ONE_MODAL_L4_MATCHED_TRAINING_PROBE__ACTUAL_TRAINING_PATH_GATES_REQUIRED" and
            ruling.get("record_type") == "lead-execution-ruling",
            "RULING_SCOPE", "active Modal ruling differs")
    probe = ruling["authorized_probe"]
    require(probe["provider"] == "modal" and probe["gpu"] == "NVIDIA L4" and
            probe["compute_capability"] == "8.9" and probe["jobs"] == 1 and
            probe["steps_per_process"] == 200 and probe["usd_hard_cap"] == USD_CAP and
            probe["caps_seconds"] == {"internal": 540, "local": 900,
                                       "per_process": 90, "remote_function": 600} and
            probe["data_manifest_sha256"] == MANIFEST_SHA and
            probe["init_checkpoint_sha256"] == INIT_SHA and
            probe["checkpoint_identity_sha256"] == CHECKPOINT_IDENTITY,
            "RULING_PROBE", "single Modal L4 probe pins differ")
    require("Four fresh sequential processes: FP32/BF16/FP32/BF16" in probe["processes"] and
            "same container and GPU UUID" in probe["processes"],
            "RULING_PROCESS_ORDER", "sequential same-container process order required")
    gates = ruling.get("core_gates_before_any_gpu_call")
    require(isinstance(gates, list) and
            any("B + 11*H + O + C <= 180" in row and "Modal" in row for row in gates) and
            any("zero active Modal containers" in row and "$1.00" in row for row in gates),
            "RULING_GATES", "Modal admission/idle/budget gates required")
    forbidden = ruling.get("not_authorized", [])
    for item in ("Colab or T4 fallback", "FP8", "OD training", "automatic retry or a second probe"):
        require(item in forbidden, "RULING_EXCLUSION", item)
    require(manifest.get("schema") == "arm1-probe-data-manifest-v1" and
            manifest.get("code_commit") == FP32_COMMIT and
            manifest.get("side") == "control" and manifest.get("raw_data_policy") == POLICY and
            manifest.get("expected_num_params") == NUM_PARAMS and
            manifest.get("checkpoint_identity_sha256") == CHECKPOINT_IDENTITY and
            manifest.get("init_checkpoint_sha256") == INIT_SHA and
            manifest.get("split_rows") == {"test": 3007, "train": 19580, "val": VAL_EXAMPLES},
            "DATA_MANIFEST_PINS", "manifest fixed pins/policy differ")
    files = manifest.get("files")
    require(isinstance(files, dict) and len(files) == 18 and "init_checkpoint.bin" in files,
            "DATA_FILE_COUNT", "exactly 18 files required")
    require(DATA_DIR.is_dir() and not DATA_DIR.is_symlink() and mode_string(DATA_DIR) == "0700",
            "DATA_DIR_MODE", str(DATA_DIR))
    require({path.name for path in DATA_DIR.iterdir()} == set(files),
            "DATA_FILE_SET", "data directory file set differs")
    for name, pin in files.items():
        path = DATA_DIR / name
        require(path.is_file() and not path.is_symlink() and mode_string(path) == "0600" and
                path.stat().st_size == pin.get("bytes") and sha256_file(path) == pin.get("sha256"),
                "DATA_FILE_MISMATCH", name)
    require(files["init_checkpoint.bin"].get("sha256") == INIT_SHA and
            files["init_checkpoint.bin"].get("bytes") == CHECKPOINT_BYTES,
            "INIT_PIN", "init checkpoint pin differs")
    return {"plan": plan, "ruling": ruling, "accounting_ruling": accounting_ruling,
            "manifest": manifest, "source_file_maps": plan["pins"]["source_file_maps"]}


def validate_review(path, expected_sha, worktree):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and mode_string(path) == "0600" and
            sha256_file(path) == expected_sha, "REVIEW_SHA", str(path))
    review = load_json(path)
    expected_files = {
        LOCAL_REL: worktree["local_runner_sha256"], REMOTE_REL: worktree["remote_runner_sha256"],
        LOCAL_TEST_REL: worktree["local_test_sha256"],
        ACCOUNTING_REL: worktree["accounting_module_sha256"],
        ACCOUNTING_TEST_REL: worktree["accounting_test_sha256"],
        MATCHER_REL: MATCHER_SHA,
        MATCHER_TEST_REL: MATCHER_TEST_SHA, DRIVER_REL: DRIVER_SHA,
        PINNED_REL: PINNED_RUNNER_SHA, PROPOSAL_DOC_REL: PROPOSAL_DOC_SHA,
    }
    require(review.get("schema") == REVIEW_SCHEMA and review.get("verdict") == "PASS" and
            review.get("independent") is True and
            review.get("integration_head") == worktree["head"] and
            review.get("worktree") == str(ROOT) and
            review.get("ruling_sha256") == RULING_SHA and
            review.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
            review.get("files") == expected_files,
            "REVIEW_SCOPE", "independent PASS must bind exact Modal HEAD/runner SHAs")
    require(review.get("admission_amendment_sha256") == ADMISSION_AMENDMENT_SHA,
            "REVIEW_AMENDMENT_SCOPE", "independent PASS must bind the prospective 240 amendment")
    require(review.get("provider_calls") == 0 and review.get("training_processes") == 0,
            "REVIEW_EXECUTION_SCOPE", "review must be CPU/read-only")
    return review


def modal_c_reserve(remote_timer_residual_bound):
    """Authorized floor plus measured/bounded timer residual; never known work."""
    return accounting_call(accounting_rule.c_reserve, remote_timer_residual_bound)


def local_cap_exceeded(seconds):
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return True
    try:
        value = float(seconds)
    except (OverflowError, TypeError, ValueError):
        return True
    return (not math.isfinite(value) or value < 0 or
            value > CAPS["local_seconds"])


def build_package(run_dir, worktree, authority, review_sha):
    run_dir = Path(run_dir)
    private_dir(run_dir)
    package = run_dir / "package"
    require(not package.exists() and not package.is_symlink(), "PACKAGE_EXISTS", str(package))
    private_dir(package)
    exports = {}
    for precision, commit in (("fp32", FP32_COMMIT), ("bf16", BF16_COMMIT)):
        exports[precision] = export_source(commit, authority["source_file_maps"][precision],
                                           package / f"{precision}-src")
    tools_dir = package / "tools"
    private_dir(tools_dir)
    for relative in PACKAGE_TOOL_RELS:
        copy_private(ROOT / relative, package / relative)
    go_dir = package / "go"
    private_dir(go_dir)
    copy_private(PLAN_PATH, go_dir / "plan.json")
    copy_private(MANIFEST_PATH, go_dir / "data-manifest.json")
    data_dir = package / "data"
    private_dir(data_dir)
    for name in sorted(authority["manifest"]["files"]):
        copy_private(DATA_DIR / name, data_dir / name)
    os.chmod(data_dir, 0o700)
    package_files = file_map(package)
    metadata = file_metadata(package)
    evidence = {
        "schema": EVIDENCE_SCHEMA, "integration_head": worktree["head"],
        "accepted_matcher_head": ACCEPTED_MATCHER_HEAD, "ruling_sha256": RULING_SHA,
        "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
        "accounting_module_sha256": worktree["accounting_module_sha256"],
        "accounting_test_sha256": worktree["accounting_test_sha256"],
        "admission_formula": ADMISSION_FORMULA, "bound_margin_rule": BOUND_MARGIN_RULE,
        "C_measurement": ADMISSION_C_MEASUREMENT, "C_formula": MODAL_C_FORMULA,
        "transport_accounting_class": TRANSPORT_ACCOUNTING_CLASS,
        "phase_accounting_boundary": PHASE_ACCOUNTING_BOUNDARY,
        "review_sha256": review_sha, "provider": "modal", "gpu": "L4",
        "compute_capability": "8.9", "image_digest": IMAGE_DIGEST,
        "image_reference": IMAGE_REFERENCE, "image_platform": IMAGE_PLATFORM,
        "image_apt_packages": list(IMAGE_APT_PACKAGES), "usd_cap": USD_CAP,
        "local_runner_sha256": worktree["local_runner_sha256"],
        "remote_runner_sha256": worktree["remote_runner_sha256"],
        "local_test_sha256": worktree["local_test_sha256"],
        "matcher_sha256": MATCHER_SHA, "matcher_tests_sha256": MATCHER_TEST_SHA,
        "driver_sha256": DRIVER_SHA, "pinned_runner_sha256": PINNED_RUNNER_SHA,
        "proposal_doc_sha256": PROPOSAL_DOC_SHA, "plan_sha256": PLAN_SHA,
        "stage0_record_sha256": STAGE0_RECORD_SHA,
        "matcher_proposal_sha256": MATCHER_PROPOSAL_SHA,
        "matcher_review_sha256": MATCHER_REVIEW_SHA,
        "base_commit": FP32_COMMIT, "proposal_commit": PROPOSAL_COMMIT,
        "source_commits": {"fp32": FP32_COMMIT, "bf16": BF16_COMMIT},
        "source_file_maps": copy.deepcopy(authority["source_file_maps"]),
        "go_template": copy.deepcopy(authority["plan"]["go_template"]),
        "data_manifest": copy.deepcopy(authority["manifest"]),
        "data_manifest_sha256": MANIFEST_SHA,
        "checkpoint_identity_sha256": CHECKPOINT_IDENTITY, "init_checkpoint_sha256": INIT_SHA,
        "expected_num_params": NUM_PARAMS, "expected_steps": 200,
        "expected_val_examples": VAL_EXAMPLES, "expected_checkpoint_bytes": CHECKPOINT_BYTES,
        "caps": dict(CAPS), "remote_root": REMOTE_ROOT, "nvidia_smi_bin": "/usr/bin/nvidia-smi",
        "helper_scope": dict(HELPER_SCOPE), "expected_sections": dict(EXPECTED_SECTIONS),
        "remote_paths": copy.deepcopy(REMOTE_PATHS), "package_files": package_files,
        "package_file_metadata": metadata, "package_exports": exports,
        "automatic_retry": False, "provider_fallback": False,
        "od_training": False, "pmc_used": False, "fp8_used": False,
        "aggregate_only": True, "raw_content_included": False,
    }
    require(set(null_paths(evidence["go_template"])) == {
        "job_authorized", "training_authorized", "nvidia_smi_bin",
        "model_pins.fp32.train_bin_sha256", "model_pins.bf16.train_bin_sha256",
    }, "GO_TEMPLATE_NULLS", "unexpected GO template null fields")
    remote, _ = load_remote_module()
    evidence["expected_training_argv"] = remote.training_commands(evidence)
    evidence["expected_training_argv_sha256"] = combined_sha(evidence["expected_training_argv"])
    evidence_path = go_dir / "evidence.json"
    atomic_json(evidence_path, evidence)
    evidence_sha = sha256_file(evidence_path)
    tarball = run_dir / "package.tar.gz"
    require(not tarball.exists() and not tarball.is_symlink(), "TARBALL_EXISTS", str(tarball))
    with tarfile.open(tarball, "w:gz") as bundle:
        for path in sorted(package.rglob("*")):
            bundle.add(path, arcname=path.relative_to(package).as_posix(), recursive=False)
    os.chmod(tarball, 0o600)
    return {"run_dir": run_dir, "package": package, "tarball": tarball,
            "tarball_sha256": sha256_file(tarball), "tarball_bytes": tarball.stat().st_size,
            "evidence_path": evidence_path, "evidence_sha256": evidence_sha,
            "evidence": evidence, "package_files_sha256": combined_sha(package_files)}


def verify_runtime_identity(record, evidence, sandbox_id, image_id):
    runtime = record.get("runtime_identity")
    require(isinstance(runtime, dict) and
            runtime.get("schema") == RUNTIME_FINGERPRINT_SCHEMA and
            runtime.get("provider") == "modal" and
            runtime.get("ruling_sha256") == RULING_SHA == evidence.get("ruling_sha256") and
            runtime.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
            runtime.get("accounting_module_sha256") == evidence.get("accounting_module_sha256") and
            runtime.get("admission_formula") == ADMISSION_FORMULA and
            runtime.get("C_measurement") == ADMISSION_C_MEASUREMENT and
            runtime.get("sandbox_id") == sandbox_id and
            runtime.get("image", {}).get("modal_image_id") == image_id and
            runtime.get("image", {}).get("digest") == IMAGE_DIGEST == evidence.get("image_digest") and
            runtime.get("image", {}).get("reference") == IMAGE_REFERENCE == evidence.get("image_reference") and
            runtime.get("image", {}).get("platform") == IMAGE_PLATFORM and
            runtime.get("image", {}).get("apt_packages") == list(IMAGE_APT_PACKAGES) and
            isinstance(runtime.get("identity_limitation"), str) and runtime["identity_limitation"],
            "RUNTIME_FINGERPRINT_SCOPE", "Modal image/Sandbox identity required")
    identity_base = {key: value for key, value in runtime.items() if key != "fingerprint_sha256"}
    require(combined_sha(identity_base) == runtime.get("fingerprint_sha256"),
            "RUNTIME_FINGERPRINT_SHA", "canonical runtime fingerprint hash")
    require(record.get("provider") == "modal" and record.get("sandbox_id") == sandbox_id and
            record.get("image_id") == image_id and record.get("image_digest") == IMAGE_DIGEST and
            record.get("image_reference") == IMAGE_REFERENCE,
            "RECORD_MODAL_IDENTITY", "top-level Modal identity mismatch")
    hardware = runtime.get("hardware")
    require(isinstance(hardware, dict) and "L4" in hardware.get("name", "") and
            hardware.get("compute_cap") == "8.9" and hardware.get("driver_version") and
            re.fullmatch(r"[A-Za-z0-9:-]{1,128}", hardware.get("uuid", "")) is not None and
            hardware.get("active_compute_apps") == 0 and
            float(hardware.get("baseline_memory_mib", 512.1)) <= 512.0 and
            Path(hardware.get("nvidia_smi_path", "")).is_absolute(),
            "HARDWARE_IDENTITY", "genuine idle L4/sm89/driver identity required")
    tools = runtime.get("tools")
    required_tools = ("nvcc", "cmake", "cuobjdump", "nm", "c++filt", "ld", "nvidia-smi", "python")
    require(isinstance(tools, dict) and set(tools) == set(required_tools),
            "TOOL_FINGERPRINT_SET", "exact runtime tool set required")
    for name, tool in tools.items():
        require(isinstance(tool, dict) and Path(tool.get("path", "")).is_absolute() and
                re.fullmatch(r"[0-9a-f]{64}", tool.get("sha256", "")) and
                re.fullmatch(r"[0-9a-f]{64}", tool.get("version_sha256", "")) and
                isinstance(tool.get("version_first_line"), str) and tool["version_first_line"],
                "TOOL_FINGERPRINT", name)
    require(hardware["nvidia_smi_path"] == tools["nvidia-smi"]["path"],
            "NVIDIA_TOOL_BINDING", "hardware and fingerprint nvidia-smi paths differ")
    os_identity = runtime.get("os")
    require(isinstance(os_identity, dict) and
            re.fullmatch(r"[0-9a-f]{64}", os_identity.get("os_release_sha256", "")) and
            re.fullmatch(r"[0-9a-f]{64}", os_identity.get("uname_sha256", "")) and
            all(isinstance(os_identity.get(key), str) and os_identity[key]
                for key in ("ID", "VERSION_ID", "system", "release", "version", "machine")),
            "OS_FINGERPRINT", "OS/kernel identity incomplete")
    require(runtime.get("remote_absolute_paths") == evidence["remote_paths"],
            "REMOTE_PATH_FINGERPRINT", "remote absolute paths differ")
    uploaded = runtime.get("uploaded_hashes")
    package_map = dict(evidence["package_files"])
    package_map["go/evidence.json"] = record["evidence_sha256"]
    require(isinstance(uploaded, dict) and
            uploaded.get("source_file_maps") == evidence["source_file_maps"] and
            uploaded.get("data_manifest_sha256") == MANIFEST_SHA and
            uploaded.get("data_files_combined_sha256") == combined_sha(evidence["data_manifest"]["files"]) and
            uploaded.get("remote_runner_sha256") == evidence["remote_runner_sha256"] and
            uploaded.get("local_runner_sha256") == evidence["local_runner_sha256"] and
            uploaded.get("driver_sha256") == DRIVER_SHA and
            uploaded.get("matcher_sha256") == MATCHER_SHA and
            uploaded.get("accounting_module_sha256") == evidence["accounting_module_sha256"] and
            uploaded.get("package_files_combined_sha256") == combined_sha(package_map) ==
            record.get("package_files_sha256"),
            "UPLOADED_HASH_FINGERPRINT", "uploaded source/data/runner hashes differ")
    return runtime


def verify_preflight_bundle(bundle_path, destination, result_sha, bundle_sha,
                            evidence, evidence_sha, evidence_path, authority, worktree,
                            sandbox_id, image_id, accounting_evidence):
    record, root = verify_bundle_files(bundle_path, destination, "preflight-result.json",
                                       result_sha, bundle_sha)
    require(record.get("schema") == "bf16-integrated-modal-result-v1" and
            record.get("verdict") == "PASS_PREFLIGHT" and record.get("complete") is False and
            record.get("phase") == "preflight" and record.get("training_processes_executed") == 0 and
            record.get("provider") == "modal" and record.get("sandbox_id") == sandbox_id and
            record.get("image_id") == image_id and record.get("image_digest") == IMAGE_DIGEST and
            record.get("image_reference") == IMAGE_REFERENCE and
            record.get("integration_head") == worktree["head"] and
            record.get("accepted_matcher_head") == ACCEPTED_MATCHER_HEAD and
            record.get("ruling_sha256") == RULING_SHA and
            record.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
            record.get("accounting_module_sha256") == worktree["accounting_module_sha256"] and
            record.get("admission_formula") == ADMISSION_FORMULA and
            record.get("remote_runner_sha256") == worktree["remote_runner_sha256"] and
            record.get("matcher_sha256") == MATCHER_SHA and
            record.get("driver_sha256") == DRIVER_SHA and record.get("caps") == CAPS and
            record.get("evidence_sha256") == evidence_sha,
            "PREFLIGHT_RECORD_SCOPE", "preflight identity/verdict mismatch")
    require(record.get("pretraining_gates") == {
        "package": True, "hardware": True, "data_od": True, "build": True,
        "binary_hashes": True, "sass_census": True,
    }, "PREFLIGHT_GATES", "all pretraining gates must be true")
    require(record.get("data") == {"manifest_sha256": MANIFEST_SHA, "files_verified": 18,
                                   "side": "control", "external_train_only": True,
                                   "od_eval_only": True, "pmc_used": False},
            "PREFLIGHT_DATA_SCOPE", "control/OD data scope mismatch")
    runtime = verify_runtime_identity(record, evidence, sandbox_id, image_id)
    require(record.get("hardware") == runtime.get("hardware"),
            "PREFLIGHT_HARDWARE_BINDING", "top-level and runtime hardware differ")
    for relative, local_path in (("go/evidence.json", evidence_path),
                                 ("go/plan.json", PLAN_PATH),
                                 ("go/data-manifest.json", MANIFEST_PATH)):
        require(sha256_file(root / relative) == sha256_file(local_path),
                "PREFLIGHT_METADATA_SHA", relative)
    require(sha256_file(root / "go/evidence.json") == evidence_sha,
            "PREFLIGHT_EVIDENCE_SHA", "evidence")
    actual_package = dict(evidence["package_files"])
    actual_package["go/evidence.json"] = evidence_sha
    require(record.get("package_files_verified") == len(actual_package) and
            record.get("package_files_sha256") == combined_sha(actual_package),
            "PACKAGE_MAP_REPLAY", "remote package map mismatch")
    remote, matcher = load_remote_module()
    binaries = {}
    for precision in ("fp32", "bf16"):
        row = record.get("binaries", {}).get(precision)
        require(isinstance(row, dict), "BINARY_RECORD", precision)
        expected_path = str(Path(evidence["remote_root"]) / f"{precision}-build" / "train")
        require(row.get("path") == expected_path, "BINARY_PATH", precision)
        relative = Path(row["path"]).relative_to(evidence["remote_root"]).as_posix()
        require(relative in EXECUTABLE_BUNDLE_PATHS and
                row.get("remote_mode") in EXECUTABLE_REMOTE_MODES,
                "BINARY_REMOTE_MODE", precision)
        manifest_pin = record.get("bundle_files", {}).get(relative, {})
        require(manifest_pin.get("remote_mode") == row.get("remote_mode") and
                manifest_pin.get("executable") is True,
                "BINARY_REMOTE_MODE", precision)
        path = root / relative
        require(path.is_file() and not path.is_symlink() and mode_string(path) == "0600" and
                path.stat().st_size == row.get("bytes") and sha256_file(path) == row.get("sha256"),
                "BINARY_REHASH", precision)
        binaries[precision] = {"path": row["path"], "bytes": row["bytes"],
                               "sha256": row["sha256"], "remote_mode": row["remote_mode"]}
    go_path = root / "go/go.json"
    go = load_json(go_path)
    go_sha = sha256_file(go_path)
    require(go_sha == record.get("go_sha256"), "GO_SHA_RECORD", "preflight GO")
    expected_go = remote.make_go(evidence, binaries, runtime["tools"])
    require(canonical(go) == canonical(expected_go), "GO_REPLAY_MISMATCH", "GO fields differ")
    require(not null_paths(go), "GO_NULLS", "GO contains null fields")
    require(record.get("expected_training_argv") == evidence["expected_training_argv"] and
            record.get("expected_training_argv_sha256") == evidence["expected_training_argv_sha256"],
            "PREFLIGHT_ARGV", "expected training argv mismatch")
    replay_sass(record, root, evidence, authority, matcher)
    sidecar, accounting_write = load_verified_sidecar(
        accounting_evidence, "preflight", result_sha, bundle_sha)
    bound = accounting_call(
        accounting_rule.derive_bound, sidecar, accounting_write,
        record, go, evidence, bundle_path.stat().st_size,
        accounting_evidence.get("exec_seconds"))
    bound_sha = combined_sha(bound)
    preflight_sha = sha256_file(root / "preflight-result.json")
    return {"record": record, "root": root, "binaries": binaries, "go": go,
            "go_sha256": go_sha, "preflight_sha256": preflight_sha,
            "runtime_identity": runtime, "accounting_bound": bound,
            "accounting_bound_sha256": bound_sha,
            "accounting_sidecar": sidecar,
            "accounting_sidecar_sha256": accounting_evidence["payload_sha256"],
            "accounting_sidecar_file_sha256": accounting_evidence["file_sha256"],
            "accounting_write_seconds": accounting_write,
            "accounting_write_binding": accounting_evidence["write_binding"],
            "preflight_exec_seconds": bound["preflight_exec_seconds"],
            "preflight_post_sidecar_seconds": bound["preflight_post_sidecar_seconds"],
            "post_sidecar_bound": bound["post_sidecar_bound"],
            "preflight_bundle_bytes": bundle_path.stat().st_size}


def verify_train_runtime_binding(record, preflight, evidence, sandbox_id, image_id):
    runtime = verify_runtime_identity(record, evidence, sandbox_id, image_id)
    before = preflight["runtime_identity"]
    for key in ("schema", "provider", "ruling_sha256", "accounting_ruling_sha256",
                "accounting_module_sha256", "admission_formula", "C_measurement",
                "sandbox_id", "image", "tools", "os", "remote_absolute_paths", "uploaded_hashes"):
        require(runtime.get(key) == before.get(key),
                "FINAL_RUNTIME_BINDING", f"stable Modal identity changed: {key}")
    live = runtime.get("hardware")
    old = before.get("hardware")
    require(isinstance(live, dict) and isinstance(old, dict) and
            live.get("uuid") == old.get("uuid") and
            live.get("driver_version") == old.get("driver_version") and
            live.get("name") == old.get("name") and live.get("compute_cap") == "8.9" and
            live.get("active_compute_apps") == 0 and
            float(live.get("baseline_memory_mib", 512.1)) <= 512.0,
            "FINAL_LIVE_HARDWARE", "live train hardware gate mismatch")
    require(record.get("preflight_runtime_identity") == before and
            record.get("preflight_hardware") == preflight["record"].get("hardware") and
            record.get("train_hardware") == live == record.get("hardware") and
            math.isfinite(float(record.get("train_remote_deadline", -1))) and
            record.get("train_enforced_deadline") == record.get("train_remote_deadline") and
            0 < float(record.get("local_pretraining_verification", {}).get(
                "remaining_seconds_at_start", 0)) <= CAPS["internal_seconds"],
            "FINAL_RUNTIME_BINDING", "runtime, live hardware, or train budget changed")
    expected_remaining = accounting_call(
        accounting_rule.combined_remote_remaining, preflight["accounting_bound"],
        preflight["admission_upload_record"]["admission"]["modal_local_known_seconds"], CAPS)
    require(math.isclose(float(record["local_pretraining_verification"][
                "remaining_seconds_at_start"]), expected_remaining,
                rel_tol=0, abs_tol=1e-6),
            "FINAL_RUNTIME_BINDING", "train remaining budget is not derived from verified preflight")
    return runtime


def verify_final_bundle(bundle_path, destination, result_sha, bundle_sha,
                        evidence, authority, worktree, preflight, sandbox_id, image_id,
                        accounting_evidence):
    record, root = verify_bundle_files(bundle_path, destination, "result.json",
                                       result_sha, bundle_sha)
    require(record.get("schema") == "bf16-integrated-modal-result-v1" and
            record.get("verdict") == PENDING_TRAIN_VERDICT and record.get("complete") is False and
            record.get("phase") == "train" and record.get("records_completed") == 4 and
            record.get("training_processes_executed") == 4 and
            record.get("provider") == "modal" and record.get("sandbox_id") == sandbox_id and
            record.get("image_id") == image_id and
            record.get("integration_head") == worktree["head"] and
            record.get("ruling_sha256") == RULING_SHA and
            record.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
            record.get("accounting_module_sha256") == worktree["accounting_module_sha256"] and
            record.get("admission_formula") == ADMISSION_FORMULA and
            record.get("remote_runner_sha256") == worktree["remote_runner_sha256"] and
            record.get("driver_sha256") == DRIVER_SHA and record.get("caps") == CAPS,
            "FINAL_RECORD_SCOPE", "final identity/verdict mismatch")
    require(record.get("preflight_sha256") == preflight["preflight_sha256"] and
            record.get("go_sha256") == preflight["go_sha256"] and
            record.get("binaries") == preflight["binaries"],
            "FINAL_PREFLIGHT_BINDING", "final result is not bound to verified preflight/GO/binaries")
    verify_final_admission_binding(record, preflight)
    require(sha256_file(root / "preflight-result.json") == preflight["preflight_sha256"] and
            sha256_file(root / "go/go.json") == preflight["go_sha256"],
            "FINAL_PREFLIGHT_FILES", "preflight/GO bytes changed")
    verify_train_runtime_binding(record, preflight, evidence, sandbox_id, image_id)
    preflight_bound = preflight["accounting_bound"]
    preflight_outer_exec = admission_number(
        preflight_bound.get("preflight_exec_seconds"),
        "FINAL_TIME_BINDING", "preflight outer exec seconds")
    require(math.isclose(admission_number(record.get("preflight_outer_exec_seconds"),
                                          "FINAL_TIME_BINDING", "record preflight outer exec"),
                         preflight_outer_exec, rel_tol=0, abs_tol=1e-9) and
            math.isclose(preflight_bound["preflight_remote_inclusive_seconds"],
                         preflight_outer_exec, rel_tol=0, abs_tol=1e-9) and
            not {"preflight_remote_seconds", "train_remote_seconds", "remote_seconds"} & set(record),
            "FINAL_TIME_BINDING", "authoritative outer exec missing or partial self durations present")
    expected_argv = evidence["expected_training_argv"]
    require(record.get("training_argv") == expected_argv and
            record.get("training_argv_sha256") == combined_sha(expected_argv) and
            record.get("expected_training_argv_sha256") == combined_sha(expected_argv),
            "FINAL_ARGV", "exact four training argv lists required")
    final_sidecar, final_accounting_write = load_verified_sidecar(
        accounting_evidence, "train", result_sha, bundle_sha)
    actual = accounting_call(accounting_rule.reconcile_actual,
                             preflight["accounting_bound"], final_sidecar,
                             final_accounting_write, expected_argv,
                             accounting_evidence.get("exec_seconds"))
    actual_bound = copy.deepcopy(preflight["accounting_bound"])
    actual_bound.update({"B_all": actual["B_all_actual"],
                         "D_all": actual["D_all_actual"],
                         "O_all": actual["O_all_actual"]})
    c_seconds = preflight["admission_upload_record"]["admission"]["C_seconds"]
    actual_total = accounting_call(accounting_rule.admission_total, actual_bound, c_seconds)
    train_outer_exec = admission_number(actual.get("final_exec_seconds"),
                                        "FINAL_TIME_BINDING", "train outer exec seconds")
    require(math.isclose(actual["train_remote_inclusive_seconds"], train_outer_exec,
                         rel_tol=0, abs_tol=1e-9) and
            math.isclose(train_outer_exec,
                         admission_number(accounting_evidence.get("exec_seconds"),
                                          "FINAL_TIME_BINDING", "accounting evidence exec"),
                         rel_tol=0, abs_tol=1e-9),
            "FINAL_TIME_BINDING", "train outer exec is not bound to the reconciled actual")
    remote_actual_total = accounting_rule.deterministic_sum(
        (preflight_outer_exec, train_outer_exec))
    require(remote_actual_total <= CAPS["internal_seconds"] and
            remote_actual_total <= CAPS["function_seconds"],
            "FINAL_REMOTE_CAP", "actual combined remote duration exceeds 540/600s caps")
    local_known = admission_number(
        preflight["admission_upload_record"]["admission"].get("modal_local_known_seconds"),
        "LOCAL_COMBINED_CAP", "Modal local known work")
    require(accounting_rule.deterministic_sum((local_known, remote_actual_total)) <=
            CAPS["local_seconds"] + 1e-9,
            "LOCAL_COMBINED_CAP", "local known work plus actual remote exceeds 900s")
    driver_result = load_json(root / "driver-result.json")
    require(canonical(driver_result) == canonical(record.get("driver")) and
            driver_result.get("verdict") == "PASS" and
            driver_result.get("records_completed") == 4 and
            driver_result.get("automatic_retry_performed") is False,
            "DRIVER_RESULT_REPLAY", "driver result mismatch")
    expected_outputs = {f"repeat-{index}-{'fp32' if index % 2 == 0 else 'bf16'}.bin"
                        for index in range(4)}
    expected_records = {f"repeat-{index}.json" for index in range(4)}
    require({path.name for path in (root / "output").iterdir()} == expected_outputs and
            {path.name for path in (root / "records").iterdir()} == expected_records,
            "FINAL_ARTIFACT_SET", "exactly four outputs and four records required")
    repeats = record.get("repeats")
    require(isinstance(repeats, list) and len(repeats) == 4 and
            [row.get("precision") for row in repeats] == ["fp32", "bf16", "fp32", "bf16"] and
            [row.get("repeat_index") for row in repeats] == [0, 1, 2, 3],
            "FINAL_REPEAT_ORDER", "FP32/BF16/FP32/BF16 order required")
    for index, row in enumerate(repeats):
        require(row.get("schema") == "bf16-matched-repeat-v1" and
                row.get("aggregate_only") is True and row.get("raw_content_included") is False and
                row.get("num_steps") == 200 and row.get("val_examples") == VAL_EXAMPLES and
                row.get("gpu_uuid") == preflight["runtime_identity"]["hardware"]["uuid"] and
                row.get("train_bin_sha256") == preflight["binaries"][row["precision"]]["sha256"] and
                row.get("data_manifest_sha256") == MANIFEST_SHA and
                row.get("init_checkpoint_sha256") == INIT_SHA and
                row.get("init_identity_sha256") == CHECKPOINT_IDENTITY,
                "REPEAT_PINS", f"repeat {index}")
        metrics = row.get("metrics")
        require(isinstance(metrics, dict) and
                set(metrics) == {"val_nll", "val_brier", "val_kl", "val_acc", "val_ece"} and
                all(isinstance(value, (int, float)) and not isinstance(value, bool) and
                    math.isfinite(value) for value in metrics.values()),
                "REPEAT_METRICS", f"repeat {index}")
        checkpoint = row.get("output_checkpoint")
        require(isinstance(checkpoint, dict) and checkpoint.get("bytes") == CHECKPOINT_BYTES and
                checkpoint.get("mode") == "0600" and
                re.fullmatch(r"[0-9a-f]{64}", checkpoint.get("sha256", "")) is not None,
                "REPEAT_CHECKPOINT", f"repeat {index}")
        output_name = f"repeat-{index}-{row['precision']}.bin"
        output_path = root / "output" / output_name
        require(output_path.is_file() and mode_string(output_path) == "0600" and
                output_path.stat().st_size == CHECKPOINT_BYTES and
                sha256_file(output_path) == checkpoint["sha256"],
                "OUTPUT_REHASH", output_name)
        output_pin = record.get("bundle_files", {}).get(f"output/{output_name}", {})
        require(output_pin.get("remote_mode") == checkpoint.get("mode") == "0600" and
                output_pin.get("executable") is False,
                "OUTPUT_REMOTE_MODE", output_name)
        record_path = root / "records" / f"repeat-{index}.json"
        require(record_path.is_file() and canonical(load_json(record_path)) == canonical(row),
                "RECORD_REPLAY", f"repeat {index}")
    for precision in ("fp32", "bf16"):
        selected = [row for row in repeats if row["precision"] == precision]
        require(len(selected) == 2 and
                selected[0]["output_checkpoint"]["sha256"] == selected[1]["output_checkpoint"]["sha256"] and
                selected[0]["metric_sha256"] == selected[1]["metric_sha256"] and
                selected[0]["metrics"] == selected[1]["metrics"],
                "FINAL_DETERMINISM", precision)
    require(record.get("claim_boundaries") == {
        "quality": False, "timing": False, "readiness": False,
        "cross_provider": False, "cross_hardware": False,
        "promotion": False, "integrated_runner_approval": False,
    }, "CLAIM_BOUNDARIES", "no quality/timing/readiness/cross-provider claim permitted")
    require(record.get("od_training") is False and record.get("pmc_used") is False and
            record.get("automatic_retry") is False and record.get("provider_fallback") is False,
            "FINAL_SCOPE_FLAGS", "forbidden scope flag")
    return {"record": record, "root": root, "repeats": repeats,
            "result_sha256": sha256_file(root / "result.json"),
            "accounting_actual": actual, "accounting_actual_total_seconds": actual_total,
            "preflight_outer_exec_seconds": preflight_outer_exec,
            "train_outer_exec_seconds": train_outer_exec,
            "remote_actual_total_seconds": remote_actual_total,
            "accounting_sidecar_sha256": accounting_evidence["payload_sha256"],
            "accounting_write_seconds": final_accounting_write}


def budget_snapshot(log_dir, label, enforce=True):
    result = run_process([str(REPO / "rig-budget"), "--refresh", "--json"], timeout=60)
    private_file(Path(log_dir) / f"{label}.log", result["stdout"] + result["stderr"])
    require(not result["timed_out"] and result["returncode"] == 0,
            "RIG_BUDGET", f"rc={result['returncode']}")
    try:
        payload = json.loads(result["stdout"])
    except (ValueError, TypeError) as exc:
        raise Fail("BLOCKED", "BUDGET_JSON", type(exc).__name__)
    require(isinstance(payload, dict) and payload.get("errors") == [] and
            isinstance(payload.get("modal"), dict),
            "BUDGET_JSON", "fresh rig-budget snapshot/errors")
    observed_at = payload.get("ts")
    observed_epoch = payload.get("epoch")
    require(isinstance(observed_at, str) and observed_at and
            isinstance(observed_epoch, (int, float)) and not isinstance(observed_epoch, bool) and
            math.isfinite(float(observed_epoch)) and float(observed_epoch) > 0,
            "BUDGET_JSON", "snapshot observation time/epoch required")
    modal = payload["modal"]
    fields = {
        "credits_remaining_usd": "credits_remaining_usd",
        "credits_total_usd": "credit_cap_usd",
        "modal_mtd_usd": "mtd_metered_usd",
        "modal_today_usd": "today_total_usd",
        "m5_today_usd": "today_project_usd",
    }
    snapshot = {}
    for output_key, input_key in fields.items():
        value = modal.get(input_key)
        require(isinstance(value, (int, float)) and not isinstance(value, bool) and
                math.isfinite(float(value)), "BUDGET_PARSE", input_key)
        snapshot[output_key] = float(value)
    live = modal.get("active_containers")
    require(isinstance(live, int) and not isinstance(live, bool) and live >= 0,
            "BUDGET_PARSE", "active_containers")
    snapshot["live_containers"] = live
    snapshot["observed_at"] = observed_at
    snapshot["observed_epoch"] = float(observed_epoch)
    snapshot["snapshot_sha256"] = sha256_bytes(result["stdout"])
    if enforce:
        require(snapshot["live_containers"] == 0, "MODAL_LIVE_BEFORE", str(snapshot))
        require(snapshot["credits_remaining_usd"] >= USD_CAP, "MODAL_CREDITS", str(snapshot))
    return snapshot


def _spend_snapshot_number(snapshot, key):
    require(isinstance(snapshot, dict), "SPEND_SNAPSHOT_FIELD", "snapshot root")
    value = snapshot.get(key)
    require(isinstance(value, (int, float)) and not isinstance(value, bool) and
            math.isfinite(float(value)), "SPEND_SNAPSHOT_FIELD", key)
    return float(value)


def require_fresh_snapshot(before, after):
    epochs = {}
    for label, snapshot in (("before", before), ("after", after)):
        require(isinstance(snapshot, dict), "SPEND_SNAPSHOT_FIELD", label)
        require(isinstance(snapshot.get("observed_at"), str) and snapshot["observed_at"],
                "SPEND_SNAPSHOT_IDENTITY", label + " observed_at")
        require(isinstance(snapshot.get("snapshot_sha256"), str) and
                re.fullmatch(r"[0-9a-f]{64}", snapshot["snapshot_sha256"]) is not None,
                "SPEND_SNAPSHOT_IDENTITY", label + " snapshot_sha256")
        epochs[label] = _spend_snapshot_number(snapshot, "observed_epoch")
        require(epochs[label] > 0, "SPEND_SNAPSHOT_FIELD", label + " observed_epoch")
    require(epochs["after"] > epochs["before"] and
            after["snapshot_sha256"] != before["snapshot_sha256"],
            "SPEND_SNAPSHOT_STALE", "strictly later non-replayed snapshot required")


def spend_reconciliation(before, after):
    """Conservative append-only credit/MTD delta; project today is evidence only."""
    require_fresh_snapshot(before, after)
    before_credits = _spend_snapshot_number(before, "credits_remaining_usd")
    after_credits = _spend_snapshot_number(after, "credits_remaining_usd")
    before_mtd = _spend_snapshot_number(before, "modal_mtd_usd")
    after_mtd = _spend_snapshot_number(after, "modal_mtd_usd")
    before_project = _spend_snapshot_number(before, "m5_today_usd")
    after_project = _spend_snapshot_number(after, "m5_today_usd")
    credit_spend = before_credits - after_credits
    mtd_delta = after_mtd - before_mtd
    project_delta = after_project - before_project
    spend_delta = max(credit_spend, mtd_delta)
    require(all(math.isfinite(value) for value in
                (credit_spend, mtd_delta, project_delta, spend_delta)),
            "SPEND_RECONCILIATION", "non-finite delta")
    return {
        "schema": "bf16-modal-spend-reconciliation-v1",
        "method": "MAX_CREDIT_SPEND_AND_MTD_METERED_DELTA__APPEND_ONLY__NOT_TODAY_PROJECT",
        "before_snapshot": copy.deepcopy(before),
        "after_snapshot": copy.deepcopy(after),
        "credit_spend_usd": credit_spend,
        "mtd_metered_delta_usd": mtd_delta,
        "today_project_delta_usd": project_delta,
        "spend_delta_usd": spend_delta,
        "snapshot_disagreement": len({credit_spend, mtd_delta, project_delta}) != 1,
    }


def modal_cli_preflight(log_dir, label, allow_nonzero=False, deadline=None):
    def request_timeout():
        if deadline is None:
            return 45.0
        require(isinstance(deadline, (int, float)) and not isinstance(deadline, bool) and
                math.isfinite(float(deadline)), "MODAL_POST_CLEANUP_TIMEOUT", "invalid deadline")
        remaining = float(deadline) - time.monotonic()
        require(remaining > 0, "MODAL_POST_CLEANUP_TIMEOUT", "cleanup poll deadline exhausted")
        return min(45.0, remaining)

    apps_result = run_process(["modal", "app", "list", "--json"], timeout=request_timeout())
    private_file(Path(log_dir) / f"{label}-apps.log",
                 apps_result["stdout"] + apps_result["stderr"])
    require(not apps_result["timed_out"] and apps_result["returncode"] == 0,
            "MODAL_APP_LIST", f"rc={apps_result['returncode']}")
    try:
        apps = json.loads(apps_result["stdout"])
    except (ValueError, TypeError) as exc:
        raise Fail("BLOCKED", "MODAL_APP_LIST_JSON", type(exc).__name__)
    require(isinstance(apps, list), "MODAL_APP_LIST", "root")
    active_states = {"running", "initializing", "starting", "restarting", "deploying"}
    inactive_states = {"stopped", "deployed"}
    active = []
    unknown = []
    for app in apps:
        require(isinstance(app, dict), "MODAL_APP_RECORD", "app record")
        state = str(app.get("state", ""))
        try:
            tasks = int(app.get("tasks") or 0)
        except (TypeError, ValueError):
            tasks = -1
        if tasks != 0 or state in active_states:
            active.append({"app_id": app.get("app_id"), "state": state, "tasks": tasks})
        if state not in active_states | inactive_states:
            unknown.append({"app_id": app.get("app_id"), "state": state, "tasks": tasks})
    require(not unknown and (allow_nonzero or not active), "MODAL_ACTIVE_APP",
            json.dumps({"active": active, "unknown": unknown}))
    containers_result = run_process(["modal", "container", "list", "--json"],
                                    timeout=request_timeout())
    private_file(Path(log_dir) / f"{label}-containers.log",
                 containers_result["stdout"] + containers_result["stderr"])
    require(not containers_result["timed_out"] and containers_result["returncode"] == 0,
            "MODAL_CONTAINER_LIST", f"rc={containers_result['returncode']}")
    try:
        containers = json.loads(containers_result["stdout"])
    except (ValueError, TypeError) as exc:
        raise Fail("BLOCKED", "MODAL_CONTAINER_LIST_JSON", type(exc).__name__)
    if allow_nonzero:
        require(isinstance(containers, list), "MODAL_CONTAINER_LIST", "root")
        return {"apps_seen": len(apps), "active_compute_apps": len(active),
                "active_containers": len(containers),
                "inactive_deployed_apps": sum(app.get("state") == "deployed" for app in apps),
                "active_app_records": active, "active_container_records": containers}
    require(isinstance(containers, list) and not containers,
            "MODAL_ACTIVE_CONTAINER", "zero active Modal containers required")
    return {"apps_seen": len(apps), "active_compute_apps": 0, "active_containers": 0,
            "inactive_deployed_apps": sum(app.get("state") == "deployed" for app in apps)}


class ModalTransport:
    """Small injectable Modal SDK transport; no provider import at module load."""
    def __init__(self, launcher, modal):
        self.launcher = launcher
        self.modal = modal
        self.app = None
        self.image = None
        self.sandbox = None
        self.sandbox_id = None
        self.image_id = None
        self.labels = set()
        self.recorded_labels = set()
        self.terminated = False

    def _reserve(self, label):
        require(label not in self.labels, "MODAL_CALL_RETRY", label)
        self.labels.add(label)

    def _record(self, label, operation, started, details=None, error=None):
        require(label in self.labels and label not in self.recorded_labels,
                "MODAL_CALL_RETRY", label)
        self.recorded_labels.add(label)
        row = {"label": label, "operation": operation,
               "seconds": time.monotonic() - started,
               "details": details or {}}
        if error is not None:
            row["error"] = type(error).__name__
        self.launcher.record.setdefault("provider_calls", []).append(row)
        atomic_json(self.launcher.log_dir / f"provider-{label}.json", row)
        return row

    def _call(self, label, operation, function, details=None):
        self._reserve(label)
        require(self.launcher.remaining() > 0, "LOCAL_DEADLINE_EXCEEDED", label)
        started = time.monotonic()
        try:
            value = function()
        except Exception as exc:
            self._record(label, operation, started, details, exc)
            raise Fail("BLOCKED", "MODAL_CALL_FAILED", f"{label}: {type(exc).__name__}")
        self._record(label, operation, started, details)
        return value

    def create(self):
        app_name = self.launcher.app_name
        self.app = self._call("01-app-lookup", "App.lookup", lambda:
                              self.modal.App.lookup(app_name, create_if_missing=True))
        self.image = self._call("02-image-define", "Image.from_registry.apt_install", lambda:
                                self.modal.Image.from_registry(
                                    IMAGE_REFERENCE, add_python="3.11", platform=IMAGE_PLATFORM)
                                .apt_install(*IMAGE_APT_PACKAGES))
        self.image = self._call("03-image-build", "Image.build", lambda: self.image.build(self.app))
        self.image_id = getattr(self.image, "object_id", None)
        require(isinstance(self.image_id, str) and self.image_id,
                "MODAL_IMAGE_ID", "built Modal image ID missing")
        # Image construction may use a build container; require it to be gone
        # before the one GPU Sandbox is created.
        self.launcher.modal_preflight("04-pre-gpu")
        run_tag = self.launcher.run_tag
        self.sandbox = self._call("05-sandbox-create", "Sandbox.create", lambda:
                                  self.modal.Sandbox.create(
                                      "/bin/sleep", "600", app=self.app,
                                      name=run_tag, image=self.image, gpu="L4",
                                      timeout=CAPS["function_seconds"], idle_timeout=None,
                                      cpu=8.0, memory=32768, workdir="/root"))
        self._call("06-sandbox-ready", "Sandbox.wait_until_ready", lambda:
                   self.sandbox.wait_until_ready(timeout=60))
        self.sandbox_id = getattr(self.sandbox, "object_id", None)
        require(isinstance(self.sandbox_id, str) and self.sandbox_id,
                "MODAL_SANDBOX_ID", "Modal Sandbox ID missing")
        require(self.poll("06A-sandbox-poll") is None, "MODAL_SANDBOX_NOT_RUNNING", self.sandbox_id)
        self.launcher.sandbox_id = self.sandbox_id
        self.launcher.image_id = self.image_id
        self.launcher.record["modal_identity"] = {
            "app_name": app_name, "app_id": getattr(self.app, "object_id", None),
            "image_id": self.image_id, "sandbox_id": self.sandbox_id,
            "image_digest": IMAGE_DIGEST, "image_reference": IMAGE_REFERENCE,
            "gpu": "L4", "timeout_seconds": CAPS["function_seconds"],
        }

    def poll(self, label):
        return self._call(label, "Sandbox.poll", lambda: self.sandbox.poll())

    def assert_fresh(self):
        entries = self._call("07-root-list", "Sandbox.filesystem.list_files", lambda:
                             self.sandbox.filesystem.list_files("/root"))
        names = set()
        for entry in entries:
            name = entry.get("name") if isinstance(entry, dict) else getattr(entry, "name", None)
            require(isinstance(name, str) and name, "MODAL_ROOT_ENTRY", "invalid root entry")
            names.add(name)
        expected = {Path(value).name for value in REMOTE_PATHS.values()}
        require(not names & expected, "MODAL_REMOTE_EXISTS", sorted(names & expected))

    def upload(self, label, local_path, remote_path, expected_sha=None):
        local_path = Path(local_path)
        require(local_path.is_file() and not local_path.is_symlink(),
                "UPLOAD_MISSING", str(local_path))
        digest = sha256_file(local_path)
        require(expected_sha is None or digest == expected_sha,
                "UPLOAD_SHA", str(local_path))
        self._call(label, "Sandbox.filesystem.copy_from_local", lambda:
                   self.sandbox.filesystem.copy_from_local(str(local_path), remote_path),
                   {"local_path": str(local_path), "remote_path": remote_path,
                    "bytes": local_path.stat().st_size, "sha256": digest})
        append_deterministic_seconds(
            self.launcher, "transfer_seconds", "transfer_second_values",
            self.launcher.record["provider_calls"][-1]["seconds"])

    def download(self, label, remote_path, local_path):
        local_path = Path(local_path)
        private_dir(local_path.parent)
        require(not local_path.exists() and not local_path.is_symlink(),
                "DOWNLOAD_EXISTS", str(local_path))
        self._call(label, "Sandbox.filesystem.copy_to_local", lambda:
                   self.sandbox.filesystem.copy_to_local(remote_path, str(local_path)),
                   {"remote_path": remote_path, "local_path": str(local_path)})
        require(local_path.is_file() and not local_path.is_symlink(),
                "DOWNLOAD_MISSING", str(local_path))
        os.chmod(local_path, 0o600)
        row = self.launcher.record["provider_calls"][-1]
        row["details"]["bytes"] = local_path.stat().st_size
        row["details"]["sha256"] = sha256_file(local_path)
        atomic_json(self.launcher.log_dir / f"provider-{label}-download-verified.json", row)
        append_deterministic_seconds(
            self.launcher, "transfer_seconds", "transfer_second_values", row["seconds"])
        return local_path

    def exec_command(self, label, argv, timeout):
        self._reserve(label)
        require(self.launcher.remaining() > 0, "LOCAL_DEADLINE_EXCEEDED", label)
        argv = [str(part) for part in argv]
        require(isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and
                math.isfinite(float(timeout)) and float(timeout) > 0,
                "LOCAL_TIMEOUT_INVALID", label)
        available = min(float(timeout), self.launcher.remaining())
        require(available >= 1.0, "LOCAL_DEADLINE_EXCEEDED", label)
        bounded = int(math.floor(available))
        require(bounded > 0 and bounded <= available, "LOCAL_DEADLINE_EXCEEDED", label)
        started = time.monotonic()
        timed_out = False
        returncode = 125
        stdout = b""
        stderr = b""
        try:
            process = self.sandbox.exec(*argv, timeout=bounded, workdir="/root", text=True)
            returncode = process.wait()
            out = process.stdout.read()
            err = process.stderr.read()
            stdout = out.encode() if isinstance(out, str) else bytes(out)
            stderr = err.encode() if isinstance(err, str) else bytes(err)
        except Exception as exc:
            timed_out = "timeout" in type(exc).__name__.lower()
            returncode = 124 if timed_out else 125
            stderr = (type(exc).__name__ + ": " + str(exc)).encode()[:4096]
        result = {"argv": argv, "returncode": returncode, "stdout": stdout,
                  "stderr": stderr, "timed_out": timed_out,
                  "seconds": time.monotonic() - started}
        private_file(self.launcher.log_dir / f"{label}.log", stdout + stderr)
        self.launcher.record.setdefault("provider_calls", []).append({
            "label": label, "operation": "Sandbox.exec", "argv": argv,
            "returncode": returncode, "timed_out": timed_out, "seconds": result["seconds"],
            "stdout_sha256": sha256_bytes(stdout), "stderr_sha256": sha256_bytes(stderr),
        })
        self.recorded_labels.add(label)
        return result

    def exec_phase(self, label, argv, timeout):
        return self.exec_command(label, ["python3", "-B", REMOTE_PATHS["runner"], *argv], timeout)

    def terminate(self):
        if self.sandbox is None or self.terminated:
            return
        # Cleanup must be attempted even after the local 900s budget is exhausted.
        self._reserve("99-sandbox-terminate")
        started = time.monotonic()
        try:
            self.sandbox.terminate(wait=True)
        except Exception as exc:
            self._record("99-sandbox-terminate", "Sandbox.terminate", started, error=exc)
            raise Fail("BLOCKED", "MODAL_CALL_FAILED", f"sandbox terminate: {type(exc).__name__}")
        self.terminated = True
        self._record("99-sandbox-terminate", "Sandbox.terminate", started)


def validate_modal_python():
    require(Path(sys.executable).resolve() == MODAL_PYTHON.resolve() and
            sha256_file(Path(sys.executable).resolve()) == MODAL_PYTHON_SHA,
            "MODAL_PYTHON_IDENTITY", sys.executable)
    modal = importlib.import_module("modal")
    require(getattr(modal, "__version__", None) == MODAL_SDK_VERSION,
            "MODAL_SDK_VERSION", str(getattr(modal, "__version__", None)))
    return modal


class Launcher:
    def __init__(self, launch_path, launch_payload_sha, modal_module=None):
        self.started = time.monotonic()
        self.launch_path = Path(launch_path)
        self.launch_payload_sha = launch_payload_sha
        self.modal_module = modal_module
        self.record = {
            "schema": RESULT_SCHEMA, "verdict": "BLOCKED", "complete": False,
            "issues": [], "aggregate_only": True, "raw_content_included": False,
            "provider": "modal", "gpu": "L4", "compute_capability": "8.9",
            "automatic_retry": False, "provider_fallback": False,
            "quality_claim": False, "timing_claim": False,
            "training_readiness_claim": False, "cross_provider_claim": False,
            "launch_path": str(self.launch_path),
            "launch_payload_sha256": launch_payload_sha,
        }
        self.lock_fd = None
        self.transport = None
        self.transfer_seconds = 0.0
        self.transfer_second_values = []
        self.remote_exec_seconds = 0.0
        self.remote_exec_second_values = []
        self.preflight_started_local = None
        self.budget_before = None
        self.budget_after = None
        self._validate_launch()

    def remaining(self):
        return CAPS["local_seconds"] - (time.monotonic() - self.started)

    def _validate_launch(self):
        require(self.launch_path.is_file() and not self.launch_path.is_symlink() and
                mode_string(self.launch_path) == "0600", "LAUNCH_FILE", str(self.launch_path))
        launch = load_json(self.launch_path)
        require(launch.get("schema") == "bf16-modal-launch-v1" and
                isinstance(launch.get("payload"), dict), "LAUNCH_SCHEMA", "launch record")
        payload = launch["payload"]
        require(combined_sha(payload) == self.launch_payload_sha,
                "LAUNCH_PAYLOAD_SHA", "launch payload hash mismatch")
        authenticate_full_shell_argv(launch.get("execute_argv"))
        require(payload.get("python_executable") == sys.executable and
                payload.get("python_sha256") == sha256_file(Path(sys.executable).resolve()),
                "EXECUTE_ARGV_MISMATCH", "execute exactly the recorded argv/python")
        self.launch = launch
        self.payload = payload
        self.run_dir = Path(payload["run_dir"])
        require(self.run_dir.parent == LOG_ROOT and self.run_dir.name.startswith("bf16-modal-") and
                self.run_dir.is_dir() and not self.run_dir.is_symlink() and
                mode_string(self.run_dir) == "0700" and self.launch_path.parent == self.run_dir,
                "RUN_DIR", str(self.run_dir))
        self.record["run_dir"] = str(self.run_dir)
        self.result_path = self.run_dir / "execution-result.json"
        require(not self.result_path.exists() and not self.result_path.is_symlink(),
                "EXECUTION_RESULT_EXISTS", str(self.result_path))
        self.log_dir = self.run_dir / "local-logs"
        require(not self.log_dir.exists() and not self.log_dir.is_symlink(),
                "LOCAL_LOG_DIR_EXISTS", str(self.log_dir))
        private_dir(self.log_dir)
        self.preexec_path = Path(payload["preexec_path"])
        require(self.preexec_path.parent == self.run_dir and
                sha256_file(self.preexec_path) == payload["preexec_sha256"],
                "PREEXEC_SHA", str(self.preexec_path))
        self.preexec = load_json(self.preexec_path)
        require(self.preexec.get("schema") == "bf16-modal-preexec-v1" and
                self.preexec.get("integration_head") == payload["integration_head"] and
                self.preexec.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
                self.preexec.get("accounting_module_sha256") == payload["accounting_module_sha256"] and
                self.preexec.get("admission_formula") == ADMISSION_FORMULA and
                self.preexec.get("run_tag") == payload["run_tag"] and
                self.preexec.get("evidence_sha256") == payload["evidence_sha256"] and
                self.preexec.get("package_sha256") == payload["package_sha256"],
                "PREEXEC_SCOPE", "preexec/launch binding mismatch")
        self.run_tag = payload["run_tag"]
        self.app_name = payload["app_name"]
        self.evidence_path = Path(payload["evidence_path"])
        require(self.evidence_path.parent == self.run_dir / "package" / "go" and
                sha256_file(self.evidence_path) == payload["evidence_sha256"],
                "EVIDENCE_SHA", str(self.evidence_path))
        self.evidence = load_json(self.evidence_path)
        self.package_dir = self.run_dir / "package"
        self.package_tarball = self.run_dir / "package.tar.gz"
        require(Path(payload["package_path"]) == self.package_tarball and
                Path(payload["evidence_path"]) == self.evidence_path and
                sha256_file(self.package_tarball) == payload["package_sha256"] and
                self.package_tarball.stat().st_size == payload["package_bytes"],
                "PACKAGE_TARBALL_SHA", str(self.package_tarball))
        actual_package = file_map(self.package_dir)
        expected_package = dict(self.evidence["package_files"])
        expected_package["go/evidence.json"] = payload["evidence_sha256"]
        actual_metadata = file_metadata(self.package_dir)
        evidence_metadata = actual_metadata.pop("go/evidence.json", None)
        require(evidence_metadata == {"bytes": self.evidence_path.stat().st_size,
                                      "sha256": payload["evidence_sha256"], "mode": "0600"} and
                actual_package == expected_package and
                actual_metadata == self.evidence["package_file_metadata"],
                "PACKAGE_REHASH", "package files or modes changed")
        self.worktree = validate_worktree()
        for key in ("integration_head", "local_runner_sha256", "remote_runner_sha256",
                    "local_test_sha256", "accounting_module_sha256", "accounting_test_sha256"):
            worktree_key = "head" if key == "integration_head" else key
            require(self.worktree[worktree_key] == payload[key],
                    "LAUNCH_WORKTREE_BINDING", key)
        require(self.evidence.get("integration_head") == self.worktree["head"] and
                self.evidence.get("remote_runner_sha256") == self.worktree["remote_runner_sha256"] and
                self.evidence.get("local_runner_sha256") == self.worktree["local_runner_sha256"] and
                self.evidence.get("accounting_module_sha256") == self.worktree["accounting_module_sha256"] and
                self.evidence.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
                self.evidence.get("admission_formula") == ADMISSION_FORMULA and
                self.evidence.get("C_measurement") == ADMISSION_C_MEASUREMENT and
                self.evidence.get("provider") == "modal" and
                self.evidence.get("image_digest") == IMAGE_DIGEST and
                self.evidence.get("image_reference") == IMAGE_REFERENCE and
                self.evidence.get("caps") == CAPS and
                self.evidence.get("remote_paths") == REMOTE_PATHS and
                payload.get("remote_paths") == REMOTE_PATHS,
                "EVIDENCE_WORKTREE_BINDING", "evidence runner/image/path identity")
        self.authority = validate_authority()
        self.review = validate_review(payload["review_path"], payload["review_sha256"],
                                      self.worktree)
        require(self.evidence.get("review_sha256") == payload["review_sha256"] and
                self.evidence.get("ruling_sha256") == RULING_SHA and
                payload.get("ruling_sha256") == RULING_SHA and
                payload.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
                payload.get("ruling_path") == str(RULING_PATH),
                "EVIDENCE_REVIEW_BINDING", "review/ruling hashes")
        self.record.update({"integration_head": self.worktree["head"],
                            "local_runner_sha256": self.worktree["local_runner_sha256"],
                            "remote_runner_sha256": self.worktree["remote_runner_sha256"],
                            "review_sha256": payload["review_sha256"],
                            "ruling_sha256": RULING_SHA,
                            "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
                            "accounting_module_sha256": self.worktree["accounting_module_sha256"],
                            "evidence_sha256": payload["evidence_sha256"],
                            "package_sha256": payload["package_sha256"],
                            "run_tag": self.run_tag, "app_name": self.app_name})

    def acquire_lock(self):
        descriptor = os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(descriptor)
            blocked("GPU_LOCK_BUSY", LOCK_PATH)
        except Exception:
            os.close(descriptor)
            raise
        self.lock_fd = descriptor
        print(f"GPU_LOCK_ACQUIRED={LOCK_PATH}", flush=True)

    def modal_preflight(self, label, allow_nonzero=False, deadline=None):
        result = modal_cli_preflight(self.log_dir, label, allow_nonzero=allow_nonzero,
                                     deadline=deadline)
        self.record.setdefault("modal_preflights", []).append({"label": label, **result})
        return result

    def require_budget_snapshot_fresh(self, snapshot):
        previous = self.budget_after
        checkpoints = self.record.get("budget_checkpoints", [])
        if previous is None and checkpoints:
            previous = checkpoints[-1].get("snapshot")
        if previous is None:
            previous = self.budget_before
        if previous is not None:
            require_fresh_snapshot(previous, snapshot)

    def spend_check(self, label, required_headroom_usd=PHASE_USD_RESERVE):
        require(self.budget_before is not None, "BUDGET_BASELINE_MISSING", label)
        require(isinstance(required_headroom_usd, (int, float)) and
                not isinstance(required_headroom_usd, bool) and
                math.isfinite(float(required_headroom_usd)) and required_headroom_usd > 0,
                "USD_RESERVE_INVALID", label)
        snapshot = budget_snapshot(self.log_dir, label, enforce=False)
        self.require_budget_snapshot_fresh(snapshot)
        reconciliation = spend_reconciliation(self.budget_before, snapshot)
        delta = reconciliation["spend_delta_usd"]
        self.record.setdefault("budget_checkpoints", []).append({
            "label": label, "spend_delta_usd": delta,
            "required_headroom_usd": required_headroom_usd,
            "credits_remaining_usd": snapshot["credits_remaining_usd"],
            "live_containers": snapshot["live_containers"],
            "snapshot": copy.deepcopy(snapshot),
            "reconciliation": reconciliation,
        })
        require(math.isfinite(delta) and delta >= 0 and
                math.isfinite(delta + required_headroom_usd) and
                delta + required_headroom_usd <= USD_CAP and
                snapshot["credits_remaining_usd"] >= required_headroom_usd,
                "USD_CAP_EXCEEDED", f"{label}: spend_delta={delta}, reserve={required_headroom_usd}")
        return snapshot

    def reconcile_final_spend(self):
        require(self.budget_before is not None and self.budget_after is not None,
                "BUDGET_BASELINE_MISSING", "final spend reconciliation")
        reconciliation = spend_reconciliation(self.budget_before, self.budget_after)
        delta = reconciliation["spend_delta_usd"]
        self.record["spend_reconciliation"] = reconciliation
        self.record["spend_delta_usd"] = delta
        require(math.isfinite(delta) and 0 <= delta <= USD_CAP,
                "USD_CAP_EXCEEDED", f"spend_delta={delta}")
        require(self.budget_after["credits_remaining_usd"] >= 0,
                "MODAL_CREDITS_AFTER", str(self.budget_after))
        return reconciliation

    def prechecks(self):
        self.acquire_lock()
        pool = pool_entries()
        rig = check_rig_status(self.log_dir)
        self.budget_before = budget_snapshot(self.log_dir, "00-budget-before")
        modal = self.modal_preflight("00-modal-preflight")
        self.record["prechecks"] = {"pool": pool, "rig_status": rig,
                                    "budget_before": self.budget_before,
                                    "modal": modal, "active_containers": 0}

    def create_and_upload(self):
        modal = self.modal_module or validate_modal_python()
        self.transport = ModalTransport(self, modal)
        self.transport.create()
        self.spend_check("00A-budget-after-sandbox-create")
        self.transport.assert_fresh()
        for index, relative in enumerate((REMOTE_REL, DRIVER_REL, MATCHER_REL, ACCOUNTING_REL)):
            local_path = ROOT / relative
            remote_path = REMOTE_BOOTSTRAP + "/" + Path(relative).name
            expected = self.evidence["package_files"][relative]
            self.transport.upload(f"10-bootstrap-{index}", local_path, remote_path, expected)
        self.transport.upload("13-package-upload", self.package_tarball, REMOTE_PACKAGE,
                              self.payload["package_sha256"])
        self.transport.upload("14-evidence-upload", self.evidence_path, REMOTE_EVIDENCE,
                              self.payload["evidence_sha256"])

    def preflight_argv(self):
        return ["--phase", "preflight", "--evidence-json", REMOTE_EVIDENCE,
                "--evidence-sha256", self.payload["evidence_sha256"],
                "--workdir", REMOTE_ROOT, "--tarball", REMOTE_PACKAGE,
                "--bundle", REMOTE_PREFLIGHT,
                "--sandbox-id", self.sandbox_id, "--image-id", self.image_id]

    def write_phase_preexec(self, phase, argv, extra=None):
        require(phase in {"preflight", "train"}, "PHASE_PREEXEC_PHASE", str(phase))
        argv = [str(part) for part in argv]
        record = {"schema": "bf16-modal-phase-preexec-v1", "verdict": "PHASE_PREEXEC_PASS",
                  "phase": phase, "integration_head": self.worktree["head"],
                  "review_path": str(Path(self.payload["review_path"]).resolve()),
                  "review_sha256": self.payload["review_sha256"],
                  "ruling_path": str(RULING_PATH), "ruling_sha256": RULING_SHA,
                  "accounting_ruling_path": str(ACCOUNTING_RULING_PATH),
                  "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
                  "accounting_module_sha256": self.worktree["accounting_module_sha256"],
                  "accounting_test_sha256": self.worktree["accounting_test_sha256"],
                  "local_runner_sha256": self.worktree["local_runner_sha256"],
                  "remote_runner_sha256": self.worktree["remote_runner_sha256"],
                  "local_test_sha256": self.worktree["local_test_sha256"],
                  "admission_formula": ADMISSION_FORMULA,
                  "expected_training_argv_sha256": self.evidence["expected_training_argv_sha256"],
                  "run_tag": self.run_tag, "app_name": self.app_name,
                  "provider": "modal", "gpu": "L4",
                  "sandbox_id": self.sandbox_id, "image_id": self.image_id,
                  "image_digest": IMAGE_DIGEST, "image_reference": IMAGE_REFERENCE,
                  "evidence_sha256": self.payload["evidence_sha256"],
                  "package_sha256": self.payload["package_sha256"],
                  "argv": argv, "caps": dict(CAPS), "automatic_retry": False,
                  "provider_fallback": False,
                  "created_at": dt.datetime.now(dt.timezone.utc).isoformat()}
        if extra:
            require(not (set(extra) & set(record)), "PHASE_PREEXEC_SCOPE",
                    "extra fields may not override protected preexec bindings")
            record.update(copy.deepcopy(extra))
        path = self.run_dir / f"{phase}-preexec.json"
        atomic_json(path, record)
        return path, sha256_file(path)

    def execute_phase(self, phase, argv, timeout, expected_preexec_sha):
        argv = [str(part) for part in argv]
        require(phase in {"preflight", "train"} and
                isinstance(expected_preexec_sha, str) and
                re.fullmatch(r"[0-9a-f]{64}", expected_preexec_sha) is not None and
                self.record.get(f"{phase}_preexec_sha256") == expected_preexec_sha,
                "PHASE_PREEXEC_SHA", phase)
        preexec_path = self.run_dir / f"{phase}-preexec.json"
        require(preexec_path.parent == self.run_dir and
                preexec_path.is_file() and not preexec_path.is_symlink() and
                stat.S_ISREG(preexec_path.lstat().st_mode) and
                mode_string(preexec_path) == "0600",
                "PHASE_PREEXEC_FILE", str(preexec_path))
        raw = preexec_path.read_bytes()
        require(sha256_bytes(raw) == expected_preexec_sha,
                "PHASE_PREEXEC_SHA", str(preexec_path))
        try:
            preexec = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise Fail("BLOCKED", "PHASE_PREEXEC_JSON", type(exc).__name__)
        require(isinstance(preexec, dict), "PHASE_PREEXEC_JSON", phase)
        expected = {
            "schema": "bf16-modal-phase-preexec-v1", "verdict": "PHASE_PREEXEC_PASS",
            "phase": phase, "integration_head": self.worktree["head"],
            "review_path": str(Path(self.payload["review_path"]).resolve()),
            "review_sha256": self.payload["review_sha256"],
            "ruling_path": str(RULING_PATH), "ruling_sha256": RULING_SHA,
            "accounting_ruling_path": str(ACCOUNTING_RULING_PATH),
            "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
            "accounting_module_sha256": self.worktree["accounting_module_sha256"],
            "accounting_test_sha256": self.worktree["accounting_test_sha256"],
            "local_runner_sha256": self.worktree["local_runner_sha256"],
            "remote_runner_sha256": self.worktree["remote_runner_sha256"],
            "local_test_sha256": self.worktree["local_test_sha256"],
            "admission_formula": ADMISSION_FORMULA,
            "expected_training_argv_sha256": self.evidence["expected_training_argv_sha256"],
            "run_tag": self.run_tag, "app_name": self.app_name,
            "provider": "modal", "gpu": "L4",
            "sandbox_id": self.sandbox_id, "image_id": self.image_id,
            "image_digest": IMAGE_DIGEST, "image_reference": IMAGE_REFERENCE,
            "evidence_sha256": self.payload["evidence_sha256"],
            "package_sha256": self.payload["package_sha256"],
            "argv": argv, "caps": dict(CAPS), "automatic_retry": False,
            "provider_fallback": False,
        }
        for key, value in expected.items():
            require(preexec.get(key) == value, "PHASE_PREEXEC_BINDING", f"{phase}:{key}")
        result = self.transport.exec_phase(f"20-{phase}-exec", argv, timeout)
        append_deterministic_seconds(
            self, "remote_exec_seconds", "remote_exec_second_values", result["seconds"])
        return result

    def markers_or_preserve_on_error(self, result, phase, remote_path, local_path):
        try:
            return (one_marker(result, "INTEGRATED_REMOTE_VERDICT"),
                    one_marker(result, "INTEGRATED_REMOTE_RESULT_SHA256"),
                    one_marker(result, "INTEGRATED_REMOTE_BUNDLE_SHA256"))
        except Fail:
            try:
                self.transport.download(f"21-{phase}-error-download", remote_path, local_path)
            except Fail as exc:
                self.record["issues"].append({"code": "EVIDENCE_DOWNLOAD_AFTER_MARKER_FAILURE",
                                               "message": exc.code})
            raise

    def download_accounting(self, result, phase, remote_path, local_path, label):
        payload_sha = one_marker(result, "INTEGRATED_REMOTE_ACCOUNTING_SHA256")
        write_binding = one_marker(result, "INTEGRATED_REMOTE_ACCOUNTING_WRITE_BINDING")
        write_raw = one_marker(result, "INTEGRATED_REMOTE_ACCOUNTING_WRITE_SECONDS")
        exec_seconds = admission_number(result.get("seconds"),
                                        "EXTERNAL_EXEC_UNMEASURED", phase)
        require(re.fullmatch(r"[0-9a-f]{64}", payload_sha) is not None and
                re.fullmatch(r"[0-9a-f]{64}", write_binding) is not None,
                "ACCOUNTING_MARKER_SHA", phase)
        try:
            write_seconds = float(write_raw)
        except ValueError:
            blocked("ACCOUNTING_WRITE_UNMEASURED", phase)
        require(math.isfinite(write_seconds) and write_seconds >= 0,
                "ACCOUNTING_WRITE_UNMEASURED", phase)
        path = self.transport.download(label, remote_path, local_path)
        return {"path": path, "payload_sha256": payload_sha,
                "file_sha256": sha256_file(path), "write_seconds": write_seconds,
                "write_binding": write_binding, "exec_seconds": exec_seconds}

    def observe_accounting(self, phase, accounting_evidence, result_sha, bundle_sha):
        sidecar, write = load_verified_sidecar(
            accounting_evidence, phase, result_sha, bundle_sha)
        post_sidecar = post_sidecar_actual(accounting_evidence, phase, sidecar, write)
        totals = accounting_call(accounting_rule.phase_totals, sidecar, phase, write)
        observed = {
            "payload_sha256": accounting_evidence["payload_sha256"],
            "write_seconds": write,
            "B_seconds": totals["B"], "D_seconds": totals["D"],
            "O_seconds": totals["O"], "T_seconds": totals["T"],
            "remote_inclusive_seconds": totals["remote_inclusive_seconds"],
            "external_exec_seconds": float(accounting_evidence["exec_seconds"]),
            "post_sidecar_remote_seconds": post_sidecar,
            "post_sidecar_accounting": accounting_rule.EXTERNAL_POST_ACCOUNTING,
            "remote_inclusive_with_post_seconds": accounting_rule.deterministic_sum(
                (totals["remote_inclusive_seconds"], post_sidecar)),
            "timer_residual_seconds": totals["timer_residual_seconds"],
            "components": [{"name": row["name"], "class": row["class"],
                            "seconds": row["seconds"],
                            "inclusive_seconds": row["inclusive_seconds"]}
                           for row in totals["components"]],
        }
        self.record[f"{phase}_accounting_observed"] = observed
        if phase == "train":
            bound = self.preflight_verified["accounting_bound"]
            components = totals["components"]

            def inclusive_class(kind):
                return inclusive_class_seconds(components, kind)

            # Attach fail-closed raw actuals before any gate can raise.  The
            # strict reconciler below may replace these with its exact graph
            # totals, but failure evidence must never lose the four fields.
            actual_bound = copy.deepcopy(bound)
            actual_bound.update({
                "B_all": accounting_rule.deterministic_sum(
                    (bound["preflight_B_actual"], inclusive_class("B"))),
                "D_all": accounting_rule.deterministic_sum((
                    bound["outer_data_actual_seconds"],
                    bound["driver_preflight_data_actual_seconds"], inclusive_class("D"))),
                "O_all": accounting_rule.deterministic_sum((
                    bound["preflight_O_actual"], totals["O"], post_sidecar)),
            })
            remote_total = accounting_rule.deterministic_sum((
                bound["preflight_exec_seconds"], totals["remote_inclusive_seconds"], post_sidecar))
            observed.update({"B_all_actual": actual_bound["B_all"],
                             "D_all_actual": actual_bound["D_all"],
                             "O_all_actual": actual_bound["O_all"],
                             "remote_actual_total_seconds": remote_total})
            self.record["train_accounting_observed"] = observed
            actual = accounting_call(
                accounting_rule.reconcile_actual, bound, sidecar, write,
                self.evidence["expected_training_argv"], accounting_evidence.get("exec_seconds"))
            actual_bound.update({"B_all": actual["B_all_actual"],
                                 "D_all": actual["D_all_actual"],
                                 "O_all": actual["O_all_actual"]})
            require(math.isclose(actual["train_remote_inclusive_seconds"],
                                 actual["final_exec_seconds"], rel_tol=0, abs_tol=1e-9),
                    "FINAL_TIME_BINDING", "observed train wall differs from outer exec actual")
            remote_total = accounting_rule.deterministic_sum((
                bound["preflight_exec_seconds"], actual["final_exec_seconds"]))
            observed.update({"B_all_actual": actual["B_all_actual"],
                             "D_all_actual": actual["D_all_actual"],
                             "O_all_actual": actual["O_all_actual"],
                             "remote_actual_total_seconds": remote_total})
            self.record["train_accounting_observed"] = observed
            require(remote_total <= CAPS["internal_seconds"] + 1e-9 and
                    remote_total <= CAPS["function_seconds"] + 1e-9,
                    "FINAL_REMOTE_CAP", "actual combined remote duration exceeds 540/600s caps")
            local_known = admission_number(self.admission.get("modal_local_known_seconds"),
                                           "LOCAL_COMBINED_CAP", "Modal local known work")
            require(accounting_rule.deterministic_sum((local_known, remote_total)) <=
                    CAPS["local_seconds"] + 1e-9,
                    "LOCAL_COMBINED_CAP", "local known work plus actual remote exceeds 900s")
            accounting_call(accounting_rule.admission_total,
                            actual_bound, self.admission["C_seconds"])
        else:
            remote_with_post = accounting_rule.deterministic_sum(
                (totals["remote_inclusive_seconds"], post_sidecar))
            require(remote_with_post <= CAPS["internal_seconds"] + 1e-9 and
                    remote_with_post <= CAPS["function_seconds"] + 1e-9,
                    "PHASE_REMOTE_CAP", f"{phase} actual remote duration exceeds caps")
        return observed

    def preflight(self):
        self.preflight_started_local = time.monotonic()
        argv = self.preflight_argv()
        _, preexec_sha = self.write_phase_preexec("preflight", argv)
        self.preflight_preexec_sha = preexec_sha
        self.record["preflight_preexec_sha256"] = preexec_sha
        result = self.execute_phase("preflight", argv, min(CAPS["function_seconds"], self.remaining()),
                                    expected_preexec_sha=preexec_sha)
        local_bundle = self.run_dir / "downloads" / "preflight.tar.gz"
        verdict, result_sha, bundle_sha = self.markers_or_preserve_on_error(
            result, "preflight", REMOTE_PREFLIGHT, local_bundle)
        collection_started = time.monotonic()
        bundle = self.transport.download("21-preflight-download", REMOTE_PREFLIGHT, local_bundle)
        accounting_evidence = self.download_accounting(
            result, "preflight", REMOTE_PREFLIGHT_ACCOUNTING,
            self.run_dir / "downloads" / "preflight-accounting.json",
            "21-preflight-accounting-download")
        self.observe_accounting("preflight", accounting_evidence, result_sha, bundle_sha)
        remote_record, _ = verify_bundle_files(
            bundle, self.run_dir / "verify-preflight-raw", "preflight-result.json",
            result_sha, bundle_sha)
        require(not result["timed_out"] and result["returncode"] == 0 and
                verdict == "PASS_PREFLIGHT" and remote_record.get("verdict") == "PASS_PREFLIGHT",
                "REMOTE_PREFLIGHT_FAILED", json.dumps(remote_record.get("issues", [])))
        require(one_marker(result, "INTEGRATED_REMOTE_RECONCILIATION") == "LOCAL_REQUIRED",
                "REMOTE_RECONCILIATION_BINDING", "preflight finalization did not defer to local reconciliation")
        verified = verify_preflight_bundle(
            bundle, self.run_dir / "verify-preflight", result_sha, bundle_sha,
            self.evidence, self.payload["evidence_sha256"], self.evidence_path,
            self.authority, self.worktree, self.sandbox_id, self.image_id,
            accounting_evidence)
        require(result_sha == verified["preflight_sha256"],
                "PREFLIGHT_RESULT_BINDING", "marker and replayed preflight SHA differ")
        collection_seconds = time.monotonic() - collection_started
        self.record["preflight_local_collection_seconds"] = collection_seconds
        local_elapsed = time.monotonic() - self.started
        bound = verified["accounting_bound"]
        remote_measured = bound["preflight_exec_seconds"]
        # remote_measured is the externally measured Sandbox.exec wall.  Local
        # collection/verification outside that exec is recorded separately under
        # local=900, so the exec interval is never double-counted or used for C.
        local_known = max(0.0, local_elapsed - remote_measured)
        c_seconds, residual = modal_c_reserve(bound["C_timer_residual_bound"])
        total = accounting_call(accounting_rule.admission_total, bound, c_seconds)
        gpu_uuid = verified["runtime_identity"]["hardware"]["uuid"]
        self.admission = {
            "formula": ADMISSION_FORMULA, "gate": "PASS", "provider": "modal",
            "B_all": bound["B_all"], "D_all": bound["D_all"], "O_all": bound["O_all"],
            "C_seconds": c_seconds, "total_seconds": total,
            "accounting_bound_sha256": verified["accounting_bound_sha256"],
            "expected_train_components_sha256": combined_sha(bound["expected_train_components"]),
            "C_timer_residual_bound": bound["C_timer_residual_bound"],
            "C_measurement": ADMISSION_C_MEASUREMENT, "C_formula": MODAL_C_FORMULA,
            "modal_local_known_seconds": local_known,
            "modal_residual_seconds": residual,
            "preflight_exec_seconds": bound["preflight_exec_seconds"],
            "preflight_post_sidecar_seconds": bound["preflight_post_sidecar_seconds"],
            "post_sidecar_bound": bound["post_sidecar_bound"],
            "remote_measured_seconds": remote_measured,
            "sandbox_id": self.sandbox_id, "image_id": self.image_id, "gpu_uuid": gpu_uuid,
            "cross_provider_timing_claim": False, "timing_claim": False,
        }
        self.preflight_verified = verified
        self.pretraining_record = {
            "schema": "bf16-modal-pretraining-verification-v1", "verdict": "PASS",
            "preflight_sha256": verified["preflight_sha256"],
            "preflight_result_sha256": result_sha, "preflight_bundle_sha256": bundle_sha,
            "preflight_bundle_bytes": verified["preflight_bundle_bytes"],
            "preflight_accounting_sha256": verified["accounting_sidecar_sha256"],
            "preflight_accounting_file_sha256": verified["accounting_sidecar_file_sha256"],
            "preflight_accounting_write_seconds": verified["accounting_write_seconds"],
            "preflight_accounting_write_binding": verified["accounting_write_binding"],
            "preflight_exec_seconds": self.admission["preflight_exec_seconds"],
            "preflight_post_sidecar_seconds": self.admission["preflight_post_sidecar_seconds"],
            "post_sidecar_bound": self.admission["post_sidecar_bound"],
            "accounting_bound_sha256": verified["accounting_bound_sha256"],
            "expected_train_components_sha256": combined_sha(bound["expected_train_components"]),
            "accounting_bound": bound,
            "go_sha256": verified["go_sha256"], "binaries": verified["binaries"],
            "runtime_identity": verified["runtime_identity"],
            "integration_head": self.worktree["head"], "review_sha256": self.payload["review_sha256"],
            "ruling_sha256": RULING_SHA,
            "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
            "accounting_module_sha256": self.worktree["accounting_module_sha256"],
            "sandbox_id": self.sandbox_id, "image_id": self.image_id,
            "image_digest": IMAGE_DIGEST, "image_reference": IMAGE_REFERENCE, "gpu_uuid": gpu_uuid,
            "expected_training_argv": self.evidence["expected_training_argv"],
            "expected_training_argv_sha256": self.evidence["expected_training_argv_sha256"],
            "admission": self.admission, "raw_metric_strings_included": False,
            "metric_hash_recompute_limitation": "Driver-computed aggregate metric hashes are bound and compared; raw marker strings are not included.",
        }
        atomic_json(self.run_dir / "pretraining-verification.json", self.pretraining_record)
        self.record["pretraining_verification_sha256"] = sha256_file(
            self.run_dir / "pretraining-verification.json")
        self.record["admission"] = self.admission
        self.record["preflight"] = {
            "verdict": "PASS_PREFLIGHT", "result_sha256": result_sha, "bundle_sha256": bundle_sha,
            "go_sha256": verified["go_sha256"],
            "binary_sha256": {p: row["sha256"] for p, row in verified["binaries"].items()},
            "gpu_uuid": gpu_uuid, "fingerprint_sha256": verified["runtime_identity"]["fingerprint_sha256"],
            "remote_measured_seconds": remote_measured, "local_elapsed_seconds": local_elapsed,
            "local_known_seconds": local_known, "residual_seconds": residual,
            "accounting_bound_sha256": verified["accounting_bound_sha256"],
            "accounting_sidecar_sha256": verified["accounting_sidecar_sha256"],
        }
        self.spend_check("02-budget-after-preflight")

    def remaining_remote_budget(self):
        require(self.preflight_started_local is not None, "TRAIN_BUDGET", "preflight not started")
        return accounting_call(
            accounting_rule.combined_remote_remaining,
            self.preflight_verified["accounting_bound"],
            self.admission["modal_local_known_seconds"], CAPS)

    def train_argv(self, remaining, admission_sha):
        verified = self.preflight_verified
        return ["--phase", "train", "--evidence-json", REMOTE_EVIDENCE,
                "--evidence-sha256", self.payload["evidence_sha256"],
                "--admission-json", REMOTE_ADMISSION, "--admission-sha256", admission_sha,
                "--workdir", REMOTE_ROOT, "--bundle", REMOTE_FINAL,
                "--preflight-sha256", verified["preflight_sha256"],
                "--go-sha256", verified["go_sha256"],
                "--fp32-sha256", verified["binaries"]["fp32"]["sha256"],
                "--bf16-sha256", verified["binaries"]["bf16"]["sha256"],
                "--remaining-seconds", f"{remaining:.6f}",
                "--sandbox-id", self.sandbox_id, "--image-id", self.image_id]

    def train_preexec(self):
        self.spend_check("03-budget-before-train")
        verified = self.preflight_verified
        remaining = self.remaining_remote_budget()
        require(remaining >= 4 * CAPS["per_process_seconds"] + 30.0,
                "TRAIN_BUDGET_INSUFFICIENT", f"remaining_seconds={remaining:.3f}")
        total = accounting_call(accounting_rule.admission_total,
                                verified["accounting_bound"], self.admission["C_seconds"])
        require(math.isclose(total, float(self.admission["total_seconds"]),
                             rel_tol=0, abs_tol=1e-6),
                "ADMISSION_GATE_FAILED", "stored admission total differs from recomputation")
        require(self.transport.poll("22-stage-b-poll") is None,
                "MODAL_SANDBOX_RECYCLED", self.sandbox_id)
        uuid = self.admission["gpu_uuid"]  # Live UUID is re-proven inside the train exec.
        remaining = self.remaining_remote_budget()
        require(remaining >= 4 * CAPS["per_process_seconds"] + 5.0,
                "TRAIN_BUDGET_INSUFFICIENT", f"remaining_seconds={remaining:.3f}")
        admission_record = copy.deepcopy(self.pretraining_record)
        admission_record.update({"stage_b_transport_verified": True,
                                 "stage_b_sandbox_id": self.sandbox_id,
                                 "stage_b_image_id": self.image_id,
                                 "stage_b_gpu_uuid": uuid})
        admission_path = self.run_dir / "stage-b-admission.json"
        atomic_json(admission_path, admission_record)
        admission_sha = sha256_file(admission_path)
        # The upload is deliberately after all budget/admission/UUID gates.
        self.transport.upload("23-admission-upload", admission_path, REMOTE_ADMISSION, admission_sha)
        self.spend_check("04-budget-after-admission-upload")
        verified["admission_upload_record"] = admission_record
        verified["admission_upload_sha256"] = admission_sha
        remaining = self.remaining_remote_budget()
        require(remaining >= 4 * CAPS["per_process_seconds"] + 5.0,
                "TRAIN_BUDGET_INSUFFICIENT", f"remaining_seconds={remaining:.3f}")
        argv = self.train_argv(remaining, admission_sha)
        extra = {"remaining_seconds": remaining,
                 "remote_budget_basis": ("external Sandbox.exec wall actuals; "
                                          "local work outside exec excluded"),
                 "admission_sha256": admission_sha,
                 "admission_upload_remote": REMOTE_ADMISSION,
                 "stage_b_gpu_uuid": uuid,
                 "remote_seconds_before_train": self.remote_exec_seconds}
        preexec_path, preexec_sha = self.write_phase_preexec("train", argv, extra)
        self.train_preexec_record = load_json(preexec_path)
        self.train_preexec_sha = preexec_sha
        self.record["train_preexec_sha256"] = preexec_sha
        self.record["admission_upload_sha256"] = admission_sha
        self.record["train_budget"] = {"remaining_seconds": remaining,
                                       "preflight_exec_seconds":
                                           verified["accounting_bound"]["preflight_exec_seconds"],
                                       "preflight_remote_inclusive_seconds":
                                           verified["accounting_bound"]["preflight_remote_inclusive_seconds"],
                                       "remote_seconds_before_train": self.remote_exec_seconds}
        return argv, remaining

    def train(self):
        argv, remaining = self.train_preexec()
        result = self.execute_phase("train", argv, remaining,
                                    expected_preexec_sha=self.train_preexec_sha)
        local_bundle = self.run_dir / "downloads" / "final.tar.gz"
        verdict, result_sha, bundle_sha = self.markers_or_preserve_on_error(
            result, "train", REMOTE_FINAL, local_bundle)
        bundle = self.transport.download("21-train-download", REMOTE_FINAL, local_bundle)
        mismatch = remote_bound_mismatch_from_bundle(bundle, result_sha)
        if mismatch is not None:
            self.record["remote_admission_bound_mismatch"] = mismatch
        accounting_evidence = self.download_accounting(
            result, "train", REMOTE_FINAL_ACCOUNTING,
            self.run_dir / "downloads" / "final-accounting.json",
            "21-train-accounting-download")
        self.observe_accounting("train", accounting_evidence, result_sha, bundle_sha)
        remote_record, _ = verify_bundle_files(
            bundle, self.run_dir / "verify-final-raw", "result.json", result_sha, bundle_sha)
        require(not result["timed_out"] and result["returncode"] == 0 and
                verdict == PENDING_TRAIN_VERDICT and
                remote_record.get("verdict") == PENDING_TRAIN_VERDICT,
                "REMOTE_TRAIN_FAILED", json.dumps(remote_record.get("issues", [])))
        verified = verify_final_bundle(
            bundle, self.run_dir / "verify-final", result_sha, bundle_sha,
            self.evidence, self.authority, self.worktree, self.preflight_verified,
            self.sandbox_id, self.image_id, accounting_evidence)
        require(one_marker(result, "INTEGRATED_REMOTE_RECONCILIATION") == "LOCAL_REQUIRED",
                "REMOTE_RECONCILIATION_BINDING", "remote finalization did not defer to local reconciliation")
        local_reconciliation_sha = combined_sha(verified["accounting_actual"])
        budget_after = budget_snapshot(self.log_dir, "97-budget-after-train", enforce=False)
        self.require_budget_snapshot_fresh(budget_after)
        self.budget_after = budget_after
        self.record["budget_after"] = self.budget_after
        self.reconcile_final_spend()
        self.record["final"] = {
            "verdict": "PASS", "result_sha256": result_sha, "bundle_sha256": bundle_sha,
            "records_completed": 4, "training_processes_executed": 4,
            "output_checkpoints": [row["output_checkpoint"] for row in verified["repeats"]],
            "metric_sha256": [row["metric_sha256"] for row in verified["repeats"]],
            "local_exec_wall_seconds": result["seconds"],
            "preflight_outer_exec_seconds": verified["preflight_outer_exec_seconds"],
            "train_outer_exec_seconds": verified["train_outer_exec_seconds"],
            "remote_actual_total_seconds": verified["remote_actual_total_seconds"],
            "accounting_actual_total_seconds": verified["accounting_actual_total_seconds"],
            "accounting_actual": verified["accounting_actual"],
            "local_reconciliation_sha256": local_reconciliation_sha,
            "accounting_sidecar_sha256": verified["accounting_sidecar_sha256"],
        }
        self.record["verdict"] = "PASS"
        self.record["complete"] = True

    def poll_cleanup(self):
        timeout = float(CLEANUP_POLL_TIMEOUT_SECONDS)
        interval = float(CLEANUP_POLL_INTERVAL_SECONDS)
        require(math.isfinite(timeout) and timeout > 0 and
                math.isfinite(interval) and interval > 0,
                "CLEANUP_POLL_CONFIG", "positive finite timeout/interval required")
        deadline = time.monotonic() + timeout
        max_attempts = max(1, int(math.ceil(timeout / interval)) + 1)
        require(max_attempts <= 1000, "CLEANUP_POLL_CONFIG", "attempt bound exceeded")
        last_snapshot = None
        for attempt in range(max_attempts):
            if time.monotonic() >= deadline:
                break
            self.record["cleanup_poll_attempts"] = self.record.get("cleanup_poll_attempts", 0) + 1
            snapshot = self.modal_preflight(f"99-post-cleanup-poll-{attempt:02d}",
                                            allow_nonzero=True, deadline=deadline)
            require(isinstance(snapshot, dict) and
                    isinstance(snapshot.get("active_compute_apps"), int) and
                    not isinstance(snapshot.get("active_compute_apps"), bool) and
                    snapshot["active_compute_apps"] >= 0 and
                    isinstance(snapshot.get("active_containers"), int) and
                    not isinstance(snapshot.get("active_containers"), bool) and
                    snapshot["active_containers"] >= 0,
                    "MODAL_POST_CLEANUP_SNAPSHOT", "invalid cleanup snapshot")
            last_snapshot = snapshot
            if time.monotonic() > deadline:
                break
            if snapshot["active_compute_apps"] == 0 and snapshot["active_containers"] == 0:
                return snapshot
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(interval, remaining))
        raise Fail("BLOCKED", "MODAL_POST_CLEANUP_FAILED", json.dumps({
            "error": "PERSISTENT_NONZERO_OR_DEADLINE",
            "timeout_seconds": timeout, "max_attempts": max_attempts,
            "last_snapshot": last_snapshot,
        }, sort_keys=True, allow_nan=False))

    def final_resource_gate(self, budget_after):
        self.record["final_resource_gate_attempts"] = \
            self.record.get("final_resource_gate_attempts", 0) + 1
        evidence = {"evaluated": False, "issues": [],
                    "budget_after": copy.deepcopy(budget_after) if budget_after is not None else None}
        self.record["final_resource_gate"] = evidence
        try:
            snapshot = self.modal_preflight(
                "99-final-resource-gate", allow_nonzero=True,
                deadline=self.started + CAPS["local_seconds"])
        except Fail as exc:
            evidence.update({"reason": exc.code, "message": exc.message})
            raise
        except Exception as exc:
            evidence["reason"] = type(exc).__name__
            raise
        evidence["evaluated"] = True
        evidence["modal"] = copy.deepcopy(snapshot)
        issues = evidence["issues"]
        if budget_after is None:
            issues.append({"code": "FINAL_BUDGET_AFTER_MISSING",
                           "message": "fresh post-cleanup budget snapshot missing"})
        else:
            live = budget_after.get("live_containers") if isinstance(budget_after, dict) else None
            if not isinstance(live, int) or isinstance(live, bool) or live < 0:
                issues.append({"code": "FINAL_BUDGET_SNAPSHOT",
                               "message": "invalid final live_containers"})
            elif live != 0:
                issues.append({"code": "MODAL_FINAL_LIVE_CONTAINERS",
                               "message": "final live_containers must be zero", "count": live})
        counts_valid = (isinstance(snapshot, dict) and all(
            isinstance(snapshot.get(key), int) and not isinstance(snapshot.get(key), bool) and
            snapshot[key] >= 0 for key in ("active_compute_apps", "active_containers")))
        if not counts_valid:
            issues.append({"code": "MODAL_FINAL_RESOURCE_SNAPSHOT",
                           "message": "invalid final app/container snapshot"})
        else:
            for key, code in (("active_compute_apps", "MODAL_FINAL_ACTIVE_APPS"),
                              ("active_containers", "MODAL_FINAL_ACTIVE_CONTAINERS")):
                if snapshot[key] != 0:
                    issues.append({"code": code, "message": key + " must be zero",
                                   "count": snapshot[key]})
            unknown = snapshot.get("unknown_app_states", snapshot.get("unknown_states", []))
            if unknown:
                issues.append({"code": "MODAL_FINAL_UNKNOWN_APP_STATE",
                               "message": "unknown final app state"})
        if issues:
            raise Fail("BLOCKED", "MODAL_FINAL_RESOURCE_GATE_FAILED",
                       json.dumps({"issues": issues}, sort_keys=True, allow_nan=False))
        return evidence

    def cleanup(self):
        started = time.monotonic()
        cleanup_issues = []
        if self.transport is not None:
            try:
                self.transport.terminate()
            except Exception as exc:
                cleanup_issues.append({"code": "MODAL_TERMINATE_FAILED",
                                       "message": type(exc).__name__})
            if self.transport.sandbox_id is not None:
                try:
                    self.poll_cleanup()
                except Fail as exc:
                    cleanup_issues.append({"code": "MODAL_POST_CLEANUP_FAILED",
                                           "message": exc.message, "reason": exc.code})
                except Exception as exc:
                    cleanup_issues.append({"code": "MODAL_POST_CLEANUP_FAILED",
                                           "message": type(exc).__name__})
        if self.lock_fd is not None:
            descriptor = self.lock_fd
            self.lock_fd = None
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            except Exception as exc:
                cleanup_issues.append({"code": "GPU_LOCK_RELEASE_ERROR",
                                       "message": type(exc).__name__})
            finally:
                try:
                    os.close(descriptor)
                except OSError as exc:
                    cleanup_issues.append({"code": "GPU_LOCK_CLOSE_ERROR",
                                           "message": type(exc).__name__})
                print(f"GPU_LOCK_RELEASED={LOCK_PATH}", flush=True)
        if cleanup_issues:
            self.record["issues"].extend(cleanup_issues)
            self.record["verdict"] = "BLOCKED"
            self.record["complete"] = False
        self.record["cleanup_seconds"] = time.monotonic() - started

    def run(self):
        try:
            self.prechecks()
            self.create_and_upload()
            self.spend_check("01-budget-before-preflight")
            self.preflight()
            self.train()
        except Fail as exc:
            self.record["verdict"] = exc.verdict
            self.record["issues"].append({"code": exc.code, "message": exc.message})
        except Exception as exc:
            self.record["verdict"] = "BLOCKED"
            self.record["issues"].append({"code": "LOCAL_INTERNAL_ERROR",
                                           "message": type(exc).__name__})
        finally:
            post_cleanup_started = time.monotonic()
            self.record.setdefault("cleanup_poll_attempts", 0)
            self.record.setdefault("final_resource_gate_attempts", 0)
            self.cleanup()
            final_refresh_started = time.monotonic()
            final_budget_after = None
            if self.budget_before is not None:
                # Train-time reconciliation is intermediate evidence only.  Always
                # refresh after cleanup so its spend cannot be omitted, while
                # preserving any earlier snapshot and its disagreement.
                if self.budget_after is not None:
                    self.record["pre_cleanup_budget_after"] = copy.deepcopy(self.budget_after)
                    if "spend_reconciliation" in self.record:
                        self.record["pre_cleanup_spend_reconciliation"] = copy.deepcopy(
                            self.record["spend_reconciliation"])
                try:
                    budget_after = budget_snapshot(
                        self.log_dir, "98-budget-after", enforce=False)
                    self.require_budget_snapshot_fresh(budget_after)
                    self.budget_after = budget_after
                    self.record["budget_after"] = self.budget_after
                    final_budget_after = budget_after
                    self.reconcile_final_spend()
                except Fail as exc:
                    self.record["issues"].append({"code": exc.code, "message": exc.message})
                    self.record["verdict"] = exc.verdict
                    self.record["complete"] = False
                except Exception as exc:
                    self.record["issues"].append({"code": "BUDGET_AFTER_FAILED",
                                                   "message": type(exc).__name__})
                    self.record["verdict"] = "BLOCKED"
                    self.record["complete"] = False
                try:
                    self.final_resource_gate(final_budget_after)
                except Fail as exc:
                    details = copy.deepcopy(self.record.get("final_resource_gate", {}).get(
                        "issues", []))
                    reason = details[0].get("code", exc.code) if details else exc.code
                    issue = {"code": "MODAL_FINAL_RESOURCE_GATE_FAILED",
                             "message": exc.message, "reason": reason}
                    if details:
                        issue["details"] = details
                    self.record["issues"].append(issue)
                    self.record["verdict"] = "BLOCKED"
                    self.record["complete"] = False
                except Exception as exc:
                    self.record["issues"].append({
                        "code": "MODAL_FINAL_RESOURCE_GATE_FAILED",
                        "message": type(exc).__name__})
                    self.record["verdict"] = "BLOCKED"
                    self.record["complete"] = False
            else:
                self.record["final_resource_gate"] = {
                    "evaluated": False, "reason": "BUDGET_BASELINE_MISSING", "issues": []}
                self.record["issues"].append({
                    "code": "MODAL_FINAL_RESOURCE_GATE_FAILED",
                    "reason": "BUDGET_BASELINE_MISSING",
                    "message": "final resource gate requires a budget baseline"})
                self.record["verdict"] = "BLOCKED"
                self.record["complete"] = False
            self.record["final_refresh_seconds"] = time.monotonic() - final_refresh_started
            self.record["post_cleanup_seconds"] = time.monotonic() - post_cleanup_started
            self.record["remote_exec_seconds_observed"] = self.remote_exec_seconds
            self.record["transfer_seconds_observed"] = self.transfer_seconds
            provider_calls = self.record.get("provider_calls", [])
            self.record["provider_call_count"] = len(provider_calls)
            self.record["provider_call_seconds_total"] = provider_call_seconds_total(provider_calls)
            local_seconds = time.monotonic() - self.started
            self.record["local_seconds"] = local_seconds
            cleanup_seconds = self.record.get("cleanup_seconds", 0.0)
            cleanup_attempts = self.record.get("cleanup_poll_attempts", 0)
            final_attempts = self.record.get("final_resource_gate_attempts", 0)
            component_seconds = cleanup_seconds + self.record["final_refresh_seconds"]
            post_residual = self.record["post_cleanup_seconds"] - component_seconds
            local_residual = local_seconds - self.record["post_cleanup_seconds"]
            durations = (cleanup_seconds, self.record["final_refresh_seconds"],
                         self.record["post_cleanup_seconds"], local_seconds, component_seconds)
            durations_valid = all(
                isinstance(value, (int, float)) and not isinstance(value, bool) and
                math.isfinite(float(value)) and value >= 0 for value in durations)
            attempts_valid = all(type(value) is int and value >= 0
                                 for value in (cleanup_attempts, final_attempts))
            evidence_valid = (durations_valid and attempts_valid and
                              math.isfinite(post_residual) and math.isfinite(local_residual) and
                              post_residual >= -1e-9 and local_residual >= -1e-9)
            within_cap = not local_cap_exceeded(local_seconds)
            self.record["local_cap_evidence"] = {
                "scope": "LOCAL_WALL_TIME_ONLY__REMOTE_B_D_O_GRAPH_UNCHANGED",
                "cleanup_seconds": cleanup_seconds,
                "final_refresh_seconds": self.record["final_refresh_seconds"],
                "cleanup_plus_final_refresh_seconds": component_seconds,
                "post_cleanup_seconds": self.record["post_cleanup_seconds"],
                "post_cleanup_residual_seconds": post_residual,
                "local_seconds": local_seconds,
                "local_residual_seconds": local_residual,
                "local_cap_seconds": CAPS["local_seconds"],
                "cleanup_poll_attempts": cleanup_attempts,
                "final_resource_gate_attempts": final_attempts,
                "total_post_cleanup_attempts": (cleanup_attempts + final_attempts
                                                 if attempts_valid else None),
                "evidence_valid": evidence_valid,
                "within_local_cap": within_cap,
            }
            if not evidence_valid:
                self.record["issues"].append({
                    "code": "LOCAL_CAP_EVIDENCE",
                    "message": json.dumps({
                        "post_residual": _nonfinite_text(post_residual),
                        "local_residual": _nonfinite_text(local_residual)},
                        sort_keys=True, allow_nan=False)})
                self.record["verdict"] = "BLOCKED"
                self.record["complete"] = False
            if not within_cap:
                self.record["issues"].append({"code": "LOCAL_CAP_EXCEEDED",
                                               "message": str(local_seconds)})
                self.record["verdict"] = "BLOCKED"
                self.record["complete"] = False
            self.record, nonfinite_paths = _sanitize_nonfinite_evidence(self.record)
            if nonfinite_paths:
                self.record["issues"].append({
                    "code": "NONFINITE_EVIDENCE",
                    "message": json.dumps({"paths": sorted(nonfinite_paths)}, sort_keys=True)})
                self.record["verdict"] = "BLOCKED"
                self.record["complete"] = False
                if "local_cap_evidence" in self.record:
                    self.record["local_cap_evidence"]["evidence_valid"] = False
            if not self.result_path.exists():
                atomic_json(self.result_path, self.record)
            print(f"INTEGRATED_LOCAL_VERDICT={self.record['verdict']}", flush=True)
            print(f"EXECUTION_RESULT_SHA256={sha256_file(self.result_path)}", flush=True)
        return 0 if self.record["verdict"] == "PASS" else 2 if self.record["verdict"] == "ISSUES" else 3


def prepare_command(args):
    modal = validate_modal_python()
    require(modal is not None, "MODAL_SDK_MISSING", "Modal SDK import failed")
    run_dir = Path(args.run_dir)
    require(run_dir.parent == LOG_ROOT and run_dir.name.startswith("bf16-modal-") and
            not run_dir.exists() and not run_dir.is_symlink(), "PREPARE_RUN_DIR", str(run_dir))
    worktree = validate_worktree()
    authority = validate_authority()
    review = validate_review(args.review_json, args.review_sha256, worktree)
    require(review["verdict"] == "PASS", "REVIEW_VERDICT", "independent PASS required")
    built = build_package(run_dir, worktree, authority, args.review_sha256)
    run_tag = "pod-arch-bf16-" + uuid.uuid4().hex[:12]
    app_name = "m5-" + run_tag
    preexec = {
        "schema": "bf16-modal-preexec-v1",
        "status": "PREEXEC_COMPLETE__EXACT_LAUNCH_RECORD_REQUIRED",
        "integration_head": worktree["head"], "worktree": str(ROOT),
        "run_tag": run_tag, "app_name": app_name,
        "review_path": str(Path(args.review_json).resolve()),
        "review_sha256": args.review_sha256,
        "ruling_path": str(RULING_PATH), "ruling_sha256": RULING_SHA,
        "accounting_ruling_path": str(ACCOUNTING_RULING_PATH),
        "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
        "accounting_module_sha256": worktree["accounting_module_sha256"],
        "accounting_test_sha256": worktree["accounting_test_sha256"],
        "admission_formula": ADMISSION_FORMULA, "C_measurement": ADMISSION_C_MEASUREMENT,
        "C_formula": MODAL_C_FORMULA,
        "local_runner_sha256": worktree["local_runner_sha256"],
        "remote_runner_sha256": worktree["remote_runner_sha256"],
        "local_test_sha256": worktree["local_test_sha256"],
        "matcher_sha256": MATCHER_SHA, "matcher_tests_sha256": MATCHER_TEST_SHA,
        "driver_sha256": DRIVER_SHA, "pinned_runner_sha256": PINNED_RUNNER_SHA,
        "proposal_doc_sha256": PROPOSAL_DOC_SHA, "plan_sha256": PLAN_SHA,
        "stage0_record_sha256": STAGE0_RECORD_SHA,
        "matcher_proposal_sha256": MATCHER_PROPOSAL_SHA,
        "matcher_review_sha256": MATCHER_REVIEW_SHA,
        "source_commits": {"fp32": FP32_COMMIT, "bf16": BF16_COMMIT},
        "source_file_maps": copy.deepcopy(authority["source_file_maps"]),
        "data_manifest_sha256": MANIFEST_SHA,
        "data_files": copy.deepcopy(authority["manifest"]["files"]),
        "init_checkpoint_sha256": INIT_SHA, "checkpoint_identity_sha256": CHECKPOINT_IDENTITY,
        "evidence_path": str(built["evidence_path"]), "evidence_sha256": built["evidence_sha256"],
        "package_path": str(built["tarball"]), "package_sha256": built["tarball_sha256"],
        "package_bytes": built["tarball_bytes"],
        "package_files_sha256": built["package_files_sha256"],
        "expected_training_argv": built["evidence"]["expected_training_argv"],
        "expected_training_argv_sha256": built["evidence"]["expected_training_argv_sha256"],
        "remote_paths": copy.deepcopy(REMOTE_PATHS), "caps": dict(CAPS), "usd_cap": USD_CAP,
        "image_digest": IMAGE_DIGEST, "image_reference": IMAGE_REFERENCE,
        "image_platform": IMAGE_PLATFORM, "image_apt_packages": list(IMAGE_APT_PACKAGES),
        "modal_sdk_version": MODAL_SDK_VERSION,
        "dynamic_identity_rule": "Actual Modal image/Sandbox object IDs are recorded and hash-bound in each phase preexec before that exec.",
        "automatic_retry": False, "provider_fallback": False,
        "od_training": False, "pmc_used": False, "fp8_used": False,
        "quality_claim": False, "timing_claim": False, "readiness_claim": False,
        "cross_provider_claim": False, "aggregate_only": True, "raw_content_included": False,
    }
    preexec_path = run_dir / "preexec.json"
    atomic_json(preexec_path, preexec)
    preexec_sha = sha256_file(preexec_path)
    launch_path = run_dir / "launch.json"
    payload = {
        "run_dir": str(run_dir), "preexec_path": str(preexec_path), "preexec_sha256": preexec_sha,
        "python_executable": sys.executable, "python_sha256": sha256_file(Path(sys.executable).resolve()),
        "integration_head": worktree["head"],
        "local_runner_sha256": worktree["local_runner_sha256"],
        "remote_runner_sha256": worktree["remote_runner_sha256"],
        "local_test_sha256": worktree["local_test_sha256"],
        "accounting_module_sha256": worktree["accounting_module_sha256"],
        "accounting_test_sha256": worktree["accounting_test_sha256"],
        "review_path": preexec["review_path"], "review_sha256": args.review_sha256,
        "ruling_path": str(RULING_PATH), "ruling_sha256": RULING_SHA,
        "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
        "evidence_path": str(built["evidence_path"]), "evidence_sha256": built["evidence_sha256"],
        "package_path": str(built["tarball"]), "package_sha256": built["tarball_sha256"],
        "package_bytes": built["tarball_bytes"], "run_tag": run_tag, "app_name": app_name,
        "remote_paths": copy.deepcopy(REMOTE_PATHS), "caps": dict(CAPS),
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    payload_sha = combined_sha(payload)
    execute_argv = full_shell_argv(["--execute", "--launch", str(launch_path),
                                    "--launch-sha256", payload_sha])
    atomic_json(launch_path, {"schema": "bf16-modal-launch-v1",
                              "payload": payload, "execute_argv": execute_argv})
    print(f"PREEXEC_PATH={preexec_path}", flush=True)
    print(f"PREEXEC_SHA256={preexec_sha}", flush=True)
    print(f"LAUNCH_PATH={launch_path}", flush=True)
    print(f"LAUNCH_FILE_SHA256={sha256_file(launch_path)}", flush=True)
    print(f"LAUNCH_PAYLOAD_SHA256={payload_sha}", flush=True)
    print("EXECUTE_ARGV=" + json.dumps(execute_argv), flush=True)
    return 0


def early_failure(args, exc):
    try:
        launch_path = Path(args.launch)
        require(launch_path.is_file() and not launch_path.is_symlink() and
                mode_string(launch_path) == "0600", "LAUNCH_FILE", str(launch_path))
        raw = launch_path.read_bytes()
        try:
            launch = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as nested:
            raise Fail("BLOCKED", "LAUNCH_JSON", type(nested).__name__)
        require(isinstance(launch, dict) and launch.get("schema") == "bf16-modal-launch-v1" and
                isinstance(launch.get("payload"), dict), "LAUNCH_SCHEMA", "launch record")
        payload = launch["payload"]
        require(isinstance(args.launch_sha256, str) and
                re.fullmatch(r"[0-9a-f]{64}", args.launch_sha256) is not None and
                combined_sha(payload) == args.launch_sha256,
                "LAUNCH_PAYLOAD_SHA", "launch payload hash mismatch")
        authenticate_full_shell_argv(launch.get("execute_argv"))
        run_dir = Path(payload["run_dir"])
        require(run_dir.parent == LOG_ROOT and run_dir.name.startswith("bf16-modal-") and
                run_dir.is_dir() and not run_dir.is_symlink() and
                mode_string(run_dir) == "0700" and launch_path.parent == run_dir,
                "EARLY_RUN_DIR", str(run_dir))
        path = run_dir / "execution-result.json"
        require(not path.exists() and not path.is_symlink(),
                "EXECUTION_RESULT_EXISTS", str(path))
        atomic_json(path, {"schema": RESULT_SCHEMA, "verdict": exc.verdict,
                           "complete": False,
                           "issues": [{"code": exc.code, "message": exc.message}],
                           "aggregate_only": True, "raw_content_included": False,
                           "automatic_retry": False, "provider_fallback": False,
                           "launch_path": str(args.launch)})
        print(f"EXECUTION_RESULT_SHA256={sha256_file(path)}", flush=True)
    except Exception as nested:
        print(f"EARLY_EVIDENCE_WRITE_ERROR={type(nested).__name__}", file=sys.stderr, flush=True)
    print(f"INTEGRATED_LOCAL_VERDICT={exc.verdict} CODE={exc.code}", flush=True)
    return 2 if exc.verdict == "ISSUES" else 3


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--run-dir")
    parser.add_argument("--review-json")
    parser.add_argument("--review-sha256")
    parser.add_argument("--launch")
    parser.add_argument("--launch-sha256")
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        require(args.prepare != args.execute, "MODE", "choose exactly one of --prepare/--execute")
        if args.prepare:
            require(all((args.run_dir, args.review_json, args.review_sha256)),
                    "PREPARE_ARGS", "run dir and independent review are required")
            return prepare_command(args)
        require(args.launch and args.launch_sha256,
                "EXECUTE_ARGS", "launch record and payload SHA required")
        modal = validate_modal_python()
        launcher = Launcher(args.launch, args.launch_sha256, modal_module=modal)
        return launcher.run()
    except Fail as exc:
        if args.execute and args.launch:
            return early_failure(args, exc)
        print(f"INTEGRATED_PREPARE_BLOCKED={exc.code}: {exc.message}", file=sys.stderr, flush=True)
        return 3
    except Exception as exc:
        if args.execute and args.launch:
            return early_failure(args, Fail("BLOCKED", "LOCAL_INTERNAL_ERROR", type(exc).__name__))
        print(f"INTEGRATED_LOCAL_EXCEPTION={type(exc).__name__}", file=sys.stderr, flush=True)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
