#!/usr/bin/env python3
"""Exact-SHA runner for the synthetic raw-LM data-path package.

No execution is authorized by the source package itself. The runner requires a
separate lead GO, exact argv, external memory/swap scope, and absent outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import stat
import subprocess
import sys
import time

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
BASE_HEAD = "7ff0ae2f65166fdba1440686c8be5472fc279bf3"
FIX_PARENT_HEAD = "08703d4f64a4516783af5c7ce0c7d9bb15645d6e"
RULING_SHA256 = "5a96772b5c97198fdb75b59cf9dc63137bdba177d3795948ffa5201b2f0fda80"
PREREG_SCHEMA = "pod-oov-stage1-rawlm-data-path-prereg-v1"
RESULT_SCHEMA = "pod-oov-stage1-rawlm-data-path-result-v1"
MAX_JSON_BYTES = 16 * 1024 * 1024
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
UPPER_LABEL = re.compile(r"^[A-Z][A-Z0-9_]*$")

MODULE_REL = "tools/pod_oov_rawlm_data_path.py"
TEST_REL = "tools/test_pod_oov_rawlm_data_path.py"
RUNNER_REL = "tools/pod_oov_rawlm_data_path_runner.py"
SOURCE_RELS = {
    "format": "evals/od-adapter/format.py",
    "arm2": "evals/od-repr/arm2_subword.py",
    "armcommon": "evals/od-repr/armcommon.py",
    "gen": "tasks/phase1/gen.py",
}

ALLOWED_KEYS = {
    "schema", "aggregate_only", "authority", "caps", "resources", "result",
    "result_sha256", "summary", "evidence", "status", "tests_run", "failures",
    "errors", "skipped", "error_code", "package_head", "base_head",
    "prereg_sha256", "ruling_sha256", "argv_sha256", "code_sha256",
    "candidate_sha256", "toolchain", "platform", "numpy_version",
    "python_executable_sha256", "module", "tests", "runner", "prereg", "ruling",
    "format", "arm2", "armcommon", "gen", "manifest", "model", "vocab",
    "interface", "prereg_md", "design", "design_json", "candidate_acceptance",
    "split_name", "memory_max_bytes", "swap_max_bytes", "wall_cap_seconds",
    "ru_maxrss_bytes", "ru_maxrss_units", "scope_evidence", "scope_env_verified",
    "rlimit_as_bytes", "swap_cap_declared_bytes", "force_atomic_cases", "fallback_cases",
    "cache_evictions", "cache_max_entries", "boundary_cases",
    "special_guard_cases", "malformed_cases", "decision_cross_rejection_cases",
    "real_split_guard_cases", "file_guard_cases", "metric_numerator",
    "metric_predicted_positions", "metric_ignored_boundary_positions",
    "metric_val_lm_nll", "metric_perplexity", "fixture_sha256", "input_sha256",
    "output_tokens_sha256", "output_offsets_sha256", "output_lengths_sha256",
    "output_flags_sha256", "roundtrip_rows", "roundtrip_articles",
    "predicted_positions", "ignored_boundary_positions", "unk_count",
    "deterministic_repeat", "row_final_ignored",
    "nonfinal_row_boundary_ignored", "nonfirst_row_context_ignored",
}
ALLOWED_STRINGS = {
    RESULT_SCHEMA,
    "pod-oov-stage1-rawlm-pack-v1",
    "MODEL_INTERFACE_RAWLM_V1",
    "RIG_BG_SIDECAR_REQUIRED",
    "EXTERNAL_SCOPE_VERIFIED__SIDECAR_REQUIRED",
    "EXTERNAL_SCOPE_NOT_VERIFIED",
    "LINUX_KIB", "linux_x86_64", "2.4.6",
    "syn_a", "syn_b", "train", "val", "test",
    "synthetic-fixture", "accepted-candidate", "pmc-derived",
}


class RunnerError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise RunnerError("DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def _invalid_json_constant(value: str) -> None:
    raise RunnerError("INVALID_JSON_CONSTANT")


def _load_json(path: Path, expected_sha: str) -> dict:
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise RunnerError("INPUT_READ_FAILED") from exc
    if size > MAX_JSON_BYTES:
        raise RunnerError("JSON_BYTES_EXCEEDED")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise RunnerError("INPUT_READ_FAILED") from exc
    if len(data) != size:
        raise RunnerError("INPUT_SIZE_CHANGED")
    if _sha(data) != expected_sha:
        raise RunnerError("INPUT_SHA256_MISMATCH")
    try:
        value = json.loads(
            data.decode("utf-8"), object_pairs_hook=_no_duplicates,
            parse_constant=_invalid_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunnerError("INVALID_JSON") from exc
    if not isinstance(value, dict):
        raise RunnerError("JSON_ROOT_NOT_OBJECT")
    return value


def _load_module(name: str, path: Path, expected_sha: str):
    if _sha_file(path) != expected_sha:
        raise RunnerError("CODE_SHA256_MISMATCH")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RunnerError("MODULE_LOAD_FAILED")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(ROOT), *args],
        capture_output=True, text=True, timeout=10, check=False,
    )
    if result.returncode != 0:
        raise RunnerError("GIT_CHECK_FAILED")
    return result.stdout.strip()


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(ROOT),
         "merge-base", "--is-ancestor", ancestor, descendant],
        capture_output=True, text=True, timeout=10, check=False,
    )
    if result.returncode not in (0, 1):
        raise RunnerError("GIT_CHECK_FAILED")
    return result.returncode == 0


def _argv_identity(argv: list[str]) -> list[str]:
    identity = []
    index = 0
    removed = 0
    while index < len(argv):
        if argv[index] == "--expected-argv-sha256":
            if index + 1 >= len(argv):
                raise RunnerError("INVALID_ARGV")
            removed += 1
            index += 2
            continue
        identity.append(argv[index])
        index += 1
    if removed != 1:
        raise RunnerError("INVALID_ARGV_HASH_ARGUMENT")
    return identity


INT_KEYS = {
    "tests_run", "failures", "errors", "skipped", "memory_max_bytes",
    "swap_max_bytes", "wall_cap_seconds", "ru_maxrss_bytes", "rlimit_as_bytes",
    "swap_cap_declared_bytes", "force_atomic_cases", "fallback_cases",
    "cache_evictions", "cache_max_entries", "boundary_cases", "special_guard_cases",
    "malformed_cases", "decision_cross_rejection_cases", "real_split_guard_cases",
    "file_guard_cases", "metric_predicted_positions", "metric_ignored_boundary_positions",
    "roundtrip_rows", "roundtrip_articles", "predicted_positions",
    "ignored_boundary_positions", "unk_count", "row_final_ignored",
    "nonfinal_row_boundary_ignored", "nonfirst_row_context_ignored",
}
FLOAT_KEYS = {"metric_numerator", "metric_val_lm_nll", "metric_perplexity"}
BOOL_KEYS = {"aggregate_only", "deterministic_repeat", "scope_env_verified"}


def _assert_aggregate(value: object, path: str = "$", depth: int = 0) -> None:
    if depth > 12:
        raise RunnerError("AGGREGATE_DEPTH_EXCEEDED")
    if isinstance(value, dict):
        if len(value) > 64:
            raise RunnerError("AGGREGATE_DICT_SIZE_EXCEEDED")
        for key, child in value.items():
            if not isinstance(key, str) or key not in ALLOWED_KEYS:
                raise RunnerError("NON_AGGREGATE_KEY")
            if key in INT_KEYS and (isinstance(child, bool) or not isinstance(child, int)):
                raise RunnerError("AGGREGATE_INT_TYPE_MISMATCH")
            if key in FLOAT_KEYS and (isinstance(child, bool) or not isinstance(child, float)):
                raise RunnerError("AGGREGATE_FLOAT_TYPE_MISMATCH")
            if key in BOOL_KEYS and not isinstance(child, bool):
                raise RunnerError("AGGREGATE_BOOL_TYPE_MISMATCH")
            _assert_aggregate(child, path + "." + key, depth + 1)
    elif isinstance(value, (list, tuple)):
        raise RunnerError("AGGREGATE_LIST_FORBIDDEN")
    elif isinstance(value, str):
        if len(value) > 256:
            raise RunnerError("AGGREGATE_STRING_TOO_LONG")
        if (value not in ALLOWED_STRINGS and not UPPER_LABEL.fullmatch(value)
                and not HEX64.fullmatch(value) and not HEX40.fullmatch(value)):
            raise RunnerError("NON_AGGREGATE_STRING")
    elif value is None or isinstance(value, bool):
        return
    elif isinstance(value, int):
        if abs(value) > (1 << 63) - 1:
            raise RunnerError("AGGREGATE_INT_TOO_LARGE")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise RunnerError("NON_FINITE_AGGREGATE")
    else:
        raise RunnerError("NON_AGGREGATE_TYPE")


def _fsync_parent(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(path, flags)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        raise RunnerError("OUTPUT_WRITE_FAILED") from exc


def _write_oexcl(path: Path, data: bytes) -> None:
    _require_private_parent(path.parent)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "wb") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        raise
    except OSError as exc:
        raise RunnerError("OUTPUT_WRITE_FAILED") from exc
    _fsync_parent(path.parent)


def _require_private_parent(parent: Path) -> None:
    try:
        info = os.lstat(parent)
        real_parent = os.path.realpath(parent)
    except OSError as exc:
        raise RunnerError("OUTPUT_PARENT_MISSING") from exc
    if stat.S_ISLNK(info.st_mode) or real_parent != str(parent):
        raise RunnerError("OUTPUT_PARENT_SYMLINK")
    if not stat.S_ISDIR(info.st_mode):
        raise RunnerError("OUTPUT_PARENT_MISSING")
    if stat.S_IMODE(info.st_mode) != 0o700:
        raise RunnerError("OUTPUT_PARENT_MODE_MISMATCH")


def _require_output_parent(out: Path) -> None:
    if not out.is_absolute() or not out.name:
        raise RunnerError("INVALID_OUTPUT_PATH")
    _require_private_parent(out.parent)
    for path in (out, Path(str(out) + ".sha256")):
        if os.path.lexists(path):
            raise RunnerError("OUTPUT_PATH_EXISTS")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prereg", required=True)
    parser.add_argument("--prereg-sha256", required=True)
    parser.add_argument("--ruling", required=True)
    parser.add_argument("--ruling-sha256", required=True)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument("--expected-argv-sha256", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--memory-max-bytes", required=True, type=int)
    parser.add_argument("--swap-max-bytes", required=True, type=int)
    parser.add_argument("--wall-cap-seconds", required=True, type=int)
    return parser.parse_args()


def load_context(args: argparse.Namespace) -> dict:
    for path in (args.prereg, args.ruling):
        if not Path(path).is_absolute():
            raise RunnerError("INPUT_PATH_NOT_ABSOLUTE")
    if not HEX40.fullmatch(args.expected_head) or not HEX64.fullmatch(args.expected_argv_sha256):
        raise RunnerError("INVALID_EXPECTED_IDENTITY")
    if not HEX64.fullmatch(args.prereg_sha256) or not HEX64.fullmatch(args.ruling_sha256):
        raise RunnerError("INVALID_INPUT_SHA256")
    if args.ruling_sha256 != RULING_SHA256:
        raise RunnerError("RULING_SHA256_MISMATCH")
    argv_hash = _sha(_canonical(_argv_identity(sys.argv[1:])))
    if argv_hash != args.expected_argv_sha256:
        raise RunnerError("ARGV_SHA256_MISMATCH")

    prereg = _load_json(Path(args.prereg), args.prereg_sha256)
    ruling = _load_json(Path(args.ruling), args.ruling_sha256)
    if prereg.get("schema") != PREREG_SCHEMA:
        raise RunnerError("PREREG_SCHEMA_MISMATCH")
    if (prereg.get("base_head") != BASE_HEAD
            or prereg.get("fix_parent_head") != FIX_PARENT_HEAD
            or prereg.get("ruling_sha256") != RULING_SHA256):
        raise RunnerError("PREREG_AUTHORITY_MISMATCH")
    output = prereg.get("output", {})
    if set(output) != {"parent", "result_name", "sidecar_suffix", "dir_mode", "file_mode"}:
        raise RunnerError("OUTPUT_PREREG_KEYS_MISMATCH")
    expected_out = Path(output["parent"]) / output["result_name"]
    if os.path.normpath(args.out) != os.path.normpath(str(expected_out)):
        raise RunnerError("OUTPUT_PATH_NOT_PREREGISTERED")
    if (output["sidecar_suffix"] != ".sha256"
            or type(output["dir_mode"]) is not int or output["dir_mode"] != 0o700
            or type(output["file_mode"]) is not int or output["file_mode"] != 0o600):
        raise RunnerError("OUTPUT_MODE_PREREG_MISMATCH")
    if ruling.get("schema") != "lead-rawlm-design-ruling-v1":
        raise RunnerError("RULING_SCHEMA_MISMATCH")
    if ruling.get("status") != "DESIGN_APPROVED_WITH_AMENDMENTS__SYNTHETIC_DATA_PATH_PACKAGE_REQUESTED__HOST_MODEL_STEP_BLOCKED__NO_EXECUTION_AUTHORIZED":
        raise RunnerError("RULING_STATUS_MISMATCH")
    ruling_source = ruling.get("source", {})
    if (ruling_source.get("source_base_head") != BASE_HEAD
            or ruling_source.get("source_base_commit_verified") is not True
            or ruling_source.get("pod_worktree_clean_at_head_verified") is not True):
        raise RunnerError("RULING_SOURCE_BASE_MISMATCH")
    design = prereg.get("design", {})
    if (design.get("design_sha256") != ruling_source.get("design_sha256")
            or design.get("json_sha256") != ruling_source.get("json_sha256")):
        raise RunnerError("DESIGN_PIN_MISMATCH")
    for path_key, sha_key in (("design_path", "design_sha256"), ("json_path", "json_sha256")):
        path = Path(design.get(path_key, ""))
        if not path.is_absolute() or _sha_file(path) != design.get(sha_key):
            raise RunnerError("DESIGN_FILE_SHA256_MISMATCH")
    acceptance = prereg.get("candidate_acceptance", {})
    acceptance_path = Path(acceptance.get("path", ""))
    if not acceptance_path.is_absolute():
        raise RunnerError("CANDIDATE_ACCEPTANCE_PATH_NOT_ABSOLUTE")
    acceptance_report = _load_json(acceptance_path, acceptance.get("sha256", ""))
    if (acceptance_report.get("checks_passed") != 58
            or acceptance_report.get("status") != "PASS__EXACT_NONPRODUCTION_CANDIDATE_ACCEPTED__EFFECTIVE_V_DIFFERENCE_DISCLOSED__NO_REPEAT_CLAIM"
            or acceptance_report.get("effective_vocab", {}).get("effective") != 16374
            or acceptance_report.get("effective_vocab", {}).get("target") != 16384):
        raise RunnerError("CANDIDATE_ACCEPTANCE_MISMATCH")
    package_pins = prereg.get("package_sha256", {})
    interface_rel = "docs/interface-changes.md"
    prereg_md_rel = "docs/research/pod-oov-stage1-rawlm-data-path-prereg-20261223.md"
    for relative in (interface_rel, prereg_md_rel):
        if package_pins.get(relative) != _sha_file(ROOT / relative):
            raise RunnerError("PACKAGE_DOC_SHA256_MISMATCH")
    interface_text = (ROOT / interface_rel).read_text(encoding="utf-8")
    if "## IC-17:" not in interface_text or RULING_SHA256 not in interface_text:
        raise RunnerError("IC17_MISSING_OR_UNBOUND")
    caps = prereg.get("caps")
    expected_caps = {
        "memory_max_bytes": args.memory_max_bytes,
        "swap_max_bytes": args.swap_max_bytes,
        "wall_cap_seconds": args.wall_cap_seconds,
    }
    if caps != expected_caps:
        raise RunnerError("CAP_ARGUMENT_MISMATCH")
    for key, expected in prereg.get("scope_env", {}).items():
        if os.environ.get(key) != expected:
            raise RunnerError("SCOPE_ENV_MISMATCH")
    if set(prereg.get("scope_env", {})) != {"M5_BG_MEM_MAX", "M5_BG_SWAP_MAX", "RAWLM_WALL_CAP_SECONDS"}:
        raise RunnerError("SCOPE_ENV_SET_MISMATCH")

    code_pins = prereg.get("code_sha256", {})
    for relative in (MODULE_REL, TEST_REL, RUNNER_REL):
        if code_pins.get(relative) != _sha_file(ROOT / relative):
            raise RunnerError("PACKAGE_CODE_SHA256_MISMATCH")
    source_pins = prereg.get("source_sha256", {})
    if set(source_pins) != set(SOURCE_RELS):
        raise RunnerError("SOURCE_PIN_SET_MISMATCH")
    for label, relative in SOURCE_RELS.items():
        if source_pins[label] != _sha_file(ROOT / relative):
            raise RunnerError("SOURCE_SHA256_MISMATCH")

    if _git("rev-parse", "HEAD") != args.expected_head:
        raise RunnerError("HEAD_MISMATCH")
    if _git("rev-parse", FIX_PARENT_HEAD + "^") != BASE_HEAD:
        raise RunnerError("BASE_PARENT_MISMATCH")
    if not _is_ancestor(FIX_PARENT_HEAD, "HEAD"):
        raise RunnerError("FIX_PARENT_ANCESTOR_MISMATCH")
    if not _is_ancestor(BASE_HEAD, "HEAD"):
        raise RunnerError("BASE_ANCESTOR_MISMATCH")
    if _git("status", "--porcelain", "-uall"):
        raise RunnerError("WORKTREE_DIRTY")

    toolchain = prereg.get("toolchain", {})
    if set(toolchain) != {"platform", "numpy_version", "python_executable_sha256"}:
        raise RunnerError("TOOLCHAIN_PIN_SET_MISMATCH")
    if (toolchain["platform"] != "linux_x86_64" or sys.platform != "linux"
            or os.uname().machine != "x86_64"):
        raise RunnerError("TOOLCHAIN_PLATFORM_MISMATCH")
    if _sha_file(Path(sys.executable)) != toolchain["python_executable_sha256"]:
        raise RunnerError("PYTHON_EXECUTABLE_SHA256_MISMATCH")
    np = importlib.import_module("numpy")
    if getattr(np, "__version__", None) != toolchain["numpy_version"]:
        raise RunnerError("NUMPY_VERSION_MISMATCH")

    dp = _load_module("pod_oov_rawlm_data_path", ROOT / MODULE_REL, code_pins[MODULE_REL])
    runner_contract = _load_module(
        "pod_oov_rawlm_runner_contract", ROOT / RUNNER_REL, code_pins[RUNNER_REL]
    )
    ac = _load_module("armcommon", ROOT / SOURCE_RELS["armcommon"], source_pins["armcommon"])
    sys.modules["armcommon"] = ac
    pinned_source_shas = {
        ROOT / relative: source_pins[label]
        for label, relative in SOURCE_RELS.items()
    }
    def _load_armcommon_module(name: str, path: Path):
        path = Path(path)
        expected_sha = pinned_source_shas.get(path)
        if expected_sha is None:
            raise RunnerError("UNPINNED_ARMCOMMON_MODULE")
        return _load_module(name, path, expected_sha)
    ac.load_module = _load_armcommon_module
    fmt = ac.load_format()
    a2 = ac.load_module("pod_oov_rawlm_arm2", ROOT / SOURCE_RELS["arm2"])
    gen = ac.load_gen()
    if getattr(gen, "np", None) is not np:
        raise RunnerError("NUMPY_MODULE_IDENTITY_MISMATCH")
    fmt._PHASE1_GEN = gen

    candidate = prereg.get("candidate", {})
    candidate_dir = Path(candidate.get("directory", ""))
    if not candidate_dir.is_absolute():
        raise RunnerError("CANDIDATE_PATH_NOT_ABSOLUTE")
    candidate_hashes = {
        "manifest": _sha_file(candidate_dir / "manifest.json"),
        "model": _sha_file(candidate_dir / "sentencepiece.model"),
        "vocab": _sha_file(candidate_dir / "vocab.json"),
    }
    if candidate_hashes != {
        "manifest": candidate.get("manifest_sha256"),
        "model": candidate.get("model_sha256"),
        "vocab": candidate.get("vocab_sha256"),
    }:
        raise RunnerError("CANDIDATE_SHA256_MISMATCH")
    manifest = _load_json(candidate_dir / "manifest.json", candidate_hashes["manifest"])
    if (manifest.get("vocab_size") != dp.ACCEPTED_VOCAB_SIZE
            or manifest.get("vocab_target") != 16384
            or manifest.get("vocab_sha256") != dp.ACCEPTED_TOKENIZER_IDENTITY["vocab_sha256"]
            or manifest.get("model", {}).get("model_sha256") != dp.ACCEPTED_TOKENIZER_IDENTITY["model_sha256"]
            or manifest.get("model", {}).get("piece_sequence_sha256") != dp.ACCEPTED_TOKENIZER_IDENTITY["piece_sequence_sha256"]
            or manifest.get("role_image_sha256") != dp.ACCEPTED_TOKENIZER_IDENTITY["role_image_sha256"]):
        raise RunnerError("CANDIDATE_IDENTITY_MISMATCH")

    test_module = _load_module("test_pod_oov_rawlm_data_path", ROOT / TEST_REL, code_pins[TEST_REL])
    code_hashes = {
        "module": code_pins[MODULE_REL],
        "tests": code_pins[TEST_REL],
        "runner": code_pins[RUNNER_REL],
        "prereg": args.prereg_sha256,
        "ruling": args.ruling_sha256,
        "interface": package_pins[interface_rel],
        "prereg_md": package_pins[prereg_md_rel],
        "design": design["design_sha256"],
        "design_json": design["json_sha256"],
        "candidate_acceptance": acceptance["sha256"],
        **source_pins,
    }
    context = {
        "dp": dp, "fmt": fmt, "a2": a2, "gen": gen, "ac": ac,
        "runner": runner_contract, "test_module": test_module, "prereg": prereg,
        "code_hashes": code_hashes, "candidate_hashes": candidate_hashes,
    }
    test_module.CTX = context
    return context


def _scope_bytes(value: str) -> int:
    match = re.fullmatch(r"([0-9]+)([KMG])", value or "")
    if not match:
        raise RunnerError("SCOPE_ENV_MISMATCH")
    multiplier = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}[match.group(2)]
    return int(match.group(1)) * multiplier


def _validate_cap_arguments(args: argparse.Namespace) -> None:
    if sys.platform != "linux":
        raise RunnerError("UNSUPPORTED_PLATFORM")
    for value in (args.memory_max_bytes, args.swap_max_bytes, args.wall_cap_seconds):
        if type(value) is not int or value <= 0:
            raise RunnerError("INVALID_CAP_VALUES")
    if _scope_bytes(os.environ.get("M5_BG_MEM_MAX", "")) != args.memory_max_bytes:
        raise RunnerError("MEMORY_SCOPE_ARG_MISMATCH")
    if _scope_bytes(os.environ.get("M5_BG_SWAP_MAX", "")) != args.swap_max_bytes:
        raise RunnerError("SWAP_SCOPE_ARG_MISMATCH")
    wall_env = os.environ.get("RAWLM_WALL_CAP_SECONDS", "")
    if not wall_env.isdigit() or int(wall_env) != args.wall_cap_seconds:
        raise RunnerError("WALL_SCOPE_ARG_MISMATCH")
    args.scope_env_verified = True


def _apply_caps(args: argparse.Namespace) -> float:
    _validate_cap_arguments(args)
    _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY and hard < args.memory_max_bytes:
        raise RunnerError("MEMORY_HARD_CAP_TOO_LOW")
    resource.setrlimit(resource.RLIMIT_AS, (args.memory_max_bytes, args.memory_max_bytes))
    args.rlimit_applied = True
    deadline = time.monotonic() + args.wall_cap_seconds
    def wall_exceeded(signum, frame):
        raise RunnerError("WALL_CAP_EXCEEDED")
    signal.signal(signal.SIGALRM, wall_exceeded)
    signal.setitimer(
        signal.ITIMER_REAL, float(args.wall_cap_seconds),
        min(1.0, float(args.wall_cap_seconds)),
    )
    return deadline


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise RunnerError("WALL_CAP_EXCEEDED")


def _record(context: dict | None, args: argparse.Namespace, summary: dict, evidence: dict) -> dict:
    result = {"summary": summary, "evidence": evidence}
    authority = {
        "package_head": args.expected_head,
        "base_head": BASE_HEAD,
        "prereg_sha256": args.prereg_sha256,
        "ruling_sha256": args.ruling_sha256,
        "argv_sha256": _sha(_canonical(_argv_identity(sys.argv[1:]))),
        "code_sha256": context["code_hashes"] if context else {},
        "candidate_sha256": context["candidate_hashes"] if context else {},
        "toolchain": context["prereg"]["toolchain"] if context else {},
    }
    return {
        "schema": RESULT_SCHEMA,
        "aggregate_only": True,
        "authority": authority,
        "caps": {
            "memory_max_bytes": args.memory_max_bytes,
            "swap_max_bytes": args.swap_max_bytes,
            "wall_cap_seconds": args.wall_cap_seconds,
        },
        "resources": {
            "ru_maxrss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "ru_maxrss_units": "LINUX_KIB",
            "rlimit_as_bytes": args.memory_max_bytes if getattr(args, "rlimit_applied", False) else 0,
            "swap_cap_declared_bytes": args.swap_max_bytes,
            "scope_env_verified": getattr(args, "scope_env_verified", False),
            "scope_evidence": (
                "EXTERNAL_SCOPE_VERIFIED__SIDECAR_REQUIRED"
                if getattr(args, "rlimit_applied", False) and getattr(args, "scope_env_verified", False)
                else "EXTERNAL_SCOPE_NOT_VERIFIED"
            ),
        },
        "result": result,
        "result_sha256": _sha(_canonical(result)),
    }


def _write_record(out: Path, record: dict) -> None:
    _assert_aggregate(record)
    data = (json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _write_oexcl(out, data)
    sidecar = Path(str(out) + ".sha256")
    _write_oexcl(sidecar, (_sha(data) + "  " + out.name + "\n").encode("ascii"))


def _error_code(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    if isinstance(code, str) and UPPER_LABEL.fullmatch(code):
        return code
    if isinstance(exc, SystemExit):
        return "INVALID_ARGV"
    if isinstance(exc, FileExistsError):
        return "OUTPUT_PATH_EXISTS"
    if isinstance(exc, FileNotFoundError):
        return "INPUT_FILE_MISSING"
    if isinstance(exc, PermissionError):
        return "PERMISSION_DENIED"
    if isinstance(exc, subprocess.TimeoutExpired):
        return "EXTERNAL_COMMAND_TIMEOUT"
    if isinstance(exc, OSError):
        return "OS_ERROR"
    if isinstance(exc, ValueError):
        return "INVALID_VALUE"
    return "INTERNAL_ERROR"


def main() -> int:
    args = None
    out = None
    write_attempted = False
    output_parent_ok = False
    context = None
    try:
        args = _parse_args()
        args.scope_env_verified = False
        args.rlimit_applied = False
        out = Path(args.out)
        _require_output_parent(out)
        output_parent_ok = True
        deadline = _apply_caps(args)
        context = load_context(args)
        _check_deadline(deadline)
        summary, evidence = context["test_module"].run_suite(deadline)
        if summary.pop("deadline_exceeded", False):
            raise RunnerError("WALL_CAP_EXCEEDED")
        _check_deadline(deadline)
        record = _record(context, args, summary, evidence)
        write_attempted = True
        _write_record(out, record)
        signal.setitimer(signal.ITIMER_REAL, 0)
        return 0 if summary["status"] == "PASS" else 1
    except BaseException as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        code = _error_code(exc)
        if not write_attempted and output_parent_ok and args is not None and out is not None:
            write_attempted = True
            summary = {
                "status": "FAIL", "tests_run": 0, "failures": 0,
                "errors": 1, "skipped": 0, "error_code": code,
            }
            try:
                _write_record(out, _record(context, args, summary, {}))
            except BaseException as write_exc:
                code = _error_code(write_exc)
        sys.stderr.write("pod-oov-rawlm-data-path " + code + "\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
