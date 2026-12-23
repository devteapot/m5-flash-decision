#!/usr/bin/env python3
"""Fail-closed quote and argv preflight for new Colab decision-training jobs.

This module is CPU-only. It imports no provider SDK and starts no process. The
public submit and worker gates return aggregate-only dictionaries. Historical
pre-IC17 forms may use lex_extra() and canonical_argv_sha256() as lexer fixtures
only; those helpers impose no new protocol requirement on grandfathered runs.

The initial job schema is quote-preflight-job-v1. A schema extension requires a
new reviewed module and lead pin. PASS_PREFLIGHT_ONLY is not execution authority.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import sys
import types
from dataclasses import dataclass
from pathlib import Path

JOB_SCHEMA = "quote-preflight-job-v1"
RESULT_SCHEMA = "quote-preflight-result-v1"
COLAB_LOCK = "/tmp/m5-gpu-lock"
JOB_FIELDS = {
    "id", "worktree", "provider", "gpu", "time_budget", "extra", "desc",
    "submitted",
}
STRING_FIELDS = {"id", "worktree", "provider", "gpu", "extra", "desc"}
SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
SAFE_OPTION = re.compile(r"^--[a-z0-9-]+$")
SAFE_VALUE = re.compile(r"^[A-Za-z0-9_./:+,=%-]+$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
GIT_HEAD = re.compile(r"^[0-9a-f]{40}$")
STABLE_CODE = re.compile(r"^[A-Z0-9_]+$")


class PreflightBlocked(Exception):
    """A stable, aggregate-safe preflight rejection."""

    def __init__(self, code: str, field: str):
        super().__init__(code)
        self.code = code
        self.field = field


@dataclass(frozen=True)
class FilePin:
    path: str
    sha256: str


@dataclass(frozen=True)
class ProtocolPin:
    arm_id: str
    record_sha256: str
    interface: str
    train_compute_dtype: str
    train_time_eval_compute_dtype: str
    standalone_eval_compute_dtype: str
    gpu_sm_major: int


@dataclass(frozen=True)
class DaemonPin:
    pid: int
    started_utc: str
    cmdline: tuple[str, ...]
    pool_sha256: str
    adapter_sha256: str


@dataclass(frozen=True)
class Pins:
    job_sha256: str
    extra_sha256: str
    parsed_extra_sha256: str
    direct_argv_sha256: str
    runner_argv_sha256: str
    train_argv_sha256: str
    remote_train_argv_sha256: str
    rendered_command_sha256: str
    pool: FilePin
    runner: FilePin
    adapter: FilePin
    protocol_file: FilePin
    worktree_path: str
    worktree_head: str
    protocol: ProtocolPin
    matched_protocols: tuple[ProtocolPin, ...] = ()
    daemon: DaemonPin | None = None


@dataclass
class FileSnapshot:
    pin: FilePin
    data: bytes
    digest: str
    device: int
    inode: int
    size: int
    mtime_ns: int


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# Bind the executing source at import; a caller cannot substitute adapter bytes.
MODULE_SOURCE_SHA256 = sha256_bytes(Path(__file__).read_bytes())


def canonical_argv_sha256(tokens: list[str] | tuple[str, ...]) -> str:
    """Hash the canonical JSON argv representation, not its quoting."""
    raw = json.dumps(list(tokens), ensure_ascii=False,
                     separators=(",", ":")).encode("utf-8")
    return sha256_bytes(raw)


def _require_sha(value: str, field: str) -> None:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise PreflightBlocked("SHA256_INVALID", field)


def _reject_controls(value: str, field: str) -> None:
    if not isinstance(value, str):
        raise PreflightBlocked("TYPE_INVALID", field)
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise PreflightBlocked("CONTROL_CHARACTER", field)


def _finite_numbers(value, field: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise PreflightBlocked("NONFINITE_NUMBER", field)
    if isinstance(value, dict):
        for key, item in value.items():
            _finite_numbers(key, field)
            _finite_numbers(item, field)
    elif isinstance(value, list):
        for item in value:
            _finite_numbers(item, field)


def strict_json_loads(data: bytes):
    """Decode strict UTF-8 JSON and reject duplicates and non-finite numbers."""
    try:
        text = data.decode("utf-8", errors="strict")
    except (UnicodeDecodeError, AttributeError) as exc:
        raise PreflightBlocked("UTF8_INVALID", "job") from exc

    def pairs_hook(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise PreflightBlocked("DUPLICATE_JSON_KEY", key)
            result[key] = value
        return result

    def invalid_constant(_value):
        raise PreflightBlocked("NONFINITE_NUMBER", "job")

    try:
        value = json.loads(text, object_pairs_hook=pairs_hook,
                           parse_constant=invalid_constant)
    except PreflightBlocked:
        raise
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise PreflightBlocked("JSON_INVALID", "job") from exc
    _finite_numbers(value, "job")
    return value


def decode_job(data: bytes) -> dict:
    value = strict_json_loads(data)
    if not isinstance(value, dict):
        raise PreflightBlocked("JOB_TYPE_INVALID", "job")
    keys = set(value)
    if keys != JOB_FIELDS:
        missing = sorted(JOB_FIELDS - keys)
        unknown = sorted(keys - JOB_FIELDS)
        if missing:
            raise PreflightBlocked("JOB_FIELD_MISSING", missing[0])
        raise PreflightBlocked("JOB_FIELD_UNKNOWN", unknown[0])
    for field in STRING_FIELDS:
        _reject_controls(value[field], field)
        if not value[field] and field != "extra":
            raise PreflightBlocked("JOB_FIELD_EMPTY", field)
    if not SAFE_ID.fullmatch(value["id"]):
        raise PreflightBlocked("JOB_ID_INVALID", "id")
    if value["provider"] != "colab":
        raise PreflightBlocked("PROVIDER_NOT_ALLOWED", "provider")
    if not value["worktree"].startswith("/"):
        raise PreflightBlocked("WORKTREE_NOT_ABSOLUTE", "worktree")
    for field in ("time_budget", "submitted"):
        number = value[field]
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise PreflightBlocked("JOB_NUMBER_TYPE_INVALID", field)
        try:
            finite = math.isfinite(number)
        except OverflowError as exc:
            raise PreflightBlocked("NONFINITE_NUMBER", field) from exc
        if not finite:
            raise PreflightBlocked("NONFINITE_NUMBER", field)
    if value["time_budget"] <= 0 or value["submitted"] < 0:
        raise PreflightBlocked("JOB_NUMBER_RANGE", "time_budget")
    return value


def strict_shlex_split(value: str, field: str = "extra") -> list[str]:
    """Apply POSIX shlex semantics and convert every lexing error to BLOCKED."""
    _reject_controls(value, field)
    try:
        import shlex
        return shlex.split(value, posix=True)
    except (ValueError, TypeError) as exc:
        raise PreflightBlocked("QUOTE_MALFORMED", field) from exc


def lex_extra(raw_extra: str) -> list[str]:
    """Historical lexer fixture only; no protocol validation is imposed."""
    return strict_shlex_split(raw_extra, "extra")


def _validate_token(token: str, field: str, seen: set[str]) -> None:
    _reject_controls(token, field)
    if token.startswith("--"):
        if token.startswith("--compute-dtype="):
            raise PreflightBlocked("DTYPE_COUNT_OR_FORM", field)
        if not SAFE_OPTION.fullmatch(token):
            raise PreflightBlocked("OPTION_MALFORMED", field)
        if token in seen:
            raise PreflightBlocked("DUPLICATE_OPTION", field)
        seen.add(token)
        return
    if any(char.isspace() for char in token):
        raise PreflightBlocked("WHITESPACE_VALUE_NOT_ALLOWED", field)
    if not SAFE_VALUE.fullmatch(token):
        raise PreflightBlocked("VALUE_NOT_ALLOWLISTED", field)


def validate_tokens(tokens: list[str], field: str) -> None:
    seen: set[str] = set()
    for token in tokens:
        _validate_token(token, field, seen)


def validate_runner_tokens(tokens: list[str]) -> list[str]:
    """Validate runner tokens and return the single structured train-args value."""
    seen: set[str] = set()
    train_tokens: list[str] | None = None
    train_args_count = 0
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--compute-dtype":
            raise PreflightBlocked("RUNNER_DTYPE_NOT_ALLOWED", "runner_argv")
        if token == "--train-args":
            train_args_count += 1
            if train_args_count > 1:
                raise PreflightBlocked("DUPLICATE_OPTION", "--train-args")
            _validate_token(token, "runner_argv", seen)
            if index + 1 >= len(tokens):
                raise PreflightBlocked("TRAIN_ARGS_MISSING", "--train-args")
            value = tokens[index + 1]
            train_tokens = strict_shlex_split(value, "--train-args")
            if not train_tokens:
                raise PreflightBlocked("TRAIN_ARGS_EMPTY", "--train-args")
            validate_tokens(train_tokens, "train_argv")
            if "--train-args" in train_tokens:
                raise PreflightBlocked("DUPLICATE_OPTION", "--train-args")
            index += 2
            continue
        _validate_token(token, "runner_argv", seen)
        index += 1
    if train_args_count != 1 or train_tokens is None:
        raise PreflightBlocked("TRAIN_ARGS_COUNT", "--train-args")
    return train_tokens


def build_colab_argv(job: dict, extra_tokens: list[str]) -> list[str]:
    """Mirror pool 5242bcb4 direct Colab argv construction without executing it."""
    exec_timeout = float(job["time_budget"]) + 1800.0
    return [
        "flock", COLAB_LOCK,
        "python3", "colab_run.py",
        "--gpu", str(job["gpu"]),
        "--session", f"pool-{job['id']}",
        "--exec-timeout", str(exec_timeout),
        "--time-budget", str(job["time_budget"]),
        *extra_tokens,
    ]


def split_colab_argv(direct_argv: list[str]) -> list[str]:
    prefix = ["flock", COLAB_LOCK, "python3", "colab_run.py"]
    if direct_argv[:len(prefix)] != prefix:
        raise PreflightBlocked("COLAB_ARGV_PREFIX", "direct_argv")
    return direct_argv[len(prefix):]


def extract_remote_train_argv(command: str) -> list[str]:
    marker = "./build/train "
    if not isinstance(command, str) or marker not in command:
        raise PreflightBlocked("REMOTE_TRAIN_MISSING", "rendered_command")
    return strict_shlex_split(command.split(marker, 1)[1], "rendered_command")


def read_file_snapshot(pin: FilePin) -> FileSnapshot:
    """Read a regular non-symlink file and bind content and inode identity."""
    _require_sha(pin.sha256, "file_sha256")
    path = Path(pin.path)
    try:
        before = os.lstat(path)
        if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode):
            raise PreflightBlocked("FILE_TYPE_INVALID", pin.path)
        with open(path, "rb") as handle:
            opened = os.fstat(handle.fileno())
            if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                raise PreflightBlocked("FILE_CHANGED", pin.path)
            data = handle.read()
    except PreflightBlocked:
        raise
    except OSError as exc:
        raise PreflightBlocked("FILE_UNREADABLE", pin.path) from exc
    digest = sha256_bytes(data)
    if digest != pin.sha256:
        raise PreflightBlocked("FILE_SHA_MISMATCH", pin.path)
    return FileSnapshot(pin=pin, data=data, digest=digest,
                        device=before.st_dev, inode=before.st_ino,
                        size=before.st_size, mtime_ns=before.st_mtime_ns)


def assert_snapshot_current(snapshot: FileSnapshot) -> None:
    current = read_file_snapshot(snapshot.pin)
    identity = (snapshot.device, snapshot.inode, snapshot.size,
                snapshot.mtime_ns, snapshot.digest)
    latest = (current.device, current.inode, current.size,
              current.mtime_ns, current.digest)
    if identity != latest:
        raise PreflightBlocked("FILE_CHANGED", snapshot.pin.path)


def module_from_snapshot(snapshot: FileSnapshot) -> types.ModuleType:
    """Execute only the verified runner bytes needed by the pure adapter."""
    name = f"_quote_preflight_runner_{snapshot.digest}"
    module = types.ModuleType(name)
    module.__file__ = snapshot.pin.path
    sys.modules[name] = module
    try:
        exec(compile(snapshot.data, snapshot.pin.path, "exec"), module.__dict__)
    except (Exception, SystemExit) as exc:
        sys.modules.pop(name, None)
        raise PreflightBlocked("RUNNER_IMPORT_INVALID", snapshot.pin.path) from exc
    return module


def render_with_runner(snapshot: FileSnapshot, runner_argv: list[str]) -> str:
    """Call only the reviewed pure Colab parser and render functions."""
    module = module_from_snapshot(snapshot)
    try:
        parser = module.build_parser()
        args = parser.parse_args(runner_argv)
        module.validate_args(parser, args)
        command = module.build_run_command(args)
    except (Exception, SystemExit) as exc:
        raise PreflightBlocked("RUNNER_REJECTED", "runner_argv") from exc
    if not isinstance(command, str) or not command:
        raise PreflightBlocked("REMOTE_COMMAND_INVALID", "rendered_command")
    return command


def _protocol_declaration(pin: ProtocolPin) -> tuple:
    _require_sha(pin.record_sha256, "protocol_sha256")
    if not SAFE_ID.fullmatch(pin.arm_id):
        raise PreflightBlocked("ARM_ID_INVALID", "arm_id")
    if pin.interface != "decision-v2":
        raise PreflightBlocked("INTERFACE_NOT_ALLOWED", "interface")
    if pin.train_compute_dtype not in ("fp32", "bf16"):
        raise PreflightBlocked("TRAIN_DTYPE_INVALID", "train_compute_dtype")
    if pin.train_time_eval_compute_dtype != pin.train_compute_dtype:
        raise PreflightBlocked("TRAIN_EVAL_DTYPE_SPLIT", "train_time_eval_compute_dtype")
    if pin.standalone_eval_compute_dtype != "fp32":
        raise PreflightBlocked("STANDALONE_EVAL_DTYPE_INVALID", "standalone_eval_compute_dtype")
    if (isinstance(pin.gpu_sm_major, bool) or
            not isinstance(pin.gpu_sm_major, int) or pin.gpu_sm_major <= 0):
        raise PreflightBlocked("GPU_MAJOR_INVALID", "gpu_sm_major")
    if pin.train_compute_dtype == "bf16" and pin.gpu_sm_major < 8:
        raise PreflightBlocked("BF16_REQUIRES_SM80", "gpu_sm_major")
    return (pin.interface, pin.train_compute_dtype,
            pin.train_time_eval_compute_dtype,
            pin.standalone_eval_compute_dtype, pin.gpu_sm_major)


def validate_protocol_with_train(pin: ProtocolPin, train_tokens: list[str]) -> None:
    _protocol_declaration(pin)
    dtype_tokens = [token for token in train_tokens
                    if token == "--compute-dtype" or
                    token.startswith("--compute-dtype=")]
    if len(dtype_tokens) != 1 or dtype_tokens[0] != "--compute-dtype":
        raise PreflightBlocked("DTYPE_COUNT_OR_FORM", "--compute-dtype")
    index = train_tokens.index("--compute-dtype")
    if (index + 1 >= len(train_tokens) or
            train_tokens[index + 1].startswith("--")):
        raise PreflightBlocked("DTYPE_VALUE_MISSING", "--compute-dtype")
    if train_tokens[index + 1] != pin.train_compute_dtype:
        raise PreflightBlocked("DTYPE_DECLARATION_MISMATCH", "--compute-dtype")


def validate_matched_protocols(protocols: tuple[ProtocolPin, ...]) -> None:
    """Compare declarations; every arm still needs its own full job gate."""
    if not protocols:
        raise PreflightBlocked("MATCHED_ARMS_MISSING", "matched_protocols")
    identities = [_protocol_declaration(pin) for pin in protocols]
    arm_ids = [pin.arm_id for pin in protocols]
    if len(set(arm_ids)) != len(arm_ids):
        raise PreflightBlocked("DUPLICATE_ARM_ID", "arm_id")
    if any(identity != identities[0] for identity in identities[1:]):
        raise PreflightBlocked("MATCHED_ARM_MISMATCH", "matched_protocols")


def _validate_daemon(pin: DaemonPin, pool_digest: str,
                     adapter_digest: str) -> None:
    if isinstance(pin.pid, bool) or not isinstance(pin.pid, int) or pin.pid <= 0:
        raise PreflightBlocked("DAEMON_PID_INVALID", "daemon")
    _reject_controls(pin.started_utc, "daemon.started_utc")
    if not pin.started_utc:
        raise PreflightBlocked("DAEMON_STARTED_INVALID", "daemon.started_utc")
    if not isinstance(pin.cmdline, tuple) or not pin.cmdline:
        raise PreflightBlocked("DAEMON_CMDLINE_INVALID", "daemon.cmdline")
    for part in pin.cmdline:
        _reject_controls(part, "daemon.cmdline")
        if not part:
            raise PreflightBlocked("DAEMON_CMDLINE_INVALID", "daemon.cmdline")
    _require_sha(pin.pool_sha256, "daemon.pool_sha256")
    _require_sha(pin.adapter_sha256, "daemon.adapter_sha256")
    if pin.pool_sha256 != pool_digest or pin.adapter_sha256 != adapter_digest:
        raise PreflightBlocked("DAEMON_FILE_PIN_MISMATCH", "daemon")


def _preflight(job_bytes: bytes, pins: Pins, stage: str, head_provider,
               daemon_identity_provider=None, job_bytes_provider=None) -> dict:
    if stage not in ("submit", "worker"):
        raise PreflightBlocked("STAGE_INVALID", "stage")
    if not callable(head_provider):
        raise PreflightBlocked("HEAD_PROVIDER_MISSING", "worktree_head")
    if stage == "worker" and not callable(job_bytes_provider):
        raise PreflightBlocked("JOB_RECORD_PROVIDER_MISSING", "job")
    if not isinstance(pins.worktree_head, str) or not GIT_HEAD.fullmatch(pins.worktree_head):
        raise PreflightBlocked("HEAD_PIN_INVALID", "worktree_head")
    job = decode_job(job_bytes)
    job_sha = sha256_bytes(job_bytes)
    _require_sha(pins.job_sha256, "job_sha256")
    if job_sha != pins.job_sha256:
        raise PreflightBlocked("JOB_SHA_MISMATCH", "job")
    if stage == "worker" and job_bytes_provider() != job_bytes:
        raise PreflightBlocked("JOB_CHANGED", "job")
    if job["worktree"] != pins.worktree_path:
        raise PreflightBlocked("WORKTREE_MISMATCH", "worktree")
    if head_provider() != pins.worktree_head:
        raise PreflightBlocked("HEAD_MISMATCH", "worktree_head")

    snapshots = [read_file_snapshot(pin) for pin in
                 (pins.pool, pins.runner, pins.adapter, pins.protocol_file)]
    if (snapshots[2].digest != MODULE_SOURCE_SHA256 or
            pins.adapter.sha256 != MODULE_SOURCE_SHA256):
        raise PreflightBlocked("ADAPTER_SELF_MISMATCH", "adapter")
    if pins.protocol.record_sha256 != pins.protocol_file.sha256:
        raise PreflightBlocked("PROTOCOL_PIN_MISMATCH", "protocol_sha256")
    extra = job["extra"]
    if sha256_bytes(extra.encode("utf-8")) != pins.extra_sha256:
        raise PreflightBlocked("EXTRA_SHA_MISMATCH", "extra")
    extra_tokens = strict_shlex_split(extra, "extra")
    if canonical_argv_sha256(extra_tokens) != pins.parsed_extra_sha256:
        raise PreflightBlocked("PARSED_EXTRA_SHA_MISMATCH", "extra")

    direct_argv = build_colab_argv(job, extra_tokens)
    if canonical_argv_sha256(direct_argv) != pins.direct_argv_sha256:
        raise PreflightBlocked("DIRECT_ARGV_SHA_MISMATCH", "direct_argv")
    runner_argv = split_colab_argv(direct_argv)
    if canonical_argv_sha256(runner_argv) != pins.runner_argv_sha256:
        raise PreflightBlocked("RUNNER_ARGV_SHA_MISMATCH", "runner_argv")
    train_tokens = validate_runner_tokens(runner_argv)
    if canonical_argv_sha256(train_tokens) != pins.train_argv_sha256:
        raise PreflightBlocked("TRAIN_ARGV_SHA_MISMATCH", "train_argv")
    validate_protocol_with_train(pins.protocol, train_tokens)
    validate_matched_protocols((pins.protocol, *pins.matched_protocols))

    command = render_with_runner(snapshots[1], runner_argv)
    if sha256_bytes(command.encode("utf-8")) != pins.rendered_command_sha256:
        raise PreflightBlocked("RENDERED_COMMAND_SHA_MISMATCH", "rendered_command")
    remote_train = extract_remote_train_argv(command)
    if canonical_argv_sha256(remote_train) != pins.remote_train_argv_sha256:
        raise PreflightBlocked("REMOTE_TRAIN_SHA_MISMATCH", "remote_train_argv")
    validate_protocol_with_train(pins.protocol, remote_train)

    daemon_value = None
    if stage == "worker":
        if pins.daemon is None or not callable(daemon_identity_provider):
            raise PreflightBlocked("DAEMON_IDENTITY_MISSING", "daemon")
        daemon_value = daemon_identity_provider()
        if daemon_value != pins.daemon:
            raise PreflightBlocked("DAEMON_IDENTITY_MISMATCH", "daemon")
        _validate_daemon(pins.daemon, snapshots[0].digest, snapshots[2].digest)

    # Time-of-check/time-of-use guard: repeat every external identity check.
    for snapshot in snapshots:
        assert_snapshot_current(snapshot)
    repeated_command = render_with_runner(snapshots[1], runner_argv)
    if repeated_command != command:
        raise PreflightBlocked("RENDERED_COMMAND_CHANGED", "rendered_command")
    if extract_remote_train_argv(repeated_command) != remote_train:
        raise PreflightBlocked("REMOTE_TRAIN_CHANGED", "remote_train_argv")
    for snapshot in snapshots:
        assert_snapshot_current(snapshot)
    if stage == "worker" and job_bytes_provider() != job_bytes:
        raise PreflightBlocked("JOB_CHANGED", "job")
    if sha256_bytes(job_bytes) != job_sha:
        raise PreflightBlocked("JOB_CHANGED", "job")
    if head_provider() != pins.worktree_head:
        raise PreflightBlocked("HEAD_CHANGED", "worktree_head")
    if stage == "worker" and daemon_identity_provider() != pins.daemon:
        raise PreflightBlocked("DAEMON_CHANGED", "daemon")
    if sha256_bytes(command.encode("utf-8")) != pins.rendered_command_sha256:
        raise PreflightBlocked("RENDERED_COMMAND_CHANGED", "rendered_command")

    result = {
        "schema": RESULT_SCHEMA,
        "verdict": "PASS_PREFLIGHT_ONLY",
        "stage": stage,
        "evidence_id": f"{stage}-{job['id']}",
        "job_sha256": job_sha,
        "extra_sha256": pins.extra_sha256,
        "parsed_extra_sha256": pins.parsed_extra_sha256,
        "direct_argv_sha256": pins.direct_argv_sha256,
        "runner_argv_sha256": pins.runner_argv_sha256,
        "train_argv_sha256": pins.train_argv_sha256,
        "remote_train_argv_sha256": pins.remote_train_argv_sha256,
        "rendered_command_sha256": pins.rendered_command_sha256,
        "pool_sha256": snapshots[0].digest,
        "runner_sha256": snapshots[1].digest,
        "adapter_sha256": snapshots[2].digest,
        "protocol_sha256": snapshots[3].digest,
        "worktree_head": pins.worktree_head,
        "evidence_valid": True,
        "marks": [],
    }
    if daemon_value is not None:
        result["daemon"] = {
            "pid": daemon_value.pid,
            "started_utc": daemon_value.started_utc,
            "cmdline": list(daemon_value.cmdline),
            "pool_sha256": daemon_value.pool_sha256,
            "adapter_sha256": daemon_value.adapter_sha256,
        }
    return result


def _blocked(stage: str, error: PreflightBlocked, job_bytes: bytes) -> dict:
    marks = [error.code]
    try:
        job_sha = sha256_bytes(job_bytes)
    except Exception:
        job_sha = None
        marks.append("JOB_BYTES_INVALID")
    result = {
        "schema": RESULT_SCHEMA,
        "verdict": "BLOCKED",
        "stage": stage if stage in ("submit", "worker") else "unknown",
        "evidence_id": f"{stage}-blocked",
        "reason_code": error.code,
        "field": error.field,
        "job_sha256": job_sha,
        "evidence_valid": False,
        "marks": marks,
    }
    return result


def preflight_submit(job_bytes: bytes, pins: Pins, head_provider) -> dict:
    """Run the submit-side gate without writing queue or provider state."""
    try:
        return _preflight(job_bytes, pins, "submit", head_provider)
    except PreflightBlocked as error:
        return _blocked("submit", error, job_bytes)
    except (Exception, SystemExit) as error:
        return _blocked("submit", PreflightBlocked(
            "INTERNAL_ERROR", type(error).__name__), job_bytes)


def preflight_worker(job_bytes: bytes, pins: Pins, head_provider,
                     daemon_identity_provider, job_bytes_provider=None) -> dict:
    """Run the mandatory claimed-bytes gate before any provider subprocess."""
    try:
        return _preflight(job_bytes, pins, "worker", head_provider,
                          daemon_identity_provider, job_bytes_provider)
    except PreflightBlocked as error:
        return _blocked("worker", error, job_bytes)
    except (Exception, SystemExit) as error:
        return _blocked("worker", PreflightBlocked(
            "INTERNAL_ERROR", type(error).__name__), job_bytes)


TOP_EVIDENCE_KEYS = {
    "schema", "verdict", "stage", "evidence_id", "reason_code", "field",
    "job_sha256", "extra_sha256", "parsed_extra_sha256",
    "direct_argv_sha256", "runner_argv_sha256", "train_argv_sha256",
    "remote_train_argv_sha256", "rendered_command_sha256", "pool_sha256",
    "runner_sha256", "adapter_sha256", "protocol_sha256", "worktree_head",
    "daemon", "evidence_valid", "marks",
}
DAEMON_EVIDENCE_KEYS = {
    "pid", "started_utc", "cmdline", "pool_sha256", "adapter_sha256",
}


def sanitize_evidence(value) -> dict:
    """Return writable aggregate-only evidence and mark every unsafe value."""
    marks: list[str] = []

    def mark(code: str) -> None:
        if code not in marks:
            marks.append(code)

    def clean(item, field: str, allowed: set[str] | None = None):
        if isinstance(item, float) and not math.isfinite(item):
            mark("NONFINITE_EVIDENCE")
            if math.isnan(item):
                return "NONFINITE_NAN"
            return ("NONFINITE_POSITIVE_INFINITY" if item > 0
                    else "NONFINITE_NEGATIVE_INFINITY")
        if isinstance(item, dict):
            if field not in ("evidence", "daemon"):
                mark("EVIDENCE_FIELD_NOT_ALLOWED")
                return {}
            output = {}
            for key, child in item.items():
                if not isinstance(key, str) or (allowed is not None and
                                                key not in allowed):
                    mark("EVIDENCE_FIELD_NOT_ALLOWED")
                    continue
                output[key] = clean(child, key,
                                    DAEMON_EVIDENCE_KEYS if key == "daemon" else None)
            return output
        if isinstance(item, (list, tuple)):
            if field not in ("cmdline", "marks"):
                mark("EVIDENCE_FIELD_NOT_ALLOWED")
                return []
            return [clean(child, field) for child in item]
        if isinstance(item, str) and any(ord(char) < 32 or ord(char) == 127
                                        for char in item):
            mark("EVIDENCE_FIELD_NOT_ALLOWED")
            return None
        if (isinstance(item, int) and not isinstance(item, bool) and
                not -(1 << 63) <= item < (1 << 63)):
            mark("EVIDENCE_FIELD_NOT_ALLOWED")
            return None
        if item is None or isinstance(item, (str, int, bool)):
            return item
        if isinstance(item, float):
            return item
        mark("EVIDENCE_FIELD_NOT_ALLOWED")
        return None

    if not isinstance(value, dict):
        mark("EVIDENCE_TYPE_INVALID")
        value = {}
    cleaned = clean(value, "evidence", TOP_EVIDENCE_KEYS)
    hash_fields = (
        "job_sha256", "extra_sha256", "parsed_extra_sha256",
        "direct_argv_sha256", "runner_argv_sha256", "train_argv_sha256",
        "remote_train_argv_sha256", "rendered_command_sha256",
        "pool_sha256", "runner_sha256", "adapter_sha256", "protocol_sha256",
    )
    for field in hash_fields:
        item = cleaned.get(field)
        if item is not None and (not isinstance(item, str) or
                                 not SHA256.fullmatch(item)):
            mark("EVIDENCE_HASH_INVALID")
            cleaned[field] = None
    head = cleaned.get("worktree_head")
    if head is not None and (not isinstance(head, str) or
                             not GIT_HEAD.fullmatch(head)):
        mark("EVIDENCE_HASH_INVALID")
        cleaned["worktree_head"] = None
    daemon = cleaned.get("daemon")
    if daemon is not None:
        if not isinstance(daemon, dict):
            mark("EVIDENCE_FIELD_NOT_ALLOWED")
        else:
            if (isinstance(daemon.get("pid"), bool) or
                    not isinstance(daemon.get("pid"), int)):
                mark("EVIDENCE_FIELD_NOT_ALLOWED")
            if not isinstance(daemon.get("started_utc"), str):
                mark("EVIDENCE_FIELD_NOT_ALLOWED")
            cmdline = daemon.get("cmdline")
            if (not isinstance(cmdline, list) or
                    any(not isinstance(part, str) or not part for part in cmdline)):
                mark("EVIDENCE_FIELD_NOT_ALLOWED")
            for key in ("pool_sha256", "adapter_sha256"):
                digest = daemon.get(key)
                if not isinstance(digest, str) or not SHA256.fullmatch(digest):
                    mark("EVIDENCE_HASH_INVALID")
    if cleaned.get("schema") != RESULT_SCHEMA:
        mark("EVIDENCE_SCHEMA_INVALID")
        cleaned["schema"] = RESULT_SCHEMA
    if cleaned.get("stage") not in ("submit", "worker", "unknown"):
        mark("EVIDENCE_STAGE_INVALID")
        cleaned["stage"] = "unknown"
    if not isinstance(cleaned.get("evidence_valid"), bool):
        mark("EVIDENCE_VALIDITY_INVALID")
        cleaned["evidence_valid"] = False

    raw_marks = cleaned.get("marks", [])
    if not isinstance(raw_marks, list):
        mark("EVIDENCE_FIELD_NOT_ALLOWED")
        raw_marks = []
    stable_marks = []
    for code in raw_marks:
        if not isinstance(code, str) or not STABLE_CODE.fullmatch(code):
            mark("EVIDENCE_FIELD_NOT_ALLOWED")
            continue
        stable_marks.append(code)
    reason = cleaned.get("reason_code")
    if reason is not None and (not isinstance(reason, str) or
                               not STABLE_CODE.fullmatch(reason)):
        mark("EVIDENCE_FIELD_NOT_ALLOWED")
        cleaned.pop("reason_code", None)
    field = cleaned.get("field")
    if field is not None:
        if (not isinstance(field, str) or len(field) > 256 or
                any(ord(char) < 32 or ord(char) == 127 for char in field)):
            mark("EVIDENCE_FIELD_NOT_ALLOWED")
            cleaned["field"] = "evidence"

    verdict = cleaned.get("verdict", "BLOCKED")
    if verdict not in ("PASS_PREFLIGHT_ONLY", "BLOCKED"):
        mark("EVIDENCE_VERDICT_INVALID")
        verdict = "BLOCKED"
    evidence_id = cleaned.get("evidence_id")
    if evidence_id is not None and (not isinstance(evidence_id, str) or
                                    not SAFE_ID.fullmatch(evidence_id)):
        mark("EVIDENCE_ID_INVALID")
    if verdict == "PASS_PREFLIGHT_ONLY":
        if cleaned.get("reason_code") is not None:
            mark("EVIDENCE_VERDICT_INVALID")
            cleaned.pop("reason_code", None)
        required = (
            "evidence_id", "job_sha256", "extra_sha256",
            "parsed_extra_sha256", "direct_argv_sha256", "runner_argv_sha256",
            "train_argv_sha256", "remote_train_argv_sha256",
            "rendered_command_sha256", "pool_sha256", "runner_sha256",
            "adapter_sha256", "protocol_sha256", "worktree_head",
        )
        if any(cleaned.get(key) is None for key in required):
            mark("EVIDENCE_MISSING")
        if cleaned.get("evidence_valid") is not True:
            mark("EVIDENCE_VALIDITY_INVALID")
        if cleaned.get("stage") == "worker":
            daemon = cleaned.get("daemon")
            if not isinstance(daemon, dict):
                mark("EVIDENCE_MISSING")
            else:
                for key, top_key in (("pool_sha256", "pool_sha256"),
                                     ("adapter_sha256", "adapter_sha256")):
                    if daemon.get(key) != cleaned.get(top_key):
                        mark("EVIDENCE_DAEMON_MISMATCH")
    if marks or stable_marks:
        verdict = "BLOCKED"
    cleaned["verdict"] = verdict
    cleaned["marks"] = list(dict.fromkeys([*stable_marks, *marks]))
    cleaned.setdefault("stage", "unknown")
    cleaned.setdefault("evidence_id", "preflight-blocked")
    if verdict == "BLOCKED":
        cleaned.setdefault("field", "evidence")
        cleaned["evidence_valid"] = False
        if "reason_code" not in cleaned:
            cleaned["reason_code"] = (cleaned["marks"][0] if cleaned["marks"]
                                      else "EVIDENCE_INVALID")
        if not cleaned["marks"]:
            cleaned["marks"] = [cleaned["reason_code"]]
    return cleaned


def _fallback_blocked() -> dict:
    return {
        "schema": RESULT_SCHEMA, "verdict": "BLOCKED", "stage": "unknown",
        "evidence_id": "preflight-blocked",
        "reason_code": "EVIDENCE_SANITIZE_FAILED", "field": "evidence",
        "evidence_valid": False, "marks": ["EVIDENCE_SANITIZE_FAILED"],
    }


def write_evidence(value, directory: str | os.PathLike) -> Path:
    """Write sanitized evidence with O_EXCL, directory 0700 and file 0600."""
    target_dir = Path(directory)
    try:
        try:
            cleaned = sanitize_evidence(value)
        except (Exception, SystemExit):
            cleaned = _fallback_blocked()
        target_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory_stat = os.lstat(target_dir)
        if (not stat.S_ISDIR(directory_stat.st_mode) or
                stat.S_ISLNK(directory_stat.st_mode)):
            raise PreflightBlocked("EVIDENCE_DIR_INVALID", str(target_dir))
        os.chmod(target_dir, 0o700)
        if stat.S_IMODE(os.lstat(target_dir).st_mode) != 0o700:
            raise PreflightBlocked("EVIDENCE_DIR_INVALID", str(target_dir))
        evidence_id = cleaned.get("evidence_id", "preflight-blocked")
        if not isinstance(evidence_id, str) or not SAFE_ID.fullmatch(evidence_id):
            evidence_id = "preflight-blocked"
            cleaned["marks"] = list(dict.fromkeys(
                [*cleaned.get("marks", []), "EVIDENCE_ID_INVALID"]))
            cleaned["verdict"] = "BLOCKED"
            cleaned["evidence_valid"] = False
        path = target_dir / f"{evidence_id}.json"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(path, flags, 0o600)
        with os.fdopen(descriptor, "w") as handle:
            json.dump(cleaned, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.chmod(path, 0o600)
        file_stat = os.lstat(path)
        if (not stat.S_ISREG(file_stat.st_mode) or
                stat.S_ISLNK(file_stat.st_mode) or
                stat.S_IMODE(file_stat.st_mode) != 0o600):
            raise PreflightBlocked("EVIDENCE_FILE_INVALID", str(path))
        return path
    except PreflightBlocked:
        raise
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        raise PreflightBlocked("EVIDENCE_WRITE_FAILED", str(target_dir)) from exc
