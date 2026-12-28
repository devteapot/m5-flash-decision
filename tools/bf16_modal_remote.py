#!/usr/bin/env python3
"""Two-phase remote core for one bounded Modal L4 BF16/FP32 probe.

Phase `preflight` stops before training and returns a bundle for local rehashing.
Phase `train` runs only after the local wrapper verifies that bundle and sends the
exact preflight/GO/binary hashes. Both phases share one Modal Sandbox and GPU UUID.
"""
from __future__ import annotations

import time
import os
PROCESS_STARTED = time.monotonic()

# Modal copy_from_local does not document mode preservation.  When executed as
# the remote script (never on a local test import), normalize only the pinned
# bootstrap/input files before importing any project module.  This work is inside
# PROCESS_STARTED and therefore inside the phase's hierarchical O root.
if __name__ == "__main__":
    _BOOTSTRAP_DIR = os.path.dirname(os.path.abspath(__file__))
    os.chmod(_BOOTSTRAP_DIR, 0o700)
    for _name in ("bf16_modal_remote.py", "bf16_matched_driver.py",
                  "bf16_exact_mangled_matcher.py", "bf16_modal_accounting.py"):
        os.chmod(os.path.join(_BOOTSTRAP_DIR, _name), 0o600)
    for _path in ("/root/bf16-modal-evidence.json", "/root/bf16-modal-package.tar.gz",
                  "/root/bf16-modal-stage-b-admission.json"):
        if os.path.exists(_path):
            os.chmod(_path, 0o600)

import argparse
import copy
from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import platform

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import bf16_matched_driver as driver
import bf16_exact_mangled_matcher as matcher
import bf16_modal_accounting as accounting_rule

SCHEMA = "bf16-integrated-modal-result-v1"
PENDING_TRAIN_VERDICT = "PASS_PENDING_RECONCILIATION"
HELPER = "__cuda_sm70_warpsync"
CAPS = {"per_process_seconds": 90, "local_seconds": 900,
        "function_seconds": 600, "internal_seconds": 540}
EXECUTABLE_BUNDLE_PATHS = {"fp32-build/train", "bf16-build/train"}
EXECUTABLE_REMOTE_MODES = {"0700", "0755"}
RULING_SHA = "dd710594b23ffdc0e65d22a856a403925f8cd3541562c98955d40aed4b726499"
ACCOUNTING_RULING_SHA = accounting_rule.ACCOUNTING_RULING_SHA
IMAGE_DIGEST = "sha256:14c54fad24b376ab78a70e1ef6595a2b7c8cdbf187e4f9b76de99a926fb62460"
IMAGE_REFERENCE = "docker.io/nvidia/cuda@" + IMAGE_DIGEST
IMAGE_PLATFORM = "linux/amd64"
IMAGE_APT_PACKAGES = ("build-essential", "cmake", "binutils")
RUNTIME_FINGERPRINT_SCHEMA = "bf16-modal-runtime-fingerprint-v1"
ADMISSION_FORMULA = accounting_rule.FORMULA
BOUND_MARGIN_RULE = accounting_rule.MARGIN_RULE
ADMISSION_C_MEASUREMENT = "MEASURED_TIMER_RESIDUAL_BOUND_PLUS_30S_FLOOR__NO_KNOWN_WORK"
MODAL_C_FORMULA = "30 + ceil(remote_timer_residual_bound)"
TRANSPORT_ACCOUNTING_CLASS = "LOCAL_WRAPPER_SDK_COPY_API__LOCAL_900_ONLY__NOT_C"
PHASE_ACCOUNTING_BOUNDARY = "OUTER_EXEC_ENVELOPE__TAIL_ONCE_O_MAY_INCLUDE_SDK_WAIT__NO_FIXED_CLAMP"


class ProbeFail(Exception):
    def __init__(self, verdict, code, message):
        super().__init__(message)
        self.verdict = verdict
        self.code = code
        self.message = message


def blocked(code, message):
    raise ProbeFail("BLOCKED", code, message)


def issues(code, message):
    raise ProbeFail("ISSUES", code, message)


def require(condition, code, message, verdict="BLOCKED"):
    if not condition:
        raise ProbeFail(verdict, code, message)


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


def build_command_seconds(components):
    return accounting_rule.deterministic_sum(
        row["seconds"] for row in components.values())


def private_tar_filter(member):
    """Normalize archive modes without changing the remote executable files."""
    if member.isfile():
        member.mode = 0o600
    elif member.isdir():
        member.mode = 0o700
    return member


class Accounting:
    """Hierarchical exclusive timers: every known operation has a named class.

    Parent exclusive time subtracts direct children, so nested driver/probe methods
    never double-count subprocesses, data passes, or training commands.
    """

    def __init__(self, phase, started=None):
        self.phase = phase
        self.components = []
        self.stack = []
        self.closed = False
        self.negative_exclusive = []
        self._push(f"{phase}_orchestration", "O")
        if started is not None:
            self.stack[0]["started"] = float(started)

    def _push(self, name, kind, argv=None):
        frame = {"name": name, "class": kind, "argv": argv,
                 "started": time.monotonic(), "child_seconds": 0.0, "child_walls": []}
        self.stack.append(frame)

    @contextmanager
    def measure(self, name, kind="O", argv=None):
        require(not self.closed and self.stack, "ACCOUNTING_CLOSED", name)
        require(kind in {"B", "D", "O", "T"}, "ACCOUNTING_CLASS", kind)
        self._push(name, kind, list(argv) if argv is not None else None)
        frame = self.stack[-1]
        try:
            yield
        finally:
            wall = time.monotonic() - frame["started"]
            self.stack.pop()
            exclusive = wall - frame["child_seconds"]
            if exclusive < -0.001:
                self.negative_exclusive.append({"name": name, "seconds": exclusive})
            component = {"name": name, "class": kind,
                         "seconds": max(0.0, exclusive),
                         "inclusive_seconds": wall}
            if frame["argv"] is not None:
                component["argv"] = frame["argv"]
            self.components.append(component)
            if self.stack:
                parent = self.stack[-1]
                parent["child_walls"].append(wall)
                parent["child_seconds"] = accounting_rule.deterministic_sum(parent["child_walls"])

    def close(self):
        require(not self.closed and len(self.stack) == 1,
                "ACCOUNTING_OPEN", "all nested timers must close before phase close")
        frame = self.stack[0]
        wall = time.monotonic() - frame["started"]
        exclusive = wall - frame["child_seconds"]
        if exclusive < -0.001:
            self.negative_exclusive.append({"name": frame["name"], "seconds": exclusive})
        self.components.append({"name": frame["name"], "class": "O",
                                "seconds": max(0.0, exclusive),
                                "inclusive_seconds": wall})
        self.stack = []
        self.closed = True
        accounted = accounting_rule.deterministic_sum(row["seconds"] for row in self.components)
        residual = wall - accounted
        if -0.001 <= residual < 0:
            wall = accounted
            residual = 0.0
        valid = (not self.negative_exclusive and math.isfinite(residual) and
                 0.0 <= residual <= 0.05)
        return {"schema": "bf16-modal-accounting-v1", "phase": self.phase,
                "valid": valid, "phase_wall_seconds": wall,
                "accounted_seconds": accounted, "timer_residual_seconds": residual,
                "negative_exclusive": self.negative_exclusive,
                "components": copy.deepcopy(self.components)}


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        value = json.load(handle)
    require(isinstance(value, dict), "JSON_ROOT", str(path))
    return value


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


def private_dir(path):
    path = Path(path)
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(path, 0o700)


def private_file(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(path.parent, 0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
    os.chmod(path, 0o600)


def no_nulls(value, path="go"):
    if value is None:
        blocked("GO_NULL_FIELD", path)
    if isinstance(value, dict):
        for key, item in value.items():
            no_nulls(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            no_nulls(item, f"{path}[{index}]")


def training_commands(evidence):
    """Return the exact four argv lists accepted from the preserved driver."""
    root = Path(evidence["remote_root"])
    data_dir = root / "data"
    output_dir = root / "output"
    init_path = data_dir / "init_checkpoint.bin"
    init_sha = evidence.get("init_checkpoint_sha256")
    require(isinstance(init_sha, str) and re.fullmatch(r"[0-9a-f]{64}", init_sha),
            "INIT_PIN_MISMATCH", "init checkpoint SHA-256 required")
    commands = []
    for repeat in range(4):
        precision = "fp32" if repeat % 2 == 0 else "bf16"
        pin = evidence["go_template"]["model_pins"][precision]
        # R3: the pinned expected argv carries the same verified content hash
        # that the shared driver computes from the verified init file.
        command = [str(root / f"{precision}-build" / "train"),
                   "--data", str(data_dir),
                   "--time-budget", f"{evidence['caps']['per_process_seconds']:g}",
                   *driver.TRAIN_ARGUMENTS,
                   "--init-from", str(init_path),
                   "--init-from-sha256", init_sha]
        if pin["compute_dtype_mode"] == "explicit":
            command.extend(["--compute-dtype", precision])
        command.extend(["--output", str(output_dir / f"repeat-{repeat}-{precision}.bin")])
        commands.append(command)
    require(len(commands) == 4, "TRAIN_ARGV_COUNT", "four commands required")
    require(all("--od" not in command and "--pmc" not in command and
                "--split" not in command for command in commands),
            "OD_TRAIN_ARGUMENT", "OD/PMC/split flags are forbidden")
    return commands


def make_go(evidence, binaries, runtime_tools=None):
    """Fill the preserved stage0 GO only after both binary hashes exist."""
    runtime_tools = runtime_tools or {}
    nvidia_path = runtime_tools.get("nvidia-smi", {}).get("path", evidence["nvidia_smi_bin"])
    cmake_path = runtime_tools.get("cmake", {}).get("path", "/usr/bin/cmake")
    require(Path(nvidia_path).is_absolute() and Path(cmake_path).is_absolute(),
            "GO_TOOL_PATHS", "absolute runtime tool paths required")
    go = copy.deepcopy(evidence["go_template"])
    root = Path(evidence["remote_root"])
    go.update({
        "schema": "bf16-matched-driver-go-v1",
        "execution_class": "real_training",
        "training_authorized": True,
        "job_authorized": True,
        "base_commit": evidence["base_commit"],
        "proposal_commit": evidence["proposal_commit"],
        "shared_driver_sha256": evidence["driver_sha256"],
        "data_manifest_path": str(root / "go" / "data-manifest.json"),
        "data_manifest_sha256": evidence["data_manifest_sha256"],
        "checkpoint_identity_sha256": evidence["checkpoint_identity_sha256"],
        "init_checkpoint_sha256": evidence["init_checkpoint_sha256"],
        "expected_num_params": evidence["expected_num_params"],
        "expected_steps": evidence["expected_steps"],
        "expected_val_examples": evidence["expected_val_examples"],
        "expected_checkpoint_bytes": evidence["expected_checkpoint_bytes"],
        "caps": dict(evidence["caps"]),
        "nvidia_smi_bin": nvidia_path,
        "status": "PINNED_AFTER_SASS_BEFORE_TRAINING",
        "integration_head": evidence["integration_head"],
        "accepted_matcher_head": evidence["accepted_matcher_head"],
        "ruling_sha256": evidence["ruling_sha256"],
        "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
        "accounting_module_sha256": evidence["accounting_module_sha256"],
        "admission_formula": ADMISSION_FORMULA,
        "bound_margin_rule": BOUND_MARGIN_RULE,
        "remote_runner_sha256": evidence["remote_runner_sha256"],
        "provider": "modal", "image_digest": evidence["image_digest"],
        "image_reference": evidence["image_reference"],
        "image_platform": evidence["image_platform"],
        "image_apt_packages": list(evidence["image_apt_packages"]),
        "usd_cap": evidence["usd_cap"],
    })
    require(set(go["model_pins"]) == {"fp32", "bf16"}, "GO_MODEL_PINS", "both precisions")
    for precision in ("fp32", "bf16"):
        pin = go["model_pins"][precision]
        pin.update({
            "source_dir": str(root / f"{precision}-src"),
            "build_command": [cmake_path, "--build",
                              str(root / f"{precision}-build"),
                              "--target", "train", "-j8"],
            "train_bin": str(root / f"{precision}-build" / "train"),
            "train_bin_sha256": binaries[precision]["sha256"],
            "files": dict(evidence["source_file_maps"][precision]),
            "compute_dtype_mode": "default_fp32" if precision == "fp32" else "explicit",
        })
    no_nulls(go)
    require(go["base_commit"] == driver.BASE_COMMIT and
            go["proposal_commit"] == driver.PROPOSAL_COMMIT,
            "DRIVER_PROPOSAL_PIN", "preserved driver proposal pin mismatch")
    require(go["caps"] == CAPS, "GO_CAPS", "exact frozen caps required")
    return go


class IntegratedDriver(driver.Driver):
    """Preserved driver plus shared deadline, exact argv, and nested accounting."""

    def __init__(self, args, *, outer_deadline, expected_commands, accounting):
        super().__init__(args)
        self.outer_deadline = outer_deadline
        self.expected_commands = expected_commands
        self.accounting = accounting
        self.actual_commands = []
        self.data_pass_index = 0
        self.uuid_index = 0
        self.parse_index = 0

    def validate_go(self):
        with self.accounting.measure("driver:validate_go", "O"):
            super().validate_go()
            self.budget.deadline = min(self.budget.deadline, self.outer_deadline)
            self.budget.require_remaining()

    def verify_model_pin(self, precision):
        with self.accounting.measure(f"driver:verify_model_pin:{precision}", "O"):
            return super().verify_model_pin(precision)

    def verify_data(self):
        self.data_pass_index += 1
        with self.accounting.measure(f"driver:data:{self.data_pass_index}", "D"):
            return super().verify_data()

    def execute(self, command, *, cwd, timeout, timeout_code):
        is_train = ("--init-from" in command and "--output" in command and
                    "--max-steps" in command)
        build_precisions = [precision for precision, pin in self.go.get("model_pins", {}).items()
                            if command == pin.get("build_command")]
        if is_train:
            index = len(self.actual_commands)
            name = f"driver:execute:train:{index}"
            kind = "T"
        elif build_precisions:
            name = f"driver:execute:build:{build_precisions[0]}"
            kind = "B"
        elif "--query-gpu=uuid" in command:
            name = "driver:execute:uuid"
            kind = "O"
        else:
            name = "driver:execute:other"
            kind = "O"
        with self.accounting.measure(name, kind, command):
            if is_train:
                index = len(self.actual_commands)
                if index >= len(self.expected_commands):
                    raise driver.Fail("BLOCKED", "TRAIN_ARGV_UNKNOWN", "unexpected training process")
                if command != self.expected_commands[index]:
                    raise driver.Fail("BLOCKED", "TRAIN_ARGV_MISMATCH",
                                      f"repeat {index} argv differs from the pinned command")
                self.actual_commands.append(list(command))
            return super().execute(command, cwd=cwd, timeout=timeout, timeout_code=timeout_code)

    def gpu_uuid(self):
        self.uuid_index += 1
        with self.accounting.measure(f"driver:gpu_uuid:{self.uuid_index}", "O"):
            return super().gpu_uuid()

    def build(self, precision, pin):
        with self.accounting.measure(f"driver:build:{precision}", "O"):
            return super().build(precision, pin)

    def parse_train(self, stdout, precision, output, dtype_mode):
        self.parse_index += 1
        with self.accounting.measure(f"driver:parse_train:{self.parse_index}", "O"):
            return super().parse_train(stdout, precision, output, dtype_mode)

    def train(self, repeat, precision, pin):
        with self.accounting.measure(f"driver:train:{repeat}", "O"):
            return super().train(repeat, precision, pin)

    def run(self):
        with self.accounting.measure("driver:run", "O"):
            return super().run()

    def result(self, verdict, code, message):
        with self.accounting.measure("driver:result", "O"):
            result = super().result(verdict, code, message)
            result["training_argv"] = self.actual_commands
            result["training_argv_sha256"] = combined_sha(self.actual_commands)
            result["expected_training_argv_sha256"] = combined_sha(self.expected_commands)
            return result


class IntegratedProbe:
    def __init__(self, evidence, *, phase, workdir, tarball, evidence_sha256,
                 preflight_sha256=None, go_sha256=None, binary_shas=None,
                 remaining_seconds=None, local_admission=None, admission_sha256=None,
                 sandbox_id=None, image_id=None):
        require(phase in {"preflight", "train"}, "PHASE", phase)
        require(isinstance(sandbox_id, str) and
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}", sandbox_id),
                "MODAL_SANDBOX_ID", "exact Modal Sandbox ID required")
        require(isinstance(image_id, str) and
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}", image_id),
                "MODAL_IMAGE_ID", "exact Modal image ID required")
        self.evidence = evidence
        self.phase = phase
        self.sandbox_id = sandbox_id
        self.image_id = image_id
        self.workdir = Path(workdir)
        self.tarball = Path(tarball) if tarball else None
        self.evidence_sha256 = evidence_sha256
        self.preflight_path = self.workdir / "preflight-result.json"
        self.result_path = self.workdir / ("preflight-result.json" if phase == "preflight" else "result.json")
        self.go_path = self.workdir / "go" / "go.json"
        self.preflight_sha256 = preflight_sha256
        self.expected_go_sha256 = go_sha256
        self.expected_binary_shas = binary_shas or {}
        self.local_admission = local_admission
        self.admission_sha256 = admission_sha256
        if phase == "train":
            require(isinstance(local_admission, dict) and
                    isinstance(admission_sha256, str) and
                    re.fullmatch(r"[0-9a-f]{64}", admission_sha256),
                    "ADMISSION_MISSING", "hash-bound Stage-B admission record required")
        self.started = PROCESS_STARTED
        self.accounting = Accounting(phase, started=PROCESS_STARTED)
        self.accounting_summary = None
        self.function_deadline = self.started + CAPS["function_seconds"]
        self.internal_deadline = self.started + CAPS["internal_seconds"]
        if phase == "preflight":
            remaining = float(CAPS["internal_seconds"])
            self.remote_deadline = min(self.function_deadline, self.internal_deadline)
            self.deadline = self.started + remaining
        else:
            require(isinstance(remaining_seconds, (int, float)) and
                    not isinstance(remaining_seconds, bool) and
                    math.isfinite(float(remaining_seconds)) and
                    0 < float(remaining_seconds) <= CAPS["internal_seconds"],
                    "TRAIN_BUDGET", "positive combined remote remaining budget required")
            remaining = float(remaining_seconds)
            self.remote_deadline = self.started + remaining
            self.deadline = self.remote_deadline
            require(self.deadline > self.started, "TRAIN_BUDGET", "no remote budget remains")
        self.remaining_seconds_at_start = remaining
        self.raw_dir = self.workdir / "raw"
        self.raw_files = []
        self.binaries = {}
        self.sass = {}
        self.hardware = None
        self.runtime_identity = None
        self.tools = {}
        self.go_sha256 = go_sha256
        self.driver_result = None
        self.actual_commands = []
        self.record = self._new_record()
        if phase == "train":
            with self.accounting.measure("train:load_preflight", "O"):
                self._load_preflight()
    def _new_record(self):
        return {
            "schema": SCHEMA, "verdict": "BLOCKED", "complete": False,
            "issues": [], "aggregate_only": True, "raw_content_included": False,
            "provider": "modal", "gpu": "L4", "compute_capability": "8.9",
            "phase": self.phase, "sandbox_id": self.sandbox_id, "image_id": self.image_id,
            "image_digest": IMAGE_DIGEST, "image_reference": IMAGE_REFERENCE,
            "image_platform": IMAGE_PLATFORM, "image_apt_packages": list(IMAGE_APT_PACKAGES),
            "integration_head": self.evidence["integration_head"],
            "accepted_matcher_head": self.evidence["accepted_matcher_head"],
            "ruling_sha256": RULING_SHA,
            "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
            "admission_formula": ADMISSION_FORMULA,
            "bound_margin_rule": BOUND_MARGIN_RULE,
            "accounting_module_sha256": self.evidence["accounting_module_sha256"],
            "remote_runner_sha256": self.evidence["remote_runner_sha256"],
            "matcher_sha256": self.evidence["matcher_sha256"],
            "driver_sha256": self.evidence["driver_sha256"],
            "caps": dict(self.evidence["caps"]), "usd_cap": 1.0,
            "modal_sandbox_creations": 1, "automatic_retry": False, "provider_fallback": False,
            "training_processes_executed": 0, "od_training": False, "pmc_used": False,
            "quality_claim": False, "timing_claim": False,
            "training_readiness_claim": False, "cross_provider_claim": False,
        }
    def _load_preflight(self):
        require(self.preflight_path.is_file(), "PREFLIGHT_MISSING", str(self.preflight_path))
        require(sha256_file(self.preflight_path) == self.preflight_sha256,
                "PREFLIGHT_SHA_MISMATCH", "local preflight hash mismatch")
        saved = load_json(self.preflight_path)
        require(saved.get("verdict") == "PASS_PREFLIGHT" and
                saved.get("training_processes_executed") == 0 and
                saved.get("pretraining_gates", {}).get("sass_census") is True,
                "PREFLIGHT_NOT_PASS", "training requires a passing preflight")
        require(saved.get("evidence_sha256") == self.evidence_sha256 and
                saved.get("caps") == CAPS and saved.get("provider") == "modal" and
                saved.get("sandbox_id") == self.sandbox_id and saved.get("image_id") == self.image_id,
                "PREFLIGHT_EVIDENCE_BINDING", "preflight evidence/caps/Modal identity mismatch")
        current_identities = {
            "remote_runner_sha256": sha256_file(Path(__file__).resolve()),
            "driver_sha256": sha256_file(Path(driver.__file__).resolve()),
            "matcher_sha256": sha256_file(Path(matcher.__file__).resolve()),
            "accounting_module_sha256": sha256_file(Path(accounting_rule.__file__).resolve()),
        }
        for key, current in current_identities.items():
            require(saved.get(key) == current == self.evidence.get(key),
                    "PHASE_IDENTITY_MISMATCH", key)
        self.record = saved
        self.record["phase"] = "train"
        self.raw_files = list(saved.get("raw_files", []))
        self.binaries = dict(saved.get("binaries", {}))
        self.sass = dict(saved.get("sass", {}))
        self.hardware = saved.get("hardware")
        self.runtime_identity = saved.get("runtime_identity")
        self.go_sha256 = saved.get("go_sha256")
        require(set(self.binaries) == {"fp32", "bf16"} and isinstance(self.hardware, dict),
                "PREFLIGHT_ARTIFACTS", "both binaries and hardware are required")
        require(self.expected_go_sha256 == self.go_sha256,
                "GO_SHA_MISMATCH", "local GO hash mismatch")
        saved_identity = self.runtime_identity
        require(isinstance(saved_identity, dict), "RUNTIME_FINGERPRINT_MISMATCH", "fingerprint missing")
        identity_base = {key: value for key, value in saved_identity.items()
                         if key != "fingerprint_sha256"}
        require(saved_identity.get("schema") == RUNTIME_FINGERPRINT_SCHEMA and
                saved_identity.get("provider") == "modal" and
                saved_identity.get("ruling_sha256") == RULING_SHA == self.evidence.get("ruling_sha256") and
                saved_identity.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
                saved_identity.get("accounting_module_sha256") == self.evidence.get("accounting_module_sha256") and
                saved_identity.get("admission_formula") == ADMISSION_FORMULA and
                saved_identity.get("C_measurement") == ADMISSION_C_MEASUREMENT and
                saved_identity.get("sandbox_id") == self.sandbox_id and
                saved_identity.get("image", {}).get("modal_image_id") == self.image_id and
                saved_identity.get("image", {}).get("digest") == IMAGE_DIGEST and
                saved_identity.get("image", {}).get("reference") == IMAGE_REFERENCE and
                saved_identity.get("remote_absolute_paths") == self.evidence["remote_paths"] and
                saved_identity.get("fingerprint_sha256") == combined_sha(identity_base),
                "RUNTIME_FINGERPRINT_MISMATCH", "saved Modal runtime fingerprint is invalid")
        admission = self.local_admission
        gate = admission.get("admission")
        expected_argv = training_commands(self.evidence)
        require(admission.get("schema") == "bf16-modal-pretraining-verification-v1" and
                admission.get("verdict") == "PASS" and
                admission.get("preflight_sha256") == self.preflight_sha256 and
                admission.get("preflight_result_sha256") == self.preflight_sha256 and
                admission.get("go_sha256") == self.go_sha256 and
                admission.get("binaries") == self.binaries and
                admission.get("runtime_identity") == saved_identity and
                admission.get("integration_head") == self.evidence["integration_head"] and
                admission.get("review_sha256") == self.evidence["review_sha256"] and
                admission.get("ruling_sha256") == RULING_SHA and
                admission.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
                admission.get("accounting_module_sha256") == self.evidence["accounting_module_sha256"] and
                admission.get("sandbox_id") == self.sandbox_id and
                admission.get("image_id") == self.image_id and
                admission.get("image_digest") == IMAGE_DIGEST and
                admission.get("image_reference") == IMAGE_REFERENCE and
                admission.get("gpu_uuid") == self.hardware.get("uuid") and
                admission.get("expected_training_argv") == expected_argv and
                admission.get("expected_training_argv_sha256") == combined_sha(expected_argv) and
                admission.get("stage_b_transport_verified") is True and
                admission.get("stage_b_sandbox_id") == self.sandbox_id and
                admission.get("stage_b_image_id") == self.image_id and
                admission.get("stage_b_gpu_uuid") == self.hardware.get("uuid"),
                "ADMISSION_BINDING", "Stage-B admission identity/argv/transport mismatch")
        bundle_path = Path(self.evidence["remote_paths"]["preflight_bundle"])
        require(sha256_file(bundle_path) == admission.get("preflight_bundle_sha256") and
                bundle_path.stat().st_size == admission.get("preflight_bundle_bytes"),
                "ADMISSION_BUNDLE_BINDING", "locally verified bundle/bytes differ from remote bundle")
        sidecar_path = Path(self.evidence["remote_paths"]["preflight_accounting"])
        require(sha256_file(sidecar_path) == admission.get("preflight_accounting_file_sha256"),
                "ADMISSION_ACCOUNTING_FILE_SHA", "preflight accounting sidecar file hash")
        sidecar = load_json(sidecar_path)
        sidecar_sha = combined_sha(sidecar)
        require(sidecar_sha == admission.get("preflight_accounting_sha256") and
                sidecar.get("result_sha256") == self.preflight_sha256 and
                sidecar.get("bundle_sha256") == admission.get("preflight_bundle_sha256"),
                "ADMISSION_ACCOUNTING_BINDING", "sidecar payload/result/bundle mismatch")
        write_seconds = admission_number(admission.get("preflight_accounting_write_seconds"),
                                         "ADMISSION_ACCOUNTING_WRITE", "preflight sidecar write")
        require(combined_sha({"payload_sha256": sidecar_sha, "write_seconds": write_seconds}) ==
                admission.get("preflight_accounting_write_binding"),
                "ADMISSION_ACCOUNTING_WRITE", "sidecar write-time binding mismatch")
        go = load_json(self.go_path)
        require(sha256_file(self.go_path) == self.go_sha256,
                "GO_SHA_MISMATCH", "GO changed before accounting recomputation")
        bound = accounting_call(
            accounting_rule.derive_bound, sidecar, write_seconds,
            saved, go, self.evidence, bundle_path.stat().st_size,
            admission.get("preflight_exec_seconds"))
        bound_sha = combined_sha(bound)
        graph_sha = combined_sha(bound["expected_train_components"])
        expected_c, expected_residual = accounting_call(
            accounting_rule.c_reserve, bound["C_timer_residual_bound"])
        diagnostics = accounting_call(
            accounting_rule.bound_mismatch_diagnostics,
            admission.get("accounting_bound"),
            gate.get("C_seconds") if isinstance(gate, dict) else None,
            bound, expected_c, gate if isinstance(gate, dict) else None, admission)
        if (bound_sha != admission.get("accounting_bound_sha256") or
                graph_sha != admission.get("expected_train_components_sha256")):
            self.record["admission_bound_mismatch"] = diagnostics
            blocked("ADMISSION_BOUND_SHA", "local/remote accounting bounds/component graph differ")
        require(isinstance(gate, dict) and
                gate.get("formula") == ADMISSION_FORMULA and gate.get("gate") == "PASS" and
                gate.get("provider") == "modal" and gate.get("timing_claim") is False and
                gate.get("cross_provider_timing_claim") is False and
                gate.get("C_measurement") == ADMISSION_C_MEASUREMENT and
                gate.get("C_formula") == MODAL_C_FORMULA and
                gate.get("sandbox_id") == self.sandbox_id and gate.get("image_id") == self.image_id and
                gate.get("gpu_uuid") == self.hardware.get("uuid") and
                gate.get("accounting_bound_sha256") == bound_sha and
                gate.get("expected_train_components_sha256") == graph_sha,
                "ADMISSION_MEASUREMENT_BINDING", "Stage-B admission scope is incomplete")
        for key in ("B_all", "D_all", "O_all"):
            require(admission_number(gate.get(key), "ADMISSION_MEASUREMENT_BINDING", key) ==
                    admission_number(bound.get(key), "ADMISSION_MEASUREMENT_BINDING", "bound " + key),
                    "ADMISSION_MEASUREMENT_BINDING", f"Stage-B {key} differs from recomputation")
        require(admission_number(gate.get("remote_measured_seconds"),
                                 "ADMISSION_MEASUREMENT_BINDING", "remote measured") ==
                bound["preflight_exec_seconds"] and
                admission_number(gate.get("C_timer_residual_bound"),
                                 "ADMISSION_MEASUREMENT_BINDING", "timer residual bound") ==
                bound["C_timer_residual_bound"],
                "ADMISSION_MEASUREMENT_BINDING", "remote/residual measurements differ")
        require(admission_number(gate.get("preflight_exec_seconds"),
                                 "ADMISSION_MEASUREMENT_BINDING", "preflight exec") ==
                admission_number(admission.get("preflight_exec_seconds"),
                                 "ADMISSION_MEASUREMENT_BINDING", "admission exec") ==
                bound["preflight_exec_seconds"],
                "ADMISSION_MEASUREMENT_BINDING", "external exec measurements differ")
        require(admission_number(gate.get("preflight_post_sidecar_seconds"),
                                 "ADMISSION_MEASUREMENT_BINDING", "preflight post") ==
                admission_number(admission.get("preflight_post_sidecar_seconds"),
                                 "ADMISSION_MEASUREMENT_BINDING", "admission post") ==
                bound["preflight_post_sidecar_seconds"] and
                gate.get("post_sidecar_bound") == bound["post_sidecar_bound"] ==
                admission.get("post_sidecar_bound"),
                "ADMISSION_MEASUREMENT_BINDING", "post-sidecar measurements/bound differ")
        local_known = admission_number(gate.get("modal_local_known_seconds"),
                                       "ADMISSION_MEASUREMENT_BINDING", "Modal local known work")
        admission_number(gate.get("modal_residual_seconds"),
                         "ADMISSION_MEASUREMENT_BINDING", "Modal residual")
        require(gate.get("C_seconds") == expected_c and
                admission_number(gate.get("modal_residual_seconds"),
                                 "ADMISSION_MEASUREMENT_BINDING", "Modal residual") == expected_residual,
                "ADMISSION_C_ACCOUNTING", "C is not the exact shared residual-floor formula")
        expected_total = accounting_call(accounting_rule.admission_total, bound, gate.get("C_seconds"))
        recorded_total = admission_number(gate.get("total_seconds"),
                                          "ADMISSION_GATE_FAILED", "total")
        require(math.isclose(recorded_total, expected_total, rel_tol=0, abs_tol=1e-6),
                "ADMISSION_GATE_FAILED", "Stage-B admission total differs from recomputation")
        caller_combined = accounting_rule.deterministic_sum((
            float(self.remaining_seconds_at_start), bound["preflight_exec_seconds"]))
        require(caller_combined <= CAPS["internal_seconds"] + 1e-9 and
                caller_combined <= CAPS["function_seconds"] + 1e-9 and
                accounting_rule.deterministic_sum((local_known, caller_combined)) <=
                CAPS["local_seconds"] + 1e-9,
                "TRAIN_BUDGET", "caller budget exceeds combined local/remote caps")
        derived_remaining = accounting_call(
            accounting_rule.combined_remote_remaining, bound, local_known, CAPS)
        require(math.isclose(float(self.remaining_seconds_at_start), derived_remaining,
                             rel_tol=0, abs_tol=1e-6),
                "TRAIN_BUDGET", "caller remaining budget differs from hash-bound derivation")
        # The verified sidecar/admission derivation, not argv, now owns the deadline.
        self.remaining_seconds_at_start = derived_remaining
        self.remote_deadline = self.started + derived_remaining
        self.deadline = self.remote_deadline
        self.accounting_bound = bound
        self.record["preflight_outer_exec_seconds"] = bound["preflight_exec_seconds"]
        self.record["accounting_bound_sha256"] = bound_sha
        self.record["admission_sha256"] = self.admission_sha256
        self.record["local_admission"] = admission
    def remaining(self):
        return self.deadline - time.monotonic()

    def require_remaining(self):
        if self.remaining() <= 0:
            blocked("INTERNAL_DEADLINE_EXCEEDED", "integrated remote deadline exhausted")

    def run_logged(self, argv, name, *, timeout=30, cwd=None):
        self.require_remaining()
        timeout = min(float(timeout), self.remaining())
        require(timeout > 0, "INTERNAL_DEADLINE_EXCEEDED", name)
        argv = [str(part) for part in argv]
        build_names = {f"{precision}/{stage}" for precision in ("fp32", "bf16")
                       for stage in ("configure", "build", "warm-rebuild")}
        kind = "B" if name in build_names else "O"
        with self.accounting.measure(f"command:{name}", kind, argv):
            started = time.monotonic()
            try:
                process = subprocess.Popen(argv, cwd=str(cwd or self.workdir),
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           start_new_session=True)
            except OSError as exc:
                blocked("SPAWN_OSERROR", f"{name}: {type(exc).__name__}")
            timed_out = False
            try:
                stdout, stderr = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = process.communicate()
            seconds = time.monotonic() - started
            content = stdout + stderr
            relative = f"{name}.log"
            private_file(self.raw_dir / relative, content)
            row = {"path": relative, "bytes": len(content),
                   "sha256": sha256_bytes(content), "mode": "0600",
                   "argv": argv, "returncode": process.returncode,
                   "timed_out": timed_out, "seconds": seconds}
            self.raw_files.append(row)
            if timed_out:
                blocked("COMMAND_TIMEOUT", name)
            require(process.returncode == 0, "COMMAND_FAILED",
                    f"{name} rc={process.returncode}")
            return stdout, stderr, row

    def extract_package(self):
        require(not self.workdir.exists() and not self.workdir.is_symlink(),
                "WORKDIR_EXISTS", str(self.workdir))
        require(self.tarball is not None and self.tarball.is_file() and
                not self.tarball.is_symlink(),
                "PACKAGE_MISSING", str(self.tarball))
        private_dir(self.workdir)
        with tarfile.open(self.tarball, "r:gz") as bundle:
            members = bundle.getmembers()
            for member in members:
                path = Path(member.name)
                require(not path.is_absolute() and ".." not in path.parts and
                        not member.issym() and not member.islnk() and
                        (member.isfile() or member.isdir()),
                        "PACKAGE_UNSAFE_MEMBER", member.name)
            bundle.extractall(self.workdir, members=members, filter="data")
        for path in [self.workdir, *[p for p in self.workdir.rglob("*")]]:
            os.chmod(path, 0o700 if path.is_dir() else 0o600)
        # Keep the original package bytes for failure forensics; Sandbox
        # termination destroys the remote VM, while the local wrapper retains its own copy.
        self.record["package_tarball_preserved"] = True

    def verify_package(self):
        evidence_path = self.workdir / "go" / "evidence.json"
        require(sha256_file(evidence_path) == self.evidence_sha256,
                "EVIDENCE_SHA_MISMATCH", str(evidence_path))
        self.record["evidence_sha256"] = self.evidence_sha256
        require(sha256_file(self.workdir / "tools" / "bf16_matched_driver.py") ==
                self.evidence["driver_sha256"], "DRIVER_SHA_MISMATCH", "driver")
        require(sha256_file(self.workdir / "tools" / "bf16_exact_mangled_matcher.py") ==
                self.evidence["matcher_sha256"], "MATCHER_SHA_MISMATCH", "matcher")
        require(sha256_file(self.workdir / "tools" / "bf16_modal_accounting.py") ==
                self.evidence["accounting_module_sha256"], "ACCOUNTING_MODULE_SHA_MISMATCH",
                "packaged accounting module")
        require(sha256_file(self.workdir / "tools" / "bf16_modal_remote.py") ==
                self.evidence["remote_runner_sha256"], "REMOTE_RUNNER_SHA_MISMATCH",
                "packaged remote runner")
        require(sha256_file(self.workdir / "tools" /
                            "bf16_capped_modal_run.pinned-794a365c.py") ==
                self.evidence["pinned_runner_sha256"], "PINNED_RUNNER_SHA_MISMATCH",
                "inert pinned runner")
        expected = dict(self.evidence["package_files"])
        expected["go/evidence.json"] = self.evidence_sha256
        actual = {str(path.relative_to(self.workdir)): sha256_file(path)
                  for path in self.workdir.rglob("*") if path.is_file()}
        require(actual == expected, "PACKAGE_FILE_MAP_MISMATCH",
                f"files={len(actual)} expected={len(expected)}")
        for precision in ("fp32", "bf16"):
            source = self.workdir / f"{precision}-src"
            for relative, expected_sha in self.evidence["source_file_maps"][precision].items():
                require(sha256_file(source / relative) == expected_sha,
                        "MODEL_FILE_SHA_MISMATCH", f"{precision}/{relative}")
        self.record["package_files_verified"] = len(actual)
        self.record["package_files_sha256"] = combined_sha(actual)

    def verify_data(self):
        manifest_path = self.workdir / "go" / "data-manifest.json"
        require(sha256_file(manifest_path) == self.evidence["data_manifest_sha256"],
                "DATA_MANIFEST_SHA_MISMATCH", "manifest")
        manifest = load_json(manifest_path)
        require(manifest == self.evidence["data_manifest"], "DATA_MANIFEST_CONTENT",
                "manifest differs from evidence")
        require(manifest.get("side") == "control" and
                manifest.get("raw_data_policy") ==
                "private 0700/0600; external train only; OD eval-only; no raw rows/IDs/tokens/predictions/checkpoints in reports",
                "OD_DATA_POLICY", "arm1 external-control policy required")
        data_dir = self.workdir / "data"
        require(data_dir.is_dir() and not data_dir.is_symlink() and
                stat.S_IMODE(data_dir.stat().st_mode) == 0o700,
                "DATA_DIR_MODE", "data directory must be 0700")
        files = manifest["files"]
        require(len(files) == 18 and {p.name for p in data_dir.iterdir()} == set(files),
                "DATA_FILE_SET", "exact 18 arm1 files required")
        for name, pin in files.items():
            path = data_dir / name
            require(path.is_file() and not path.is_symlink() and
                    stat.S_IMODE(path.stat().st_mode) == 0o600 and
                    path.stat().st_size == pin["bytes"] and
                    sha256_file(path) == pin["sha256"],
                    "DATA_FILE_MISMATCH", name)
        require(files["init_checkpoint.bin"]["sha256"] == self.evidence["init_checkpoint_sha256"] and
                files["init_checkpoint.bin"]["bytes"] == self.evidence["expected_checkpoint_bytes"],
                "INIT_PIN_MISMATCH", "init checkpoint")
        self.record["data"] = {"manifest_sha256": self.evidence["data_manifest_sha256"],
                               "files_verified": 18, "side": "control",
                               "external_train_only": True, "od_eval_only": True,
                               "pmc_used": False}

    def measure_data_verification(self):
        seconds = []
        for index in range(3):
            started = time.monotonic()
            with self.accounting.measure(f"data:outer:{index + 1}", "D"):
                self.verify_data()
            seconds.append(time.monotonic() - started)
        require(len(seconds) == 3 and all(math.isfinite(value) and value >= 0
                                          for value in seconds),
                "ADMISSION_H_UNMEASURED", "three complete data passes required")
        self.record["data_verification"] = {
            "passes": 3, "seconds": seconds, "outer_max_seconds": max(seconds),
            "outer_selector": "slowest of three complete outer verify_data passes",
            "file_count": 18, "manifest_sha256": self.evidence["data_manifest_sha256"],
            "driver_intrinsic_verify_data_passes": 11,
        }

    def measure_driver_data_verification(self):
        """Measure the preserved driver's own data path once before admission.

        This is an additional measured calibration pass, not one of the 11
        train passes.  Its actual duration is therefore included in D_all.
        Constructing Driver only reads the pinned GO; no run/build/train method
        is called and no output directory is created.
        """
        args = argparse.Namespace(
            go_json=str(self.go_path), data_dir=str(self.workdir / "data"),
            output_dir=str(self.workdir / "output"),
            records_dir=str(self.workdir / "records"),
            result_json=str(self.workdir / "driver-result.json"))
        try:
            calibration = driver.Driver(args)
            started = time.monotonic()
            with self.accounting.measure("data:driver-preflight:1", "D"):
                calibration.verify_data()
            seconds = time.monotonic() - started
        except driver.Fail as exc:
            blocked(exc.code, exc.message)
        require(math.isfinite(seconds) and seconds >= 0,
                "ADMISSION_H_UNMEASURED", "driver-path data pass")
        self.record["driver_data_verification"] = {
            "passes": 1, "seconds": seconds,
            "method": "bf16_matched_driver.Driver.verify_data",
            "driver_sha256": calibration.driver_sha,
            "go_sha256": calibration.go_sha,
        }

    def check_hardware(self, label="hardware"):
        discovered = shutil.which("nvidia-smi") or self.evidence["nvidia_smi_bin"]
        nvidia = str(Path(discovered).resolve())
        require(Path(nvidia).is_file(), "NVIDIA_SMI_MISSING", nvidia)
        stdout, _, _ = self.run_logged(
            [nvidia, "--query-gpu=name,compute_cap,memory.total,uuid,driver_version",
             "--format=csv,noheader,nounits"], f"{label}/gpu", timeout=20)
        lines = [line for line in stdout.decode("utf-8").splitlines() if line.strip()]
        require(len(lines) == 1, "GPU_COUNT", f"lines={len(lines)}")
        row = next(csv.reader([lines[0]]))
        require(len(row) == 5, "GPU_MARKER_MALFORMED", lines[0])
        name, compute_cap, memory_total, uuid, driver_version = [field.strip() for field in row]
        require("L4" in name and compute_cap == "8.9" and driver_version and
                re.fullmatch(r"[A-Za-z0-9:-]{1,128}", uuid) is not None and
                float(memory_total) > 0, "GPU_L4_SM89_REQUIRED", lines[0])
        apps, _, _ = self.run_logged(
            [nvidia, "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"], f"{label}/apps", timeout=20)
        require(not [line for line in apps.decode("utf-8").splitlines() if line.strip()],
                "GPU_ACTIVE_APPS", "compute apps must be idle before the phase")
        memory, _, _ = self.run_logged(
            [nvidia, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            f"{label}/memory", timeout=20)
        baseline = float(memory.decode("utf-8").strip())
        require(baseline <= 512.0, "GPU_BASELINE_MEMORY", str(baseline))
        self.hardware = {"name": name, "compute_cap": compute_cap,
                         "memory_total_mib": float(memory_total), "uuid": uuid,
                         "driver_version": driver_version,
                         "baseline_memory_mib": baseline, "active_compute_apps": 0,
                         "nvidia_smi_path": nvidia}
        self.record["hardware"] = self.hardware

    def record_runtime_identity(self, label="hardware"):
        require(self.evidence.get("provider") == "modal" and
                self.evidence.get("ruling_sha256") == RULING_SHA and
                self.evidence.get("image_digest") == IMAGE_DIGEST and
                self.evidence.get("image_reference") == IMAGE_REFERENCE and
                self.evidence.get("image_platform") == IMAGE_PLATFORM and
                self.evidence.get("image_apt_packages") == list(IMAGE_APT_PACKAGES),
                "MODAL_IMAGE_PIN", "exact Modal L4 image/ruling pins required")
        self.check_hardware(label)
        tools = {}
        for name in ("nvcc", "cmake", "cuobjdump", "nm", "c++filt", "ld", "nvidia-smi"):
            discovered = shutil.which(name)
            require(discovered, "TOOL_MISSING", name)
            path = Path(discovered).resolve()
            require(path.is_absolute() and path.is_file(), "TOOL_PATH_INVALID", str(path))
            stdout, stderr, _ = self.run_logged([str(path), "--version"],
                                                f"{label}/tools/{name}-version", timeout=20)
            content = stdout + stderr
            require(content.strip(), "TOOL_VERSION_MISSING", name)
            tools[name] = {"path": str(path), "sha256": sha256_file(path),
                           "version_sha256": sha256_bytes(content),
                           "version_first_line": content.decode("utf-8", "replace").splitlines()[0]}
        stdout, stderr, _ = self.run_logged([sys.executable, "--version"],
                                            f"{label}/tools/python-version", timeout=20)
        content = stdout + stderr
        require(content.strip(), "PYTHON_VERSION_MISSING", sys.executable)
        python_path = Path(sys.executable).resolve()
        tools["python"] = {"path": str(python_path), "sha256": sha256_file(python_path),
                           "version_sha256": sha256_bytes(content),
                           "version_first_line": content.decode("utf-8", "replace").splitlines()[0]}
        self.tools = tools
        uname_path = shutil.which("uname")
        require(uname_path, "UNAME_MISSING", "uname")
        uname_path = str(Path(uname_path).resolve())
        uname_stdout, uname_stderr, _ = self.run_logged([uname_path, "-a"],
                                                        f"{label}/uname", timeout=20)
        uname_bytes = uname_stdout + uname_stderr
        require(uname_bytes.strip(), "UNAME_EMPTY", "uname output")
        os_release_path = Path("/etc/os-release").resolve()
        require(os_release_path.is_file(), "OS_RELEASE_MISSING", str(os_release_path))
        os_release_bytes = os_release_path.read_bytes()
        os_fields = {}
        for line in os_release_bytes.decode("utf-8", "replace").splitlines():
            if line.startswith(("ID=", "VERSION_ID=")):
                key, value = line.split("=", 1)
                os_fields[key] = value.strip().strip('"')
        require(os_fields.get("ID") and os_fields.get("VERSION_ID"),
                "OS_IDENTITY_INCOMPLETE", "ID/VERSION_ID required")
        paths = self.evidence.get("remote_paths")
        require(isinstance(paths, dict) and paths and
                all(isinstance(value, str) and value.startswith("/root/")
                    for value in paths.values()) and
                Path(__file__).resolve() == Path(paths["runner"]),
                "REMOTE_PATH_IDENTITY", "remote absolute path mismatch")
        package_map = dict(self.evidence["package_files"])
        package_map["go/evidence.json"] = self.evidence_sha256
        identity = {
            "schema": RUNTIME_FINGERPRINT_SCHEMA, "provider": "modal",
            "ruling_sha256": RULING_SHA,
            "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
            "accounting_module_sha256": self.evidence["accounting_module_sha256"],
            "admission_formula": ADMISSION_FORMULA,
            "C_measurement": ADMISSION_C_MEASUREMENT,
            "sandbox_id": self.sandbox_id,
            "image": {"digest": IMAGE_DIGEST, "reference": IMAGE_REFERENCE,
                      "platform": IMAGE_PLATFORM, "apt_packages": list(IMAGE_APT_PACKAGES),
                      "modal_image_id": self.image_id},
            "identity_limitation": "Pinned registry digest and Modal image ID are bound locally; remote tool/OS evidence is not an independent registry attestation or a cross-provider claim.",
            "hardware": copy.deepcopy(self.hardware), "tools": tools,
            "os": {"requested_os_release_path": "/etc/os-release",
                   "resolved_os_release_path": str(os_release_path),
                   "os_release_sha256": sha256_bytes(os_release_bytes),
                   "ID": os_fields["ID"], "VERSION_ID": os_fields["VERSION_ID"],
                   "uname_sha256": sha256_bytes(uname_bytes),
                   "system": platform.system(), "release": platform.release(),
                   "version": platform.version(), "machine": platform.machine()},
            "remote_absolute_paths": copy.deepcopy(paths),
            "uploaded_hashes": {
                "source_file_maps": copy.deepcopy(self.evidence["source_file_maps"]),
                "data_manifest_sha256": self.evidence["data_manifest_sha256"],
                "data_files_combined_sha256": combined_sha(self.evidence["data_manifest"]["files"]),
                "remote_runner_sha256": self.evidence["remote_runner_sha256"],
                "local_runner_sha256": self.evidence["local_runner_sha256"],
                "driver_sha256": self.evidence["driver_sha256"],
                "matcher_sha256": self.evidence["matcher_sha256"],
                "accounting_module_sha256": self.evidence["accounting_module_sha256"],
                "package_files_combined_sha256": combined_sha(package_map),
            },
        }
        self.runtime_identity = {**identity, "fingerprint_sha256": combined_sha(identity)}
        self.record["runtime_identity"] = self.runtime_identity
    def build_and_sass(self):
        plan_path = self.workdir / "go" / "plan.json"
        require(sha256_file(plan_path) == self.evidence["plan_sha256"],
                "PLAN_SHA_MISMATCH", "plan")
        inventory = load_json(plan_path)["function_inventory"]
        initial_binary_shas = {}
        for precision in ("fp32", "bf16"):
            source = self.workdir / f"{precision}-src"
            build = self.workdir / f"{precision}-build"
            self.run_logged([self.tools["cmake"]["path"], "-S", str(source), "-B", str(build),
                             "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=89"],
                            f"{precision}/configure", timeout=self.remaining(), cwd=source)
            self.run_logged([self.tools["cmake"]["path"], "--build", str(build),
                             "--target", "train", "-j8"],
                            f"{precision}/build", timeout=self.remaining(), cwd=source)
            train = build / "train"
            require(train.is_file() and not train.is_symlink() and os.access(train, os.X_OK),
                    "TRAIN_BIN_MISSING", precision)
            self.binaries[precision] = {"path": str(train), "bytes": train.stat().st_size,
                                        "sha256": sha256_file(train),
                                        "remote_mode": f"{stat.S_IMODE(train.stat().st_mode):04o}"}
            initial_binary_shas[precision] = self.binaries[precision]["sha256"]
        warm_rebuild_pins = {}
        for precision in ("fp32", "bf16"):
            source = self.workdir / f"{precision}-src"
            build = self.workdir / f"{precision}-build"
            argv = [self.tools["cmake"]["path"], "--build", str(build),
                    "--target", "train", "-j8"]
            self.run_logged(argv, f"{precision}/warm-rebuild",
                            timeout=self.remaining(), cwd=source)
            train = build / "train"
            require(train.is_file() and not train.is_symlink() and
                    sha256_file(train) == initial_binary_shas[precision],
                    "WARM_REBUILD_IDENTITY", f"{precision} warm rebuild changed binary")
            self.binaries[precision] = {"path": str(train), "bytes": train.stat().st_size,
                                        "sha256": initial_binary_shas[precision],
                                        "remote_mode": f"{stat.S_IMODE(train.stat().st_mode):04o}"}
            warm_rebuild_pins[precision] = {
                "argv": argv, "build_dir": str(build), "source_dir": str(source),
                "source_files_sha256": combined_sha(self.evidence["source_file_maps"][precision]),
                "binary_sha256": initial_binary_shas[precision],
                "state": "same build tree; no source/config change after initial build",
            }
        build_components = {}
        for precision in ("fp32", "bf16"):
            for stage in ("configure", "build", "warm-rebuild"):
                relative = f"{precision}/{stage}.log"
                rows = [row for row in self.raw_files if row["path"] == relative]
                require(len(rows) == 1, "ADMISSION_B_UNMEASURED", relative)
                build_components[f"{precision}/{stage}"] = {
                    "seconds": rows[0]["seconds"], "argv": rows[0]["argv"]}
        self.record["B_components"] = build_components
        self.record["preflight_build_command_seconds"] = build_command_seconds(build_components)
        self.record["warm_rebuild_pins"] = warm_rebuild_pins
        self.record["binaries"] = self.binaries
        collection_started = time.monotonic()
        for precision in ("fp32", "bf16"):
            train = Path(self.binaries[precision]["path"])
            sass_bytes, _, _ = self.run_logged([self.tools["cuobjdump"]["path"], "-sass", str(train)],
                                               f"{precision}/train.sass", timeout=90)
            symbols_bytes, _, _ = self.run_logged([self.tools["cuobjdump"]["path"], "-symbols", str(train)],
                                                  f"{precision}/cuobjdump-symbols", timeout=90)
            nm_bytes, _, _ = self.run_logged([self.tools["nm"]["path"], "--defined-only", str(train)],
                                             f"{precision}/nm-defined", timeout=90)
            nm_demangled_bytes, _, _ = self.run_logged(
                [self.tools["nm"]["path"], "-C", "--defined-only", str(train)],
                f"{precision}/nm-demangled", timeout=90)
            try:
                sass_text = sass_bytes.decode("utf-8")
                symbols_text = symbols_bytes.decode("utf-8")
                nm_text = nm_bytes.decode("utf-8")
                nm_demangled_text = nm_demangled_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                blocked("SASS_DECODE", f"{precision}: {type(exc).__name__}")
            parsed = matcher.parse_sass(sass_text)
            mangled = [section["mangled"] for section in parsed["sections"]]
            require(mangled, "SASS_SECTIONS", precision)
            demangled_bytes, _, _ = self.run_logged([self.tools["c++filt"]["path"], *mangled],
                                                    f"{precision}/cxxfilt", timeout=90)
            demangled = demangled_bytes.decode("utf-8").splitlines()
            context = dict(self.evidence["helper_scope"])
            context["raw_sass_sha256"] = sha256_bytes(sass_bytes)
            dispositions = (matcher.make_runtime_helper_disposition(HELPER, **context)
                            if precision == "bf16" else {})
            report = matcher.match_census(
                precision, parsed, symbols_text, demangled, inventory,
                artifact_context=context, helper_dispositions=dispositions,
                nm_defined_text=nm_text, nm_demangled_text=nm_demangled_text)
            require(report["pass"] and
                    report["section_count"] == self.evidence["expected_sections"][precision] and
                    report["original_kernel_count"] == 42,
                    "SASS_CENSUS_GATE", f"{precision}: {report['issues']}")
            require(report["allowed_instantiation_count"] == (3 if precision == "bf16" else 0),
                    "SASS_ALLOWLIST_GATE", precision)
            if precision == "bf16":
                require(report["runtime_helper_dispositions_applied"] == [HELPER],
                        "SASS_HELPER_GATE", "scoped helper required")
            else:
                require(not report["runtime_helper_dispositions_applied"],
                        "SASS_FP32_HELPER_GATE", "FP32 helper unexpected")
            self.sass[precision] = report
        self.record["collection_seconds"] = time.monotonic() - collection_started
        self.record["sass"] = self.sass
        self.record["pretraining_gates"] = {"package": True, "hardware": True,
                                            "data_od": True, "build": True,
                                            "binary_hashes": True, "sass_census": True}

    def prepare_go(self):
        go = make_go(self.evidence, self.binaries, self.tools)
        atomic_json(self.go_path, go)
        self.go_sha256 = sha256_file(self.go_path)
        self.record["go_sha256"] = self.go_sha256
        self.record["expected_training_argv"] = training_commands(self.evidence)
        self.record["expected_training_argv_sha256"] = combined_sha(self.record["expected_training_argv"])

    def verify_train_preconditions(self):
        require(sha256_file(self.go_path) == self.expected_go_sha256,
                "GO_SHA_MISMATCH", "GO changed after local verification")
        require(not (self.workdir / "output").exists() and
                not (self.workdir / "records").exists(),
                "TRAIN_OUTPUT_EXISTS", "training outputs must be fresh")
        for precision in ("fp32", "bf16"):
            expected = self.expected_binary_shas.get(precision)
            require(expected and sha256_file(self.binaries[precision]["path"]) == expected ==
                    self.binaries[precision]["sha256"],
                    "BINARY_SHA_MISMATCH", f"{precision} changed after local rehash")
            binary_path = Path(self.binaries[precision]["path"])
            require(self.binaries[precision].get("remote_mode") in EXECUTABLE_REMOTE_MODES and
                    os.access(binary_path, os.X_OK),
                    "BINARY_REMOTE_MODE", f"{precision} remote mode/executable bit changed")
        preflight_hardware = copy.deepcopy(self.hardware)
        preflight_identity = copy.deepcopy(self.runtime_identity)
        self.record_runtime_identity("train-hardware")
        live_hardware = self.hardware
        live_identity = self.runtime_identity
        require(live_hardware.get("uuid") == preflight_hardware.get("uuid") and
                live_hardware.get("driver_version") == preflight_hardware.get("driver_version") and
                live_hardware.get("name") == preflight_hardware.get("name") and
                live_hardware.get("compute_cap") == "8.9" and
                live_hardware.get("active_compute_apps") == 0 and
                float(live_hardware.get("baseline_memory_mib", 512.1)) <= 512.0,
                "TRAIN_HARDWARE_CHANGED", "live GPU UUID/driver/L4 identity changed")
        for key in ("schema", "provider", "ruling_sha256", "accounting_ruling_sha256",
                    "accounting_module_sha256", "admission_formula", "C_measurement",
                    "sandbox_id", "image", "tools", "os", "remote_absolute_paths", "uploaded_hashes"):
            require(live_identity.get(key) == preflight_identity.get(key),
                    "RUNTIME_FINGERPRINT_MISMATCH", f"live Modal identity changed: {key}")
        self.record["preflight_hardware"] = preflight_hardware
        self.record["preflight_runtime_identity"] = preflight_identity
        self.record["train_hardware"] = live_hardware
        self.record["preflight_sha256"] = self.preflight_sha256
        self.record["train_remote_deadline"] = self.remote_deadline
        self.record["train_enforced_deadline"] = self.deadline
        self.record["local_pretraining_verification"] = {
            "preflight_sha256": self.preflight_sha256,
            "go_sha256": self.expected_go_sha256,
            "binary_sha256": dict(self.expected_binary_shas),
            "remaining_seconds_at_start": self.remaining_seconds_at_start,
            "admission_sha256": self.admission_sha256,
        }
    def run_driver(self):
        require(sha256_file(self.go_path) == self.go_sha256,
                "GO_SHA_MISMATCH", "GO changed before driver")
        expected_commands = training_commands(self.evidence)
        args = argparse.Namespace(
            go_json=str(self.go_path), data_dir=str(self.workdir / "data"),
            output_dir=str(self.workdir / "output"),
            records_dir=str(self.workdir / "records"),
            result_json=str(self.workdir / "driver-result.json"))
        with self.accounting.measure("driver:init", "O"):
            integrated = IntegratedDriver(args, outer_deadline=self.deadline,
                                          expected_commands=expected_commands,
                                          accounting=self.accounting)
        try:
            with self.accounting.measure("driver:run_call", "O"):
                result = integrated.run()
        except driver.Fail as exc:
            result = integrated.result(exc.verdict, exc.code, exc.message)
        except Exception as exc:
            result = integrated.result("BLOCKED", "DRIVER_INTERNAL_ERROR", type(exc).__name__)
        self.actual_commands = integrated.actual_commands
        self.driver_result = result
        if result.get("verdict") == "PASS":
            require(result.get("records_completed") == 4 and
                    integrated.actual_commands == expected_commands,
                    "DRIVER_ARGV_OR_COVERAGE", "four exact training argv records required")
        require(not Path(args.result_json).exists() and not Path(args.result_json).is_symlink(),
                "DRIVER_RESULT_EXISTS", "driver result must be create-only")
        with self.accounting.measure("driver:result_write", "O"):
            atomic_json(Path(args.result_json), result)
        return result

    def _bundle(self, bundle_path):
        bundle_path = Path(bundle_path)
        require(not bundle_path.exists() and not bundle_path.is_symlink(),
                "BUNDLE_EXISTS", str(bundle_path))
        private_dir(self.workdir)
        private_dir(self.raw_dir)
        files = {}
        if self.go_path.is_file():
            files[str(self.go_path.relative_to(self.workdir))] = self.go_path
        elif self.phase == "train":
            blocked("GO_MISSING", "training bundle requires GO")
        for relative in ("go/evidence.json", "go/plan.json", "go/data-manifest.json"):
            path = self.workdir / relative
            if path.is_file():
                files[relative] = path
        if self.phase == "train" and self.preflight_path.is_file():
            files[str(self.preflight_path.relative_to(self.workdir))] = self.preflight_path
        if self.phase == "train" and (self.workdir / "driver-result.json").is_file():
            files["driver-result.json"] = self.workdir / "driver-result.json"
        for precision, row in self.binaries.items():
            path = Path(row["path"])
            files[str(path.relative_to(self.workdir))] = path
        for row in self.raw_files:
            path = self.raw_dir / row["path"]
            files[str(path.relative_to(self.workdir))] = path
        if self.phase == "train":
            for directory in ("records", "output"):
                root = self.workdir / directory
                if root.is_dir():
                    for path in root.iterdir():
                        if path.is_file():
                            files[str(path.relative_to(self.workdir))] = path
        self.record["bundle_contents"] = {
            "private_evidence_bundle": True,
            "aggregate_json_raw_content_included": False,
            "raw_tool_logs_included": bool(self.raw_files),
            "output_checkpoint_bytes_included": any(relative.startswith("output/")
                                                     for relative in files),
            "dataset_rows_included": False,
            "training_stdout_included": False,
        }
        manifest = {}
        with self.accounting.measure("bundle:manifest_hash", "O"):
            for relative, path in sorted(files.items()):
                require(path.is_file() and not path.is_symlink(), "BUNDLE_FILE_MISSING", relative)
                remote_mode = f"{stat.S_IMODE(path.stat().st_mode):04o}"
                executable = relative in EXECUTABLE_BUNDLE_PATHS
                if executable:
                    require(remote_mode in EXECUTABLE_REMOTE_MODES and
                            os.access(path, os.X_OK), "BUNDLE_REMOTE_MODE", relative)
                else:
                    require(remote_mode == "0600", "BUNDLE_REMOTE_MODE", relative)
                manifest[relative] = {"bytes": path.stat().st_size,
                                      "sha256": sha256_file(path), "mode": "0600",
                                      "remote_mode": remote_mode, "executable": executable}
            self.record["bundle_files"] = manifest
        with self.accounting.measure("bundle:result_write", "O"):
            atomic_json(self.result_path, self.record)
        with self.accounting.measure("bundle:tar_create", "O"):
            with tarfile.open(bundle_path, "w:gz") as bundle:
                bundle.add(self.result_path, arcname=self.result_path.name, recursive=False,
                           filter=private_tar_filter)
                for relative, path in sorted(files.items()):
                    bundle.add(path, arcname=relative, recursive=False,
                               filter=private_tar_filter)
            os.chmod(bundle_path, 0o600)

    def execute_preflight(self, bundle_path):
        try:
            with self.accounting.measure("preflight:staging", "O"):
                staging_started = time.monotonic()
                self.extract_package()
                self.verify_package()
                self.record["staging_seconds"] = time.monotonic() - staging_started
            with self.accounting.measure("preflight:identity_hardware", "O"):
                fingerprint_started = time.monotonic()
                self.record_runtime_identity("hardware")
                self.record["fingerprint_seconds"] = time.monotonic() - fingerprint_started
            with self.accounting.measure("preflight:data_orchestration", "O"):
                self.measure_data_verification()
            with self.accounting.measure("preflight:build_sass", "O"):
                self.build_and_sass()
            with self.accounting.measure("preflight:go_preparation", "O"):
                go_started = time.monotonic()
                self.prepare_go()
                self.measure_driver_data_verification()
                self.record["go_seconds"] = time.monotonic() - go_started
            self.record["verdict"] = "PASS_PREFLIGHT"
            self.record["complete"] = False
        except ProbeFail as exc:
            self.record["verdict"] = exc.verdict
            self.record["issues"].append({"code": exc.code, "message": exc.message})
        except Exception as exc:
            self.record["verdict"] = "BLOCKED"
            self.record["issues"].append({"code": "REMOTE_INTERNAL_ERROR",
                                           "message": type(exc).__name__})
        return self.finish(bundle_path)

    def execute_train(self, bundle_path):
        try:
            with self.accounting.measure("train:verify_preconditions", "O"):
                self.verify_train_preconditions()
            with self.accounting.measure("train:driver_and_result", "O"):
                result = self.run_driver()
                self.record["driver"] = result
                self.record["verdict"] = result.get("verdict", "BLOCKED")
                self.record["complete"] = result.get("verdict") == "PASS"
                self.record["records_completed"] = result.get("records_completed", 0)
                self.record["training_processes_executed"] = len(self.actual_commands)
                self.record["repeats"] = result.get("repeats", [])
                self.record["checks"] = result.get("checks", {})
                self.record["builds"] = result.get("builds", [])
                self.record["training_argv"] = result.get("training_argv", [])
                self.record["training_argv_sha256"] = result.get("training_argv_sha256")
                self.record["expected_training_argv_sha256"] = result.get("expected_training_argv_sha256")
                if result.get("verdict") != "PASS":
                    self.record["issues"].append({"code": result.get("failure_code", "DRIVER_FAILED"),
                                                   "message": result.get("message", "driver failure")})
        except ProbeFail as exc:
            self.record["verdict"] = exc.verdict
            self.record["issues"].append({"code": exc.code, "message": exc.message})
        except Exception as exc:
            self.record["verdict"] = "BLOCKED"
            self.record["issues"].append({"code": "REMOTE_INTERNAL_ERROR",
                                           "message": type(exc).__name__})
        self.record["claim_boundaries"] = {
            "quality": False, "timing": False, "readiness": False,
            "cross_provider": False, "cross_hardware": False,
            "promotion": False, "integrated_runner_approval": False,
        }
        return self.finish(bundle_path)

    def finish(self, bundle_path):
        self.record["raw_files"] = self.raw_files
        elapsed = time.monotonic() - self.started
        if self.phase == "train":
            # Partial self-elapsed is only a backstop, never a bundled duration
            # claim.  Local PASS uses the validated outer exec actuals instead.
            combined_elapsed = accounting_rule.deterministic_sum((admission_number(
                self.record.get("preflight_outer_exec_seconds"),
                "PREFLIGHT_TIME_MISSING", "preflight outer exec seconds"), elapsed))
            if (combined_elapsed > CAPS["internal_seconds"] or
                    combined_elapsed > CAPS["function_seconds"]):
                self.record["verdict"] = "BLOCKED"
                self.record["complete"] = False
                self.record["issues"].append({
                    "code": "FINAL_REMOTE_CAP",
                    "message": "combined preflight/train elapsed exceeds 540/600s caps"})
            elif self.record.get("verdict") == "PASS":
                # Result and bundle are create-only.  Do not write a PASS before
                # the exact final sidecar has been reconciled; local acceptance
                # is a separate, independently recomputed gate.
                self.record["verdict"] = PENDING_TRAIN_VERDICT
                self.record["complete"] = False
        bundle_ok = False
        try:
            with self.accounting.measure(f"{self.phase}:bundle", "O"):
                self._bundle(bundle_path)
            bundle_ok = True
        except ProbeFail as exc:
            self.record["verdict"] = "BLOCKED"
            code = exc.code if exc.code.startswith("BUNDLE_") else "BUNDLE_" + exc.code
            self.record["issues"].append({"code": code, "message": exc.message})
        except Exception as exc:
            self.record["verdict"] = "BLOCKED"
            self.record["issues"].append({"code": "BUNDLE_INTERNAL_ERROR",
                                           "message": type(exc).__name__})
        result_sha = "UNAVAILABLE"
        try:
            with self.accounting.measure(f"{self.phase}:result_rehash", "O"):
                if not self.result_path.exists():
                    atomic_json(self.result_path, self.record)
                result_sha = sha256_file(self.result_path) if self.result_path.is_file() else "UNAVAILABLE"
        except Exception as exc:
            result_sha = "UNAVAILABLE"
            self.record["issues"].append({"code": "RESULT_WRITE_ERROR",
                                           "message": type(exc).__name__})
        bundle_sha = sha256_file(bundle_path) if bundle_ok and Path(bundle_path).is_file() else "UNAVAILABLE"
        try:
            summary = self.accounting.close()
        except Exception as exc:
            summary = {"schema": "bf16-modal-accounting-v1", "phase": self.phase,
                       "valid": False, "error": type(exc).__name__, "components": []}
        self.accounting_summary = summary
        if not summary.get("valid"):
            self.record["verdict"] = "BLOCKED"
            self.record["issues"].append({"code": "ACCOUNTING_INVALID",
                                           "message": "hierarchical remote accounting did not close cleanly"})
        accounting_sha = "UNAVAILABLE"
        accounting_write_seconds = "UNAVAILABLE"
        accounting_write_binding = "UNAVAILABLE"
        try:
            key = "preflight_accounting" if self.phase == "preflight" else "final_accounting"
            sidecar_path = Path(self.evidence["remote_paths"][key])
            payload = {"schema": "bf16-modal-accounting-sidecar-v1",
                       "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
                       "result_sha256": result_sha, "bundle_sha256": bundle_sha,
                       "accounting": summary}
            accounting_sha = combined_sha(payload)
            write_started = time.monotonic()
            atomic_json(sidecar_path, payload)
            accounting_write_seconds = time.monotonic() - write_started
            accounting_write_binding = combined_sha({
                "payload_sha256": accounting_sha,
                "write_seconds": accounting_write_seconds,
            })
        except Exception as exc:
            self.record["verdict"] = "BLOCKED"
            self.record["issues"].append({"code": "ACCOUNTING_SIDECAR_ERROR",
                                           "message": type(exc).__name__})
        # Reconciliation is deliberately local.  Every print/flush below and
        # process exit remain inside the local wrapper's external Sandbox.exec
        # wall; local accounting subtracts the validated sidecar boundary from
        # that wall, so no self-measured tail or fixed allowance is needed.
        print("INTEGRATED_REMOTE_VERDICT=" + str(self.record["verdict"]), flush=True)
        print("INTEGRATED_REMOTE_RESULT_SHA256=" + str(result_sha), flush=True)
        print("INTEGRATED_REMOTE_BUNDLE_SHA256=" + str(bundle_sha), flush=True)
        print("INTEGRATED_REMOTE_ACCOUNTING_SHA256=" + str(accounting_sha), flush=True)
        print("INTEGRATED_REMOTE_ACCOUNTING_WRITE_SECONDS=" + str(accounting_write_seconds), flush=True)
        print("INTEGRATED_REMOTE_ACCOUNTING_WRITE_BINDING=" + str(accounting_write_binding), flush=True)
        reconciliation = ("LOCAL_REQUIRED" if self.record.get("verdict") in {
            "PASS_PREFLIGHT", PENDING_TRAIN_VERDICT} else "BLOCKED")
        print("INTEGRATED_REMOTE_RECONCILIATION=" + reconciliation, flush=True)
        print("INTEGRATED_REMOTE_ISSUES=" + json.dumps(self.record["issues"], sort_keys=True), flush=True)
        return self.record


def emergency_result(args, exc):
    verdict = exc.verdict if isinstance(exc, ProbeFail) else "BLOCKED"
    code = exc.code if isinstance(exc, ProbeFail) else "REMOTE_INTERNAL_ERROR"
    message = exc.message if isinstance(exc, ProbeFail) else type(exc).__name__
    workdir = Path(args.workdir)
    result_path = workdir / ("preflight-result.json" if args.phase == "preflight" else "result.json")
    bundle_path = Path(args.bundle)
    record = {"schema": SCHEMA, "verdict": verdict, "complete": False,
              "issues": [{"code": code, "message": message}], "phase": args.phase,
              "provider": "modal", "gpu": "L4", "compute_capability": "8.9",
              "sandbox_id": getattr(args, "sandbox_id", None),
              "image_id": getattr(args, "image_id", None),
              "image_digest": IMAGE_DIGEST, "image_reference": IMAGE_REFERENCE,
              "aggregate_only": True, "raw_content_included": False,
              "training_processes_executed": 0, "automatic_retry": False,
              "provider_fallback": False, "caps": dict(CAPS), "bundle_files": {},
              "bundle_contents": {"private_evidence_bundle": True,
                                  "aggregate_json_raw_content_included": False,
                                  "raw_tool_logs_included": False,
                                  "output_checkpoint_bytes_included": False,
                                  "dataset_rows_included": False,
                                  "training_stdout_included": False}}
    result_sha = "UNAVAILABLE"
    bundle_sha = "UNAVAILABLE"
    try:
        private_dir(workdir)
        private_dir(workdir / "raw")
        if not result_path.exists():
            atomic_json(result_path, record)
        result_sha = sha256_file(result_path)
        if not bundle_path.exists() and not bundle_path.is_symlink():
            with tarfile.open(bundle_path, "w:gz") as bundle:
                bundle.add(result_path, arcname=result_path.name, recursive=False)
            os.chmod(bundle_path, 0o600)
            bundle_sha = sha256_file(bundle_path)
    except Exception as nested:
        print("INTEGRATED_REMOTE_EMERGENCY_ERROR=" + type(nested).__name__, flush=True)
    print("INTEGRATED_REMOTE_VERDICT=" + verdict, flush=True)
    print("INTEGRATED_REMOTE_RESULT_SHA256=" + result_sha, flush=True)
    print("INTEGRATED_REMOTE_BUNDLE_SHA256=" + bundle_sha, flush=True)
    print("INTEGRATED_REMOTE_ISSUES=" + json.dumps(record["issues"], sort_keys=True), flush=True)
    return 2 if verdict == "ISSUES" else 3


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("preflight", "train"), required=True)
    parser.add_argument("--evidence-json", required=True)
    parser.add_argument("--evidence-sha256", required=True)
    parser.add_argument("--admission-json")
    parser.add_argument("--admission-sha256")
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--tarball", default="")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--preflight-sha256")
    parser.add_argument("--go-sha256")
    parser.add_argument("--fp32-sha256")
    parser.add_argument("--bf16-sha256")
    parser.add_argument("--remaining-seconds", type=float)
    parser.add_argument("--sandbox-id", required=True)
    parser.add_argument("--image-id", required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        require(sha256_file(args.evidence_json) == args.evidence_sha256,
                "EVIDENCE_SHA_MISMATCH", "evidence file loaded by main")
        evidence = load_json(args.evidence_json)
        require(evidence.get("schema") == "bf16-integrated-modal-evidence-v1",
                "EVIDENCE_SCHEMA", "unsupported evidence schema")
        require(evidence.get("caps") == CAPS, "EVIDENCE_CAPS", "exact caps required")
        require(evidence.get("provider") == "modal" and evidence.get("gpu") == "L4" and
                evidence.get("compute_capability") == "8.9" and
                evidence.get("ruling_sha256") == RULING_SHA and
                evidence.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
                evidence.get("admission_formula") == ADMISSION_FORMULA and
                evidence.get("bound_margin_rule") == BOUND_MARGIN_RULE and
                evidence.get("C_measurement") == ADMISSION_C_MEASUREMENT and
                evidence.get("C_formula") == MODAL_C_FORMULA and
                evidence.get("transport_accounting_class") == TRANSPORT_ACCOUNTING_CLASS and
                evidence.get("phase_accounting_boundary") == PHASE_ACCOUNTING_BOUNDARY and
                evidence.get("image_digest") == IMAGE_DIGEST and
                evidence.get("image_reference") == IMAGE_REFERENCE and
                evidence.get("image_platform") == IMAGE_PLATFORM and
                evidence.get("image_apt_packages") == list(IMAGE_APT_PACKAGES) and
                evidence.get("usd_cap") == 1.0,
                "MODAL_EVIDENCE_SCOPE", "exact Modal L4/image/ruling/budget pins required")
        require(isinstance(evidence.get("remote_paths"), dict) and
                all(isinstance(value, str) and value.startswith("/root/")
                    for value in evidence["remote_paths"].values()),
                "REMOTE_PATH_SCOPE", "absolute /root remote paths required")
        helper_scope = evidence.get("helper_scope")
        require(isinstance(helper_scope, dict) and
                all(isinstance(helper_scope.get(key), str) and
                    re.fullmatch(r"[0-9a-f]{64}", helper_scope[key])
                    for key in ("lead_review_sha256", "original_result_sha256")),
                "HELPER_SCOPE_INVALID", "pinned helper review/result hashes required")
        require(sha256_file(Path(__file__).resolve()) == evidence.get("remote_runner_sha256"),
                "REMOTE_RUNNER_SHA_MISMATCH", "executing remote runner")
        require(sha256_file(Path(driver.__file__).resolve()) == evidence.get("driver_sha256"),
                "DRIVER_SHA_MISMATCH", "imported driver")
        require(sha256_file(Path(matcher.__file__).resolve()) == evidence.get("matcher_sha256"),
                "MATCHER_SHA_MISMATCH", "imported matcher")
        require(sha256_file(Path(accounting_rule.__file__).resolve()) ==
                evidence.get("accounting_module_sha256"),
                "ACCOUNTING_MODULE_SHA_MISMATCH", "imported accounting module")
        local_admission = None
        if args.phase == "train":
            require(args.admission_json and args.admission_sha256,
                    "ADMISSION_MISSING", "Stage-B admission path/hash required")
            require(Path(args.admission_json).resolve() ==
                    Path(evidence["remote_paths"]["pretraining"]).resolve(),
                    "ADMISSION_PATH_MISMATCH", "Stage-B admission path")
            require(sha256_file(args.admission_json) == args.admission_sha256,
                    "ADMISSION_SHA_MISMATCH", "Stage-B admission file hash")
            local_admission = load_json(args.admission_json)
        probe = IntegratedProbe(
            evidence, phase=args.phase, workdir=args.workdir, tarball=args.tarball,
            evidence_sha256=args.evidence_sha256,
            preflight_sha256=args.preflight_sha256, go_sha256=args.go_sha256,
            binary_shas={"fp32": args.fp32_sha256, "bf16": args.bf16_sha256},
            remaining_seconds=args.remaining_seconds,
            local_admission=local_admission, admission_sha256=args.admission_sha256,
            sandbox_id=args.sandbox_id, image_id=args.image_id)
        if args.phase == "preflight":
            result = probe.execute_preflight(args.bundle)
        else:
            result = probe.execute_train(args.bundle)
        return 0 if result["verdict"] in {"PASS", "PASS_PREFLIGHT", PENDING_TRAIN_VERDICT} else 2 if result["verdict"] == "ISSUES" else 3
    except ProbeFail as exc:
        return emergency_result(args, exc)
    except Exception as exc:
        return emergency_result(args, exc)


if __name__ == "__main__":
    sys.exit(main())
