#!/usr/bin/env python3
"""Shared sequential BF16/FP32 matched-probe driver and aggregate collector.

Stage 0 authorization is CPU-only: execute this driver only with a GO whose
``execution_class`` is ``hermetic_stub`` and whose train/build/UUID binaries are
stubs. ``real_training`` requires a separate later lead GO and accepts only the
frozen proposal caps. This file does not itself grant training authorization.

All reports are aggregate-only. No automatic retry, concurrent training,
cross-provider timing claim, quality claim, or readiness claim is implemented.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import time

BASE_COMMIT = "88ce68521db2c60346a045fc7cc9e22a4d2d7467"
PROPOSAL_COMMIT = "66ce015fc5b6bc14570caa46644833efa878f14e"
IDENTITY = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874"
INIT_SHA = "3bcea5cf23a5ebd23ab4d527be64649c39e90a4366aa2f37d6461dff0f36c329"
NUM_PARAMS = 3017856
STEPS = 200
VAL_EXAMPLES = 2513
CHECKPOINT_BYTES = 12071516
DEFAULT_CAPS = {
    "per_process_seconds": 90,
    "local_seconds": 900,
    "function_seconds": 600,
    "internal_seconds": 540,
}
REQUIRED_MODEL_FILES = {"CMakeLists.txt", "src/model.cu", "src/model.h", "src/train.cpp"}
METRIC_NAMES = ("val_nll", "val_brier", "val_kl", "val_acc", "val_ece")
TRAIN_ARGUMENTS = [
    "--batch-size", "1", "--seq-len", "1024", "--d-model", "128",
    "--n-heads", "4", "--n-layers", "4", "--d-ff", "512",
    "--lr", "0.0001", "--seed", "42", "--eval-every", "50",
    "--max-steps", "200", "--strict-seq-len", "--a1-pool",
]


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


def require(condition, verdict, code, message):
    if not condition:
        raise Fail(verdict, code, message)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def combined_sha(data):
    return sha256_bytes(canonical(data))


def load_json(path, code="GO_JSON_INVALID"):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError) as exc:
        blocked(code, f"invalid JSON input: {type(exc).__name__}")
    require(isinstance(value, dict), "BLOCKED", code, "JSON root must be an object")
    return value


def atomic_write_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(temporary, flags, 0o600)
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


def prepare_directory(path):
    path = Path(path)
    if path.exists():
        require(path.is_dir() and not path.is_symlink(), "BLOCKED",
                "OUTPUT_DIR_INVALID", f"not a real directory: {path}")
        require(stat.S_IMODE(path.stat().st_mode) == 0o700, "BLOCKED",
                "OUTPUT_DIR_MODE", f"directory mode is not 0700: {path}")
        require(not any(path.iterdir()), "BLOCKED",
                "OUTPUT_DIR_NOT_EMPTY", f"directory is not empty: {path}")
    else:
        path.mkdir(parents=True, mode=0o700)
        os.chmod(path, 0o700)


def prepare_result_path(path):
    path = Path(path)
    require(not path.exists(), "BLOCKED", "RESULT_EXISTS", f"result already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def mode_string(path):
    return f"{stat.S_IMODE(Path(path).stat().st_mode):04o}"


class Budget:
    def __init__(self, caps, clock=time.monotonic):
        self.caps = dict(caps)
        self.clock = clock
        self.started = clock()
        self.deadline = self.started + min(
            float(caps["local_seconds"]), float(caps["function_seconds"]),
            float(caps["internal_seconds"]))

    def remaining(self):
        return self.deadline - self.clock()

    def require_remaining(self):
        if self.remaining() <= 0:
            blocked("INTERNAL_DEADLINE_EXCEEDED", "layered budget deadline exhausted")


class Driver:
    def __init__(self, args):
        self.args = args
        self.go_path = Path(args.go_json)
        self.data_dir = Path(args.data_dir)
        self.output_dir = Path(args.output_dir)
        self.records_dir = Path(args.records_dir)
        self.result_path = Path(args.result_json)
        self.go = load_json(self.go_path)
        self.go_sha = sha256_file(self.go_path)
        self.driver_sha = sha256_file(Path(__file__).resolve())
        self.budget = None
        self.manifest = None
        self.manifest_sha = None
        self.initial_uuid = None
        self.records = []
        self.builds = []
        self.checks = {
            "preflight": False, "both_builds": False, "sequential": True,
            "same_gpu_uuid": False, "incremental_collection": False,
            "no_retry": True, "raw_content_included": False,
        }

    def validate_go(self):
        go = self.go
        require(go.get("schema") == "bf16-matched-driver-go-v1", "BLOCKED",
                "GO_SCHEMA", "unsupported GO schema")
        require(go.get("training_authorized") is True and
                go.get("job_authorized") is True, "BLOCKED", "GO_NOT_AUTHORIZED",
                "GO does not authorize the requested execution class")
        self.execution_class = go.get("execution_class")
        require(self.execution_class in {"hermetic_stub", "real_training"}, "BLOCKED",
                "GO_EXECUTION_CLASS", "execution_class must be hermetic_stub or real_training")
        require(go.get("base_commit") == BASE_COMMIT and
                go.get("proposal_commit") == PROPOSAL_COMMIT, "BLOCKED",
                "GO_BASE_OR_PROPOSAL", "base/proposal commit mismatch")
        require(go.get("shared_driver_sha256") == self.driver_sha, "BLOCKED",
                "DRIVER_SHA_MISMATCH", "shared driver SHA-256 mismatch")
        require(go.get("checkpoint_identity_sha256") == IDENTITY and
                go.get("init_checkpoint_sha256") == INIT_SHA and
                go.get("expected_num_params") == NUM_PARAMS and
                go.get("expected_steps") == STEPS and
                go.get("expected_val_examples") == VAL_EXAMPLES and
                go.get("expected_checkpoint_bytes") == CHECKPOINT_BYTES,
                "BLOCKED", "GO_FIXED_PIN_MISMATCH", "fixed identity/data/gate pin mismatch")
        caps = go.get("caps")
        require(isinstance(caps, dict) and set(caps) == set(DEFAULT_CAPS), "BLOCKED",
                "GO_CAPS_SCHEMA", "caps must contain the four pinned values")
        for key, maximum in DEFAULT_CAPS.items():
            value = caps[key]
            require(isinstance(value, (int, float)) and not isinstance(value, bool) and
                    math.isfinite(value) and 0 < value <= maximum, "BLOCKED",
                    "GO_CAPS_RANGE", f"invalid cap: {key}")
        require(caps["internal_seconds"] <= caps["function_seconds"] <=
                caps["local_seconds"], "BLOCKED", "GO_CAPS_ORDER", "caps are not layered")
        require(4 * caps["per_process_seconds"] <= caps["internal_seconds"],
                "BLOCKED", "GO_CAPS_SLACK", "four processes exceed internal deadline")
        if self.execution_class == "real_training":
            require(caps == DEFAULT_CAPS, "BLOCKED", "GO_REAL_CAPS_MISMATCH",
                    "real training requires the exact frozen caps")
        self.caps = caps
        self.budget = Budget(caps)
        require(isinstance(go.get("nvidia_smi_bin"), str) and
                Path(go["nvidia_smi_bin"]).is_absolute(), "BLOCKED",
                "GPU_UUID_BIN_PIN", "nvidia_smi_bin must be an absolute path")
        require(isinstance(go.get("model_pins"), dict) and
                set(go["model_pins"]) == {"fp32", "bf16"}, "BLOCKED",
                "GO_MODEL_PINS", "model_pins must contain fp32 and bf16")

    def verify_model_pin(self, precision):
        pin = self.go["model_pins"][precision]
        require(isinstance(pin, dict), "BLOCKED", "MODEL_PIN_SCHEMA", precision)
        source = Path(pin.get("source_dir", ""))
        files = pin.get("files")
        require(source.is_dir() and not source.is_symlink() and isinstance(files, dict) and
                REQUIRED_MODEL_FILES <= set(files), "BLOCKED", "MODEL_PIN_SCHEMA", precision)
        for relative, expected in files.items():
            require(isinstance(relative, str) and not Path(relative).is_absolute() and
                    ".." not in Path(relative).parts and isinstance(expected, str) and
                    len(expected) == 64, "BLOCKED", "MODEL_FILE_PIN", relative)
            path = source / relative
            require(path.is_file() and not path.is_symlink(), "BLOCKED",
                    "MODEL_FILE_MISSING", relative)
            require(sha256_file(path) == expected, "BLOCKED",
                    "MODEL_FILE_SHA_MISMATCH", relative)
        command = pin.get("build_command")
        require(isinstance(command, list) and command and
                all(isinstance(part, str) and part for part in command), "BLOCKED",
                "BUILD_COMMAND_SCHEMA", precision)
        train_bin = Path(pin.get("train_bin", ""))
        require(train_bin.is_absolute() and isinstance(pin.get("train_bin_sha256"), str),
                "BLOCKED", "TRAIN_BIN_PIN", precision)
        dtype_mode = pin.get("compute_dtype_mode")
        require(dtype_mode in {"explicit", "default_fp32"} and
                (dtype_mode == "explicit" or precision == "fp32"), "BLOCKED",
                "COMPUTE_DTYPE_MODE", "mode must be explicit, or default_fp32 for FP32 only")
        return {"source": source, "command": command, "train_bin": train_bin,
                "train_bin_sha256": pin["train_bin_sha256"], "files": files,
                "compute_dtype_mode": dtype_mode}

    def verify_data(self):
        go = self.go
        manifest_path = Path(go.get("data_manifest_path", ""))
        require(manifest_path.is_file() and not manifest_path.is_symlink(), "BLOCKED",
                "DATA_MANIFEST_MISSING", "data manifest missing")
        manifest_sha = sha256_file(manifest_path)
        require(manifest_sha == go.get("data_manifest_sha256"), "BLOCKED",
                "DATA_MANIFEST_SHA_MISMATCH", "data manifest SHA-256 mismatch")
        manifest = load_json(manifest_path, "DATA_MANIFEST_INVALID")
        require(manifest.get("schema") == "arm1-probe-data-manifest-v1" and
                manifest.get("code_commit") == BASE_COMMIT and
                manifest.get("expected_num_params") == NUM_PARAMS and
                manifest.get("checkpoint_identity_sha256") == IDENTITY and
                manifest.get("init_checkpoint_sha256") == INIT_SHA and
                manifest.get("split_rows") == {"test": 3007, "train": 19580, "val": 2513},
                "BLOCKED", "DATA_MANIFEST_PINS", "data manifest fixed pins mismatch")
        files = manifest.get("files")
        require(isinstance(files, dict) and len(files) == 18 and
                "init_checkpoint.bin" in files, "BLOCKED", "DATA_FILE_COUNT",
                "data manifest must pin exactly 18 files")
        require(self.data_dir.is_dir() and not self.data_dir.is_symlink() and
                stat.S_IMODE(self.data_dir.stat().st_mode) == 0o700, "BLOCKED",
                "DATA_DIR_MODE", "data directory must be a real 0700 directory")
        actual = {path.name for path in self.data_dir.iterdir()}
        require(actual == set(files), "BLOCKED", "DATA_FILE_SET", "data directory file set mismatch")
        for name, pin in files.items():
            path = self.data_dir / name
            require(path.is_file() and not path.is_symlink() and
                    stat.S_IMODE(path.stat().st_mode) == 0o600 and
                    path.stat().st_size == pin.get("bytes") and
                    sha256_file(path) == pin.get("sha256"), "BLOCKED",
                    "DATA_FILE_MISMATCH", name)
        require(files["init_checkpoint.bin"].get("sha256") == INIT_SHA and
                files["init_checkpoint.bin"].get("bytes") == CHECKPOINT_BYTES,
                "BLOCKED", "INIT_PIN_MISMATCH", "init checkpoint pin mismatch")
        if self.manifest_sha is None:
            self.manifest = manifest
            self.manifest_sha = manifest_sha
        else:
            require(manifest_sha == self.manifest_sha and manifest == self.manifest,
                    "BLOCKED", "DATA_CHANGED_BETWEEN_REPEATS", "data manifest changed")

    def execute(self, command, *, cwd, timeout, timeout_code):
        self.budget.require_remaining()
        timeout = min(float(timeout), self.budget.remaining())
        if timeout <= 0:
            blocked("INTERNAL_DEADLINE_EXCEEDED", "no budget remains for command")
        try:
            process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True,
                                       start_new_session=True)
        except OSError as exc:
            blocked("SPAWN_OSERROR", f"spawn failed: {type(exc).__name__}")
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            blocked(timeout_code, f"command exceeded {timeout:.6f}s timeout")
        self.budget.require_remaining()
        return process.returncode, stdout, stderr

    def gpu_uuid(self):
        command = [self.go["nvidia_smi_bin"], "--query-gpu=uuid", "--format=csv,noheader"]
        code, stdout, _ = self.execute(command, cwd=self.output_dir, timeout=10,
                                       timeout_code="GPU_UUID_TIMEOUT")
        require(code == 0, "BLOCKED", "GPU_UUID_UNAVAILABLE", "nvidia-smi failed")
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        require(len(lines) == 1 and len(lines[0]) <= 128 and
                all(character.isalnum() or character in "-:" for character in lines[0]),
                "BLOCKED", "GPU_UUID_MALFORMED", "expected exactly one GPU UUID")
        if self.initial_uuid is None:
            self.initial_uuid = lines[0]
            self.checks["same_gpu_uuid"] = True
        if lines[0] != self.initial_uuid:
            self.checks["same_gpu_uuid"] = False
        require(lines[0] == self.initial_uuid, "BLOCKED", "GPU_UUID_CHANGED",
                "GPU UUID changed during the probe")
        return lines[0]

    def build(self, precision, pin):
        self.budget.require_remaining()
        code, _, _ = self.execute(pin["command"], cwd=pin["source"],
                                  timeout=self.budget.remaining(), timeout_code="BUILD_TIMEOUT")
        require(code == 0, "BLOCKED", "BUILD_FAILED", f"{precision} build failed")
        train_bin = pin["train_bin"]
        require(train_bin.is_file() and not train_bin.is_symlink() and
                os.access(train_bin, os.X_OK), "BLOCKED", "TRAIN_BIN_MISSING", precision)
        require(sha256_file(train_bin) == pin["train_bin_sha256"], "BLOCKED",
                "TRAIN_BIN_SHA_MISMATCH", precision)
        self.builds.append({"precision": precision,
                            "command_sha256": combined_sha(pin["command"]),
                            "train_bin_sha256": pin["train_bin_sha256"]})

    def marker(self, stdout, name, *, required=True):
        prefix = name + ":"
        values = [line[len(prefix):].strip() for line in stdout.splitlines()
                  if line.startswith(prefix)]
        if not values and not required:
            return None
        require(len(values) == 1, "BLOCKED",
                "TRAIN_MARKER_MISSING" if not values else "TRAIN_MARKER_DUPLICATE", name)
        return values[0]

    def parse_train(self, stdout, precision, output, dtype_mode):
        dtype_markers = [line for line in stdout.splitlines()
                         if line.startswith("compute_dtype:")]
        if dtype_mode == "explicit":
            require(self.marker(stdout, "compute_dtype") == precision, "BLOCKED",
                    "TRAIN_DTYPE_MISMATCH", "train dtype marker mismatch")
        else:
            require(precision == "fp32" and not dtype_markers, "BLOCKED",
                    "TRAIN_DTYPE_MARKER_UNEXPECTED",
                    "default_fp32 mode requires the base no-flag/no-marker path")
        require(self.marker(stdout, "init_from_identity") == IDENTITY, "BLOCKED",
                "INIT_IDENTITY_MISMATCH", "loaded init identity mismatch")
        model_lines = [line for line in stdout.splitlines() if line.startswith("model:")]
        require(len(model_lines) == 1, "BLOCKED", "PARAM_COUNT_MARKER",
                "model marker missing or duplicate")
        params_match = re.search(r"(?:^|\s)params=([0-9]+)(?=\s|$)", model_lines[0])
        require(params_match is not None and int(params_match.group(1)) == NUM_PARAMS,
                "BLOCKED", "PARAM_COUNT_MARKER", "model parameter-count marker mismatch")
        saved_lines = [line for line in stdout.splitlines()
                       if line.startswith("saved checkpoint to ")]
        require(len(saved_lines) == 1, "BLOCKED", "TRAIN_OUTPUT_MARKER",
                "saved-checkpoint marker missing or duplicate")
        saved = saved_lines[0][len("saved checkpoint to "):].strip()
        require(saved == str(output), "BLOCKED",
                "TRAIN_OUTPUT_MISMATCH", "saved-checkpoint marker mismatch")
        raw_metrics = {name: self.marker(stdout, name) for name in METRIC_NAMES}
        metrics = {}
        for name, raw in raw_metrics.items():
            try:
                value = float(raw)
            except ValueError:
                blocked("TRAIN_METRIC_MALFORMED", name)
            require(math.isfinite(value), "ISSUES", "TRAIN_METRIC_NONFINITE", name)
            metrics[name] = value
        try:
            steps = int(self.marker(stdout, "num_steps"))
            val_examples = int(self.marker(stdout, "val_examples"))
            latency_ms = float(self.marker(stdout, "latency_ms"))
        except ValueError:
            blocked("TRAIN_MARKER_MALFORMED", "integer/latency marker")
        require(math.isfinite(latency_ms), "ISSUES", "TRAIN_LATENCY_NONFINITE", "latency_ms")
        require(steps == STEPS, "ISSUES", "STEP_COUNT_MISMATCH", f"num_steps={steps}")
        require(val_examples == VAL_EXAMPLES, "ISSUES", "VAL_COVERAGE_MISMATCH",
                f"val_examples={val_examples}")
        metric_sha = combined_sha(raw_metrics)
        return metrics, metric_sha, steps, val_examples, latency_ms

    def train(self, repeat, precision, pin):
        self.budget.require_remaining()
        self.verify_data()
        uuid_before = self.gpu_uuid()
        output = self.output_dir / f"repeat-{repeat}-{precision}.bin"
        init_path = self.data_dir / "init_checkpoint.bin"
        # R3 (pin-required loading, lead global hold eee83c8b…9fbfc): train.cpp
        # now fails closed on --init-from without --init-from-sha256, so the
        # driver pins the init file's content hash alongside the path.
        init_sha = hashlib.sha256(init_path.read_bytes()).hexdigest()
        command = [str(pin["train_bin"]), "--data", str(self.data_dir),
                   "--time-budget", f"{self.caps['per_process_seconds']:g}",
                   *TRAIN_ARGUMENTS, "--init-from", str(init_path),
                   "--init-from-sha256", init_sha]
        if pin["compute_dtype_mode"] == "explicit":
            command.extend(["--compute-dtype", precision])
        command.extend(["--output", str(output)])
        started = time.monotonic()
        code, stdout, stderr = self.execute(
            command, cwd=self.output_dir, timeout=self.caps["per_process_seconds"],
            timeout_code="TRAIN_TIMEOUT")
        wall_seconds = time.monotonic() - started
        if code != 0:
            combined = (stdout + "\n" + stderr).lower()
            if "out of memory" in combined or "oom" in combined:
                blocked("TRAIN_OOM", f"repeat {repeat} reported OOM")
            if "preempt" in combined:
                blocked("TRAIN_PREEMPTED", f"repeat {repeat} was preempted")
            blocked("TRAIN_NONZERO_EXIT", f"repeat {repeat} exit={code}")
        uuid_after = self.gpu_uuid()
        require(uuid_before == uuid_after == self.initial_uuid, "BLOCKED",
                "GPU_UUID_CHANGED", "GPU UUID changed across training process")
        metrics, metric_sha, steps, val_examples, latency_ms = self.parse_train(
            stdout, precision, output, pin["compute_dtype_mode"])
        require(output.is_file() and not output.is_symlink(), "BLOCKED",
                "CHECKPOINT_MISSING", str(output))
        size = output.stat().st_size
        mode = mode_string(output)
        require(size == CHECKPOINT_BYTES, "ISSUES", "CHECKPOINT_SIZE_MISMATCH",
                f"checkpoint bytes={size}")
        require(mode == "0600", "ISSUES", "CHECKPOINT_MODE_MISMATCH", f"checkpoint mode={mode}")
        checkpoint_sha = sha256_file(output)
        expected_outputs = {f"repeat-{index}-{p}.bin" for index, p, _ in self.records}
        expected_outputs.add(output.name)
        require({path.name for path in self.output_dir.iterdir()} == expected_outputs,
                "BLOCKED", "OUTPUT_UNKNOWN_FILE", "unknown output artifact")
        model_files = pin["files"]
        record = {
            "schema": "bf16-matched-repeat-v1", "aggregate_only": True,
            "execution_class": self.execution_class, "repeat_index": repeat,
            "precision": precision, "compute_dtype_mode": pin["compute_dtype_mode"],
            "driver_pid": os.getpid(),
            "driver_sha256": self.driver_sha, "go_sha256": self.go_sha,
            "model_files_sha256": model_files,
            "model_files_combined_sha256": combined_sha(model_files),
            "train_bin_sha256": pin["train_bin_sha256"],
            "data_manifest_sha256": self.manifest_sha,
            "data_files_combined_sha256": combined_sha(self.manifest["files"]),
            "init_checkpoint_sha256": INIT_SHA,
            "init_identity_sha256": IDENTITY, "gpu_uuid": uuid_after,
            "output_checkpoint": {"bytes": size, "mode": mode, "sha256": checkpoint_sha},
            "metrics": metrics, "metric_sha256": metric_sha,
            "num_steps": steps, "val_examples": val_examples,
            "wall_time_seconds": wall_seconds, "latency_ms": latency_ms,
            "caps": self.caps, "raw_content_included": False,
            "quality_claim": False, "timing_claim": False,
            "training_readiness_claim": False,
        }
        record_path = self.records_dir / f"repeat-{repeat}.json"
        require(not record_path.exists(), "BLOCKED", "RECORD_EXISTS", str(record_path))
        atomic_write_json(record_path, record)
        self.records.append((repeat, precision, record))
        self.checks["incremental_collection"] = True
        previous = [item for item in self.records[:-1] if item[1] == precision]
        if previous:
            require(len(previous) == 1, "BLOCKED", "REPEAT_PLAN", "unexpected repeat count")
            before = previous[0][2]
            require(before["output_checkpoint"]["sha256"] == checkpoint_sha,
                    "ISSUES", "DETERMINISM_CHECKPOINT_MISMATCH", precision)
            require(before["metric_sha256"] == metric_sha,
                    "ISSUES", "DETERMINISM_METRIC_MISMATCH", precision)
        self.verify_data()

    def run(self):
        prepare_directory(self.output_dir)
        prepare_directory(self.records_dir)
        require(self.output_dir.resolve() != self.records_dir.resolve(), "BLOCKED",
                "OUTPUT_RECORDS_COLLISION", "output and records directories must differ")
        prepare_result_path(self.result_path)
        self.validate_go()
        pins = {precision: self.verify_model_pin(precision)
                for precision in ("fp32", "bf16")}
        self.verify_data()
        self.gpu_uuid()
        self.checks["preflight"] = True
        for precision in ("fp32", "bf16"):
            self.build(precision, pins[precision])
        self.checks["both_builds"] = True
        # Builds are untrusted with respect to source/binary mutation: re-pin
        # both before any training spawn, including the first build's binary.
        for precision in ("fp32", "bf16"):
            pins[precision] = self.verify_model_pin(precision)
            train_bin = pins[precision]["train_bin"]
            require(train_bin.is_file() and
                    sha256_file(train_bin) == pins[precision]["train_bin_sha256"],
                    "BLOCKED", "TRAIN_BIN_SHA_MISMATCH", precision)
        self.verify_data()
        self.gpu_uuid()
        for repeat in range(4):
            precision = "fp32" if repeat % 2 == 0 else "bf16"
            self.train(repeat, precision, pins[precision])
        self.verify_data()
        require(len(self.records) == 4, "BLOCKED", "REPEAT_COUNT", "four records required")
        for precision in ("fp32", "bf16"):
            selected = [record for _, p, record in self.records if p == precision]
            require(len(selected) == 2 and
                    selected[0]["output_checkpoint"]["sha256"] ==
                    selected[1]["output_checkpoint"]["sha256"] and
                    selected[0]["metric_sha256"] == selected[1]["metric_sha256"],
                    "ISSUES", "FINAL_DETERMINISM_MISMATCH", precision)
        return self.result("PASS", None,
                           "all driver collection gates passed; no quality or readiness claim")

    def result(self, verdict, code, message):
        return {
            "schema": "bf16-matched-result-v1", "verdict": verdict,
            "failure_code": code, "message": message,
            "aggregate_only": True, "execution_class": getattr(self, "execution_class", None),
            "driver_sha256": self.driver_sha, "go_sha256": self.go_sha,
            "checks": self.checks, "builds": self.builds,
            "repeats": [record for _, _, record in self.records],
            "records_completed": len(self.records),
            "cross_precision_hashes_may_differ": True,
            "raw_content_included": False, "eval_submission_performed": False,
            "quality_claim": False, "timing_claim": False,
            "training_readiness_claim": False, "automatic_retry_performed": False,
        }


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go-json", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--records-dir", required=True)
    parser.add_argument("--result-json", required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    for name in ("go_json", "data_dir", "output_dir", "records_dir", "result_json"):
        setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    try:
        prepare_result_path(args.result_json)
    except Fail as exc:
        print(f"BLOCKED {exc.code}: {exc.message}", file=sys.stderr)
        return 3
    driver = None
    try:
        driver = Driver(args)
        result = driver.run()
    except Fail as exc:
        if driver is None:
            result = {"schema": "bf16-matched-result-v1", "verdict": exc.verdict,
                      "failure_code": exc.code, "message": exc.message,
                      "aggregate_only": True, "raw_content_included": False,
                      "quality_claim": False, "timing_claim": False,
                      "training_readiness_claim": False, "automatic_retry_performed": False}
        else:
            result = driver.result(exc.verdict, exc.code, exc.message)
    except Exception as exc:  # fail closed without emitting raw process content
        if driver is None:
            result = {"schema": "bf16-matched-result-v1", "verdict": "BLOCKED",
                      "failure_code": "DRIVER_INTERNAL_ERROR",
                      "message": type(exc).__name__, "aggregate_only": True,
                      "raw_content_included": False, "quality_claim": False,
                      "timing_claim": False, "training_readiness_claim": False,
                      "automatic_retry_performed": False}
        else:
            result = driver.result("BLOCKED", "DRIVER_INTERNAL_ERROR", type(exc).__name__)
    try:
        atomic_write_json(args.result_json, result)
    except Exception as exc:
        print(f"BLOCKED result write failed: {type(exc).__name__}", file=sys.stderr)
        return 3
    print(json.dumps({"verdict": result["verdict"],
                      "failure_code": result.get("failure_code"),
                      "records_completed": result.get("records_completed", 0),
                      "result_json": args.result_json}, sort_keys=True))
    return 0 if result["verdict"] == "PASS" else 2 if result["verdict"] == "ISSUES" else 3


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
