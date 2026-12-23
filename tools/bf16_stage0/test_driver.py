#!/usr/bin/env python3
"""Hermetic Stage 0 driver tests. All build/train/UUID execution is stubbed."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parents[2]
DRIVER = REPO / "tools/bf16_matched_driver.py"
STUB = REPO / "tools/bf16_stage0/driver_stub.py"
OFFICIAL_MANIFEST = Path("/home/carlid/dev/m5-rig/logs/arm1-control-probe-data-manifest-88ce685.json")
REAL_INIT = Path("/home/carlid/dev/m5-rig/wt-archive/pod-oov-arm1-ev/arm1-package/data_control/init_checkpoint.bin")
BASE = "88ce68521db2c60346a045fc7cc9e22a4d2d7467"
PROPOSAL = "66ce015fc5b6bc14570caa46644833efa878f14e"
IDENTITY = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874"
INIT_SHA = "3bcea5cf23a5ebd23ab4d527be64649c39e90a4366aa2f37d6461dff0f36c329"
CAPS = {"per_process_seconds": 90, "local_seconds": 900,
        "function_seconds": 600, "internal_seconds": 540}
METRICS = {
    "fp32": {"val_nll": "0.500000", "val_brier": "0.250000", "val_kl": "0.125000",
             "val_acc": "0.750000", "val_ece": "0.050000"},
    "bf16": {"val_nll": "0.600000", "val_brier": "0.260000", "val_kl": "0.135000",
             "val_acc": "0.700000", "val_ece": "0.060000"},
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def mode(path):
    return stat.S_IMODE(Path(path).stat().st_mode)


class DriverFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="bf16-driver-test-")
        self.root = Path(self.temporary.name)
        os.chmod(self.root, 0o700)
        self.log = self.root / "events.jsonl"
        self.log.write_text("")
        os.chmod(self.log, 0o600)
        self.data = self.root / "data"
        self.data.mkdir(mode=0o700)
        os.chmod(self.data, 0o700)
        self.output = self.root / "output"
        self.records = self.root / "records"
        self.result = self.root / "result.json"
        self.go_path = self.root / "go.json"
        self.manifest_path = self.root / "manifest.json"
        self.uuid_file = self.root / "uuid.txt"
        self.uuid_file.write_text("GPU-A\n")
        self.uuid_change = self.root / "uuid-change"
        self.lock = self.root / "train.lock"
        self.bin = self.root / "bin"
        self.bin.mkdir(mode=0o700)
        self._make_data()
        self._make_sources_and_stubs()
        self.write_go()

    def tearDown(self):
        self.temporary.cleanup()

    def _make_data(self):
        official = json.loads(OFFICIAL_MANIFEST.read_text())
        files = {}
        for name in official["files"]:
            path = self.data / name
            if name == "init_checkpoint.bin":
                # Never hardlink the archived original: every fixture gets an
                # independent inode so a future faulty stub cannot corrupt it.
                shutil.copyfile(REAL_INIT, path)
                os.chmod(path, 0o600)
            else:
                path.write_bytes(("synthetic-" + name).encode())
                os.chmod(path, 0o600)
            self.assertEqual(mode(path), 0o600)
            files[name] = {"bytes": path.stat().st_size, "sha256": sha(path)}
        manifest = dict(official)
        manifest["files"] = files
        self.manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.chmod(self.manifest_path, 0o600)

    def _make_sources_and_stubs(self):
        self.sources = {}
        self.model_files = {}
        self.trains = {}
        self.builds = {}
        for precision in ("fp32", "bf16"):
            source = self.root / f"source-{precision}"
            source.mkdir(mode=0o700)
            files = {}
            for relative in ("CMakeLists.txt", "src/model.cu", "src/model.h", "src/train.cpp"):
                path = source / relative
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                path.write_text(f"{precision} {relative}\n")
                os.chmod(path, 0o600)
                files[relative] = sha(path)
            self.sources[precision] = source
            self.model_files[precision] = files
            for kind in ("build", "train"):
                path = self.bin / f"{kind}-{precision}"
                shutil.copyfile(STUB, path)
                os.chmod(path, 0o700)
                if kind == "build":
                    self.builds[precision] = path
                else:
                    self.trains[precision] = path
        self.nvidia = self.bin / "nvidia-smi"
        shutil.copyfile(STUB, self.nvidia)
        os.chmod(self.nvidia, 0o700)

    def write_go(self, edit=None):
        go = {
            "schema": "bf16-matched-driver-go-v1",
            "execution_class": "hermetic_stub",
            "training_authorized": True,
            "job_authorized": True,
            "base_commit": BASE,
            "proposal_commit": PROPOSAL,
            "shared_driver_sha256": sha(DRIVER),
            "data_manifest_path": str(self.manifest_path),
            "data_manifest_sha256": sha(self.manifest_path),
            "checkpoint_identity_sha256": IDENTITY,
            "init_checkpoint_sha256": INIT_SHA,
            "expected_num_params": 3017856,
            "expected_steps": 200,
            "expected_val_examples": 2513,
            "expected_checkpoint_bytes": 12071516,
            "caps": dict(CAPS),
            "nvidia_smi_bin": str(self.nvidia),
            "model_pins": {},
        }
        for precision in ("fp32", "bf16"):
            go["model_pins"][precision] = {
                "source_dir": str(self.sources[precision]),
                "files": dict(self.model_files[precision]),
                "build_command": [str(self.builds[precision])],
                "train_bin": str(self.trains[precision]),
                "train_bin_sha256": sha(self.trains[precision]),
                "compute_dtype_mode": "explicit",
            }
        if edit:
            edit(go)
        self.go_path.write_text(json.dumps(go, indent=2, sort_keys=True) + "\n")
        os.chmod(self.go_path, 0o600)
        return go

    def run_driver(self, *, behavior=None, edit=None, arguments=None, relative=False):
        self.write_go(edit)
        env = dict(os.environ)
        env.update({
            "PYTHONDONTWRITEBYTECODE": "1",
            "STUB_LOG": str(self.log),
            "STUB_RECORDS_DIR": str(self.records),
            "STUB_LOCK": str(self.lock),
            "STUB_BEHAVIOR": json.dumps(behavior or {}),
            "STUB_UUID_FILE": str(self.uuid_file),
            "STUB_UUID_CHANGE_FILE": str(self.uuid_change),
            "STUB_TRAIN_FP32": str(self.trains["fp32"]),
            "STUB_TRAIN_BF16": str(self.trains["bf16"]),
        })
        command = [sys.executable, str(DRIVER), "--go-json", str(self.go_path),
                   "--data-dir", str(self.data), "--output-dir", str(self.output),
                   "--records-dir", str(self.records), "--result-json", str(self.result)]
        if relative:
            command = [sys.executable, str(DRIVER), "--go-json", "go.json",
                       "--data-dir", "data", "--output-dir", "output",
                       "--records-dir", "records", "--result-json", "result.json"]
        if arguments is not None:
            command = arguments
        proc = subprocess.run(command, cwd=self.root, env=env, capture_output=True,
                              text=True, timeout=20)
        try:
            result = json.loads(self.result.read_text()) if self.result.exists() else None
        except ValueError:
            result = None
        events = [json.loads(line) for line in self.log.read_text().splitlines() if line]
        return proc, result, events

    def assert_verdict(self, proc, result, verdict, code):
        self.assertIsNotNone(result, proc.stdout + proc.stderr)
        self.assertEqual(result["verdict"], verdict, proc.stdout + proc.stderr)
        self.assertEqual(result.get("failure_code"), code, proc.stdout + proc.stderr)
        self.assertEqual(proc.returncode, 0 if verdict == "PASS" else
                         2 if verdict == "ISSUES" else 3, proc.stdout + proc.stderr)
        self.assertEqual(mode(self.result), 0o600)

    def starts(self, events, kind="train_start"):
        return [event for event in events if event["event"] == kind]

    def reset_outputs(self):
        self.log.write_text("")
        for path in (self.output, self.records):
            if path.exists():
                shutil.rmtree(path)
        if self.result.exists():
            self.result.unlink()
        if self.uuid_change.exists():
            self.uuid_change.unlink()


class TestDriver(DriverFixture):
    def test_happy_path_sequential_fresh_incremental_aggregate(self):
        proc, result, events = self.run_driver()
        self.assert_verdict(proc, result, "PASS", None)
        self.assertEqual(result["records_completed"], 4)
        self.assertEqual(result["execution_class"], "hermetic_stub")
        self.assertTrue(result["checks"]["both_builds"])
        self.assertTrue(result["checks"]["same_gpu_uuid"])
        self.assertTrue(result["checks"]["incremental_collection"])
        self.assertFalse(result["automatic_retry_performed"])
        self.assertEqual([e["precision"] for e in self.starts(events, "build_start")],
                         ["fp32", "bf16"])
        trains = self.starts(events)
        self.assertEqual([e["repeat"] for e in trains], [0, 1, 2, 3])
        self.assertEqual([e["precision"] for e in trains],
                         ["fp32", "bf16", "fp32", "bf16"])
        self.assertEqual(len({e["pid"] for e in trains}), 4)
        self.assertFalse(self.starts(events, "overlap"))
        self.assertFalse(self.starts(events, "incremental_violation"))
        driver_pids = {record["driver_pid"] for record in result["repeats"]}
        self.assertEqual(len(driver_pids), 1)
        self.assertEqual({e["ppid"] for e in trains}, driver_pids)
        for record in result["repeats"]:
            repeat = record["repeat_index"]
            record_path = self.records / f"repeat-{repeat}.json"
            self.assertEqual(mode(record_path), 0o600)
            checkpoint = self.output / f"repeat-{repeat}-{record['precision']}.bin"
            self.assertEqual(mode(checkpoint), 0o600)
            self.assertEqual(checkpoint.stat().st_size, 12071516)
            self.assertEqual(record["gpu_uuid"], "GPU-A")
            expected_metric_sha = hashlib.sha256(canonical(METRICS[record["precision"]])).hexdigest()
            self.assertEqual(record["metric_sha256"], expected_metric_sha)
            self.assertNotIn("wall_time_seconds", METRICS[record["precision"]])
            self.assertNotIn("latency_ms", METRICS[record["precision"]])
            self.assertFalse(record["raw_content_included"])
            self.assertFalse(record["quality_claim"])
            self.assertFalse(record["timing_claim"])
        for precision in ("fp32", "bf16"):
            selected = [r for r in result["repeats"] if r["precision"] == precision]
            self.assertEqual(selected[0]["output_checkpoint"]["sha256"],
                             selected[1]["output_checkpoint"]["sha256"])
            self.assertEqual(selected[0]["metric_sha256"], selected[1]["metric_sha256"])
        self.assertNotEqual(result["repeats"][0]["output_checkpoint"]["sha256"],
                            result["repeats"][1]["output_checkpoint"]["sha256"])
        self.assertNotEqual(result["repeats"][0]["metric_sha256"],
                            result["repeats"][1]["metric_sha256"])
        normalized = []
        for event in trains:
            argv = list(event["argv"])
            for flag in ("--compute-dtype", "--output"):
                index = argv.index(flag)
                del argv[index:index + 2]
            normalized.append(argv)
        self.assertTrue(all(argv == normalized[0] for argv in normalized))

    def test_default_fp32_base_mode_is_an_explicit_go_choice(self):
        def edit(go):
            go["model_pins"]["fp32"]["compute_dtype_mode"] = "default_fp32"
        proc, result, events = self.run_driver(edit=edit)
        self.assert_verdict(proc, result, "PASS", None)
        trains = self.starts(events)
        self.assertEqual(len(trains), 4)
        for event in trains:
            has_flag = "--compute-dtype" in event["argv"]
            self.assertEqual(has_flag, event["precision"] == "bf16")
        for record in result["repeats"]:
            expected = "default_fp32" if record["precision"] == "fp32" else "explicit"
            self.assertEqual(record["compute_dtype_mode"], expected)

    def test_driver_sha_mismatch_blocks_before_side_effects(self):
        proc, result, events = self.run_driver(
            edit=lambda go: go.update(shared_driver_sha256="0" * 64))
        self.assert_verdict(proc, result, "BLOCKED", "DRIVER_SHA_MISMATCH")
        self.assertFalse(self.starts(events, "build_start"))
        self.assertFalse(self.starts(events))

    def test_model_and_manifest_pin_mismatches_block(self):
        for edit, code in [
            (lambda go: go["model_pins"]["fp32"]["files"].update({"src/model.cu": "0" * 64}),
             "MODEL_FILE_SHA_MISMATCH"),
            (lambda go: go.update(data_manifest_sha256="0" * 64),
             "DATA_MANIFEST_SHA_MISMATCH"),
        ]:
            with self.subTest(code=code):
                self.log.write_text("")
                for path in (self.output, self.records):
                    if path.exists():
                        shutil.rmtree(path)
                if self.result.exists():
                    self.result.unlink()
                proc, result, events = self.run_driver(edit=edit)
                self.assert_verdict(proc, result, "BLOCKED", code)
                self.assertFalse(self.starts(events, "build_start"))
                self.assertFalse(self.starts(events))

    def test_data_file_change_blocks_before_build(self):
        (self.data / "train_tokens.bin").write_bytes(b"changed")
        os.chmod(self.data / "train_tokens.bin", 0o600)
        proc, result, events = self.run_driver()
        self.assert_verdict(proc, result, "BLOCKED", "DATA_FILE_MISMATCH")
        self.assertFalse(self.starts(events, "build_start"))

    def test_build_failure_and_timeout_block_zero_training(self):
        for behavior, code in [({"build_fail": "fp32"}, "BUILD_FAILED"),
                               ({"build_sleep": 1}, "BUILD_TIMEOUT")]:
            with self.subTest(code=code):
                self.log.write_text("")
                for path in (self.output, self.records):
                    if path.exists():
                        shutil.rmtree(path)
                if self.result.exists():
                    self.result.unlink()
                caps = dict(CAPS)
                if code == "BUILD_TIMEOUT":
                    caps.update(per_process_seconds=0.05, internal_seconds=0.5,
                                function_seconds=0.5, local_seconds=0.5)
                proc, result, events = self.run_driver(
                    behavior=behavior,
                    edit=lambda go, caps=caps: go.update(caps=caps))
                self.assert_verdict(proc, result, "BLOCKED", code)
                self.assertFalse(self.starts(events))

    def test_train_timeout_blocks_without_retry(self):
        caps = {"per_process_seconds": 0.2, "local_seconds": 2,
                "function_seconds": 2, "internal_seconds": 2}
        proc, result, events = self.run_driver(
            behavior={"train_sleep": 1}, edit=lambda go: go.update(caps=caps))
        self.assert_verdict(proc, result, "BLOCKED", "TRAIN_TIMEOUT")
        self.assertEqual(len(self.starts(events)), 1)
        self.assertEqual(result["records_completed"], 0)

    def test_oom_preemption_and_nonzero_exit_block(self):
        for behavior, code in [({"oom": True}, "TRAIN_OOM"),
                               ({"preempt": True}, "TRAIN_PREEMPTED"),
                               ({"nonzero": True}, "TRAIN_NONZERO_EXIT")]:
            with self.subTest(code=code):
                self.log.write_text("")
                for path in (self.output, self.records):
                    if path.exists():
                        shutil.rmtree(path)
                if self.result.exists():
                    self.result.unlink()
                proc, result, events = self.run_driver(behavior=behavior)
                self.assert_verdict(proc, result, "BLOCKED", code)
                self.assertEqual(len(self.starts(events)), 1)

    def test_uuid_change_and_failure_block(self):
        proc, result, events = self.run_driver(behavior={"uuid_change_after_repeat": 0})
        self.assert_verdict(proc, result, "BLOCKED", "GPU_UUID_CHANGED")
        self.assertEqual(len(self.starts(events)), 1)
        self.assertFalse(result["checks"]["same_gpu_uuid"])

    def test_uuid_failure_before_build(self):
        proc, result, events = self.run_driver(behavior={"uuid_fail": True})
        self.assert_verdict(proc, result, "BLOCKED", "GPU_UUID_UNAVAILABLE")
        self.assertFalse(self.starts(events, "build_start"))
        self.assertFalse(self.starts(events))

    def test_completed_process_gate_failures_are_issues(self):
        cases = [
            ({"bad_checkpoint_size": True}, "CHECKPOINT_SIZE_MISMATCH"),
            ({"bad_checkpoint_mode": True}, "CHECKPOINT_MODE_MISMATCH"),
            ({"bad_steps": True}, "STEP_COUNT_MISMATCH"),
            ({"nonfinite_metric": True}, "TRAIN_METRIC_NONFINITE"),
            ({"bad_val": True}, "VAL_COVERAGE_MISMATCH"),
        ]
        for behavior, code in cases:
            with self.subTest(code=code):
                self.log.write_text("")
                for path in (self.output, self.records):
                    if path.exists():
                        shutil.rmtree(path)
                if self.result.exists():
                    self.result.unlink()
                proc, result, events = self.run_driver(behavior=behavior)
                self.assert_verdict(proc, result, "ISSUES", code)
                self.assertEqual(len(self.starts(events)), 1)

    def test_determinism_mismatches_stop_before_next_repeat(self):
        for behavior, code in [({"checkpoint_mismatch": "fp32"},
                                "DETERMINISM_CHECKPOINT_MISMATCH"),
                               ({"metric_mismatch": "fp32"},
                                "DETERMINISM_METRIC_MISMATCH")]:
            with self.subTest(code=code):
                self.log.write_text("")
                for path in (self.output, self.records):
                    if path.exists():
                        shutil.rmtree(path)
                if self.result.exists():
                    self.result.unlink()
                proc, result, events = self.run_driver(behavior=behavior)
                self.assert_verdict(proc, result, "ISSUES", code)
                self.assertEqual([e["repeat"] for e in self.starts(events)], [0, 1, 2])
                self.assertEqual(result["records_completed"], 3)

    def test_init_identity_mismatch_blocks_after_first_record(self):
        proc, result, events = self.run_driver(behavior={"init_identity_change": "bf16"})
        self.assert_verdict(proc, result, "BLOCKED", "INIT_IDENTITY_MISMATCH")
        self.assertEqual([e["repeat"] for e in self.starts(events)], [0, 1])
        self.assertEqual(result["records_completed"], 1)

    def test_marker_output_and_unknown_file_fail_closed(self):
        cases = [
            ({"missing_marker": "num_steps"}, "TRAIN_MARKER_MISSING"),
            ({"duplicate_marker": True}, "TRAIN_MARKER_DUPLICATE"),
            ({"wrong_output_marker": True}, "TRAIN_OUTPUT_MISMATCH"),
            ({"extra_output": True}, "OUTPUT_UNKNOWN_FILE"),
        ]
        for behavior, code in cases:
            with self.subTest(code=code):
                self.log.write_text("")
                for path in (self.output, self.records):
                    if path.exists():
                        shutil.rmtree(path)
                if self.result.exists():
                    self.result.unlink()
                proc, result, events = self.run_driver(behavior=behavior)
                self.assert_verdict(proc, result, "BLOCKED", code)
                self.assertEqual(len(self.starts(events)), 1)

    def test_data_change_during_process_blocks_next_step(self):
        proc, result, events = self.run_driver(behavior={"data_change_after_repeat": 0})
        self.assert_verdict(proc, result, "BLOCKED", "DATA_FILE_MISMATCH")
        self.assertEqual(len(self.starts(events)), 1)
        self.assertEqual(result["records_completed"], 1)

    def test_spawn_exec_format_error_blocks_without_retry(self):
        self.trains["fp32"].write_text("not an executable format\n")
        os.chmod(self.trains["fp32"], 0o700)
        proc, result, events = self.run_driver(edit=lambda go: go["model_pins"]["fp32"].update(
            train_bin_sha256=sha(self.trains["fp32"])))
        self.assert_verdict(proc, result, "BLOCKED", "SPAWN_OSERROR")
        self.assertFalse(self.starts(events))
        self.assertEqual(len(self.starts(events, "build_start")), 2)

    def test_preexisting_artifacts_fail_closed(self):
        self.output.mkdir(mode=0o700)
        os.chmod(self.output, 0o700)
        (self.output / "sentinel").write_text("keep")
        proc, result, events = self.run_driver()
        self.assert_verdict(proc, result, "BLOCKED", "OUTPUT_DIR_NOT_EMPTY")
        self.assertEqual((self.output / "sentinel").read_text(), "keep")
        self.assertFalse(self.starts(events, "build_start"))

    def test_preexisting_result_is_not_overwritten(self):
        self.result.write_text("sentinel")
        proc, result, events = self.run_driver()
        self.assertEqual(proc.returncode, 3)
        self.assertEqual(self.result.read_text(), "sentinel")
        self.assertFalse(self.starts(events, "build_start"))

    def test_invalid_cli_and_real_cap_mismatch_spawn_nothing(self):
        env = dict(os.environ)
        env.update(PYTHONDONTWRITEBYTECODE="1", STUB_LOG=str(self.log),
                   STUB_RECORDS_DIR=str(self.records), STUB_LOCK=str(self.lock),
                   STUB_UUID_FILE=str(self.uuid_file),
                   STUB_UUID_CHANGE_FILE=str(self.uuid_change), STUB_BEHAVIOR="{}")
        proc = subprocess.run([sys.executable, str(DRIVER), "--result-json",
                               str(self.root / "invalid.json")], env=env,
                              capture_output=True, text=True, timeout=20)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(self.log.read_text(), "")
        small = {"per_process_seconds": 1, "local_seconds": 4,
                 "function_seconds": 4, "internal_seconds": 4}
        proc, result, events = self.run_driver(
            edit=lambda go: go.update(execution_class="real_training", caps=small))
        self.assert_verdict(proc, result, "BLOCKED", "GO_REAL_CAPS_MISMATCH")
        self.assertFalse(self.starts(events, "build_start"))

    def test_relative_paths_resolve_before_spawn(self):
        proc, result, events = self.run_driver(relative=True)
        self.assert_verdict(proc, result, "PASS", None)
        self.assertEqual(result["records_completed"], 4)
        self.assertEqual(len(self.starts(events)), 4)

    def test_parameter_count_marker_is_token_exact(self):
        for behavior in ({"bad_params": True}, {"bad_params_trailing": True}):
            with self.subTest(behavior=behavior):
                self.reset_outputs()
                proc, result, events = self.run_driver(behavior=behavior)
                self.assert_verdict(proc, result, "BLOCKED", "PARAM_COUNT_MARKER")
                self.assertEqual(len(self.starts(events)), 1)

    def test_post_build_repin_detects_first_binary_mutation(self):
        proc, result, events = self.run_driver(
            behavior={"mutate_fp32_during_bf16_build": True})
        self.assert_verdict(proc, result, "BLOCKED", "TRAIN_BIN_SHA_MISMATCH")
        self.assertEqual(len(self.starts(events, "build_start")), 2)
        self.assertFalse(self.starts(events))

    def test_dtype_mode_and_marker_rejections(self):
        cases = [
            ({"dtype_marker_mismatch": True}, None, "TRAIN_DTYPE_MISMATCH"),
            ({"force_dtype_marker": True}, "default_fp32", "TRAIN_DTYPE_MARKER_UNEXPECTED"),
            ({}, "invalid_bf16_mode", "COMPUTE_DTYPE_MODE"),
        ]
        for behavior, mode, code in cases:
            with self.subTest(code=code):
                self.reset_outputs()
                def edit(go, mode=mode):
                    if mode == "default_fp32":
                        go["model_pins"]["fp32"]["compute_dtype_mode"] = mode
                    elif mode == "invalid_bf16_mode":
                        go["model_pins"]["bf16"]["compute_dtype_mode"] = "default_fp32"
                proc, result, events = self.run_driver(behavior=behavior, edit=edit)
                self.assert_verdict(proc, result, "BLOCKED", code)
                if code == "COMPUTE_DTYPE_MODE":
                    self.assertFalse(self.starts(events, "build_start"))

    def test_malformed_uuid_blocks_before_build(self):
        proc, result, events = self.run_driver(behavior={"uuid_malformed": True})
        self.assert_verdict(proc, result, "BLOCKED", "GPU_UUID_MALFORMED")
        self.assertFalse(self.starts(events, "build_start"))

    def test_missing_checkpoint_with_valid_marker_blocks(self):
        proc, result, events = self.run_driver(behavior={"missing_checkpoint": True})
        self.assert_verdict(proc, result, "BLOCKED", "CHECKPOINT_MISSING")
        self.assertEqual(len(self.starts(events)), 1)

    def test_go_rejections_spawn_nothing(self):
        cases = [
            (lambda go: go.update(schema="wrong"), "GO_SCHEMA"),
            (lambda go: go.update(training_authorized=False), "GO_NOT_AUTHORIZED"),
            (lambda go: go["caps"].update(local_seconds=500), "GO_CAPS_ORDER"),
            (lambda go: go["caps"].update(internal_seconds=300), "GO_CAPS_SLACK"),
            (lambda go: go.update(expected_steps=201), "GO_FIXED_PIN_MISMATCH"),
        ]
        for edit, code in cases:
            with self.subTest(code=code):
                self.reset_outputs()
                proc, result, events = self.run_driver(edit=edit)
                self.assert_verdict(proc, result, "BLOCKED", code)
                self.assertFalse(self.starts(events, "build_start"))
                self.assertFalse(self.starts(events))

    def test_budget_deadline_with_injected_clock(self):
        spec = importlib.util.spec_from_file_location("bf16_driver_under_test", DRIVER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        now = [0.0]
        budget = module.Budget(CAPS, clock=lambda: now[0])
        self.assertEqual(budget.remaining(), 540)
        now[0] = 539.0
        self.assertEqual(budget.remaining(), 1.0)
        now[0] = 540.0
        with self.assertRaises(module.Fail) as caught:
            budget.require_remaining()
        self.assertEqual(caught.exception.code, "INTERNAL_DEADLINE_EXCEEDED")


if __name__ == "__main__":
    unittest.main()
