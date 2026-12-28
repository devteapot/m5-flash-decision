"""Hermetic CPU tests for the Modal L4 adapter; no provider or GPU calls."""
from __future__ import annotations
import copy
import io
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import tarfile
import tempfile
import time
import types
import unittest
from types import SimpleNamespace
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bf16_modal_l4_run as local
import bf16_modal_remote as remote
import bf16_modal_accounting as accounting_rule
import test_bf16_modal_accounting as accounting_fixtures

_STAGE0_SPEC = importlib.util.spec_from_file_location(
    "bf16_stage0_test_driver", Path(__file__).resolve().parent / "bf16_stage0" / "test_driver.py")
stage0 = importlib.util.module_from_spec(_STAGE0_SPEC)
_STAGE0_SPEC.loader.exec_module(stage0)

ORIGINAL_ADMISSION_FORMULA = "B_all + D_all + O_all + C <= 180 seconds"
ADMISSION_CLARIFICATION_SHA = "0b985be64babc62bf58f390033fcf7e179067aba5357818cdb10a3bde32fb251"


def budget_fixture(label, epoch, credits, mtd, project=0.3054, live=0):
    return {
        "credits_remaining_usd": float(credits), "credits_total_usd": 200.0,
        "modal_mtd_usd": float(mtd), "modal_today_usd": 2.2502,
        "m5_today_usd": float(project), "live_containers": live,
        "observed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch)),
        "observed_epoch": float(epoch),
        "snapshot_sha256": local.sha256_bytes(label.encode()),
    }


def cleanup_fixture(apps, containers):
    return {
        "active_compute_apps": apps, "active_containers": containers,
        "active_app_records": ([{"app_id": "ap-test", "state": "deployed", "tasks": apps}]
                               if apps else []),
        "active_container_records": ([{"container_id": "c-test"}] * containers),
    }


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class ModalAdapterTests(unittest.TestCase):
    def admission_clarification(self):
        path = local.REPO / "logs/lead-bf16-admission-240-clarification-20261223.json"
        self.assertEqual(local.sha256_file(path), ADMISSION_CLARIFICATION_SHA)
        clarification = local.load_json(path)
        self.assertEqual(clarification["supplements"]["amendment_sha256"],
                         local.ADMISSION_AMENDMENT_SHA)
        return clarification

    def packaged_accounting(self, run):
        path = run / "package/tools/bf16_modal_accounting.py"
        module = types.ModuleType("packaged_accounting_" + run.name.replace("-", "_"))
        module.__file__ = str(path)
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
        return module

    def packaged_legacy_bound(self, run, verified):
        script = r'''
import json
import sys
import types
from pathlib import Path
module_path, record_path, go_path, evidence_path, sidecar_path, bundle_path = (
    Path(value) for value in sys.argv[1:7])
write_seconds = float(sys.argv[7])
exec_seconds = float(sys.argv[8])
module = types.ModuleType("packaged_legacy_accounting")
module.__file__ = str(module_path)
exec(compile(module_path.read_bytes(), str(module_path), "exec"), module.__dict__)
record = json.loads(record_path.read_text())
go = json.loads(go_path.read_text())
evidence = json.loads(evidence_path.read_text())
sidecar = json.loads(sidecar_path.read_text())
bound = module.derive_bound(sidecar, write_seconds, record, go, evidence,
                            bundle_path.stat().st_size, exec_seconds)
print(json.dumps(bound, sort_keys=True, allow_nan=False))
'''
        interpreter = Path("/home/carlid/.local/share/uv/tools/modal/bin/python")
        self.assertTrue(interpreter.is_file())
        result = subprocess.run([
            str(interpreter), "-B", "-c", script,
            str(run / "package/tools/bf16_modal_accounting.py"),
            str(verified["root"] / "preflight-result.json"),
            str(verified["root"] / "go/go.json"),
            str(run / "package/go/evidence.json"),
            str(run / "downloads/preflight-accounting.json"),
            str(run / "downloads/preflight.tar.gz"),
            str(verified["accounting_write_seconds"]),
            str(verified["preflight_exec_seconds"])],
            text=True, capture_output=True, timeout=60,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="bf16-modal-test-")
        self.root = Path(self.temp.name)
        os.chmod(self.root, 0o700)

    def tearDown(self):
        self.temp.cleanup()

    def worktree(self):
        return {"head": "0" * 40,
                "local_runner_sha256": local.sha256_file(local.ROOT / local.LOCAL_REL),
                "remote_runner_sha256": local.sha256_file(local.ROOT / local.REMOTE_REL),
                "local_test_sha256": local.sha256_file(local.ROOT / local.LOCAL_TEST_REL),
                "accounting_module_sha256": local.sha256_file(local.ROOT / local.ACCOUNTING_REL),
                "accounting_test_sha256": local.sha256_file(local.ROOT / local.ACCOUNTING_TEST_REL)}

    def pool_fixture(self, label):
        root = self.root / f"pool-{label}"
        queue = root / "queue"
        claimed = root / "claimed"
        queue.mkdir(parents=True)
        claimed.mkdir()
        return root, queue, claimed

    def call_pool_entries(self, root):
        with mock.patch.object(local, "POOL_ROOT", root):
            return local.pool_entries()

    def assert_pool_blocked(self, root, code="POOL_NOT_IDLE", expected=None):
        with mock.patch.object(local, "POOL_ROOT", root):
            with self.assertRaises(local.Fail) as caught:
                local.pool_entries()
        self.assertEqual(caught.exception.verdict, "BLOCKED")
        self.assertEqual(caught.exception.code, code)
        if expected is not None:
            self.assertIn(str(expected), caught.exception.message)

    def evidence(self):
        plan = local.load_json(local.PLAN_PATH)
        manifest = local.load_json(local.MANIFEST_PATH)
        worktree = self.worktree()
        evidence = {
            "schema": local.EVIDENCE_SCHEMA, "caps": dict(local.CAPS),
            "remote_root": local.REMOTE_ROOT,
            "go_template": copy.deepcopy(plan["go_template"]),
            "base_commit": local.FP32_COMMIT, "proposal_commit": local.PROPOSAL_COMMIT,
            "driver_sha256": local.DRIVER_SHA,
            "data_manifest_sha256": local.MANIFEST_SHA, "data_manifest": manifest,
            "checkpoint_identity_sha256": local.CHECKPOINT_IDENTITY,
            "init_checkpoint_sha256": local.INIT_SHA,
            "expected_num_params": local.NUM_PARAMS, "expected_steps": 200,
            "expected_val_examples": local.VAL_EXAMPLES,
            "expected_checkpoint_bytes": local.CHECKPOINT_BYTES,
            "nvidia_smi_bin": "/usr/bin/nvidia-smi",
            "integration_head": "0" * 40,
            "accepted_matcher_head": local.ACCEPTED_MATCHER_HEAD,
            "ruling_sha256": local.RULING_SHA,
            "accounting_ruling_sha256": local.ACCOUNTING_RULING_SHA,
            "accounting_module_sha256": worktree["accounting_module_sha256"],
            "accounting_test_sha256": worktree["accounting_test_sha256"],
            "admission_formula": local.ADMISSION_FORMULA,
            "bound_margin_rule": local.BOUND_MARGIN_RULE,
            "C_measurement": local.ADMISSION_C_MEASUREMENT, "C_formula": local.MODAL_C_FORMULA,
            "review_sha256": "r" * 64,
            "remote_runner_sha256": worktree["remote_runner_sha256"],
            "local_runner_sha256": worktree["local_runner_sha256"],
            "matcher_sha256": local.MATCHER_SHA,
            "pinned_runner_sha256": local.PINNED_RUNNER_SHA,
            "source_file_maps": copy.deepcopy(plan["pins"]["source_file_maps"]),
            "helper_scope": dict(local.HELPER_SCOPE),
            "expected_sections": dict(local.EXPECTED_SECTIONS),
            "provider": "modal", "gpu": "L4", "compute_capability": "8.9",
            "image_digest": local.IMAGE_DIGEST, "image_reference": local.IMAGE_REFERENCE,
            "image_platform": local.IMAGE_PLATFORM,
            "image_apt_packages": list(local.IMAGE_APT_PACKAGES), "usd_cap": 1.0,
            "remote_paths": copy.deepcopy(local.REMOTE_PATHS),
            "package_files": {}, "package_file_metadata": {},
        }
        evidence["expected_training_argv"] = remote.training_commands(evidence)
        evidence["expected_training_argv_sha256"] = local.combined_sha(evidence["expected_training_argv"])
        return evidence

    def test_pool_entries_allows_15_empty_top_level_worker_dirs(self):
        root, queue, claimed = self.pool_fixture("empty")
        names = ["colab-1", "colab-2"] + [f"modal-{index}" for index in range(1, 14)]
        for name in names:
            (claimed / name).mkdir()
        self.assertEqual(self.call_pool_entries(root),
                         {"queue": 0, "claimed": 0, "ignored": 15})
        self.assertEqual(list(queue.iterdir()), [])

    def test_pool_entries_blocks_recursive_artifacts(self):
        cases = ("queue-json", "claimed-json", "non-json", "symlink",
                 "top-level-symlink", "nested-dir", "fifo")
        for case in cases:
            with self.subTest(case=case):
                root, queue, claimed = self.pool_fixture(case)
                worker = claimed / "modal-1"
                if case == "queue-json":
                    expected = queue / "job.json"
                    expected.write_text("{}")
                elif case == "claimed-json":
                    worker.mkdir()
                    expected = worker / "job.json"
                    expected.write_text("{}")
                elif case == "non-json":
                    worker.mkdir()
                    expected = worker / "claim.txt"
                    expected.write_text("claim")
                elif case == "symlink":
                    worker.mkdir()
                    target = self.root / "pool-symlink-target"
                    target.write_text("target")
                    expected = worker / "claim-link"
                    expected.symlink_to(target)
                elif case == "top-level-symlink":
                    target = self.root / "pool-top-level-target"
                    target.mkdir()
                    expected = claimed / "worker-link"
                    expected.symlink_to(target, target_is_directory=True)
                elif case == "nested-dir":
                    expected = worker / "nested"
                    expected.mkdir(parents=True)
                elif case == "fifo":
                    worker.mkdir()
                    expected = worker / "claim.fifo"
                    os.mkfifo(expected)
                else:
                    self.fail(f"unknown pool case: {case}")
                self.assert_pool_blocked(root, expected=expected)

    def test_pool_entries_missing_roots_block(self):
        for missing in ("queue", "claimed"):
            with self.subTest(missing=missing):
                root = self.root / f"pool-missing-{missing}"
                root.mkdir()
                present = "claimed" if missing == "queue" else "queue"
                (root / present).mkdir()
                self.assert_pool_blocked(root, code="POOL_DIR_MISSING",
                                         expected=root / missing)

    def test_exact_argv_and_go_pins(self):
        evidence = self.evidence()
        commands = remote.training_commands(evidence)
        self.assertEqual(len(commands), 4)
        self.assertEqual([Path(command[0]).parent.name for command in commands],
                         ["fp32-build", "bf16-build", "fp32-build", "bf16-build"])
        self.assertNotIn("--compute-dtype", commands[0])
        self.assertEqual(commands[1][commands[1].index("--compute-dtype") + 1], "bf16")
        for command in commands:
            self.assertIn("--strict-seq-len", command)
            self.assertIn("--a1-pool", command)
            self.assertEqual(command[command.index("--init-from-sha256") + 1],
                             local.INIT_SHA)
            self.assertNotIn("--od", command)
            self.assertNotIn("--pmc", command)
            self.assertNotIn("--split", command)
        binaries = {"fp32": {"sha256": "3" * 64}, "bf16": {"sha256": "4" * 64}}
        go = remote.make_go(evidence, binaries,
                            {"cmake": {"path": "/usr/bin/cmake"},
                             "nvidia-smi": {"path": "/usr/bin/nvidia-smi"}})
        self.assertEqual(go["provider"], "modal")
        self.assertEqual(go["image_digest"], local.IMAGE_DIGEST)
        self.assertEqual(go["image_reference"], local.IMAGE_REFERENCE)
        self.assertEqual(go["usd_cap"], 1.0)
        self.assertEqual(go["ruling_sha256"], local.RULING_SHA)
        self.assertEqual(go["accounting_ruling_sha256"], local.ACCOUNTING_RULING_SHA)
        self.assertEqual(go["accounting_module_sha256"], evidence["accounting_module_sha256"])
        self.assertEqual(go["model_pins"]["fp32"]["train_bin_sha256"], "3" * 64)
        self.assertEqual(go["model_pins"]["bf16"]["compute_dtype_mode"], "explicit")
        self.assertEqual(local.null_paths(go), [])

    def test_real_cpu_package_and_remote_data(self):
        authority = local.validate_authority()
        built = local.build_package(self.root / "run", self.worktree(), authority, "1" * 64)
        self.assertEqual(len(built["evidence"]["package_files"]), 49)
        self.assertIn(local.ACCOUNTING_REL, built["evidence"]["package_files"])
        self.assertEqual(len(built["evidence"]["expected_training_argv"]), 4)
        probe = remote.IntegratedProbe(
            built["evidence"], phase="preflight", workdir=self.root / "work",
            tarball=built["tarball"], evidence_sha256=built["evidence_sha256"],
            sandbox_id="sb-test", image_id="im-test")
        self.assertEqual(probe.started, remote.PROCESS_STARTED)
        probe.extract_package()
        probe.verify_package()
        probe.verify_data()
        self.assertEqual(probe.record["package_files_verified"], 50)
        self.assertEqual(probe.record["data"]["files_verified"], 18)
        self.assertEqual(probe.record["data"]["side"], "control")

    def test_preflight_measures_preserved_driver_data_path(self):
        authority = local.validate_authority()
        built = local.build_package(self.root / "run-driver-data", self.worktree(),
                                    authority, "1" * 64)
        probe = remote.IntegratedProbe(
            built["evidence"], phase="preflight", workdir=self.root / "work-driver-data",
            tarball=built["tarball"], evidence_sha256=built["evidence_sha256"],
            sandbox_id="sb-test", image_id="im-test")
        probe.extract_package()
        probe.verify_package()
        binaries = {precision: {"sha256": str(index + 3) * 64}
                    for index, precision in enumerate(("fp32", "bf16"))}
        go = remote.make_go(
            built["evidence"], binaries,
            {"cmake": {"path": "/usr/bin/cmake"},
             "nvidia-smi": {"path": "/usr/bin/nvidia-smi"}})
        go["data_manifest_path"] = str(probe.workdir / "go" / "data-manifest.json")
        local.atomic_json(probe.go_path, go)
        probe.go_sha256 = local.sha256_file(probe.go_path)
        probe.record["go_sha256"] = probe.go_sha256
        probe.measure_driver_data_verification()
        calibration = probe.record["driver_data_verification"]
        self.assertEqual(calibration["method"], "bf16_matched_driver.Driver.verify_data")
        self.assertEqual(calibration["driver_sha256"], local.DRIVER_SHA)
        self.assertEqual(calibration["go_sha256"], probe.go_sha256)
        self.assertGreaterEqual(calibration["seconds"], 0.0)
        names = [row["name"] for row in probe.accounting.components]
        self.assertIn("data:driver-preflight:1", names)
        self.assertFalse((probe.workdir / "output").exists())
        self.assertFalse((probe.workdir / "records").exists())
        self.assertFalse((probe.workdir / "driver-result.json").exists())

    def bundle_fixture(self, label, *, artifact=b"abc", artifact_mode=0o600,
                       pin_mode=None, pin_sha=None, archive_normalize=False,
                       artifact_name="artifact.bin"):
        source = self.root / f"bundle-source-{label}"
        local.private_dir(source)
        artifact_path = source / artifact_name
        local.private_dir(artifact_path.parent)
        local.private_file(artifact_path, artifact)
        os.chmod(artifact_path, artifact_mode)
        pin_mode = pin_mode or ("0600" if archive_normalize else f"{artifact_mode:04o}")
        record = {
            "raw_files": [],
            "bundle_files": {artifact_name: {
                "bytes": len(artifact), "sha256": pin_sha or local.sha256_file(artifact_path),
                "mode": pin_mode, "remote_mode": f"{artifact_mode:04o}",
                "executable": artifact_name in local.EXECUTABLE_BUNDLE_PATHS,
            }},
            "bundle_contents": {
                "private_evidence_bundle": True, "aggregate_json_raw_content_included": False,
                "raw_tool_logs_included": False, "output_checkpoint_bytes_included": False,
                "dataset_rows_included": False, "training_stdout_included": False,
            },
        }
        result_path = source / "result.json"
        local.atomic_json(result_path, record)
        bundle_path = self.root / f"bundle-{label}.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as bundle:
            bundle.add(result_path, arcname="result.json", recursive=False,
                       filter=local.private_tar_filter if archive_normalize else None)
            bundle.add(artifact_path, arcname=artifact_name, recursive=False,
                       filter=local.private_tar_filter if archive_normalize else None)
        os.chmod(bundle_path, 0o600)
        return bundle_path, local.sha256_file(result_path), local.sha256_file(bundle_path)

    def raw_replay_fixture(self, label, *, direct=False, tamper=None):
        source = self.root / f"raw-replay-source-{label}"
        local.private_dir(source)
        reports = {}
        raw_files = []
        manifest = {}
        archived = []
        for precision in ("fp32", "bf16"):
            reports[precision] = {
                "pass": True, "precision": precision,
                "section_count": local.EXPECTED_SECTIONS[precision],
                "original_kernel_count": 42,
                "allowed_instantiation_count": 3 if precision == "bf16" else 0,
                "runtime_helper_dispositions_applied": (
                    ["__cuda_sm70_warpsync"] if precision == "bf16" else []),
            }
            for name in ("train.sass", "cuobjdump-symbols", "nm-defined",
                         "nm-demangled", "cxxfilt"):
                relative = f"{precision}/{name}.log"
                content = f"{precision}:{name}\n".encode()
                archive_name = relative if direct else f"raw/{relative}"
                path = source / archive_name
                local.private_dir(path.parent)
                local.private_file(path, content)
                raw_files.append({"path": relative, "bytes": len(content),
                                  "sha256": local.sha256_bytes(content), "mode": "0600"})
                manifest[archive_name] = {
                    "bytes": len(content), "sha256": local.sha256_bytes(content),
                    "mode": "0600", "remote_mode": "0600", "executable": False,
                }
                archived.append((archive_name, path))
        if tamper == "bytes":
            manifest[archived[0][0]]["bytes"] += 1
        elif tamper == "mode":
            manifest[archived[0][0]]["mode"] = "0700"
        record = {
            "raw_files": raw_files, "bundle_files": manifest, "sass": reports,
            "bundle_contents": {
                "private_evidence_bundle": True, "aggregate_json_raw_content_included": False,
                "raw_tool_logs_included": True, "output_checkpoint_bytes_included": False,
                "dataset_rows_included": False, "training_stdout_included": False,
            },
        }
        result_path = source / "result.json"
        local.atomic_json(result_path, record)
        bundle_path = self.root / f"raw-replay-{label}.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as bundle:
            bundle.add(result_path, arcname="result.json", recursive=False,
                       filter=local.private_tar_filter)
            for index, (archive_name, path) in enumerate(archived):
                if tamper == "symlink" and index == 0:
                    member = tarfile.TarInfo(archive_name)
                    member.type = tarfile.SYMTYPE
                    member.linkname = archived[1][0]
                    member.mode = 0o600
                    bundle.addfile(member)
                else:
                    bundle.add(path, arcname=archive_name, recursive=False,
                               filter=local.private_tar_filter)
            if tamper == "unsafe-member":
                content = b"unsafe"
                member = tarfile.TarInfo("../escape")
                member.size = len(content)
                member.mode = 0o600
                bundle.addfile(member, io.BytesIO(content))
        os.chmod(bundle_path, 0o600)
        return {"bundle": bundle_path, "result_sha": local.sha256_file(result_path),
                "bundle_sha": local.sha256_file(bundle_path), "reports": reports}

    def raw_replay_matcher(self, reports):
        matcher = mock.Mock()
        matcher.parse_sass.side_effect = lambda text: {"text": text}
        matcher.make_runtime_helper_disposition.return_value = {}
        matcher.match_census.side_effect = (
            lambda precision, *args, **kwargs: reports[precision])
        return matcher

    def run_raw_replay(self, fixture, label, mutate=None):
        record, root = local.verify_bundle_files(
            fixture["bundle"], self.root / f"raw-replay-verify-{label}", "result.json",
            fixture["result_sha"], fixture["bundle_sha"])
        if mutate is not None:
            mutate(record, root)
        matcher = self.raw_replay_matcher(fixture["reports"])
        reports = local.replay_sass(
            record, root, {"helper_scope": {}},
            {"plan": {"function_inventory": {}}}, matcher)
        return reports, record, root, matcher

    def test_replay_sass_raw_layout_positive_and_direct_only_negative(self):
        positive = self.raw_replay_fixture("positive")
        reports, record, root, matcher = self.run_raw_replay(positive, "positive")
        self.assertEqual(set(reports), {"fp32", "bf16"})
        self.assertEqual(matcher.match_census.call_count, 2)
        for row in record["raw_files"]:
            self.assertFalse((root / row["path"]).exists())
            self.assertTrue((root / "raw" / row["path"]).is_file())
        direct = self.raw_replay_fixture("direct", direct=True)
        with self.assertRaises(local.Fail) as caught:
            self.run_raw_replay(direct, "direct")
        self.assertEqual(caught.exception.code, "RAW_FILE_SHA")

    def test_replay_sass_missing_sha_and_unsafe_record_path_negative(self):
        for case in ("missing", "sha", "unsafe-record"):
            with self.subTest(case=case):
                fixture = self.raw_replay_fixture(case)

                def mutate(record, root):
                    target = root / "raw/fp32/train.sass.log"
                    if case == "missing":
                        target.unlink()
                    elif case == "sha":
                        target.write_bytes(b"tampered")
                    else:
                        for row in record["raw_files"]:
                            if row["path"] == "fp32/train.sass.log":
                                row["path"] = "../fp32/train.sass.log"

                with self.assertRaises(local.Fail) as caught:
                    self.run_raw_replay(fixture, case, mutate)
                expected = "RAW_FILE_RECORD" if case == "unsafe-record" else "RAW_FILE_SHA"
                self.assertEqual(caught.exception.code, expected)

    def test_raw_bundle_replay_rejects_symlink_unsafe_byte_and_mode(self):
        expected = {
            "symlink": "BUNDLE_UNSAFE_MEMBER",
            "unsafe-member": "BUNDLE_UNSAFE_MEMBER",
            "bytes": "BUNDLE_FILE_MISMATCH",
            "mode": "BUNDLE_MODE_MISMATCH",
        }
        for tamper, code in expected.items():
            with self.subTest(tamper=tamper):
                fixture = self.raw_replay_fixture(tamper, tamper=tamper)
                with self.assertRaises(local.Fail) as caught:
                    self.run_raw_replay(fixture, tamper)
                self.assertEqual(caught.exception.code, code)

    def test_verify_bundle_files_replay_and_tamper(self):
        bundle, result_sha, bundle_sha = self.bundle_fixture("good")
        record, root = local.verify_bundle_files(
            bundle, self.root / "verify-good", "result.json", result_sha, bundle_sha)
        self.assertEqual((root / "artifact.bin").read_bytes(), b"abc")
        self.assertEqual(record["bundle_files"]["artifact.bin"]["mode"], "0600")
        with self.assertRaises(local.Fail) as caught:
            local.verify_bundle_files(bundle, self.root / "verify-result-sha", "result.json",
                                      "0" * 64, bundle_sha)
        self.assertEqual(caught.exception.code, "RESULT_SHA_MISMATCH")
        with self.assertRaises(local.Fail) as caught:
            local.verify_bundle_files(bundle, self.root / "verify-bundle-sha", "result.json",
                                      result_sha, "0" * 64)
        self.assertEqual(caught.exception.code, "BUNDLE_SHA_MISMATCH")
        bad_mode, bad_mode_result, bad_mode_bundle = self.bundle_fixture(
            "bad-mode", pin_mode="0700")
        with self.assertRaises(local.Fail) as caught:
            local.verify_bundle_files(bad_mode, self.root / "verify-bad-mode", "result.json",
                                      bad_mode_result, bad_mode_bundle)
        self.assertEqual(caught.exception.code, "BUNDLE_MODE_MISMATCH")
        bad_bytes, bad_bytes_result, bad_bytes_bundle = self.bundle_fixture(
            "bad-bytes", artifact=b"xyz", pin_sha=local.sha256_bytes(b"abc"))
        with self.assertRaises(local.Fail) as caught:
            local.verify_bundle_files(bad_bytes, self.root / "verify-bad-bytes", "result.json",
                                      bad_bytes_result, bad_bytes_bundle)
        self.assertEqual(caught.exception.code, "BUNDLE_FILE_MISMATCH")
        executable, executable_result, executable_bundle = self.bundle_fixture(
            "executable", artifact_mode=0o700)
        with self.assertRaises(local.Fail) as caught:
            local.verify_bundle_files(
                executable, self.root / "verify-executable", "result.json",
                executable_result, executable_bundle)
        self.assertEqual(caught.exception.code, "BUNDLE_MEMBER_MODE")
        normalized, normalized_result, normalized_bundle = self.bundle_fixture(
            "normalized-executable", artifact_mode=0o700, archive_normalize=True)
        with self.assertRaises(local.Fail) as caught:
            local.verify_bundle_files(
                normalized, self.root / "verify-normalized-executable", "result.json",
                normalized_result, normalized_bundle)
        self.assertEqual(caught.exception.code, "BUNDLE_MODE_MISMATCH")
        allowed, allowed_result, allowed_bundle = self.bundle_fixture(
            "allowed-executable", artifact_mode=0o700, archive_normalize=True,
            artifact_name="fp32-build/train")
        _, allowed_root = local.verify_bundle_files(
            allowed, self.root / "verify-allowed-executable", "result.json",
            allowed_result, allowed_bundle)
        self.assertEqual(local.mode_string(allowed_root / "fp32-build" / "train"), "0600")
        with tarfile.open(allowed, "r:gz") as archive:
            self.assertTrue(all(member.mode == 0o600 for member in archive.getmembers()))

    def test_consumed_preflight_bundle_offline_replay(self):
        run = local.REPO / "logs/bf16-modal-6f6846a-20261223-105906"
        result_path = run / "execution-result.json"
        original_result_bytes = result_path.read_bytes()
        self.assertEqual(local.sha256_bytes(original_result_bytes),
                         "dd0cb46fa42071137a575536c4803ecfd6ebf1207b87580f5ff8df23bfc5f1c5")
        result = local.load_json(result_path)
        clarification = self.admission_clarification()
        launch = local.load_json(run / "launch.json")
        payload = launch["payload"]
        self.assertEqual(result["verdict"], "BLOCKED")
        self.assertIn({"code": "RAW_FILE_SHA", "message": "fp32/train.sass.log"},
                      result["issues"])
        self.assertEqual(payload["integration_head"],
                         "6f6846a2f3cde584b7a211a592a0fd89c32d99fa")
        self.assertEqual(payload["review_sha256"],
                         "0412656cf22e2a4be9a80179d3a70e679cdb6392408c50ef25a2f5a06de019cc")
        log = (run / "local-logs/20-preflight-exec.log").read_text()

        def marker(name):
            prefix = name + "="
            values = [line.strip()[len(prefix):].strip() for line in log.splitlines()
                      if line.strip().startswith(prefix)]
            self.assertEqual(len(values), 1)
            return values[0]

        result_sha = marker("INTEGRATED_REMOTE_RESULT_SHA256")
        bundle_sha = marker("INTEGRATED_REMOTE_BUNDLE_SHA256")
        accounting_payload_sha = marker("INTEGRATED_REMOTE_ACCOUNTING_SHA256")
        write_binding = marker("INTEGRATED_REMOTE_ACCOUNTING_WRITE_BINDING")
        write_seconds = float(marker("INTEGRATED_REMOTE_ACCOUNTING_WRITE_SECONDS"))
        self.assertEqual(result_sha,
                         "71ad51f5197068a3e85f427255f782f9a1c72a3354d18f330aeea8bbe1f09bac")
        self.assertEqual(bundle_sha,
                         "25380acfb25f431a8eca1bed9839416b91e4117f578e0f4cdb59c2aa8f72f22b")
        self.assertEqual(accounting_payload_sha,
                         "bf432edaaee79285bcbe173c5ecdf66ab96f435e091b5cade3fdf7fc243e4cb0")
        self.assertEqual(write_binding,
                         "65b83133abfdd87d36b0967dda7f517255e7a5088b6ebe99a73f95d42fc563b7")
        bundle = run / "downloads/preflight.tar.gz"
        accounting_path = run / "downloads/preflight-accounting.json"
        evidence_path = run / "package/go/evidence.json"
        self.assertEqual(local.sha256_file(bundle), bundle_sha)
        self.assertEqual(local.sha256_file(run / "verify-preflight/preflight-result.json"),
                         result_sha)
        evidence_sha = payload["evidence_sha256"]
        self.assertEqual(evidence_sha,
                         "13e51ba62c88ae47e5b371c109aa6323d0568a301f927981bd96cfc01ac33961")
        self.assertEqual(local.sha256_file(evidence_path), evidence_sha)
        evidence = local.load_json(evidence_path)
        observed = result["preflight_accounting_observed"]
        accounting_evidence = {
            "path": accounting_path, "payload_sha256": accounting_payload_sha,
            "file_sha256": local.sha256_file(accounting_path),
            "write_seconds": write_seconds, "write_binding": write_binding,
            "exec_seconds": observed["external_exec_seconds"],
        }
        self.assertEqual(accounting_evidence["file_sha256"],
                         "a7274b7d5b5a968af1c88d9eb807db86d640910d4ce3e90862695fc73e07f16c")
        preflight_call = next(row for row in result["provider_calls"]
                              if row["label"] == "20-preflight-exec")
        self.assertEqual(accounting_evidence["exec_seconds"], preflight_call["seconds"])
        original_worktree = {"head": payload["integration_head"]}
        for key in ("local_runner_sha256", "remote_runner_sha256", "local_test_sha256",
                    "accounting_module_sha256", "accounting_test_sha256"):
            original_worktree[key] = payload[key]
        authority = local.validate_authority()
        captured = {}
        original_replay = local.replay_sass
        original_derive = local.accounting_rule.derive_bound

        def replay_spy(*args, **kwargs):
            captured["reports"] = original_replay(*args, **kwargs)
            return captured["reports"]

        def derive_spy(*args, **kwargs):
            captured["bound"] = original_derive(*args, **kwargs)
            return captured["bound"]

        # Historical identity checks use the original formula; the amended
        # accounting module still derives the prospective 240 bound.
        with mock.patch.object(local, "ADMISSION_FORMULA", ORIGINAL_ADMISSION_FORMULA), \
                mock.patch.object(remote, "ADMISSION_FORMULA", ORIGINAL_ADMISSION_FORMULA), \
                mock.patch.object(local, "replay_sass", side_effect=replay_spy) as replay, \
                mock.patch.object(local.accounting_rule, "derive_bound",
                                  side_effect=derive_spy) as derive:
            verified = local.verify_preflight_bundle(
                bundle, self.root / "consumed-offline-replay", result_sha, bundle_sha,
                evidence, evidence_sha, evidence_path, authority, original_worktree,
                result["modal_identity"]["sandbox_id"], result["modal_identity"]["image_id"],
                accounting_evidence)
        self.assertEqual(replay.call_count, 1)
        self.assertEqual(derive.call_count, 1)
        reports = captured["reports"]
        self.assertEqual(set(reports), {"fp32", "bf16"})
        self.assertTrue(all(report["pass"] for report in reports.values()))
        bound = captured["bound"]
        self.assertEqual(verified["record"]["admission_formula"], ORIGINAL_ADMISSION_FORMULA)
        self.assertEqual(bound["formula"], "B_all + D_all + O_all + C <= 240 seconds")
        self.assertEqual(bound["B_all"], 46.549127811999995)
        self.assertEqual(bound["D_all"], 14.443967791999983)
        self.assertEqual(bound["O_all"], 98.17843648055798)
        legacy = self.packaged_accounting(run)
        historical_bound = self.packaged_legacy_bound(run, verified)
        self.assertEqual(historical_bound["formula"], ORIGINAL_ADMISSION_FORMULA)
        self.assertEqual(historical_bound["O_all"], 98.17843648055796)
        self.assertEqual(local.combined_sha(historical_bound),
                         "e1f9bf9b3ff566f1b536a9c2559649958d8f35d469e72ce8d57c36203eb726a7")
        self.assertEqual(verified["accounting_bound"], bound)
        self.assertEqual(verified["accounting_bound_sha256"], local.combined_sha(bound))
        self.assertEqual(verified["accounting_bound_sha256"],
                         "7f65ad5a44d3c905c8050deb22eab88101c9c326bcc65000449024189586fd85")
        c_seconds, residual = local.accounting_rule.c_reserve(bound["C_timer_residual_bound"])
        self.assertEqual(c_seconds, 31)
        self.assertEqual(residual, bound["C_timer_residual_bound"])
        legacy_c, _ = legacy.c_reserve(historical_bound["C_timer_residual_bound"])
        self.assertEqual(legacy_c, c_seconds)
        with self.assertRaises(legacy.AccountingError) as caught:
            legacy.admission_total(historical_bound, legacy_c)
        self.assertEqual(caught.exception.code, "ADMISSION_GATE_FAILED")
        total = local.accounting_rule.admission_total(bound, c_seconds)
        self.assertEqual(total, 190.17153208455795)
        self.assertGreater(total, 180.0)
        self.assertLessEqual(total, 240.0)
        earlier = clarification["bound_clarification"]["earlier_offline_bundle"]
        self.assertEqual(earlier["bound_sha256"], local.combined_sha(historical_bound))
        self.assertEqual(earlier["B_all"], historical_bound["B_all"])
        self.assertEqual(earlier["D_all"], historical_bound["D_all"])
        self.assertEqual(earlier["O_all"], historical_bound["O_all"])
        self.assertEqual(earlier["C_seconds"], c_seconds)
        self.assertEqual(earlier["total_seconds"], total)
        self.assertEqual(verified["preflight_sha256"], result_sha)
        raw_files = verified["record"]["raw_files"]
        self.assertEqual(len(raw_files), 28)
        for row in raw_files:
            direct = verified["root"] / row["path"]
            bundled = verified["root"] / "raw" / row["path"]
            self.assertFalse(direct.exists())
            self.assertTrue(bundled.is_file() and not bundled.is_symlink())
            self.assertEqual(row["mode"], "0600")
            self.assertEqual(local.mode_string(bundled), "0600")
            self.assertEqual(bundled.stat().st_size, row["bytes"])
            self.assertEqual(local.sha256_file(bundled), row["sha256"])
        self.assertEqual(local.sha256_file(bundle), bundle_sha)
        self.assertEqual(local.sha256_file(accounting_path),
                         accounting_evidence["file_sha256"])
        self.assertEqual(local.sha256_file(evidence_path), evidence_sha)
        self.assertEqual(result_path.read_bytes(), original_result_bytes)
        self.assertEqual(local.sha256_file(result_path),
                         "dd0cb46fa42071137a575536c4803ecfd6ebf1207b87580f5ff8df23bfc5f1c5")

    def test_consumed_admission_bundle_offline_240_replay(self):
        run = local.REPO / "logs/bf16-modal-5fa91bc-20261223-112833"
        result_path = run / "execution-result.json"
        original_result_bytes = result_path.read_bytes()
        self.assertEqual(local.sha256_bytes(original_result_bytes),
                         "a1fec7aa36e806960ffebb0bc29e51eab3f0a1fec4644661bae66c46dab7382e")
        result = local.load_json(result_path)
        clarification = self.admission_clarification()
        launch = local.load_json(run / "launch.json")
        payload = launch["payload"]
        self.assertEqual(result["verdict"], "BLOCKED")
        self.assertEqual(result["issues"][0], {
            "code": "ADMISSION_GATE_FAILED",
            "message": "B_all+D_all+O_all+C=189.613303 >180",
        })
        self.assertEqual(local.combined_sha(payload),
                         "a4321d238ef6864da50f13f93f77f98245d7e0234fa7e763d8c3fb0fc0edf0ac")
        self.assertEqual(payload["integration_head"],
                         "5fa91bc3af04de528e4625b60e61f5b6c9a5c6cd")
        self.assertEqual(payload["review_sha256"],
                         "bafab8a9c56830b17b93064da1e212504e1f58ab03e2e8a39983bdd6d4f2708e")
        log = (run / "local-logs/20-preflight-exec.log").read_text()

        def marker(name):
            prefix = name + "="
            values = [line.strip()[len(prefix):].strip() for line in log.splitlines()
                      if line.strip().startswith(prefix)]
            self.assertEqual(len(values), 1)
            return values[0]

        result_sha = marker("INTEGRATED_REMOTE_RESULT_SHA256")
        bundle_sha = marker("INTEGRATED_REMOTE_BUNDLE_SHA256")
        accounting_payload_sha = marker("INTEGRATED_REMOTE_ACCOUNTING_SHA256")
        write_binding = marker("INTEGRATED_REMOTE_ACCOUNTING_WRITE_BINDING")
        write_seconds = float(marker("INTEGRATED_REMOTE_ACCOUNTING_WRITE_SECONDS"))
        self.assertEqual(result_sha,
                         "811b5f0aa9fc18705653aaea7fad2dd2fcd820921f970485c631a8599f275614")
        self.assertEqual(bundle_sha,
                         "b9d42741b3e666a41648c5d4d2543ead5d8513f8bf7ceb0a2c2becf012c80a31")
        self.assertEqual(accounting_payload_sha,
                         "75aa10b090e54c52b227a87d7686b6f84923a5989e7f44198e98cc399c67f18d")
        self.assertEqual(write_binding,
                         "ed297df16fd0f588866a3897ac9c2e5fcbc261c86c280730dd042a9dea67a754")
        bundle = run / "downloads/preflight.tar.gz"
        accounting_path = run / "downloads/preflight-accounting.json"
        evidence_path = run / "package/go/evidence.json"
        self.assertEqual(local.sha256_file(bundle), bundle_sha)
        self.assertEqual(local.sha256_file(run / "verify-preflight/preflight-result.json"),
                         result_sha)
        evidence_sha = payload["evidence_sha256"]
        self.assertEqual(evidence_sha,
                         "3ff72a7a62161b41d67f4b4d0cd35d072c3d6f594970a4c9321db484cb426795")
        self.assertEqual(local.sha256_file(evidence_path), evidence_sha)
        evidence = local.load_json(evidence_path)
        observed = result["preflight_accounting_observed"]
        accounting_evidence = {
            "path": accounting_path, "payload_sha256": accounting_payload_sha,
            "file_sha256": local.sha256_file(accounting_path),
            "write_seconds": write_seconds, "write_binding": write_binding,
            "exec_seconds": observed["external_exec_seconds"],
        }
        self.assertEqual(accounting_evidence["file_sha256"],
                         "f0dec23802aa1dd7c6c6c65c7c1b9383a49781e8ee2468a429294b9e9c5e285b")
        preflight_call = next(row for row in result["provider_calls"]
                              if row["label"] == "20-preflight-exec")
        self.assertEqual(accounting_evidence["exec_seconds"], preflight_call["seconds"])
        original_worktree = {"head": payload["integration_head"]}
        for key in ("local_runner_sha256", "remote_runner_sha256", "local_test_sha256",
                    "accounting_module_sha256", "accounting_test_sha256"):
            original_worktree[key] = payload[key]
        authority = local.validate_authority()
        captured = {}
        original_replay = local.replay_sass
        original_derive = local.accounting_rule.derive_bound

        def replay_spy(*args, **kwargs):
            captured["reports"] = original_replay(*args, **kwargs)
            return captured["reports"]

        def derive_spy(*args, **kwargs):
            captured["bound"] = original_derive(*args, **kwargs)
            return captured["bound"]

        with mock.patch.object(local, "ADMISSION_FORMULA", ORIGINAL_ADMISSION_FORMULA), \
                mock.patch.object(remote, "ADMISSION_FORMULA", ORIGINAL_ADMISSION_FORMULA), \
                mock.patch.object(local, "replay_sass", side_effect=replay_spy) as replay, \
                mock.patch.object(local.accounting_rule, "derive_bound",
                                  side_effect=derive_spy) as derive:
            verified = local.verify_preflight_bundle(
                bundle, self.root / "consumed-admission-240-replay", result_sha, bundle_sha,
                evidence, evidence_sha, evidence_path, authority, original_worktree,
                result["modal_identity"]["sandbox_id"], result["modal_identity"]["image_id"],
                accounting_evidence)
        self.assertEqual(replay.call_count, 1)
        self.assertEqual(derive.call_count, 1)
        reports = captured["reports"]
        self.assertEqual(set(reports), {"fp32", "bf16"})
        self.assertTrue(all(report["pass"] for report in reports.values()))
        bound = captured["bound"]
        self.assertEqual(verified["record"]["admission_formula"], ORIGINAL_ADMISSION_FORMULA)
        self.assertEqual(bound["formula"], "B_all + D_all + O_all + C <= 240 seconds")
        self.assertEqual(bound["B_all"], 46.469343589999994)
        self.assertEqual(bound["D_all"], 14.002358274999946)
        self.assertEqual(bound["O_all"], 98.14160111376117)
        self.assertEqual(bound["C_timer_residual_bound"], 0.05)
        historical_bound = dict(bound)
        historical_bound["formula"] = ORIGINAL_ADMISSION_FORMULA
        self.assertEqual(local.combined_sha(historical_bound),
                         "cee6a6e22239348d8c56a1548b009f22ccd7df29b5edbedd2058efebff63a8af")
        self.assertEqual(verified["accounting_bound"], bound)
        self.assertEqual(verified["accounting_bound_sha256"], local.combined_sha(bound))
        self.assertEqual(verified["accounting_bound_sha256"],
                         "f2a3c95f9f017cf552aa363973a979662a5345ba48da84d6345d0704a67b8da5")
        c_seconds, residual = local.accounting_rule.c_reserve(bound["C_timer_residual_bound"])
        self.assertEqual((c_seconds, residual), (31, 0.05))
        total = local.accounting_rule.admission_total(bound, c_seconds)
        self.assertEqual(total, 189.6133029787611)
        self.assertGreater(total, 180.0)
        self.assertLessEqual(total, 240.0)
        live = clarification["bound_clarification"]["live_bundle"]
        self.assertEqual(live["bound_sha256"], local.combined_sha(historical_bound))
        self.assertEqual(live["B_all"], bound["B_all"])
        self.assertEqual(live["D_all"], bound["D_all"])
        self.assertEqual(live["O_all"], bound["O_all"])
        self.assertEqual(live["C_seconds"], c_seconds)
        self.assertEqual(live["total_seconds"], total)
        self.assertEqual(clarification["bound_clarification"]["maximum_observed_total_seconds"],
                         190.17153208455795)
        raw_files = verified["record"]["raw_files"]
        self.assertEqual(len(raw_files), 28)
        for row in raw_files:
            direct = verified["root"] / row["path"]
            bundled = verified["root"] / "raw" / row["path"]
            self.assertFalse(direct.exists())
            self.assertTrue(bundled.is_file() and not bundled.is_symlink())
            self.assertEqual(row["mode"], "0600")
            self.assertEqual(local.mode_string(bundled), "0600")
            self.assertEqual(bundled.stat().st_size, row["bytes"])
            self.assertEqual(local.sha256_file(bundled), row["sha256"])
        self.assertEqual(result_path.read_bytes(), original_result_bytes)
        self.assertEqual(local.sha256_file(result_path),
                         "a1fec7aa36e806960ffebb0bc29e51eab3f0a1fec4644661bae66c46dab7382e")
        self.assertEqual(local.sha256_file(bundle), bundle_sha)
        self.assertEqual(local.sha256_file(accounting_path),
                         accounting_evidence["file_sha256"])
        self.assertEqual(local.sha256_file(evidence_path), evidence_sha)

    def test_modal_c_reserve_is_residual_only(self):
        self.assertEqual(local.modal_c_reserve(0.0), (30, 0.0))
        self.assertEqual(local.modal_c_reserve(0.05), (31, 0.05))
        self.assertEqual(local.modal_c_reserve(0.1), (31, 0.1))
        for value in (-0.01, 0.2):
            with self.subTest(value=value), self.assertRaises(local.Fail) as caught:
                local.modal_c_reserve(value)
            self.assertEqual(caught.exception.code, "ADMISSION_C_ACCOUNTING")

    def test_local_cap_boundary_is_strict_and_finite(self):
        self.assertFalse(local.local_cap_exceeded(900.0))
        self.assertTrue(local.local_cap_exceeded(900.001))
        for value in (float("nan"), float("inf"), float("-inf"), -0.001,
                      10 ** 1000, True, "900"):
            with self.subTest(value=value):
                self.assertTrue(local.local_cap_exceeded(value))

    def test_hierarchical_accounting_excludes_nested_double_count(self):
        accounting = remote.Accounting("preflight", started=time.monotonic() - 0.01)
        with accounting.measure("parent", "O"):
            with accounting.measure("child", "B"):
                time.sleep(0.002)
        summary = accounting.close()
        self.assertTrue(summary["valid"])
        self.assertGreaterEqual(summary["phase_wall_seconds"], 0.01)
        self.assertEqual([row["class"] for row in summary["components"]], ["B", "O", "O"])
        self.assertAlmostEqual(accounting_rule.deterministic_sum(
            row["seconds"] for row in summary["components"]), summary["accounted_seconds"])

    def runtime_record(self):
        evidence = self.evidence()
        evidence["package_files"] = {"tools/bf16_modal_remote.py": "a" * 64}
        evidence_sha = "e" * 64
        package_map = dict(evidence["package_files"])
        package_map["go/evidence.json"] = evidence_sha
        tools = {}
        for name in ("nvcc", "cmake", "cuobjdump", "nm", "c++filt", "ld", "nvidia-smi", "python"):
            tools[name] = {"path": f"/usr/bin/{name}", "sha256": "1" * 64,
                           "version_sha256": "2" * 64, "version_first_line": name}
        hardware = {"name": "NVIDIA L4", "compute_cap": "8.9", "uuid": "GPU-test",
                    "driver_version": "580.0", "baseline_memory_mib": 1.0,
                    "active_compute_apps": 0, "nvidia_smi_path": "/usr/bin/nvidia-smi"}
        identity = {
            "schema": local.RUNTIME_FINGERPRINT_SCHEMA, "provider": "modal",
            "ruling_sha256": local.RULING_SHA,
            "accounting_ruling_sha256": local.ACCOUNTING_RULING_SHA,
            "accounting_module_sha256": evidence["accounting_module_sha256"],
            "admission_formula": local.ADMISSION_FORMULA,
            "C_measurement": local.ADMISSION_C_MEASUREMENT,
            "sandbox_id": "sb-test",
            "image": {"digest": local.IMAGE_DIGEST, "reference": local.IMAGE_REFERENCE,
                      "platform": local.IMAGE_PLATFORM,
                      "apt_packages": list(local.IMAGE_APT_PACKAGES), "modal_image_id": "im-test"},
            "identity_limitation": "test identity only", "hardware": hardware, "tools": tools,
            "os": {"os_release_sha256": "3" * 64, "uname_sha256": "4" * 64,
                   "ID": "ubuntu", "VERSION_ID": "22.04", "system": "Linux",
                   "release": "test", "version": "test", "machine": "x86_64"},
            "remote_absolute_paths": copy.deepcopy(local.REMOTE_PATHS),
            "uploaded_hashes": {
                "source_file_maps": evidence["source_file_maps"],
                "data_manifest_sha256": local.MANIFEST_SHA,
                "data_files_combined_sha256": local.combined_sha(evidence["data_manifest"]["files"]),
                "remote_runner_sha256": evidence["remote_runner_sha256"],
                "local_runner_sha256": evidence["local_runner_sha256"],
                "driver_sha256": local.DRIVER_SHA, "matcher_sha256": local.MATCHER_SHA,
                "accounting_module_sha256": evidence["accounting_module_sha256"],
                "package_files_combined_sha256": local.combined_sha(package_map),
            },
        }
        identity["fingerprint_sha256"] = local.combined_sha(
            {k: v for k, v in identity.items() if k != "fingerprint_sha256"})
        record = {"runtime_identity": identity, "provider": "modal", "sandbox_id": "sb-test",
                  "image_id": "im-test", "image_digest": local.IMAGE_DIGEST,
                  "image_reference": local.IMAGE_REFERENCE, "evidence_sha256": evidence_sha,
                  "package_files_sha256": local.combined_sha(package_map)}
        return record, evidence

    def test_runtime_fingerprint_replay_and_tamper(self):
        record, evidence = self.runtime_record()
        verified = local.verify_runtime_identity(record, evidence, "sb-test", "im-test")
        self.assertEqual(verified["hardware"]["uuid"], "GPU-test")
        for mutate in ("uuid", "image", "fingerprint", "accounting"):
            with self.subTest(mutate=mutate):
                bad = copy.deepcopy(record)
                if mutate == "uuid":
                    bad["runtime_identity"]["hardware"]["uuid"] = "GPU-other"
                elif mutate == "image":
                    bad["runtime_identity"]["image"]["modal_image_id"] = "im-other"
                elif mutate == "accounting":
                    bad["runtime_identity"]["accounting_module_sha256"] = "0" * 64
                else:
                    bad["runtime_identity"]["fingerprint_sha256"] = "0" * 64
                with self.assertRaises(local.Fail):
                    local.verify_runtime_identity(bad, evidence, "sb-test", "im-test")

    def stage_b_fixture(self):
        work = self.root / "stage-b-work"
        local.private_dir(work)
        local.private_dir(work / "go")
        bundle_path = self.root / "stage-b-preflight.tar.gz"
        local.private_file(bundle_path, b"x" * 1_000_000)
        bundle_sha = local.sha256_file(bundle_path)
        runtime_row, _ = self.runtime_record()
        identity = runtime_row["runtime_identity"]
        evidence = self.evidence()
        evidence["expected_checkpoint_bytes"] = 100
        evidence["remote_paths"]["preflight_bundle"] = str(bundle_path)
        sidecar_path = self.root / "stage-b-accounting.json"
        evidence["remote_paths"]["preflight_accounting"] = str(sidecar_path)
        identity["remote_absolute_paths"] = copy.deepcopy(evidence["remote_paths"])
        identity["fingerprint_sha256"] = local.combined_sha(
            {k: v for k, v in identity.items() if k != "fingerprint_sha256"})
        hardware = identity["hardware"]
        preflight, write, saved, go, _ = accounting_fixtures.fixtures()
        go["ruling_sha256"] = local.RULING_SHA
        go_path = work / "go" / "go.json"
        local.atomic_json(go_path, go)
        go_sha = local.sha256_file(go_path)
        binaries = {}
        for precision in ("fp32", "bf16"):
            pin = go["model_pins"][precision]
            binaries[precision] = {"path": pin["train_bin"], "bytes": 1,
                                   "sha256": pin["train_bin_sha256"], "remote_mode": "0700"}
        saved.update({
            "verdict": "PASS_PREFLIGHT", "training_processes_executed": 0,
            "pretraining_gates": {"sass_census": True},
            "evidence_sha256": "e" * 64, "caps": dict(remote.CAPS),
            "provider": "modal", "sandbox_id": "sb-test", "image_id": "im-test",
            "remote_runner_sha256": evidence["remote_runner_sha256"],
            "driver_sha256": local.DRIVER_SHA, "matcher_sha256": local.MATCHER_SHA,
            "accounting_module_sha256": evidence["accounting_module_sha256"],
            "admission_formula": local.ADMISSION_FORMULA,
            "raw_files": [], "binaries": binaries, "sass": {}, "hardware": hardware,
            "runtime_identity": identity, "go_sha256": go_sha,
        })
        saved["driver_data_verification"]["driver_sha256"] = evidence["driver_sha256"]
        saved["driver_data_verification"]["go_sha256"] = go_sha
        preflight_path = work / "preflight-result.json"
        local.atomic_json(preflight_path, saved)
        preflight_sha = local.sha256_file(preflight_path)
        preflight["result_sha256"] = preflight_sha
        preflight["bundle_sha256"] = bundle_sha
        local.atomic_json(sidecar_path, preflight)
        sidecar_sha = local.combined_sha(preflight)
        write_binding = local.combined_sha({"payload_sha256": sidecar_sha,
                                            "write_seconds": write})
        bound = accounting_rule.derive_bound(preflight, write, saved, go, evidence,
                                             bundle_path.stat().st_size,
                                             accounting_fixtures.exec_wall(preflight, write))
        bound_sha = local.combined_sha(bound)
        graph_sha = local.combined_sha(bound["expected_train_components"])
        c_seconds, residual = accounting_rule.c_reserve(bound["C_timer_residual_bound"])
        total = accounting_rule.admission_total(bound, c_seconds)
        gate = {
            "formula": local.ADMISSION_FORMULA, "gate": "PASS", "provider": "modal",
            "B_all": bound["B_all"], "D_all": bound["D_all"], "O_all": bound["O_all"],
            "C_seconds": c_seconds, "total_seconds": total,
            "accounting_bound_sha256": bound_sha,
            "expected_train_components_sha256": graph_sha,
            "C_timer_residual_bound": bound["C_timer_residual_bound"],
            "C_measurement": local.ADMISSION_C_MEASUREMENT, "C_formula": local.MODAL_C_FORMULA,
            "modal_local_known_seconds": 50.0, "modal_residual_seconds": residual,
            "preflight_exec_seconds": bound["preflight_exec_seconds"],
            "preflight_post_sidecar_seconds": bound["preflight_post_sidecar_seconds"],
            "post_sidecar_bound": bound["post_sidecar_bound"],
            "remote_measured_seconds": bound["preflight_exec_seconds"],
            "sandbox_id": "sb-test", "image_id": "im-test", "gpu_uuid": hardware["uuid"],
            "timing_claim": False, "cross_provider_timing_claim": False,
        }
        expected_argv = remote.training_commands(evidence)
        admission = {
            "schema": "bf16-modal-pretraining-verification-v1", "verdict": "PASS",
            "preflight_sha256": preflight_sha, "preflight_result_sha256": preflight_sha,
            "preflight_bundle_sha256": bundle_sha,
            "preflight_bundle_bytes": bundle_path.stat().st_size,
            "preflight_accounting_sha256": sidecar_sha,
            "preflight_accounting_file_sha256": local.sha256_file(sidecar_path),
            "preflight_accounting_write_seconds": write,
            "preflight_accounting_write_binding": write_binding,
            "preflight_exec_seconds": bound["preflight_exec_seconds"],
            "preflight_post_sidecar_seconds": bound["preflight_post_sidecar_seconds"],
            "post_sidecar_bound": bound["post_sidecar_bound"],
            "accounting_bound_sha256": bound_sha,
            "expected_train_components_sha256": graph_sha, "accounting_bound": bound,
            "go_sha256": go_sha, "binaries": binaries, "runtime_identity": identity,
            "integration_head": evidence["integration_head"],
            "review_sha256": evidence["review_sha256"], "ruling_sha256": local.RULING_SHA,
            "accounting_ruling_sha256": local.ACCOUNTING_RULING_SHA,
            "accounting_module_sha256": evidence["accounting_module_sha256"],
            "sandbox_id": "sb-test", "image_id": "im-test",
            "image_digest": local.IMAGE_DIGEST, "image_reference": local.IMAGE_REFERENCE,
            "gpu_uuid": hardware["uuid"], "expected_training_argv": expected_argv,
            "expected_training_argv_sha256": local.combined_sha(expected_argv),
            "stage_b_transport_verified": True, "stage_b_sandbox_id": "sb-test",
            "stage_b_image_id": "im-test", "stage_b_gpu_uuid": hardware["uuid"],
            "admission": gate,
        }
        probe = object.__new__(remote.IntegratedProbe)
        probe.evidence = evidence
        probe.phase = "train"
        probe.sandbox_id = "sb-test"
        probe.image_id = "im-test"
        probe.workdir = work
        probe.preflight_path = preflight_path
        probe.result_path = work / "result.json"
        probe.go_path = go_path
        probe.preflight_sha256 = preflight_sha
        probe.evidence_sha256 = "e" * 64
        probe.expected_go_sha256 = go_sha
        probe.expected_binary_shas = {p: row["sha256"] for p, row in binaries.items()}
        probe.local_admission = admission
        probe.admission_sha256 = "a" * 64
        probe.started = time.monotonic()
        derived_remaining = accounting_rule.combined_remote_remaining(
            bound, gate["modal_local_known_seconds"], remote.CAPS)
        probe.remote_deadline = probe.started + derived_remaining
        probe.deadline = probe.remote_deadline
        probe.remaining_seconds_at_start = derived_remaining
        probe.raw_dir = work / "raw"
        probe.raw_files = []
        probe.binaries = {}
        probe.sass = {}
        probe.hardware = None
        probe.runtime_identity = None
        probe.tools = {}
        probe.go_sha256 = go_sha
        probe.driver_result = None
        probe.actual_commands = []
        probe.record = {}
        return probe, admission

    def test_stage_b_identity_argv_bundle_and_accounting_gates(self):
        probe, good = self.stage_b_fixture()
        probe._load_preflight()
        self.assertEqual(probe.record["admission_sha256"], "a" * 64)
        self.assertEqual(probe.record["local_admission"], good)
        self.assertEqual(probe.accounting_bound["B_all"], good["accounting_bound"]["B_all"])
        cases = ("uuid", "argv", "bundle", "B_all", "D_all", "O_all", "C", "total",
                 "image", "bound_sha", "graph", "write", "exec", "post", "exec_top")
        for case in cases:
            with self.subTest(case=case):
                bad = copy.deepcopy(good)
                if case == "uuid":
                    bad["stage_b_gpu_uuid"] = "GPU-other"
                    code = "ADMISSION_BINDING"
                elif case == "argv":
                    bad["expected_training_argv"] = []
                    code = "ADMISSION_BINDING"
                elif case == "bundle":
                    bad["preflight_bundle_sha256"] = "0" * 64
                    code = "ADMISSION_BUNDLE_BINDING"
                elif case in {"B_all", "D_all", "O_all"}:
                    bad["admission"][case] += 1.0
                    code = "ADMISSION_MEASUREMENT_BINDING"
                elif case == "C":
                    bad["admission"]["C_seconds"] = 29
                    code = "ADMISSION_C_ACCOUNTING"
                elif case == "total":
                    bad["admission"]["total_seconds"] += 1.0
                    code = "ADMISSION_GATE_FAILED"
                elif case == "bound_sha":
                    bad["accounting_bound_sha256"] = "0" * 64
                    code = "ADMISSION_BOUND_SHA"
                elif case == "graph":
                    bad["admission"]["expected_train_components_sha256"] = "0" * 64
                    code = "ADMISSION_MEASUREMENT_BINDING"
                elif case == "write":
                    bad["preflight_accounting_write_seconds"] += 1.0
                    code = "ADMISSION_ACCOUNTING_WRITE"
                elif case == "exec":
                    bad["admission"]["preflight_exec_seconds"] += 1.0
                    code = "ADMISSION_MEASUREMENT_BINDING"
                elif case == "post":
                    bad["admission"]["preflight_post_sidecar_seconds"] += 1.0
                    code = "ADMISSION_MEASUREMENT_BINDING"
                elif case == "exec_top":
                    bad["preflight_exec_seconds"] += 1.0
                    code = "ADMISSION_BOUND_SHA"
                else:
                    bad["image_id"] = "im-other"
                    code = "ADMISSION_BINDING"
                probe.local_admission = bad
                with self.assertRaises(remote.ProbeFail) as caught:
                    probe._load_preflight()
                self.assertEqual(caught.exception.code, code)

    def test_stage_b_bound_mismatch_emits_aggregate_diagnostics(self):
        probe, good = self.stage_b_fixture()
        for case in ("bound_sha", "graph_sha", "exec_top"):
            with self.subTest(case=case):
                bad = copy.deepcopy(good)
                if case == "bound_sha":
                    bad["accounting_bound_sha256"] = "0" * 64
                elif case == "graph_sha":
                    bad["expected_train_components_sha256"] = "0" * 64
                else:
                    bad["preflight_exec_seconds"] += 1.0
                probe.local_admission = bad
                with self.assertRaises(remote.ProbeFail) as caught:
                    probe._load_preflight()
                self.assertEqual(caught.exception.code, "ADMISSION_BOUND_SHA")
                diagnostic = probe.record["admission_bound_mismatch"]
                self.assertEqual(accounting_rule.validate_bound_mismatch_diagnostics(diagnostic),
                                 diagnostic)
                self.assertEqual(set(diagnostic), {"local", "remote", "recorded"})
                self.assertEqual(diagnostic["local"]["B_all"], good["accounting_bound"]["B_all"])
                self.assertEqual(diagnostic["local"]["D_all"], good["accounting_bound"]["D_all"])
                self.assertEqual(diagnostic["local"]["O_all"], good["accounting_bound"]["O_all"])
                self.assertEqual(diagnostic["local"]["C_seconds"],
                                 good["admission"]["C_seconds"])
                self.assertEqual(diagnostic["remote"]["C_seconds"],
                                 good["admission"]["C_seconds"])
                self.assertEqual(diagnostic["local"]["bound_sha256"],
                                 local.combined_sha(good["accounting_bound"]))
                self.assertEqual(diagnostic["local"]["component_graph_sha256"],
                                 local.combined_sha(good["accounting_bound"]["expected_train_components"]))
                if case == "bound_sha":
                    self.assertEqual(diagnostic["recorded"]["bound_sha256"], "0" * 64)
                elif case == "graph_sha":
                    self.assertEqual(diagnostic["recorded"]["component_graph_sha256"], "0" * 64)
                else:
                    self.assertNotEqual(diagnostic["local"]["bound_sha256"],
                                        diagnostic["remote"]["bound_sha256"])
                json.dumps(diagnostic, allow_nan=False)

    def test_remote_bound_diagnostic_bundle_roundtrip_and_scope(self):
        bound = accounting_fixtures.derive()
        remote_bound = copy.deepcopy(bound)
        remote_bound["O_all"] = math.nextafter(remote_bound["O_all"], math.inf)
        diagnostic = accounting_rule.bound_mismatch_diagnostics(
            bound, 31, remote_bound, 31, local_fallback=bound,
            recorded={"accounting_bound_sha256": local.combined_sha(bound),
                      "expected_train_components_sha256": local.combined_sha(
                          bound["expected_train_components"])})

        def write_bundle(label, record):
            result_path = self.root / (label + "-result.json")
            local.atomic_json(result_path, record)
            bundle = self.root / (label + ".tar.gz")
            with tarfile.open(bundle, "w:gz") as archive:
                archive.add(result_path, arcname="result.json")
            return bundle, local.sha256_file(result_path)

        bundle, result_sha = write_bundle("diagnostic", {
            "verdict": "BLOCKED", "admission_bound_mismatch": diagnostic,
            "raw_rows": ["must-not-be-copied"]})
        loaded = local.remote_bound_mismatch_from_bundle(bundle, result_sha)
        self.assertEqual(loaded, diagnostic)
        self.assertNotIn("raw_rows", loaded)
        with self.assertRaises(local.Fail) as caught:
            local.remote_bound_mismatch_from_bundle(bundle, "0" * 64)
        self.assertEqual(caught.exception.code, "REMOTE_DIAGNOSTICS_RESULT_SHA")
        bad = copy.deepcopy(diagnostic)
        bad["local"]["components"] = [{"seconds": 1.0}]
        bad_bundle, bad_sha = write_bundle("bad-diagnostic", {
            "verdict": "BLOCKED", "admission_bound_mismatch": bad})
        with self.assertRaises(local.Fail) as caught:
            local.remote_bound_mismatch_from_bundle(bad_bundle, bad_sha)
        self.assertEqual(caught.exception.code, "ADMISSION_DIAGNOSTICS_SCOPE")
        plain_bundle, plain_sha = write_bundle("plain-diagnostic", {"verdict": "BLOCKED"})
        self.assertIsNone(local.remote_bound_mismatch_from_bundle(plain_bundle, plain_sha))

    def test_deterministic_aggregation_helpers(self):
        rows = [{"class": "O", "inclusive_seconds": 1e16},
                {"class": "O", "inclusive_seconds": 1.0},
                {"class": "O", "inclusive_seconds": 1.0},
                {"class": "B", "inclusive_seconds": 100.0}]
        expected = math.fsum([1e16, 1.0, 1.0])
        self.assertEqual(local.inclusive_class_seconds(rows, "O"), expected)
        self.assertEqual(local.inclusive_class_seconds(rows, "B"), 100.0)
        self.assertEqual(local.provider_call_seconds_total(
            [{"seconds": 1e16}, {"seconds": 1.0}, {"seconds": 1.0}]), expected)
        self.assertEqual(remote.build_command_seconds({
            "one": {"seconds": 1e16}, "two": {"seconds": 1.0},
            "three": {"seconds": 1.0}}), expected)
        owner = SimpleNamespace(total=0.0, values=[])
        for value in (1e16, 1.0, 1.0):
            local.append_deterministic_seconds(owner, "total", "values", value)
        self.assertEqual(owner.total, expected)
        self.assertEqual(owner.total, accounting_rule.deterministic_sum(owner.values))

    def test_stage_b_rejects_caller_budget_not_derived_from_preflight(self):
        probe, _ = self.stage_b_fixture()
        probe.remaining_seconds_at_start += 1.0
        with self.assertRaises(remote.ProbeFail) as caught:
            probe._load_preflight()
        self.assertEqual(caught.exception.code, "TRAIN_BUDGET")

    def remote_finish_fixture(self, label, mutate_summary=None):
        bound = self.verified_stub()["accounting_bound"]
        final, _, argv = accounting_fixtures.final_fixture(bound)
        summary = copy.deepcopy(final["accounting"])
        if mutate_summary is not None:
            mutate_summary(summary)

        class NoopMeasure:
            def __enter__(self):
                return None

            def __exit__(self, exc_type, exc, traceback):
                return False

        class FakeAccounting:
            def measure(self, *args, **kwargs):
                return NoopMeasure()

            def close(self):
                return copy.deepcopy(summary)

        work = self.root / f"finish-{label}-work"
        local.private_dir(work)
        local.private_dir(work / "go")
        local.private_dir(work / "raw")
        executable = work / "fp32-build" / "train"
        local.private_dir(executable.parent)
        local.private_file(executable, b"exe")
        os.chmod(executable, 0o700)
        go_path = work / "go" / "go.json"
        local.atomic_json(go_path, {"fixture": label})
        sidecar_path = self.root / f"finish-{label}-accounting.json"
        probe = object.__new__(remote.IntegratedProbe)
        probe.phase = "train"
        probe.started = time.monotonic()
        probe.workdir = work
        probe.raw_dir = work / "raw"
        probe.raw_files = []
        probe.result_path = work / "result.json"
        probe.preflight_path = work / "preflight-result.json"
        probe.go_path = go_path
        probe.binaries = {"fp32": {"path": str(executable), "bytes": 3,
                                   "sha256": local.sha256_file(executable),
                                   "remote_mode": "0700"}}
        probe.evidence = {"remote_paths": {"final_accounting": str(sidecar_path)}}
        probe.accounting_bound = bound
        probe.accounting = FakeAccounting()
        probe.accounting_summary = None
        probe.record = {
            "verdict": "PASS", "complete": True, "issues": [],
            "binaries": copy.deepcopy(probe.binaries),
            "preflight_outer_exec_seconds": bound["preflight_exec_seconds"],
            "local_admission": {"admission": {"modal_local_known_seconds": 0.0}},
        }
        return probe, self.root / f"finish-{label}.tar.gz", bound, argv, sidecar_path

    def final_acceptance_fixture(self, label, verdict=local.PENDING_TRAIN_VERDICT,
                                 complete=False, post_extra=0.0, record_mutator=None):
        runtime_row, evidence = self.runtime_record()
        evidence["expected_checkpoint_bytes"] = 1024
        identity = copy.deepcopy(runtime_row["runtime_identity"])
        hardware = copy.deepcopy(identity["hardware"])
        worktree = self.worktree()
        preflight_sidecar, write, record, go, _ = accounting_fixtures.fixtures()
        go["ruling_sha256"] = local.RULING_SHA
        record["driver_data_verification"]["driver_sha256"] = evidence["driver_sha256"]
        root = self.root / f"{label}-files"
        local.private_dir(root)
        local.private_dir(root / "go")
        local.private_dir(root / "output")
        local.private_dir(root / "records")
        go_path = root / "go" / "go.json"
        local.atomic_json(go_path, go)
        go_sha = local.sha256_file(go_path)
        binaries = {precision: {"path": f"/root/work/{precision}-build/train",
                                "bytes": 1, "sha256": record["binaries"][precision]["sha256"],
                                "remote_mode": "0700"}
                    for precision in ("fp32", "bf16")}
        record.update({"go_sha256": go_sha, "binaries": copy.deepcopy(binaries),
                       "verdict": "PASS_PREFLIGHT", "phase": "preflight",
                       "training_processes_executed": 0,
                       "hardware": copy.deepcopy(hardware),
                       "runtime_identity": copy.deepcopy(identity)})
        record["driver_data_verification"]["go_sha256"] = go_sha
        bound = accounting_rule.derive_bound(
            preflight_sidecar, write, record, go, evidence, 1_000_000.0,
            accounting_fixtures.exec_wall(preflight_sidecar, write))
        bound_sha = local.combined_sha(bound)
        preflight_path = root / "preflight-result.json"
        local.atomic_json(preflight_path, record)
        preflight_sha = local.sha256_file(preflight_path)
        c_seconds, _ = accounting_rule.c_reserve(bound["C_timer_residual_bound"])
        admission = {
            "schema": "bf16-modal-pretraining-verification-v1", "verdict": "PASS",
            "admission": {"C_seconds": c_seconds, "modal_local_known_seconds": 0.0,
                          "total_seconds": accounting_rule.admission_total(bound, c_seconds),
                          "preflight_exec_seconds": bound["preflight_exec_seconds"],
                          "preflight_post_sidecar_seconds": bound["preflight_post_sidecar_seconds"],
                          "post_sidecar_bound": bound["post_sidecar_bound"]},
            "preflight_exec_seconds": bound["preflight_exec_seconds"],
            "preflight_post_sidecar_seconds": bound["preflight_post_sidecar_seconds"],
            "post_sidecar_bound": bound["post_sidecar_bound"],
            "expected_training_argv": copy.deepcopy(evidence["expected_training_argv"]),
        }
        admission_sha = local.combined_sha(admission)
        preflight = {
            "preflight_sha256": preflight_sha, "go_sha256": go_sha,
            "binaries": copy.deepcopy(binaries), "record": copy.deepcopy(record),
            "runtime_identity": copy.deepcopy(identity), "accounting_bound": bound,
            "accounting_bound_sha256": bound_sha,
            "preflight_exec_seconds": bound["preflight_exec_seconds"],
            "preflight_post_sidecar_seconds": bound["preflight_post_sidecar_seconds"],
            "post_sidecar_bound": bound["post_sidecar_bound"],
            "admission_upload_record": copy.deepcopy(admission),
            "admission_upload_sha256": admission_sha,
        }
        expected_argv = copy.deepcopy(evidence["expected_training_argv"])
        final_sidecar, final_write, _ = accounting_fixtures.final_fixture(bound)
        for row in final_sidecar["accounting"]["components"]:
            if row["class"] == "T":
                index = int(row["name"].rsplit(":", 1)[1])
                row["argv"] = copy.deepcopy(expected_argv[index])
        final_exec = accounting_fixtures.exec_wall(
            final_sidecar, final_write, accounting_fixtures.POST + post_extra)
        remaining = accounting_rule.combined_remote_remaining(bound, 0.0, local.CAPS)
        repeats = []
        for index in range(4):
            precision = "fp32" if index % 2 == 0 else "bf16"
            output = root / "output" / f"repeat-{index}-{precision}.bin"
            with open(output, "wb") as handle:
                handle.write(b"\x01" if precision == "fp32" else b"\x02")
                handle.truncate(1024)
            os.chmod(output, 0o600)
            output_sha = local.sha256_file(output)
            metrics = {"val_nll": 0.5 if precision == "fp32" else 0.6,
                       "val_brier": 0.25 if precision == "fp32" else 0.26,
                       "val_kl": 0.125 if precision == "fp32" else 0.135,
                       "val_acc": 0.75 if precision == "fp32" else 0.70,
                       "val_ece": 0.05 if precision == "fp32" else 0.06}
            row = {
                "schema": "bf16-matched-repeat-v1", "repeat_index": index,
                "precision": precision, "aggregate_only": True, "raw_content_included": False,
                "num_steps": 200, "val_examples": local.VAL_EXAMPLES,
                "gpu_uuid": hardware["uuid"],
                "train_bin_sha256": binaries[precision]["sha256"],
                "data_manifest_sha256": local.MANIFEST_SHA,
                "init_checkpoint_sha256": local.INIT_SHA,
                "init_identity_sha256": local.CHECKPOINT_IDENTITY,
                "metrics": metrics, "metric_sha256": local.combined_sha(metrics),
                "output_checkpoint": {"bytes": 1024, "mode": "0600", "sha256": output_sha},
            }
            repeats.append(row)
            local.atomic_json(root / "records" / f"repeat-{index}.json", row)
        driver_result = {"verdict": "PASS", "records_completed": 4,
                         "automatic_retry_performed": False}
        local.atomic_json(root / "driver-result.json", driver_result)
        final_record = copy.deepcopy(runtime_row)
        final_record.update({
            "schema": "bf16-integrated-modal-result-v1", "verdict": verdict,
            "complete": complete, "phase": "train", "records_completed": 4,
            "training_processes_executed": 4, "integration_head": worktree["head"],
            "ruling_sha256": local.RULING_SHA,
            "accounting_ruling_sha256": local.ACCOUNTING_RULING_SHA,
            "accounting_module_sha256": worktree["accounting_module_sha256"],
            "admission_formula": local.ADMISSION_FORMULA,
            "remote_runner_sha256": worktree["remote_runner_sha256"],
            "driver_sha256": local.DRIVER_SHA, "caps": dict(local.CAPS),
            "preflight_sha256": preflight_sha, "go_sha256": go_sha,
            "binaries": copy.deepcopy(binaries), "accounting_bound_sha256": bound_sha,
            "admission_sha256": admission_sha, "local_admission": copy.deepcopy(admission),
            "runtime_identity": copy.deepcopy(identity),
            "preflight_runtime_identity": copy.deepcopy(identity),
            "hardware": copy.deepcopy(hardware), "preflight_hardware": copy.deepcopy(hardware),
            "train_hardware": copy.deepcopy(hardware),
            "train_remote_deadline": 123.0, "train_enforced_deadline": 123.0,
            "local_pretraining_verification": {
                "remaining_seconds_at_start": remaining, "admission_sha256": admission_sha},
            "preflight_outer_exec_seconds": bound["preflight_exec_seconds"],
            "training_argv": copy.deepcopy(expected_argv),
            "training_argv_sha256": local.combined_sha(expected_argv),
            "expected_training_argv_sha256": local.combined_sha(expected_argv),
            "driver": copy.deepcopy(driver_result), "repeats": repeats,
            "claim_boundaries": {"quality": False, "timing": False, "readiness": False,
                                 "cross_provider": False, "cross_hardware": False,
                                 "promotion": False, "integrated_runner_approval": False},
            "od_training": False, "pmc_used": False, "automatic_retry": False,
            "provider_fallback": False, "raw_files": [], "aggregate_only": True,
            "raw_content_included": False,
        })
        if record_mutator is not None:
            record_mutator(final_record)
        manifest = {}
        for path in sorted(root.rglob("*")):
            if path.is_file():
                relative = path.relative_to(root).as_posix()
                manifest[relative] = {"bytes": path.stat().st_size,
                                      "sha256": local.sha256_file(path), "mode": "0600",
                                      "remote_mode": "0600", "executable": False}
        final_record["bundle_files"] = manifest
        final_record["bundle_contents"] = {
            "private_evidence_bundle": True, "aggregate_json_raw_content_included": False,
            "raw_tool_logs_included": False, "output_checkpoint_bytes_included": True,
            "dataset_rows_included": False, "training_stdout_included": False,
        }
        result_path = root / "result.json"
        local.atomic_json(result_path, final_record)
        result_sha = local.sha256_file(result_path)
        bundle_path = self.root / f"{label}-final.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as bundle:
            bundle.add(result_path, arcname="result.json", recursive=False,
                       filter=local.private_tar_filter)
            for relative in sorted(manifest):
                bundle.add(root / relative, arcname=relative, recursive=False,
                           filter=local.private_tar_filter)
        os.chmod(bundle_path, 0o600)
        bundle_sha = local.sha256_file(bundle_path)
        final_sidecar["result_sha256"] = result_sha
        final_sidecar["bundle_sha256"] = bundle_sha
        sidecar_path = self.root / f"{label}-final-accounting.json"
        local.atomic_json(sidecar_path, final_sidecar)
        payload_sha = local.combined_sha(final_sidecar)
        accounting_evidence = {
            "path": sidecar_path, "payload_sha256": payload_sha,
            "file_sha256": local.sha256_file(sidecar_path), "write_seconds": final_write,
            "write_binding": local.combined_sha({"payload_sha256": payload_sha,
                                                  "write_seconds": final_write}),
            "exec_seconds": final_exec,
        }
        return {"bundle": bundle_path, "result_sha": result_sha, "bundle_sha": bundle_sha,
                "evidence": evidence, "worktree": worktree, "preflight": preflight,
                "accounting_evidence": accounting_evidence, "record": final_record}

    def test_final_bundle_accepts_pending_and_rejects_plain_pass(self):
        with mock.patch.object(local, "CHECKPOINT_BYTES", 1024):
            good = self.final_acceptance_fixture("accept")
            verified = local.verify_final_bundle(
                good["bundle"], self.root / "verify-accept", good["result_sha"],
                good["bundle_sha"], good["evidence"], {}, good["worktree"],
                good["preflight"], "sb-test", "im-test", good["accounting_evidence"])
            self.assertTrue(verified["accounting_actual"]["complete"])
            self.assertEqual(verified["record"]["verdict"], local.PENDING_TRAIN_VERDICT)
            self.assertEqual(verified["train_outer_exec_seconds"],
                             good["accounting_evidence"]["exec_seconds"])
            self.assertAlmostEqual(
                verified["remote_actual_total_seconds"],
                verified["preflight_outer_exec_seconds"] +
                verified["train_outer_exec_seconds"])
            plain = self.final_acceptance_fixture("plain", verdict="PASS", complete=True)
            with self.assertRaises(local.Fail) as caught:
                local.verify_final_bundle(
                    plain["bundle"], self.root / "verify-plain", plain["result_sha"],
                    plain["bundle_sha"], plain["evidence"], {}, plain["worktree"],
                    plain["preflight"], "sb-test", "im-test", plain["accounting_evidence"])
            self.assertEqual(caught.exception.code, "FINAL_RECORD_SCOPE")

    def test_final_bundle_binds_external_durations_and_rejects_mismatches(self):
        def verify(label, fixture):
            return local.verify_final_bundle(
                fixture["bundle"], self.root / label, fixture["result_sha"],
                fixture["bundle_sha"], fixture["evidence"], {}, fixture["worktree"],
                fixture["preflight"], "sb-test", "im-test", fixture["accounting_evidence"])

        with mock.patch.object(local, "CHECKPOINT_BYTES", 1024):
            delayed = self.final_acceptance_fixture("delayed-duration", post_extra=0.25)
            verified = verify("verify-delayed-duration", delayed)
            self.assertAlmostEqual(verified["accounting_actual"]["post_sidecar_seconds"],
                                   accounting_fixtures.POST + 0.25)
            self.assertEqual(verified["train_outer_exec_seconds"],
                             delayed["accounting_evidence"]["exec_seconds"])
            self.assertAlmostEqual(
                verified["remote_actual_total_seconds"],
                verified["preflight_outer_exec_seconds"] +
                verified["train_outer_exec_seconds"])

            over = self.final_acceptance_fixture("over-duration", post_extra=2.0)
            with self.assertRaises(local.Fail) as caught:
                verify("verify-over-duration", over)
            self.assertEqual(caught.exception.code, "ACCOUNTING_POST_SIDECAR_OVER_BOUND")

            def mismatched(record):
                record["preflight_outer_exec_seconds"] += 0.25

            bad = self.final_acceptance_fixture("bad-duration", record_mutator=mismatched)
            with self.assertRaises(local.Fail) as caught:
                verify("verify-bad-duration", bad)
            self.assertEqual(caught.exception.code, "FINAL_TIME_BINDING")

            def legacy(record):
                record["train_remote_seconds"] = 123.0

            old = self.final_acceptance_fixture("legacy-duration", record_mutator=legacy)
            with self.assertRaises(local.Fail) as caught:
                verify("verify-legacy-duration", old)
            self.assertEqual(caught.exception.code, "FINAL_TIME_BINDING")

    def test_launcher_train_requires_local_reconciliation_marker(self):
        with mock.patch.object(local, "CHECKPOINT_BYTES", 1024):
            good = self.final_acceptance_fixture("launcher-good")
            sidecar = local.load_json(good["accounting_evidence"]["path"])
            actual = accounting_rule.reconcile_actual(
                good["preflight"]["accounting_bound"], sidecar,
                good["accounting_evidence"]["write_seconds"],
                good["evidence"]["expected_training_argv"],
                good["accounting_evidence"]["exec_seconds"])
            reconciliation_sha = local.combined_sha(actual)
            remaining = accounting_rule.combined_remote_remaining(
                good["preflight"]["accounting_bound"], 0.0, local.CAPS)

            def run_case(label, marker_verdict, reconciliation_marker):
                launcher = self.launcher_stub()
                launcher.run_dir = self.root / f"launcher-{label}"
                local.private_dir(launcher.run_dir)
                launcher.log_dir = launcher.run_dir / "logs"
                local.private_dir(launcher.log_dir)
                launcher.evidence = good["evidence"]
                launcher.worktree = good["worktree"]
                launcher.preflight_verified = good["preflight"]
                launcher.authority = {}
                launcher.admission = copy.deepcopy(
                    good["preflight"]["admission_upload_record"]["admission"])
                launcher.observe_accounting = lambda *args: \
                    local.Launcher.observe_accounting(launcher, *args)
                launcher.download_accounting = mock.Mock(
                    return_value=good["accounting_evidence"])
                launcher.train_preexec = mock.Mock(return_value=(
                    copy.deepcopy(good["evidence"]["expected_training_argv"]), remaining))
                launcher.train_preexec_sha = "t" * 64
                stdout = (
                    f"INTEGRATED_REMOTE_VERDICT={marker_verdict}\n"
                    f"INTEGRATED_REMOTE_RESULT_SHA256={good['result_sha']}\n"
                    f"INTEGRATED_REMOTE_BUNDLE_SHA256={good['bundle_sha']}\n"
                    f"INTEGRATED_REMOTE_RECONCILIATION={reconciliation_marker}\n").encode()
                launcher.execute_phase = mock.Mock(return_value={
                    "returncode": 0, "timed_out": False, "seconds": 1.0,
                    "stdout": stdout, "stderr": b""})

                def download(label, remote_path, local_path):
                    return local.private_file(local_path, good["bundle"].read_bytes())

                launcher.transport = SimpleNamespace(download=download)
                with mock.patch.object(local, "budget_snapshot", return_value=
                        budget_fixture("train-after", 1700000100, 32.81, 167.1949)):
                    launcher.train()
                return launcher

            launcher = run_case("pass", local.PENDING_TRAIN_VERDICT, "LOCAL_REQUIRED")
            self.assertEqual(launcher.record["verdict"], "PASS")
            self.assertTrue(launcher.record["complete"])
            self.assertTrue(launcher.record["final"]["accounting_actual"]["complete"])
            self.assertEqual(launcher.record["final"]["local_reconciliation_sha256"],
                             reconciliation_sha)
            with self.assertRaises(local.Fail) as caught:
                run_case("bad-marker", local.PENDING_TRAIN_VERDICT, "REMOTE_REQUIRED")
            self.assertEqual(caught.exception.code, "REMOTE_RECONCILIATION_BINDING")
            with self.assertRaises(local.Fail) as caught:
                run_case("plain-marker", "PASS", "LOCAL_REQUIRED")
            self.assertEqual(caught.exception.code, "REMOTE_TRAIN_FAILED")

    def test_launcher_train_attaches_remote_bound_diagnostics_before_marker_stop(self):
        good = self.final_acceptance_fixture("launcher-diagnostic")
        bound = good["preflight"]["accounting_bound"]
        remote_bound = copy.deepcopy(bound)
        remote_bound["O_all"] = math.nextafter(remote_bound["O_all"], math.inf)
        c_seconds = good["preflight"]["admission_upload_record"]["admission"]["C_seconds"]
        diagnostic = accounting_rule.bound_mismatch_diagnostics(
            bound, c_seconds, remote_bound, c_seconds, local_fallback=bound,
            recorded={"accounting_bound_sha256": local.combined_sha(bound),
                      "expected_train_components_sha256": local.combined_sha(
                          bound["expected_train_components"])})
        with tarfile.open(good["bundle"], "r:gz") as archive:
            remote_record = json.loads(archive.extractfile("result.json").read())
        remote_record["admission_bound_mismatch"] = diagnostic
        remote_record["raw_rows"] = ["must-not-be-copied"]
        result_path = self.root / "diagnostic-remote-result.json"
        local.atomic_json(result_path, remote_record)
        result_sha = local.sha256_file(result_path)
        bundle_path = self.root / "diagnostic-remote.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as archive:
            archive.add(result_path, arcname="result.json")
        bundle_sha = local.sha256_file(bundle_path)

        launcher = self.launcher_stub()
        launcher.run_dir = self.root / "launcher-diagnostic-run"
        local.private_dir(launcher.run_dir)
        launcher.evidence = good["evidence"]
        launcher.worktree = good["worktree"]
        launcher.preflight_verified = good["preflight"]
        launcher.authority = {}
        launcher.admission = copy.deepcopy(
            good["preflight"]["admission_upload_record"]["admission"])
        launcher.train_preexec = mock.Mock(return_value=(["--phase", "train"], 1.0))
        launcher.train_preexec_sha = "t" * 64
        launcher.execute_phase = mock.Mock(return_value={
            "returncode": 3, "timed_out": False, "seconds": 0.1,
            "stdout": (f"INTEGRATED_REMOTE_VERDICT=BLOCKED\n"
                       f"INTEGRATED_REMOTE_RESULT_SHA256={result_sha}\n"
                       f"INTEGRATED_REMOTE_BUNDLE_SHA256={bundle_sha}\n").encode(),
            "stderr": b""})
        launcher.download_accounting = mock.Mock(
            side_effect=local.Fail("BLOCKED", "REMOTE_MARKER",
                                   "INTEGRATED_REMOTE_ACCOUNTING_SHA256"))

        def download(label, remote_path, local_path):
            local.private_dir(local_path.parent)
            return local.private_file(local_path, bundle_path.read_bytes())

        launcher.transport = SimpleNamespace(download=download)
        with self.assertRaises(local.Fail) as caught:
            launcher.train()
        self.assertEqual(caught.exception.code, "REMOTE_MARKER")
        attached = launcher.record["remote_admission_bound_mismatch"]
        self.assertEqual(attached, diagnostic)
        self.assertEqual(accounting_rule.validate_bound_mismatch_diagnostics(attached), attached)
        self.assertNotIn("raw_rows", attached)
        self.assertNotIn("raw_rows", launcher.record)
        launcher.download_accounting.assert_called_once()

    def test_remote_finish_defers_reconciliation_to_local(self):
        probe, bundle, bound, argv, sidecar_path = self.remote_finish_fixture("pass")
        with mock.patch.object(remote, "training_commands", return_value=argv), \
                mock.patch.object(sys, "stdout", new_callable=io.StringIO) as output:
            record = probe.finish(bundle)
        text = output.getvalue()
        self.assertEqual(record["verdict"], remote.PENDING_TRAIN_VERDICT)
        self.assertFalse(record["complete"])
        self.assertIn("INTEGRATED_REMOTE_VERDICT=PASS_PENDING_RECONCILIATION", text)
        markers = {"stdout": text.encode(), "stderr": b""}
        self.assertEqual(local.one_marker(markers, "INTEGRATED_REMOTE_RECONCILIATION"),
                         "LOCAL_REQUIRED")
        self.assertNotIn("INTEGRATED_REMOTE_RECONCILIATION_SHA256", text)
        self.assertNotIn("INTEGRATED_REMOTE_POST_SIDECAR", text)
        write = float(local.one_marker(markers, "INTEGRATED_REMOTE_ACCOUNTING_WRITE_SECONDS"))
        sidecar = local.load_json(sidecar_path)
        exec_seconds = accounting_fixtures.exec_wall(sidecar, write)
        post = local.post_sidecar_actual(
            {"exec_seconds": exec_seconds}, "train", sidecar, write)
        self.assertAlmostEqual(post, accounting_fixtures.POST)
        actual = accounting_rule.reconcile_actual(
            bound, sidecar, write, argv, exec_seconds)
        self.assertTrue(actual["complete"])
        self.assertAlmostEqual(actual["post_sidecar_seconds"], post)
        self.assertAlmostEqual(actual["final_exec_seconds"], exec_seconds)
        self.assertAlmostEqual(actual["train_remote_inclusive_seconds"], exec_seconds)
        result_record = local.load_json(probe.result_path)
        self.assertEqual(result_record["verdict"], remote.PENDING_TRAIN_VERDICT)
        pin = result_record["bundle_files"]["fp32-build/train"]
        self.assertEqual(pin["mode"], "0600")
        self.assertEqual(pin["remote_mode"], "0700")
        self.assertTrue(pin["executable"])
        with tarfile.open(bundle, "r:gz") as archive:
            self.assertEqual(archive.getmember("fp32-build/train").mode, 0o600)
        self.assertEqual(local.mode_string(probe.workdir / "fp32-build" / "train"), "0700")
        replayed, _ = local.verify_bundle_files(
            bundle, self.root / "verify-remote-finish", "result.json",
            local.one_marker(markers, "INTEGRATED_REMOTE_RESULT_SHA256"),
            local.one_marker(markers, "INTEGRATED_REMOTE_BUNDLE_SHA256"))
        self.assertEqual(replayed["verdict"], remote.PENDING_TRAIN_VERDICT)

    def test_external_exec_wall_observes_delayed_remote_finalization(self):
        probe, bundle, bound, argv, sidecar_path = self.remote_finish_fixture("delayed-post")
        with mock.patch.object(remote, "training_commands", return_value=argv), \
                mock.patch.object(sys, "stdout", new_callable=io.StringIO) as output:
            record = probe.finish(bundle)
        self.assertEqual(record["verdict"], remote.PENDING_TRAIN_VERDICT)
        markers = {"stdout": output.getvalue().encode(), "stderr": b""}
        write = float(local.one_marker(markers, "INTEGRATED_REMOTE_ACCOUNTING_WRITE_SECONDS"))
        sidecar = local.load_json(sidecar_path)
        delayed_exec = accounting_fixtures.exec_wall(sidecar, write) + 0.25
        delayed = accounting_rule.reconcile_actual(
            bound, sidecar, write, argv, delayed_exec)
        self.assertAlmostEqual(delayed["post_sidecar_seconds"],
                               accounting_fixtures.POST + 0.25)
        over_exec = accounting_fixtures.exec_wall(
            sidecar, write, bound["post_sidecar_bound"] + 0.01)
        with self.assertRaises(accounting_rule.AccountingError) as caught:
            accounting_rule.reconcile_actual(bound, sidecar, write, argv, over_exec)
        self.assertEqual(caught.exception.code, "ACCOUNTING_POST_SIDECAR_OVER_BOUND")
        short_exec = sidecar["accounting"]["phase_wall_seconds"] + write - 0.01
        with self.assertRaises(local.Fail) as caught:
            local.post_sidecar_actual(
                {"exec_seconds": short_exec}, "train", sidecar, write)
        self.assertEqual(caught.exception.code, "EXTERNAL_EXEC_BINDING")

    def test_remote_finish_rejects_nonprivate_remote_mode(self):
        probe, bundle, _, argv, _ = self.remote_finish_fixture("bad-remote-mode")
        bad = probe.raw_dir / "bad.bin"
        local.private_file(bad, b"bad")
        os.chmod(bad, 0o755)
        probe.raw_files.append({"path": "bad.bin", "bytes": 3,
                                "sha256": local.sha256_file(bad), "mode": "0755"})
        with mock.patch.object(remote, "training_commands", return_value=argv), \
                mock.patch.object(sys, "stdout", new_callable=io.StringIO) as output:
            record = probe.finish(bundle)
        self.assertEqual(record["verdict"], "BLOCKED")
        self.assertIn("BUNDLE_REMOTE_MODE", [row["code"] for row in record["issues"]])
        self.assertIn("INTEGRATED_REMOTE_VERDICT=BLOCKED", output.getvalue())

    def test_local_reconciliation_rejects_remote_over_bound_actual(self):
        def over_bound(summary):
            for row in summary["components"]:
                if row["name"] == "driver:execute:build:fp32":
                    delta = 99.0 - row["seconds"]
                    row["seconds"] = row["inclusive_seconds"] = 99.0
                    summary["accounted_seconds"] += delta
                    summary["phase_wall_seconds"] += delta
                    return
            raise AssertionError("build component missing")

        probe, bundle, bound, argv, sidecar_path = self.remote_finish_fixture(
            "over-bound", over_bound)
        with mock.patch.object(remote, "training_commands", return_value=argv), \
                mock.patch.object(sys, "stdout", new_callable=io.StringIO) as output:
            record = probe.finish(bundle)
        text = output.getvalue()
        self.assertEqual(record["verdict"], remote.PENDING_TRAIN_VERDICT)
        self.assertIn("INTEGRATED_REMOTE_VERDICT=PASS_PENDING_RECONCILIATION", text)
        self.assertNotIn("INTEGRATED_REMOTE_VERDICT=PASS\n", text)
        markers = {"stdout": text.encode(), "stderr": b""}
        self.assertEqual(local.one_marker(markers, "INTEGRATED_REMOTE_RECONCILIATION"),
                         "LOCAL_REQUIRED")
        write = float(local.one_marker(markers, "INTEGRATED_REMOTE_ACCOUNTING_WRITE_SECONDS"))
        sidecar = local.load_json(sidecar_path)
        exec_seconds = accounting_fixtures.exec_wall(sidecar, write)
        with self.assertRaises(accounting_rule.AccountingError) as caught:
            accounting_rule.reconcile_actual(
                bound, sidecar, write, argv, exec_seconds)
        self.assertEqual(caught.exception.code, "ACCOUNTING_B_OVER_BOUND")

    def test_train_constructor_requires_admission_before_budget(self):
        with self.assertRaises(remote.ProbeFail) as caught:
            remote.IntegratedProbe({"caps": dict(remote.CAPS)}, phase="train",
                                   workdir=self.root / "deadline", tarball="",
                                   evidence_sha256="0" * 64, remaining_seconds=100,
                                   sandbox_id="sb-test", image_id="im-test")
        self.assertEqual(caught.exception.code, "ADMISSION_MISSING")
        with self.assertRaises(remote.ProbeFail) as caught:
            remote.IntegratedProbe({"caps": dict(remote.CAPS)}, phase="train",
                                   workdir=self.root / "deadline", tarball="",
                                   evidence_sha256="0" * 64, remaining_seconds=0,
                                   local_admission={}, admission_sha256="0" * 64,
                                   sandbox_id="sb-test", image_id="im-test")
        self.assertEqual(caught.exception.code, "TRAIN_BUDGET")

    def launcher_stub(self):
        run_dir = self.root / "launcher-run"
        local.private_dir(run_dir)
        launcher = object.__new__(local.Launcher)
        launcher.started = time.monotonic() - 100.0
        launcher.run_dir = run_dir
        launcher.log_dir = run_dir / "logs"
        local.private_dir(launcher.log_dir)
        launcher.record = {"issues": [], "provider_calls": []}
        launcher.payload = {"evidence_sha256": "e" * 64, "package_sha256": "p" * 64,
                            "review_sha256": "r" * 64,
                            "review_path": str(self.root / "review.json")}
        launcher.worktree = self.worktree()
        launcher.run_tag = "tag-test"
        launcher.app_name = "app-test"
        launcher.sandbox_id = "sb-test"
        launcher.image_id = "im-test"
        launcher.evidence = self.evidence()
        launcher.evidence_path = run_dir / "evidence.json"
        launcher.authority = {}
        launcher.transfer_seconds = 5.0
        launcher.transfer_second_values = [5.0]
        launcher.remote_exec_seconds = 0.0
        launcher.remote_exec_second_values = []
        launcher.preflight_started_local = time.monotonic() - 10.0
        launcher.budget_before = budget_fixture("launcher-before", 1700000000, 32.94, 167.0649)
        launcher.budget_after = None
        launcher.admission = {"modal_local_known_seconds": 0.0}
        launcher.spend_check = mock.Mock()
        launcher.observe_accounting = mock.Mock()
        launcher.remaining = lambda: 900.0
        return launcher

    def verified_stub(self):
        preflight, write, record, go, evidence = accounting_fixtures.fixtures()
        go["ruling_sha256"] = local.RULING_SHA
        evidence = self.evidence()
        evidence["expected_checkpoint_bytes"] = 100
        record["driver_data_verification"]["driver_sha256"] = evidence["driver_sha256"]
        bound = accounting_rule.derive_bound(preflight, write, record, go, evidence,
                                             1_000_000.0,
                                             accounting_fixtures.exec_wall(preflight, write))
        return {
            "preflight_sha256": "p" * 64, "go_sha256": "g" * 64,
            "binaries": {"fp32": {"sha256": "3" * 64, "remote_mode": "0700"},
                         "bf16": {"sha256": "4" * 64, "remote_mode": "0700"}},
            "runtime_identity": {"hardware": {"uuid": "GPU-test"}, "fingerprint_sha256": "f" * 64},
            "accounting_bound": bound, "accounting_bound_sha256": local.combined_sha(bound),
            "accounting_sidecar_sha256": "a" * 64, "accounting_sidecar_file_sha256": "b" * 64,
            "accounting_write_seconds": write,
            "accounting_write_binding": "c" * 64, "preflight_bundle_bytes": 1_000_000,
            "preflight_exec_seconds": bound["preflight_exec_seconds"],
            "preflight_post_sidecar_seconds": bound["preflight_post_sidecar_seconds"],
            "post_sidecar_bound": bound["post_sidecar_bound"],
            "record": {},
        }

    def test_preflight_builds_bound_and_train_preexec_upload_order(self):
        launcher = self.launcher_stub()
        launcher.preflight_argv = lambda: ["--phase", "preflight"]
        launcher.write_phase_preexec = mock.Mock(return_value=(launcher.run_dir / "preflight-preexec.json", "x" * 64))
        launcher.execute_phase = mock.Mock(return_value={
            "returncode": 0, "timed_out": False, "seconds": 40.0,
            "stdout": b"INTEGRATED_REMOTE_RECONCILIATION=LOCAL_REQUIRED\n", "stderr": b""})
        launcher.markers_or_preserve_on_error = mock.Mock(
            return_value=("PASS_PREFLIGHT", "p" * 64, "b" * 64))
        verified = self.verified_stub()
        launcher.download_accounting = mock.Mock(return_value={
            "path": self.root / "accounting.json",
            "exec_seconds": verified["preflight_exec_seconds"]})

        class FakeTransport:
            def download(self, label, remote_path, local_path):
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_bytes(b"bundle")
                launcher.record["provider_calls"].append({"seconds": 2.0})
                return local_path

        launcher.transport = FakeTransport()
        with mock.patch.object(local, "verify_bundle_files",
                               return_value=({"verdict": "PASS_PREFLIGHT"}, {})), \
                mock.patch.object(local, "verify_preflight_bundle", return_value=verified):
            launcher.preflight()
        self.assertEqual(launcher.admission["gate"], "PASS")
        self.assertEqual(launcher.admission["B_all"], verified["accounting_bound"]["B_all"])
        self.assertEqual(launcher.admission["D_all"], verified["accounting_bound"]["D_all"])
        self.assertEqual(launcher.admission["O_all"], verified["accounting_bound"]["O_all"])
        self.assertEqual(launcher.admission["preflight_exec_seconds"],
                         verified["preflight_exec_seconds"])
        self.assertEqual(launcher.pretraining_record["preflight_exec_seconds"],
                         verified["preflight_exec_seconds"])
        self.assertEqual(launcher.admission["C_seconds"], 31)
        self.assertEqual(launcher.admission["modal_residual_seconds"], 0.05)
        self.assertLessEqual(launcher.admission["total_seconds"], 240.0)
        self.assertEqual(launcher.pretraining_record["accounting_bound_sha256"],
                         verified["accounting_bound_sha256"])
        self.assertTrue((launcher.run_dir / "pretraining-verification.json").is_file())
        events = []
        launcher.transport = SimpleNamespace(
            poll=lambda label: events.append("poll") or None,
            upload=lambda *args: events.append("upload"))
        launcher.write_phase_preexec = lambda phase, argv, extra=None: \
            local.Launcher.write_phase_preexec(launcher, phase, argv, extra)
        argv, remaining = launcher.train_preexec()
        self.assertEqual(events, ["poll", "upload"])
        self.assertGreaterEqual(remaining, 365.0)
        admission_sha = local.sha256_file(launcher.run_dir / "stage-b-admission.json")
        self.assertIn(admission_sha, argv)
        self.assertNotIn("--remote-deadline", argv)
        uploaded = local.load_json(launcher.run_dir / "stage-b-admission.json")
        self.assertTrue(uploaded["stage_b_transport_verified"])
        self.assertEqual(uploaded["stage_b_gpu_uuid"], "GPU-test")
        budget_labels = [call.args[0] for call in launcher.spend_check.call_args_list]
        self.assertEqual(budget_labels[-2:], ["03-budget-before-train",
                                              "04-budget-after-admission-upload"])

    def test_train_preexec_budget_stop_precedes_poll_and_upload(self):
        launcher = self.launcher_stub()
        verified = self.verified_stub()
        verified["accounting_bound"]["preflight_exec_seconds"] = 200.0
        launcher.preflight_verified = verified
        launcher.admission = {"C_seconds": 30, "gpu_uuid": "GPU-test",
                              "modal_local_known_seconds": 0.0}
        launcher.pretraining_record = {"schema": "bf16-modal-pretraining-verification-v1"}
        launcher.transport = SimpleNamespace(poll=mock.Mock(), upload=mock.Mock())
        with self.assertRaises(local.Fail) as caught:
            launcher.train_preexec()
        self.assertEqual(caught.exception.code, "TRAIN_BUDGET_INSUFFICIENT")
        launcher.transport.poll.assert_not_called()
        launcher.transport.upload.assert_not_called()

    def test_download_accounting_markers_and_tamper(self):
        launcher = self.launcher_stub()
        sidecar, write, _, _, _ = accounting_fixtures.fixtures()
        sidecar_path = self.root / "sidecar.json"
        local.atomic_json(sidecar_path, sidecar)
        payload_sha = local.combined_sha(sidecar)
        binding = local.combined_sha({"payload_sha256": payload_sha, "write_seconds": write})
        exec_seconds = accounting_fixtures.exec_wall(sidecar, write)
        result = {"stdout": (
            f"INTEGRATED_REMOTE_ACCOUNTING_SHA256={payload_sha}\n"
            f"INTEGRATED_REMOTE_ACCOUNTING_WRITE_SECONDS={write}\n"
            f"INTEGRATED_REMOTE_ACCOUNTING_WRITE_BINDING={binding}\n").encode(),
                  "stderr": b"", "seconds": exec_seconds}
        downloaded = self.root / "downloaded.json"

        class Transport:
            def download(self, label, remote_path, local_path):
                local_path.write_bytes(sidecar_path.read_bytes())
                os.chmod(local_path, 0o600)
                return local_path

        launcher.transport = Transport()
        row = launcher.download_accounting(result, "preflight", "/root/a", downloaded, "label")
        self.assertEqual(row["payload_sha256"], payload_sha)
        verified, verified_write = local.load_verified_sidecar(
            row, "preflight", sidecar["result_sha256"], sidecar["bundle_sha256"])
        self.assertEqual(verified_write, write)
        self.assertEqual(verified["schema"], accounting_rule.SIDECAR_SCHEMA)
        self.assertEqual(row["exec_seconds"], exec_seconds)
        self.assertAlmostEqual(
            local.post_sidecar_actual(row, "preflight", verified, verified_write),
            accounting_fixtures.POST)
        short_exec = verified["accounting"]["phase_wall_seconds"] + verified_write - 0.01
        with self.assertRaises(local.Fail) as caught:
            local.post_sidecar_actual(
                dict(row, exec_seconds=short_exec), "preflight", verified, verified_write)
        self.assertEqual(caught.exception.code, "EXTERNAL_EXEC_BINDING")
        sdk_wait_row = dict(row, exec_seconds=accounting_fixtures.exec_wall(
            verified, verified_write, 6.0))
        self.assertAlmostEqual(
            local.post_sidecar_actual(sdk_wait_row, "preflight", verified, verified_write),
            6.0)  # >5s SDK-wait-dominated tail is accepted, not clamped.
        with self.assertRaises(local.Fail) as caught:
            local.post_sidecar_actual(
                dict(row, exec_seconds=None), "preflight", verified, verified_write)
        self.assertEqual(caught.exception.code, "EXTERNAL_EXEC_UNMEASURED")
        with self.assertRaises(local.Fail) as caught:
            launcher.download_accounting(dict(result, seconds=-0.01), "preflight",
                                         "/root/a", self.root / "negative.json", "negative")
        self.assertEqual(caught.exception.code, "EXTERNAL_EXEC_UNMEASURED")
        bad = dict(row, write_binding="0" * 64)
        with self.assertRaises(local.Fail) as caught:
            local.load_verified_sidecar(bad, "preflight", sidecar["result_sha256"],
                                        sidecar["bundle_sha256"])
        self.assertEqual(caught.exception.code, "ACCOUNTING_WRITE_BINDING")

    def test_early_failure_authenticates_launch_before_writing(self):
        logs = self.root / "logs"
        local.private_dir(logs)

        def make_launch(label, dirname=None):
            run_dir = logs / (dirname or f"bf16-modal-{label}")
            local.private_dir(run_dir)
            payload = {"run_dir": str(run_dir)}
            launch = {"schema": "bf16-modal-launch-v1", "payload": payload,
                      "execute_argv": [sys.executable, str(Path(sys.argv[0]).resolve()),
                                       *sys.argv[1:]]}
            path = run_dir / "launch.json"
            local.atomic_json(path, launch)
            args = SimpleNamespace(launch=str(path),
                                   launch_sha256=local.combined_sha(payload))
            return args, run_dir

        def invoke(args):
            with mock.patch.object(local, "LOG_ROOT", logs), \
                    mock.patch.object(sys, "stdout", new_callable=io.StringIO), \
                    mock.patch.object(sys, "stderr", new_callable=io.StringIO):
                return local.early_failure(args, local.Fail("BLOCKED", "TEST_STOP", "stop"))

        args, run_dir = make_launch("valid")
        self.assertEqual(invoke(args), 3)
        result_path = run_dir / "execution-result.json"
        self.assertTrue(result_path.is_file())
        self.assertEqual(local.mode_string(result_path), "0600")
        self.assertEqual(local.load_json(result_path)["issues"][0]["code"], "TEST_STOP")

        args, run_dir = make_launch("bad-hash")
        args.launch_sha256 = "0" * 64
        self.assertEqual(invoke(args), 3)
        self.assertFalse((run_dir / "execution-result.json").exists())

        args, run_dir = make_launch("bad-dir", dirname="not-a-bf16-run")
        self.assertEqual(invoke(args), 3)
        self.assertFalse((run_dir / "execution-result.json").exists())

    def test_early_failure_rejects_script_only_and_mismatched_argv(self):
        logs = self.root / "logs-argv-negative"
        local.private_dir(logs)
        full = [sys.executable, str(Path(sys.argv[0]).resolve()), *sys.argv[1:]]

        def invoke(label, recorded_argv):
            run_dir = logs / f"bf16-modal-{label}"
            local.private_dir(run_dir)
            payload = {"run_dir": str(run_dir)}
            launch = {"schema": "bf16-modal-launch-v1", "payload": payload,
                      "execute_argv": recorded_argv}
            path = run_dir / "launch.json"
            local.atomic_json(path, launch)
            args = SimpleNamespace(launch=str(path),
                                   launch_sha256=local.combined_sha(payload))
            with mock.patch.object(local, "LOG_ROOT", logs), \
                    mock.patch.object(sys, "stdout", new_callable=io.StringIO) as stdout, \
                    mock.patch.object(sys, "stderr", new_callable=io.StringIO) as stderr:
                rc = local.early_failure(
                    args, local.Fail("BLOCKED", "EXECUTE_ARGV_MISMATCH", "negative"))
            self.assertEqual(rc, 3)
            self.assertFalse((run_dir / "execution-result.json").exists())
            self.assertIn("EXECUTE_ARGV_MISMATCH", stdout.getvalue())
            self.assertIn("EARLY_EVIDENCE_WRITE_ERROR=Fail", stderr.getvalue())

        invoke("script-only", sys.argv)
        invoke("mismatched", [*full[:-1], "not-the-recorded-arg"])

    def test_main_full_shell_argv_reaches_later_stop_and_writes_early_result(self):
        logs = self.root / "logs-main-argv"
        local.private_dir(logs)
        run_dir = logs / "bf16-modal-main-regression"
        review_path = self.root / "main-review.json"
        local.private_file(review_path, b"{}\n")
        review_sha = local.sha256_file(review_path)
        worktree = self.worktree()
        script = str(local.ROOT / local.LOCAL_REL)
        prepare_args = SimpleNamespace(run_dir=str(run_dir),
                                       review_json=str(review_path),
                                       review_sha256=review_sha)
        with mock.patch.object(local, "LOG_ROOT", logs), \
                mock.patch.object(local, "validate_modal_python", return_value=object()), \
                mock.patch.object(local, "validate_worktree", return_value=worktree), \
                mock.patch.object(local, "validate_review", return_value={"verdict": "PASS"}), \
                mock.patch.object(sys, "argv", [script, "--prepare"]), \
                mock.patch.object(sys, "stdout", new_callable=io.StringIO), \
                mock.patch.object(sys, "stderr", new_callable=io.StringIO):
            self.assertEqual(local.prepare_command(prepare_args), 0)

        launch = local.load_json(run_dir / "launch.json")
        payload = launch["payload"]
        payload_sha = local.combined_sha(payload)
        execute_args = launch["execute_argv"][2:]
        self.assertEqual(launch["execute_argv"],
                         [sys.executable, script, *execute_args])
        self.assertEqual(execute_args[-1], payload_sha)
        stop = local.Fail("BLOCKED", "INTENTIONAL_LATER_STOP", "intentional test stop")
        with mock.patch.object(local, "LOG_ROOT", logs), \
                mock.patch.object(local, "validate_modal_python", return_value=object()), \
                mock.patch.object(local, "validate_worktree", return_value=worktree), \
                mock.patch.object(local, "validate_review", return_value={"verdict": "PASS"}), \
                mock.patch.object(local.Launcher, "run", side_effect=stop), \
                mock.patch.object(sys, "argv", launch["execute_argv"][1:]), \
                mock.patch.object(sys, "stdout", new_callable=io.StringIO) as stdout, \
                mock.patch.object(sys, "stderr", new_callable=io.StringIO) as stderr:
            rc = local.main(execute_args)
        output = stdout.getvalue() + stderr.getvalue()
        self.assertEqual(rc, 3)
        self.assertIn("INTENTIONAL_LATER_STOP", output)
        self.assertNotIn("EARLY_EVIDENCE_WRITE_ERROR", output)
        result_path = run_dir / "execution-result.json"
        self.assertTrue(result_path.is_file())
        self.assertEqual(local.mode_string(result_path), "0600")
        result = local.load_json(result_path)
        self.assertEqual(result["issues"][0]["code"], "INTENTIONAL_LATER_STOP")
        self.assertEqual(result["launch_path"], str(run_dir / "launch.json"))

    def test_budget_snapshot_uses_fresh_json(self):
        log_dir = self.root / "budget-logs"
        local.private_dir(log_dir)
        payload = {"errors": [], "ts": "2023-11-14T22:13:20Z", "epoch": 1700000000,
                   "modal": {
            "credits_remaining_usd": 2.0, "credit_cap_usd": 200.0,
            "mtd_metered_usd": 10.0, "today_total_usd": 1.0,
            "today_project_usd": 0.25, "active_containers": 0,
        }}
        result = {"stdout": json.dumps(payload).encode(), "stderr": b"",
                  "returncode": 0, "timed_out": False}
        with mock.patch.object(local, "run_process", return_value=result) as run:
            snapshot = local.budget_snapshot(log_dir, "fresh", enforce=True)
        self.assertEqual(snapshot["m5_today_usd"], 0.25)
        self.assertEqual(snapshot["live_containers"], 0)
        self.assertEqual(snapshot["observed_at"], "2023-11-14T22:13:20Z")
        self.assertEqual(snapshot["observed_epoch"], 1700000000.0)
        self.assertEqual(snapshot["snapshot_sha256"], local.sha256_bytes(result["stdout"]))
        argv = run.call_args.args[0]
        self.assertEqual(argv[-2:], ["--refresh", "--json"])
        bad = dict(result, stdout=json.dumps({"errors": ["failed"], "modal": {}}).encode())
        with mock.patch.object(local, "run_process", return_value=bad):
            with self.assertRaises(local.Fail) as caught:
                local.budget_snapshot(log_dir, "bad", enforce=False)
        self.assertEqual(caught.exception.code, "BUDGET_JSON")

    def test_spend_cap_stop_precedes_poll_and_upload(self):
        launcher = self.launcher_stub()
        launcher.spend_check = lambda label: local.Launcher.spend_check(launcher, label)
        cases = [
            ("over-cap", budget_fixture("cap-before-over", 1700000000, 10.0, 10.0, 1.0),
             budget_fixture("cap-after-over", 1700000001, 9.4, 10.6, 1.0), True),
            ("exact-cap", budget_fixture("cap-before-exact", 1700000000, 10.0, 10.0, 1.0),
             budget_fixture("cap-after-exact", 1700000001, 9.5, 10.5, 1.0), False),
            ("insufficient-credits", budget_fixture("cap-before-credits", 1700000000, 0.4, 10.0, 1.0),
             budget_fixture("cap-after-credits", 1700000001, 0.4, 10.0, 1.0), True),
            ("negative-delta", budget_fixture("cap-before-negative", 1700000000, 10.0, 10.0, 1.0),
             budget_fixture("cap-after-negative", 1700000001, 10.1, 9.9, 1.0), True),
            ("positive-reserve", budget_fixture("cap-before-positive", 1700000000, 10.0, 10.0, 1.0),
             budget_fixture("cap-after-positive", 1700000001, 9.75, 10.25, 1.0), False),
        ]
        for index, (label, before, after, blocked) in enumerate(cases):
            with self.subTest(label=label):
                after = budget_fixture(
                    f"{label}-{index}", 1700000001 + index * 2,
                    after["credits_remaining_usd"], after["modal_mtd_usd"],
                    after["m5_today_usd"])
                launcher.budget_before = before
                with mock.patch.object(local, "budget_snapshot", return_value=after):
                    if blocked:
                        with self.assertRaises(local.Fail) as caught:
                            launcher.spend_check(label)
                        self.assertEqual(caught.exception.code, "USD_CAP_EXCEEDED")
                    else:
                        launcher.spend_check(label)
        exact = next(row for row in launcher.record["budget_checkpoints"]
                     if row["label"] == "exact-cap")
        self.assertEqual(exact["spend_delta_usd"], 0.5)
        self.assertIn("NOT_TODAY_PROJECT", exact["reconciliation"]["method"])
        launcher.spend_check = mock.Mock(
            side_effect=local.Fail("BLOCKED", "USD_CAP_EXCEEDED", "stop"))
        launcher.transport = SimpleNamespace(poll=mock.Mock(), upload=mock.Mock())
        with self.assertRaises(local.Fail) as caught:
            launcher.train_preexec()
        self.assertEqual(caught.exception.code, "USD_CAP_EXCEEDED")
        launcher.transport.poll.assert_not_called()
        launcher.transport.upload.assert_not_called()

    def test_spend_reconciliation_credit_mtd_and_stale_snapshots(self):
        before = budget_fixture("ledger-before", 1700000000, 32.94, 167.0649)
        after = budget_fixture("ledger-after", 1700000038, 32.81, 167.1949)
        reconciliation = local.spend_reconciliation(before, after)
        self.assertAlmostEqual(reconciliation["credit_spend_usd"], 0.13)
        self.assertAlmostEqual(reconciliation["mtd_metered_delta_usd"], 0.13)
        self.assertAlmostEqual(reconciliation["spend_delta_usd"], 0.13)
        self.assertEqual(reconciliation["today_project_delta_usd"], 0.0)
        self.assertTrue(reconciliation["snapshot_disagreement"])
        self.assertEqual(reconciliation["before_snapshot"], before)
        self.assertEqual(reconciliation["after_snapshot"], after)
        self.assertIn("NOT_TODAY_PROJECT", reconciliation["method"])

        disagreement = budget_fixture("ledger-disagreement", 1700000039, 32.84, 167.1949)
        mixed = local.spend_reconciliation(before, disagreement)
        self.assertAlmostEqual(mixed["credit_spend_usd"], 0.10)
        self.assertAlmostEqual(mixed["mtd_metered_delta_usd"], 0.13)
        self.assertAlmostEqual(mixed["spend_delta_usd"], 0.13)
        self.assertTrue(mixed["snapshot_disagreement"])

        launcher = self.launcher_stub()
        launcher.budget_before = before
        launcher.budget_after = after
        launcher.record = {}
        launcher.reconcile_final_spend()
        self.assertAlmostEqual(launcher.record["spend_delta_usd"], 0.13)
        self.assertEqual(launcher.record["spend_reconciliation"]["today_project_delta_usd"], 0.0)

        stale_equal = budget_fixture("ledger-stale-equal", 1700000000, 32.81, 167.1949)
        stale_older = budget_fixture("ledger-stale-older", 1699999999, 32.81, 167.1949)
        for label, stale in (("equal", stale_equal), ("older", stale_older), ("replay", before)):
            with self.subTest(stale=label):
                with self.assertRaises(local.Fail) as caught:
                    local.spend_reconciliation(before, stale)
                self.assertEqual(caught.exception.code, "SPEND_SNAPSHOT_STALE")
        missing_hash = copy.deepcopy(after)
        del missing_hash["snapshot_sha256"]
        with self.assertRaises(local.Fail) as caught:
            local.spend_reconciliation(before, missing_hash)
        self.assertEqual(caught.exception.code, "SPEND_SNAPSHOT_IDENTITY")
        missing_epoch = copy.deepcopy(after)
        del missing_epoch["observed_epoch"]
        with self.assertRaises(local.Fail) as caught:
            local.spend_reconciliation(before, missing_epoch)
        self.assertEqual(caught.exception.code, "SPEND_SNAPSHOT_FIELD")

        checkpoints = self.launcher_stub()
        first = budget_fixture("checkpoint-first", 1700000100, 32.84, 167.1649)
        with mock.patch.object(local, "budget_snapshot", return_value=first):
            local.Launcher.spend_check(checkpoints, "first")
        older = budget_fixture("checkpoint-older", 1700000050, 32.82, 167.1749)
        for label, stale in (("replay", first), ("older", older)):
            with self.subTest(checkpoint_stale=label):
                with mock.patch.object(local, "budget_snapshot", return_value=stale):
                    with self.assertRaises(local.Fail) as caught:
                        local.Launcher.spend_check(checkpoints, label)
                self.assertEqual(caught.exception.code, "SPEND_SNAPSHOT_STALE")
        newer = budget_fixture("checkpoint-newer", 1700000138, 32.81, 167.1949)
        with mock.patch.object(local, "budget_snapshot", return_value=newer):
            local.Launcher.spend_check(checkpoints, "newer")
        self.assertEqual([row["label"] for row in checkpoints.record["budget_checkpoints"]],
                         ["first", "newer"])

    def test_run_reconciles_post_cleanup_spend_and_refresh_failure_blocks(self):
        modes = (("success", "fresh"), ("refresh-failure", "failure"),
                 ("train-replay", "replay"), ("train-older", "older"))
        for label, mode in modes:
            with self.subTest(label=label):
                launcher = self.launcher_stub()
                launcher.result_path = self.root / f"{label}-execution-result.json"
                launcher.prechecks = mock.Mock()
                launcher.create_and_upload = mock.Mock()
                launcher.preflight = mock.Mock()
                events = []
                launcher.modal_preflight = lambda label, allow_nonzero=False, deadline=None: \
                    events.append("final-modal") or cleanup_fixture(0, 0)
                launcher.cleanup = lambda: events.append("cleanup")
                pre_cleanup = budget_fixture(
                    f"{label}-pre-cleanup", 1700000100, 32.84, 167.1649)

                def train():
                    events.append("train")
                    launcher.budget_after = pre_cleanup
                    launcher.record["budget_after"] = pre_cleanup
                    launcher.reconcile_final_spend()
                    launcher.record["verdict"] = "PASS"
                    launcher.record["complete"] = True

                launcher.train = train
                post_cleanup = budget_fixture(
                    f"{label}-post-cleanup", 1700000138, 32.81, 167.1949)

                def refresh(*args, **kwargs):
                    events.append("budget")
                    if mode == "failure":
                        raise local.Fail("BLOCKED", "BUDGET_REFRESH_FAILED", "no fresh snapshot")
                    if mode == "replay":
                        return pre_cleanup
                    if mode == "older":
                        return budget_fixture(
                            f"{label}-older", 1700000050, 32.82, 167.1749)
                    return post_cleanup

                with mock.patch.object(local, "budget_snapshot", side_effect=refresh) as snapshot, \
                        mock.patch.object(sys, "stdout", new_callable=io.StringIO):
                    rc = launcher.run()
                self.assertEqual(events, ["train", "cleanup", "budget", "final-modal"])
                self.assertEqual(snapshot.call_args.args[1], "98-budget-after")
                self.assertEqual(launcher.record["final_resource_gate_attempts"], 1)
                self.assertEqual(launcher.record["pre_cleanup_budget_after"], pre_cleanup)
                self.assertAlmostEqual(
                    launcher.record["pre_cleanup_spend_reconciliation"]["spend_delta_usd"], 0.10)
                result = local.load_json(launcher.result_path)
                self.assertEqual(result["local_cap_evidence"]["local_seconds"],
                                 result["local_seconds"])
                self.assertTrue(result["local_cap_evidence"]["evidence_valid"])
                if mode != "fresh":
                    expected = ("BUDGET_REFRESH_FAILED" if mode == "failure"
                                else "SPEND_SNAPSHOT_STALE")
                    self.assertEqual(rc, 3)
                    self.assertEqual(result["verdict"], "BLOCKED")
                    self.assertFalse(result["complete"])
                    self.assertIn(expected, [row["code"] for row in result["issues"]])
                    self.assertEqual(result["budget_after"], pre_cleanup)
                else:
                    self.assertEqual(rc, 0)
                    self.assertEqual(result["verdict"], "PASS")
                    self.assertTrue(result["complete"])
                    self.assertEqual(result["budget_after"], post_cleanup)
                    self.assertAlmostEqual(result["spend_delta_usd"], 0.13)
                    self.assertAlmostEqual(
                        result["spend_reconciliation"]["credit_spend_usd"], 0.13)
                    self.assertAlmostEqual(
                        result["spend_reconciliation"]["mtd_metered_delta_usd"], 0.13)
                    self.assertEqual(result["spend_reconciliation"]["today_project_delta_usd"], 0.0)
                    self.assertTrue(result["spend_reconciliation"]["snapshot_disagreement"])

    def test_final_resource_gate_zero_and_positive_states(self):
        def run_case(label, live=0, apps=0, containers=0, pre_live=0, error=None,
                     snapshot=None):
            launcher = self.launcher_stub()
            launcher.result_path = self.root / f"{label}-execution-result.json"
            launcher.prechecks = mock.Mock()
            launcher.create_and_upload = mock.Mock()
            launcher.preflight = mock.Mock()
            launcher.cleanup = mock.Mock()
            pre_cleanup = budget_fixture(
                f"{label}-pre", 1700000100, 32.84, 167.1649, live=pre_live)

            def train():
                launcher.budget_after = pre_cleanup
                launcher.record["budget_after"] = pre_cleanup
                launcher.reconcile_final_spend()
                launcher.record["verdict"] = "PASS"
                launcher.record["complete"] = True

            launcher.train = train
            post_cleanup = budget_fixture(
                f"{label}-post", 1700000138, 32.81, 167.1949, live=live)
            calls = []

            def preflight(label, allow_nonzero=False, deadline=None):
                calls.append((label, allow_nonzero, deadline))
                if error is not None:
                    raise error
                return snapshot if snapshot is not None else cleanup_fixture(apps, containers)

            launcher.modal_preflight = preflight
            with mock.patch.object(local, "budget_snapshot", return_value=post_cleanup), \
                    mock.patch.object(sys, "stdout", new_callable=io.StringIO):
                rc = launcher.run()
            return launcher, local.load_json(launcher.result_path), rc, calls

        cases = [
            ("final-zero", {"pre_live": 1}, None),
            ("final-live-one", {"live": 1, "pre_live": 1}, "MODAL_FINAL_LIVE_CONTAINERS"),
            ("final-app-one", {"apps": 1}, "MODAL_FINAL_ACTIVE_APPS"),
            ("final-container-one", {"containers": 1}, "MODAL_FINAL_ACTIVE_CONTAINERS"),
            ("final-unknown", {"error": local.Fail("BLOCKED", "MODAL_ACTIVE_APP", "unknown")},
             "MODAL_ACTIVE_APP"),
            ("final-malformed", {"snapshot": {"active_compute_apps": True,
                                               "active_containers": 0}},
             "MODAL_FINAL_RESOURCE_SNAPSHOT"),
        ]
        for label, kwargs, expected in cases:
            with self.subTest(label=label):
                launcher, result, rc, calls = run_case(label, **kwargs)
                self.assertEqual(calls[0][0], "99-final-resource-gate")
                self.assertTrue(calls[0][1])
                self.assertEqual(calls[0][2], launcher.started + local.CAPS["local_seconds"])
                self.assertEqual(result["final_resource_gate_attempts"], 1)
                self.assertEqual(result["local_cap_evidence"]["local_seconds"],
                                 result["local_seconds"])
                self.assertTrue(result["local_cap_evidence"]["evidence_valid"])
                if expected is None:
                    self.assertEqual(rc, 0)
                    self.assertEqual(result["verdict"], "PASS")
                    self.assertTrue(result["complete"])
                    self.assertEqual(result["issues"], [])
                    self.assertEqual(result["pre_cleanup_budget_after"]["live_containers"], 1)
                    self.assertEqual(result["budget_after"]["live_containers"], 0)
                    self.assertTrue(result["final_resource_gate"]["evaluated"])
                    self.assertEqual(result["final_resource_gate"]["issues"], [])
                    cap = result["local_cap_evidence"]
                    self.assertTrue(cap["within_local_cap"])
                    self.assertEqual(cap["cleanup_poll_attempts"], 0)
                    self.assertEqual(cap["final_resource_gate_attempts"], 1)
                    self.assertGreaterEqual(cap["post_cleanup_residual_seconds"], -1e-9)
                    self.assertGreaterEqual(cap["local_residual_seconds"], -1e-9)
                    continue
                self.assertEqual(rc, 3)
                self.assertEqual(result["verdict"], "BLOCKED")
                self.assertFalse(result["complete"])
                self.assertIn("MODAL_FINAL_RESOURCE_GATE_FAILED",
                              [row["code"] for row in result["issues"]])
                if label == "final-unknown":
                    issue = next(row for row in result["issues"]
                                 if row["code"] == "MODAL_FINAL_RESOURCE_GATE_FAILED")
                    self.assertEqual(issue["reason"], expected)
                    self.assertEqual(result["final_resource_gate"]["reason"], expected)
                else:
                    issue = next(row for row in result["issues"]
                                 if row["code"] == "MODAL_FINAL_RESOURCE_GATE_FAILED")
                    self.assertEqual(issue["reason"], expected)
                    self.assertIn(expected, [row["code"] for row in issue["details"]])
                    self.assertIn(expected, [row["code"] for row in
                                             result["final_resource_gate"]["issues"]])

    def test_final_resource_gate_rejects_zero_to_one_transition(self):
        launcher = self.launcher_stub()
        launcher.result_path = self.root / "zero-to-one-execution-result.json"
        launcher.prechecks = mock.Mock()
        launcher.create_and_upload = mock.Mock()
        launcher.preflight = mock.Mock()
        launcher.lock_fd = None
        launcher.transport = SimpleNamespace(sandbox_id="sb-test", terminate=mock.Mock())
        pre_cleanup = budget_fixture("transition-pre", 1700000100, 32.84, 167.1649, live=1)

        def train():
            launcher.budget_after = pre_cleanup
            launcher.record["budget_after"] = pre_cleanup
            launcher.reconcile_final_spend()
            launcher.record["verdict"] = "PASS"
            launcher.record["complete"] = True

        launcher.train = train
        post_cleanup = budget_fixture("transition-post", 1700000138, 32.81, 167.1949, live=0)
        calls = []

        def preflight(label, allow_nonzero=False, deadline=None):
            calls.append(label)
            if label.startswith("99-post-cleanup-poll-"):
                return cleanup_fixture(0, 0)
            if label == "99-final-resource-gate":
                return cleanup_fixture(1, 0)
            raise AssertionError(label)

        launcher.modal_preflight = preflight
        with mock.patch.object(local, "budget_snapshot", return_value=post_cleanup), \
                mock.patch.object(sys, "stdout", new_callable=io.StringIO):
            rc = launcher.run()
        result = local.load_json(launcher.result_path)
        self.assertEqual(rc, 3)
        self.assertEqual(result["verdict"], "BLOCKED")
        self.assertFalse(result["complete"])
        self.assertTrue(calls[0].startswith("99-post-cleanup-poll-"))
        self.assertEqual(calls[-1], "99-final-resource-gate")
        self.assertEqual(len(calls), 2)
        self.assertIn("MODAL_FINAL_ACTIVE_APPS", [row["code"] for row in
                                                  result["final_resource_gate"]["issues"]])
        self.assertEqual(result["pre_cleanup_budget_after"]["live_containers"], 1)
        self.assertEqual(result["budget_after"]["live_containers"], 0)
        cap = result["local_cap_evidence"]
        self.assertEqual(cap["cleanup_poll_attempts"], 1)
        self.assertEqual(cap["final_resource_gate_attempts"], 1)
        self.assertEqual(cap["total_post_cleanup_attempts"], 2)
        self.assertTrue(cap["evidence_valid"])
        self.assertGreaterEqual(result["cleanup_seconds"], 0)
        self.assertGreaterEqual(result["post_cleanup_seconds"], result["cleanup_seconds"])
        self.assertGreaterEqual(result["local_seconds"], result["post_cleanup_seconds"])

    def test_final_gate_baseline_and_nonfinite_evidence_fail_closed(self):
        def make_launcher(label):
            launcher = self.launcher_stub()
            launcher.result_path = self.root / f"{label}-execution-result.json"
            launcher.prechecks = mock.Mock()
            launcher.create_and_upload = mock.Mock()
            launcher.preflight = mock.Mock()
            launcher.cleanup = mock.Mock()
            pre_cleanup = budget_fixture(f"{label}-pre", 1700000100, 32.84, 167.1649)

            def train():
                launcher.budget_after = pre_cleanup
                launcher.record["budget_after"] = pre_cleanup
                launcher.reconcile_final_spend()
                launcher.record["verdict"] = "PASS"
                launcher.record["complete"] = True

            launcher.train = train
            launcher.modal_preflight = lambda label, allow_nonzero=False, deadline=None: \
                cleanup_fixture(0, 0)
            post_cleanup = budget_fixture(f"{label}-post", 1700000138, 32.81, 167.1949)
            return launcher, post_cleanup

        launcher, _ = make_launcher("missing-baseline")
        launcher.budget_before = None
        launcher.train = lambda: launcher.record.update(verdict="PASS", complete=True)
        with mock.patch.object(local, "budget_snapshot") as refresh, \
                mock.patch.object(sys, "stdout", new_callable=io.StringIO):
            rc = launcher.run()
        result = local.load_json(launcher.result_path)
        self.assertEqual(rc, 3)
        self.assertEqual(result["verdict"], "BLOCKED")
        self.assertFalse(result["complete"])
        refresh.assert_not_called()
        issue = next(row for row in result["issues"]
                     if row["code"] == "MODAL_FINAL_RESOURCE_GATE_FAILED")
        self.assertEqual(issue["reason"], "BUDGET_BASELINE_MISSING")
        self.assertEqual(result["final_resource_gate_attempts"], 0)

        launcher, post_cleanup = make_launcher("cleanup-nan")
        launcher.cleanup = lambda: launcher.record.__setitem__("cleanup_seconds", float("nan"))
        with mock.patch.object(local, "budget_snapshot", return_value=post_cleanup), \
                mock.patch.object(sys, "stdout", new_callable=io.StringIO):
            rc = launcher.run()
        result = local.load_json(launcher.result_path)
        self.assertEqual(rc, 3)
        self.assertEqual(result["verdict"], "BLOCKED")
        self.assertFalse(result["complete"])
        codes = [row["code"] for row in result["issues"]]
        self.assertIn("LOCAL_CAP_EVIDENCE", codes)
        self.assertIn("NONFINITE_EVIDENCE", codes)
        cap = result["local_cap_evidence"]
        self.assertEqual(cap["cleanup_seconds"], "NONFINITE_NAN")
        self.assertEqual(cap["cleanup_plus_final_refresh_seconds"], "NONFINITE_NAN")
        self.assertEqual(cap["post_cleanup_residual_seconds"], "NONFINITE_NAN")
        self.assertFalse(cap["evidence_valid"])

        launcher, post_cleanup = make_launcher("modal-inf")
        launcher.modal_preflight = lambda label, allow_nonzero=False, deadline=None: {
            "active_compute_apps": 0, "active_containers": 0, "nested": float("inf")}
        with mock.patch.object(local, "budget_snapshot", return_value=post_cleanup), \
                mock.patch.object(sys, "stdout", new_callable=io.StringIO):
            rc = launcher.run()
        result = local.load_json(launcher.result_path)
        self.assertEqual(rc, 3)
        self.assertEqual(result["verdict"], "BLOCKED")
        self.assertFalse(result["complete"])
        issue = next(row for row in result["issues"] if row["code"] == "NONFINITE_EVIDENCE")
        self.assertIn("final_resource_gate.modal.nested", issue["message"])
        self.assertEqual(result["final_resource_gate"]["modal"]["nested"],
                         "NONFINITE_POSITIVE_INFINITY")
        self.assertFalse(result["local_cap_evidence"]["evidence_valid"])

    def test_spend_during_admission_upload_stops_before_train_preexec(self):
        launcher = self.launcher_stub()
        verified = self.verified_stub()
        launcher.preflight_verified = verified
        bound = verified["accounting_bound"]
        c_seconds, _ = accounting_rule.c_reserve(bound["C_timer_residual_bound"])
        launcher.admission = {
            "C_seconds": c_seconds,
            "total_seconds": accounting_rule.admission_total(bound, c_seconds),
            "gpu_uuid": "GPU-test", "modal_local_known_seconds": 0.0,
        }
        launcher.pretraining_record = {"schema": "bf16-modal-pretraining-verification-v1"}
        launcher.transport = SimpleNamespace(poll=mock.Mock(return_value=None), upload=mock.Mock())
        launcher.spend_check = mock.Mock(side_effect=[
            None, local.Fail("BLOCKED", "USD_CAP_EXCEEDED", "spend during upload")])
        with self.assertRaises(local.Fail) as caught:
            launcher.train_preexec()
        self.assertEqual(caught.exception.code, "USD_CAP_EXCEEDED")
        launcher.transport.poll.assert_called_once()
        launcher.transport.upload.assert_called_once()
        self.assertFalse((launcher.run_dir / "train-preexec.json").exists())

    def test_observe_accounting_records_actuals_before_verdict(self):
        launcher = self.launcher_stub()
        launcher.observe_accounting = lambda *args: local.Launcher.observe_accounting(launcher, *args)

        def evidence_row(label, sidecar, write):
            path = self.root / f"{label}.json"
            local.atomic_json(path, sidecar)
            payload_sha = local.combined_sha(sidecar)
            return {"path": path, "payload_sha256": payload_sha,
                    "file_sha256": local.sha256_file(path), "write_seconds": write,
                    "write_binding": local.combined_sha({
                        "payload_sha256": payload_sha, "write_seconds": write}),
                    "exec_seconds": accounting_fixtures.exec_wall(sidecar, write)}

        preflight, write, record, go, _ = accounting_fixtures.fixtures()
        observed = launcher.observe_accounting(
            "preflight", evidence_row("observed-preflight", preflight, write),
            preflight["result_sha256"], preflight["bundle_sha256"])
        self.assertAlmostEqual(observed["B_seconds"], 10.0)
        self.assertAlmostEqual(observed["D_seconds"], 5.3)
        self.assertEqual(observed["external_exec_seconds"],
                         accounting_fixtures.exec_wall(preflight, write))
        self.assertAlmostEqual(observed["post_sidecar_remote_seconds"],
                               accounting_fixtures.POST)
        self.assertEqual(observed["post_sidecar_accounting"],
                         accounting_rule.EXTERNAL_POST_ACCOUNTING)
        self.assertAlmostEqual(observed["remote_inclusive_with_post_seconds"],
                               observed["external_exec_seconds"])
        self.assertIn("preflight_accounting_observed", launcher.record)
        verified = self.verified_stub()
        bound = verified["accounting_bound"]
        launcher.preflight_verified = verified
        c_seconds, _ = accounting_rule.c_reserve(bound["C_timer_residual_bound"])
        launcher.admission = {"C_seconds": c_seconds, "modal_local_known_seconds": 0.0}
        final, final_write, final_argv = accounting_fixtures.final_fixture(bound)
        launcher.evidence["expected_training_argv"] = final_argv
        launcher.evidence["expected_training_argv_sha256"] = local.combined_sha(final_argv)
        observed = launcher.observe_accounting(
            "train", evidence_row("observed-train", final, final_write),
            final["result_sha256"], final["bundle_sha256"])
        self.assertTrue(observed["B_all_actual"] <= bound["B_all"])
        self.assertTrue(observed["D_all_actual"] <= bound["D_all"])
        self.assertTrue(observed["O_all_actual"] <= bound["O_all"])
        self.assertEqual(observed["external_exec_seconds"],
                         accounting_fixtures.exec_wall(final, final_write))
        self.assertAlmostEqual(observed["post_sidecar_remote_seconds"],
                               accounting_fixtures.POST)
        self.assertAlmostEqual(observed["remote_inclusive_with_post_seconds"],
                               observed["external_exec_seconds"])
        self.assertIn("train_accounting_observed", launcher.record)

    def test_observe_accounting_failure_preserves_all_actual_fields(self):
        launcher = self.launcher_stub()
        verified = self.verified_stub()
        launcher.preflight_verified = verified
        bound = verified["accounting_bound"]
        c_seconds, _ = accounting_rule.c_reserve(bound["C_timer_residual_bound"])
        launcher.admission = {"C_seconds": c_seconds, "modal_local_known_seconds": 0.0}
        final, write, argv = accounting_fixtures.final_fixture(bound)
        launcher.evidence["expected_training_argv"] = argv
        launcher.evidence["expected_training_argv_sha256"] = local.combined_sha(argv)

        def evidence_row(label, sidecar):
            path = self.root / f"{label}.json"
            local.atomic_json(path, sidecar)
            payload_sha = local.combined_sha(sidecar)
            return {"path": path, "payload_sha256": payload_sha,
                    "file_sha256": local.sha256_file(path), "write_seconds": write,
                    "write_binding": local.combined_sha({
                        "payload_sha256": payload_sha, "write_seconds": write}),
                    "exec_seconds": accounting_fixtures.exec_wall(sidecar, write)}

        def assert_actual_fields():
            observed = launcher.record["train_accounting_observed"]
            for key in ("B_all_actual", "D_all_actual", "O_all_actual",
                        "remote_actual_total_seconds"):
                self.assertIn(key, observed)
                self.assertTrue(math.isfinite(float(observed[key])), key)

        bad = copy.deepcopy(final)
        for row in bad["accounting"]["components"]:
            if row["name"] == "driver:execute:train:0":
                row["argv"] = ["tampered"]
        with self.assertRaises(local.Fail) as caught:
            local.Launcher.observe_accounting(
                launcher, "train", evidence_row("failure-argv", bad),
                bad["result_sha256"], bad["bundle_sha256"])
        self.assertEqual(caught.exception.code, "ACCOUNTING_T_ARGV")
        assert_actual_fields()

        actual = accounting_rule.reconcile_actual(
            bound, final, write, argv, accounting_fixtures.exec_wall(final, write))
        actual["train_remote_inclusive_seconds"] = 541.0
        actual["final_exec_seconds"] = 541.0
        with mock.patch.object(accounting_rule, "reconcile_actual", return_value=actual):
            with self.assertRaises(local.Fail) as caught:
                local.Launcher.observe_accounting(
                    launcher, "train", evidence_row("failure-cap", final),
                    final["result_sha256"], final["bundle_sha256"])
        self.assertEqual(caught.exception.code, "FINAL_REMOTE_CAP")
        assert_actual_fields()

        with mock.patch.object(accounting_rule, "admission_total",
                               side_effect=accounting_rule.AccountingError(
                                   "ADMISSION_GATE_FAILED", "test admission stop")):
            with self.assertRaises(local.Fail) as caught:
                local.Launcher.observe_accounting(
                    launcher, "train", evidence_row("failure-admission", final),
                    final["result_sha256"], final["bundle_sha256"])
        self.assertEqual(caught.exception.code, "ADMISSION_GATE_FAILED")
        assert_actual_fields()

    def test_phase_preexec_hash_and_full_scope_are_enforced(self):
        def make_launcher(label):
            launcher = self.launcher_stub()
            launcher.run_dir = self.root / f"preexec-{label}"
            local.private_dir(launcher.run_dir)
            launcher.log_dir = launcher.run_dir / "logs"
            local.private_dir(launcher.log_dir)
            launcher.transport = SimpleNamespace(
                exec_phase=mock.Mock(return_value={"seconds": 0.01}))
            launcher.remote_exec_seconds = 0.0
            launcher.remote_exec_second_values = []
            return launcher

        argv = ["--phase", "preflight"]
        launcher = make_launcher("good")
        path, sha = launcher.write_phase_preexec("preflight", argv)
        launcher.record["preflight_preexec_sha256"] = sha
        result = launcher.execute_phase("preflight", argv, 30, expected_preexec_sha=sha)
        self.assertEqual(result["seconds"], 0.01)
        launcher.transport.exec_phase.assert_called_once()

        launcher = make_launcher("hash")
        path, sha = launcher.write_phase_preexec("preflight", argv)
        launcher.record["preflight_preexec_sha256"] = sha
        changed = local.load_json(path)
        changed["run_tag"] = "tampered"
        path.write_text(json.dumps(changed, sort_keys=True), encoding="utf-8")
        os.chmod(path, 0o600)
        with self.assertRaises(local.Fail) as caught:
            launcher.execute_phase("preflight", argv, 30, expected_preexec_sha=sha)
        self.assertEqual(caught.exception.code, "PHASE_PREEXEC_SHA")
        launcher.transport.exec_phase.assert_not_called()

        launcher = make_launcher("scope")
        path, sha = launcher.write_phase_preexec("preflight", argv)
        changed = local.load_json(path)
        changed["sandbox_id"] = "sb-other"
        path.write_text(json.dumps(changed, sort_keys=True), encoding="utf-8")
        os.chmod(path, 0o600)
        changed_sha = local.sha256_file(path)
        launcher.record["preflight_preexec_sha256"] = changed_sha
        with self.assertRaises(local.Fail) as caught:
            launcher.execute_phase("preflight", argv, 30,
                                   expected_preexec_sha=changed_sha)
        self.assertEqual(caught.exception.code, "PHASE_PREEXEC_BINDING")
        launcher.transport.exec_phase.assert_not_called()

        launcher = make_launcher("mode")
        path, sha = launcher.write_phase_preexec("preflight", argv)
        launcher.record["preflight_preexec_sha256"] = sha
        os.chmod(path, 0o640)
        with self.assertRaises(local.Fail) as caught:
            launcher.execute_phase("preflight", argv, 30, expected_preexec_sha=sha)
        self.assertEqual(caught.exception.code, "PHASE_PREEXEC_FILE")
        launcher.transport.exec_phase.assert_not_called()

        launcher = make_launcher("symlink")
        path, sha = launcher.write_phase_preexec("preflight", argv)
        launcher.record["preflight_preexec_sha256"] = sha
        target = self.root / "preexec-symlink-target.json"
        target.write_bytes(path.read_bytes())
        os.chmod(target, 0o600)
        path.unlink()
        path.symlink_to(target)
        with self.assertRaises(local.Fail) as caught:
            launcher.execute_phase("preflight", argv, 30, expected_preexec_sha=sha)
        self.assertEqual(caught.exception.code, "PHASE_PREEXEC_FILE")
        launcher.transport.exec_phase.assert_not_called()

        launcher = make_launcher("unrecorded")
        _, sha = launcher.write_phase_preexec("preflight", argv)
        with self.assertRaises(local.Fail) as caught:
            launcher.execute_phase("preflight", argv, 30, expected_preexec_sha=sha)
        self.assertEqual(caught.exception.code, "PHASE_PREEXEC_SHA")
        launcher.transport.exec_phase.assert_not_called()

        launcher = make_launcher("protected")
        with self.assertRaises(local.Fail) as caught:
            launcher.write_phase_preexec("preflight", argv, {"run_tag": "override"})
        self.assertEqual(caught.exception.code, "PHASE_PREEXEC_SCOPE")

    def cleanup_launcher(self, snapshots):
        launcher = self.launcher_stub()
        launcher.record = {"issues": [], "modal_preflights": [],
                           "verdict": "PASS", "complete": True}
        launcher.lock_fd = None
        launcher.transport = SimpleNamespace(sandbox_id="sb-test", terminate=mock.Mock())
        calls = []

        def preflight(label, allow_nonzero=False, deadline=None):
            calls.append({"label": label, "allow_nonzero": allow_nonzero,
                          "deadline": deadline})
            item = snapshots[min(len(calls) - 1, len(snapshots) - 1)]
            if isinstance(item, Exception):
                raise item
            return copy.deepcopy(item)

        launcher.modal_preflight = preflight
        return launcher, calls

    def test_modal_cleanup_snapshot_nonzero_and_default_gate(self):
        log_dir = self.root / "cleanup-snapshots"
        local.private_dir(log_dir)
        apps = [{"app_id": "ap-test", "state": "deployed", "tasks": "1"}]
        containers = [{"container_id": "c-test"}]

        def result(payload):
            return {"stdout": json.dumps(payload).encode(), "stderr": b"",
                    "returncode": 0, "timed_out": False}

        with mock.patch.object(local, "run_process",
                               side_effect=[result(apps), result(containers)]) as run:
            snapshot = local.modal_cli_preflight(
                log_dir, "nonzero", allow_nonzero=True, deadline=time.monotonic() + 30.0)
        self.assertEqual(snapshot["active_compute_apps"], 1)
        self.assertEqual(snapshot["active_containers"], 1)
        self.assertEqual(snapshot["active_app_records"][0]["app_id"], "ap-test")
        self.assertEqual(snapshot["active_container_records"], containers)
        self.assertEqual(run.call_count, 2)

        with mock.patch.object(local, "run_process", return_value=result(apps)) as run:
            with self.assertRaises(local.Fail) as caught:
                local.modal_cli_preflight(log_dir, "default")
        self.assertEqual(caught.exception.code, "MODAL_ACTIVE_APP")
        self.assertEqual(run.call_count, 1)

        unknown = [{"app_id": "ap-unknown", "state": "mystery", "tasks": "0"}]
        with mock.patch.object(local, "run_process", return_value=result(unknown)):
            with self.assertRaises(local.Fail) as caught:
                local.modal_cli_preflight(log_dir, "unknown", allow_nonzero=True)
        self.assertEqual(caught.exception.code, "MODAL_ACTIVE_APP")
        with mock.patch.object(local, "run_process") as run:
            with self.assertRaises(local.Fail) as caught:
                local.modal_cli_preflight(log_dir, "expired", allow_nonzero=True,
                                          deadline=time.monotonic() - 1.0)
        self.assertEqual(caught.exception.code, "MODAL_POST_CLEANUP_TIMEOUT")
        run.assert_not_called()

    def test_cleanup_polling_transient_nonzero_then_zero(self):
        launcher, calls = self.cleanup_launcher([cleanup_fixture(1, 1), cleanup_fixture(0, 0)])
        clock = FakeClock()
        with mock.patch.object(local, "CLEANUP_POLL_TIMEOUT_SECONDS", 3.0), \
                mock.patch.object(local, "CLEANUP_POLL_INTERVAL_SECONDS", 1.0), \
                mock.patch.object(local.time, "monotonic", clock.monotonic), \
                mock.patch.object(local.time, "sleep", clock.sleep):
            launcher.cleanup()
        self.assertEqual(launcher.record["issues"], [])
        self.assertEqual(launcher.record["verdict"], "PASS")
        self.assertTrue(launcher.record["complete"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(clock.now, 1.0)
        self.assertEqual(launcher.record["cleanup_poll_attempts"], 2)
        self.assertEqual(launcher.record["cleanup_seconds"], 1.0)
        self.assertTrue(all(call["allow_nonzero"] and call["deadline"] == 3.0
                            for call in calls))
        launcher.transport.terminate.assert_called_once_with()

        immediate, immediate_calls = self.cleanup_launcher([cleanup_fixture(0, 0)])
        immediate_clock = FakeClock()
        with mock.patch.object(local, "CLEANUP_POLL_TIMEOUT_SECONDS", 3.0), \
                mock.patch.object(local, "CLEANUP_POLL_INTERVAL_SECONDS", 1.0), \
                mock.patch.object(local.time, "monotonic", immediate_clock.monotonic), \
                mock.patch.object(local.time, "sleep", immediate_clock.sleep):
            immediate.cleanup()
        self.assertEqual(immediate.record["issues"], [])
        self.assertEqual(len(immediate_calls), 1)
        self.assertEqual(immediate_clock.now, 0.0)
        self.assertEqual(immediate.record["cleanup_poll_attempts"], 1)
        self.assertEqual(immediate.record["cleanup_seconds"], 0.0)

    def test_cleanup_polling_persistent_nonzero_times_out(self):
        launcher, calls = self.cleanup_launcher([cleanup_fixture(1, 1)])
        clock = FakeClock()
        with mock.patch.object(local, "CLEANUP_POLL_TIMEOUT_SECONDS", 3.0), \
                mock.patch.object(local, "CLEANUP_POLL_INTERVAL_SECONDS", 1.0), \
                mock.patch.object(local.time, "monotonic", clock.monotonic), \
                mock.patch.object(local.time, "sleep", clock.sleep):
            launcher.cleanup()
        self.assertEqual(launcher.record["verdict"], "BLOCKED")
        self.assertFalse(launcher.record["complete"])
        self.assertEqual(len(calls), 3)
        self.assertEqual(clock.now, 3.0)
        self.assertEqual(launcher.record["cleanup_poll_attempts"], 3)
        self.assertEqual(launcher.record["cleanup_seconds"], 3.0)
        issue = launcher.record["issues"][0]
        self.assertEqual(issue["code"], "MODAL_POST_CLEANUP_FAILED")
        self.assertEqual(issue["reason"], "MODAL_POST_CLEANUP_FAILED")
        detail = json.loads(issue["message"])
        self.assertEqual(detail["error"], "PERSISTENT_NONZERO_OR_DEADLINE")
        self.assertEqual(detail["timeout_seconds"], 3.0)
        self.assertEqual(detail["max_attempts"], 4)
        self.assertEqual(detail["last_snapshot"]["active_compute_apps"], 1)
        self.assertEqual(detail["last_snapshot"]["active_containers"], 1)

    def test_cleanup_polling_cli_failure_is_not_retried(self):
        failure = local.Fail("BLOCKED", "MODAL_APP_LIST", "boom")
        launcher, calls = self.cleanup_launcher([failure])
        clock = FakeClock()
        with mock.patch.object(local, "CLEANUP_POLL_TIMEOUT_SECONDS", 3.0), \
                mock.patch.object(local, "CLEANUP_POLL_INTERVAL_SECONDS", 1.0), \
                mock.patch.object(local.time, "monotonic", clock.monotonic), \
                mock.patch.object(local.time, "sleep", clock.sleep):
            launcher.cleanup()
        self.assertEqual(len(calls), 1)
        self.assertEqual(clock.now, 0.0)
        self.assertEqual(launcher.record["cleanup_poll_attempts"], 1)
        self.assertEqual(launcher.record["cleanup_seconds"], 0.0)
        issue = launcher.record["issues"][0]
        self.assertEqual(issue["code"], "MODAL_POST_CLEANUP_FAILED")
        self.assertEqual(issue["reason"], "MODAL_APP_LIST")
        self.assertEqual(issue["message"], "boom")
        self.assertEqual(launcher.record["verdict"], "BLOCKED")

    def test_fake_modal_transport_lifecycle_and_no_retry(self):
        log_dir = self.root / "logs"
        local.private_dir(log_dir)
        launcher = SimpleNamespace(
            remaining=lambda: 900.0, record={}, log_dir=log_dir,
            app_name="app-test", run_tag="tag-test", transfer_seconds=0.0,
            transfer_second_values=[],
            modal_preflight=lambda label: {"label": label}, sandbox_id=None, image_id=None)
        calls = []

        class FakeProcess:
            def __init__(self, argv, owner):
                self.argv = argv
                self.owner = owner
                if argv and argv[0] == "python3" and owner.timeout_error:
                    raise TimeoutError("fake exec timeout")
                self.stdout = io.BytesIO(
                    b"INTEGRATED_REMOTE_VERDICT=PASS_PREFLIGHT\n"
                    b"INTEGRATED_REMOTE_RESULT_SHA256=" + b"1" * 64 + b"\n"
                    b"INTEGRATED_REMOTE_BUNDLE_SHA256=" + b"2" * 64 + b"\n"
                    b"INTEGRATED_REMOTE_RECONCILIATION=LOCAL_REQUIRED\n")
                self.stderr = io.BytesIO(b"")
                self.rc = 0

            def wait(self):
                return self.rc

        class FakeFilesystem:
            def __init__(self):
                self.files = {}

            def list_files(self, path):
                return []

            def copy_from_local(self, local_path, remote_path):
                self.files[remote_path] = Path(local_path).read_bytes()

            def copy_to_local(self, remote_path, local_path):
                Path(local_path).write_bytes(self.files[remote_path])

        class FakeSandbox:
            def __init__(self):
                self.object_id = "sb-test"
                self.filesystem = FakeFilesystem()
                self.exec_calls = []
                self.timeout_error = False
                self.terminated = False

            def wait_until_ready(self, *, timeout):
                self.ready_timeout = timeout

            def poll(self):
                return 0 if self.terminated else None

            def exec(self, *argv, **kwargs):
                self.exec_calls.append((argv, kwargs))
                return FakeProcess(argv, self)

            def terminate(self, *, wait):
                self.terminated = True

        sandbox = FakeSandbox()

        class FakeImage:
            def __init__(self):
                self.object_id = None
                self.built = False

            def apt_install(self, *packages):
                self.packages = packages
                return self

            def build(self, app):
                self.built = True
                self.object_id = "im-test"
                return self

        image = FakeImage()
        app = SimpleNamespace(object_id="ap-test")

        class AppFactory:
            @staticmethod
            def lookup(name, *, create_if_missing):
                calls.append(("app", name, create_if_missing))
                return app

        class ImageFactory:
            @staticmethod
            def from_registry(reference, *, add_python, platform):
                calls.append(("image", reference, add_python, platform))
                return image

        class SandboxFactory:
            @staticmethod
            def create(*args, **kwargs):
                calls.append(("sandbox", args, kwargs))
                return sandbox

        modal = SimpleNamespace(App=AppFactory, Image=ImageFactory,
                                Sandbox=SandboxFactory, __version__="1.7.1")
        transport = local.ModalTransport(launcher, modal)
        transport.create()
        self.assertEqual((transport.sandbox_id, transport.image_id), ("sb-test", "im-test"))
        self.assertTrue(image.built)
        sandbox_call = [row for row in calls if row[0] == "sandbox"][0]
        self.assertEqual(sandbox_call[2]["gpu"], "L4")
        self.assertEqual(sandbox_call[2]["timeout"], 600)
        self.assertEqual(sandbox_call[2]["name"], "tag-test")
        transport.assert_fresh()
        source = self.root / "source.bin"
        local.private_file(source, b"private-input")
        transport.upload("10-upload", source, "/root/input.bin", local.sha256_file(source))
        downloaded = transport.download("11-download", "/root/input.bin", self.root / "downloaded.bin")
        self.assertEqual(downloaded.read_bytes(), b"private-input")
        verified_row = local.load_json(log_dir / "provider-11-download-download-verified.json")
        self.assertEqual(verified_row["details"]["sha256"], local.sha256_file(downloaded))
        result = transport.exec_phase("20-preflight-exec", ["--phase", "preflight"], 30)
        self.assertEqual(result["returncode"], 0)
        self.assertIn(b"PASS_PREFLIGHT", result["stdout"])
        self.assertFalse(hasattr(transport, "status_uuid"))
        duplicate = mock.Mock()
        with self.assertRaises(local.Fail) as caught:
            transport._call("01-app-lookup", "duplicate", duplicate)
        self.assertEqual(caught.exception.code, "MODAL_CALL_RETRY")
        duplicate.assert_not_called()
        launcher.remaining = lambda: 0.2
        before = len(sandbox.exec_calls)
        with self.assertRaises(local.Fail) as caught:
            transport.exec_command("29-subsecond", ["python3", "-B", "x"], 30)
        self.assertEqual(caught.exception.code, "LOCAL_DEADLINE_EXCEEDED")
        self.assertEqual(len(sandbox.exec_calls), before)
        launcher.remaining = lambda: 1.2
        transport.exec_command("29A-fraction", ["python3", "-B", "x"], 30)
        self.assertEqual(sandbox.exec_calls[-1][1]["timeout"], 1)
        launcher.remaining = lambda: 900.0
        sandbox.timeout_error = True
        timed = transport.exec_command("30-timeout", ["python3", "-B", "x"], 1)
        self.assertTrue(timed["timed_out"])
        self.assertEqual(timed["returncode"], 124)
        launcher.remaining = lambda: 0.0  # Cleanup must still attempt termination.
        transport.terminate()
        self.assertTrue(sandbox.terminated)
        self.assertTrue(transport.terminated)
        self.assertEqual(launcher.record["provider_calls"][-1]["operation"], "Sandbox.terminate")


class TestIntegratedDriverAccounting(stage0.DriverFixture):
    worktree = ModalAdapterTests.worktree
    evidence = ModalAdapterTests.evidence

    def test_actual_driver_component_graph_reconciles(self):
        go = self.write_go()
        expected = []
        for repeat in range(4):
            precision = "fp32" if repeat % 2 == 0 else "bf16"
            pin = go["model_pins"][precision]
            command = [str(pin["train_bin"]), "--data", str(self.data),
                       "--time-budget", f"{stage0.CAPS['per_process_seconds']:g}",
                       *remote.driver.TRAIN_ARGUMENTS,
                       "--init-from", str(self.data / "init_checkpoint.bin"),
                       "--init-from-sha256",
                       stage0.sha(self.data / "init_checkpoint.bin")]
            if pin["compute_dtype_mode"] == "explicit":
                command.extend(["--compute-dtype", precision])
            command.extend(["--output", str(self.output / f"repeat-{repeat}-{precision}.bin")])
            expected.append(command)
        env = dict(os.environ)
        env.update({
            "PYTHONDONTWRITEBYTECODE": "1", "STUB_LOG": str(self.log),
            "STUB_RECORDS_DIR": str(self.records), "STUB_LOCK": str(self.lock),
            "STUB_BEHAVIOR": "{}", "STUB_UUID_FILE": str(self.uuid_file),
            "STUB_UUID_CHANGE_FILE": str(self.uuid_change),
            "STUB_TRAIN_FP32": str(self.trains["fp32"]),
            "STUB_TRAIN_BF16": str(self.trains["bf16"]),
        })
        args = SimpleNamespace(go_json=str(self.go_path), data_dir=str(self.data),
                               output_dir=str(self.output), records_dir=str(self.records),
                               result_json=str(self.result))
        accounting = remote.Accounting("train")
        with mock.patch.dict(os.environ, env):
            with accounting.measure("train:driver_and_result", "O"):
                with accounting.measure("driver:init", "O"):
                    integrated = remote.IntegratedDriver(
                        args, outer_deadline=time.monotonic() + 60,
                        expected_commands=expected, accounting=accounting)
                with accounting.measure("driver:run_call", "O"):
                    result = integrated.run()
                with accounting.measure("driver:result_write", "O"):
                    local.atomic_json(self.result, result)
        summary = accounting.close()
        self.assertTrue(summary["valid"], summary)
        self.assertEqual(result["verdict"], "PASS", result)
        self.assertEqual(result["records_completed"], 4)
        self.assertEqual(integrated.actual_commands, expected)
        names = [row["name"] for row in summary["components"]]
        self.assertEqual(len([n for n in names if n.startswith("driver:data:")]), 11)
        self.assertEqual(len([n for n in names if n.startswith("driver:gpu_uuid:")]), 10)
        self.assertEqual(names.count("driver:execute:uuid"), 10)
        self.assertEqual(len([n for n in names if n.startswith("driver:execute:train:")]), 4)
        self.assertEqual(len([n for n in names if n.startswith("driver:execute:build:")]), 2)
        self.assertNotIn("driver:execute:other", names)
        # Add the probe-side components outside this driver-only fixture.  The
        # reconciler must classify the resulting real driver graph without any
        # unclassified or double-counted O component.
        missing = ["train:load_preflight", "train:verify_preconditions", "train:bundle",
                   "bundle:manifest_hash", "bundle:result_write", "bundle:tar_create",
                   "train:result_rehash"]
        missing.extend(f"command:train-hardware/{name}"
                       for name in accounting_fixtures.HARDWARE_NAMES)
        rows = copy.deepcopy(summary["components"])
        for name in missing:
            rows.append(accounting_fixtures.component(name, "O", 0.001))
        residual = max(0.0, summary["timer_residual_seconds"])
        accounted = accounting_rule.deterministic_sum(row["seconds"] for row in rows)
        summary.update({"valid": True, "negative_exclusive": [], "components": rows,
                        "accounted_seconds": accounted,
                        "phase_wall_seconds": accounted + residual,
                        "timer_residual_seconds": residual})
        final = {"schema": accounting_rule.SIDECAR_SCHEMA,
                 "accounting_ruling_sha256": accounting_rule.ACCOUNTING_RULING_SHA,
                 "result_sha256": "a" * 64, "bundle_sha256": "b" * 64,
                 "accounting": summary}
        preflight, write, record, bound_go, evidence = accounting_fixtures.fixtures()
        bound_go["ruling_sha256"] = local.RULING_SHA
        evidence = self.evidence()
        evidence["expected_checkpoint_bytes"] = 100
        record["driver_data_verification"]["driver_sha256"] = evidence["driver_sha256"]
        bound = accounting_rule.derive_bound(preflight, write, record, bound_go,
                                             evidence, 1_000_000.0,
                                             accounting_fixtures.exec_wall(preflight, write))
        actual = accounting_rule.reconcile_actual(
            bound, final, 0.001, expected,
            accounting_fixtures.exec_wall(final, 0.001))
        self.assertTrue(actual["complete"])
        self.assertEqual(actual["training_actual_seconds"], accounting_rule.deterministic_sum(
            row["inclusive_seconds"] for row in rows
            if row["name"].startswith("driver:execute:train:")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
