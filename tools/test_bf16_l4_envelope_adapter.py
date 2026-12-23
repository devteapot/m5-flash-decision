#!/usr/bin/env python3
"""Hermetic tests for the L4 envelope adapter; no provider calls."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import bf16_l4_envelope_adapter as adapter  # noqa: E402


HEAD = "a" * 40


def dtype(dtype_name):
    return {
        "train_compute_dtype": dtype_name,
        "train_time_eval_compute_dtype": dtype_name,
        "standalone_eval_compute_dtype": "fp32",
    }


class EnvelopeAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.local = adapter.install()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.artifact = Path(self.temporary.name) / "artifacts"
        self.artifact.mkdir(mode=0o700)
        self.old_artifact = adapter.ARTIFACT_ROOT
        adapter.ARTIFACT_ROOT = self.artifact
        self.addCleanup(self._restore_artifact)
        self.worktree = {
            "head": HEAD,
            "adapter_sha256": adapter.sha256_file(ROOT / adapter.ADAPTER_REL),
            "support_files": adapter.support_file_map(),
        }
        self.preparation = self.make_preparation()
        self.matrix = self.make_matrix()

    def _restore_artifact(self):
        adapter.ARTIFACT_ROOT = self.old_artifact

    def make_preparation(self):
        pack = self.artifact / "capacity-t2304-seed123"
        carrier = self.artifact / "init-t2304-seed123.bin"
        argv = [
            str(self.local.MODAL_PYTHON), str(ROOT / "tools/l4_sm89_modal_run.py"),
            "--data-dir", str(pack), "--checkpoint", str(carrier),
            "--expect-head", HEAD, "--eval-only", "--a1-pool",
            "--num-examples", "16", "--seed", "123", "--budget", "600",
        ]
        record = {
            "schema": "pod-arch-l4-capacity-preparation-v1",
            "status": "CPU_PREPARATION_PASS__MODAL_DRY_RUN_ONLY__NO_PROVIDER_CALL",
            "integration_head": HEAD,
            "python": str(self.local.MODAL_PYTHON),
            "python_sha256": self.local.MODAL_PYTHON_SHA,
            "seed": 123,
            "rows": 16,
            "budget_seconds": 600,
            "provider_calls": 0,
            "gpu_calls": 0,
            "training_processes": 0,
            "consumed_artifact_reuse": False,
            "reference": {
                "meta_sha256": adapter.REFERENCE_META_SHA,
                "vocab_sha256": adapter.REFERENCE_VOCAB_SHA,
                "role_image_sha256": adapter.ROLE_IMAGE_SHA,
                "changed_fields": {"max_seq_len": [1024, 2304]},
                "rows_read": 0,
                "token_rows_copied": 0,
            },
            "pack": {
                "path": str(pack),
                "manifest_sha256": "1" * 64,
                "token_shape": [16, 2304],
                "valid_lengths": {"min": 36, "max": 2304},
                "synthetic": True,
                "allocation_stress_only": True,
                "quality_evidence": False,
            },
            "carrier": {
                "checkpoint_sha256": "2" * 64,
                "num_params": 3016576,
            },
            "dry_run": {
                "argv": argv, "argv_sha256": self.local.combined_sha(argv),
                "provider_calls": 0, "apps_submitted": 0,
            },
        }
        path = self.artifact / "preparation-seed123.json"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as handle:
            json.dump(record, handle, sort_keys=True)
        return record

    def make_job(self, kind):
        if kind == "capacity-infer":
            argv = self.preparation["dry_run"]["argv"] + ["--execute"]
            return {
                "job_id": "capacity-01", "kind": kind,
                "provider": "modal", "gpu": "L4", "sm_major": 8,
                "code_head": HEAD,
                "image_sha256": self.local.IMAGE_DIGEST.removeprefix("sha256:"),
                "runner_sha256": self.worktree["support_files"]["tools/l4_sm89_modal_run.py"],
                "driver_sha256": self.worktree["support_files"]["tools/l4_sm89_infer_run.py"],
                "matcher_sha256": self.worktree["support_files"]["tools/l4_sm89_cpu_tool.cpp"],
                "data_manifest_sha256": self.preparation["pack"]["manifest_sha256"],
                "init_sha256": self.preparation["carrier"]["checkpoint_sha256"],
                "argv": argv, "argv_sha256": self.local.combined_sha(argv),
                "num_params": 3016576, "token_shape": [16, 2304],
                "valid_lengths": {"min": 36, "max": 2304},
                "steps": 0, "processes": 1,
                "matched_group": "single-arm-capacity",
                "matched_init_sha256": self.preparation["carrier"]["checkpoint_sha256"],
                "projected_spend_usd": 0.5,
                "output_dir": str(self.artifact / "capacity-t2304-seed123"),
                "eval_only": True, "flock_owner": "gate",
                "dtype_triple": dtype("fp32"),
            }
        argv = [
            str(self.local.MODAL_PYTHON), str(ROOT / adapter.ADAPTER_REL),
            "--execute", "--launch",
            str(self.artifact / "bf16-modal-matched-01/launch.json"),
            "--launch-sha256", "3" * 64,
        ]
        common_arm = {
            "sm_major": 8,
            "data_manifest_sha256": self.local.MANIFEST_SHA,
            "init_sha256": self.local.INIT_SHA,
            "matched_init_sha256": self.local.CHECKPOINT_IDENTITY,
            "matched_group": "arm1-control-matched",
        }
        return {
            "job_id": "train-01", "kind": kind,
            "provider": "modal", "gpu": "L4", "sm_major": 8,
            "code_head": HEAD,
            "image_sha256": self.local.IMAGE_DIGEST.removeprefix("sha256:"),
            "runner_sha256": self.worktree["adapter_sha256"],
            "driver_sha256": adapter.SOURCE_PINS["tools/bf16_matched_driver.py"],
            "matcher_sha256": adapter.SOURCE_PINS["tools/bf16_exact_mangled_matcher.py"],
            "data_manifest_sha256": self.local.MANIFEST_SHA,
            "init_sha256": self.local.INIT_SHA,
            "argv": argv, "argv_sha256": self.local.combined_sha(argv),
            "num_params": self.local.NUM_PARAMS, "token_shape": [1, 1024],
            "valid_lengths": {"min": 36, "max": 618},
            "steps": 200, "processes": 4,
            "matched_group": "arm1-control-matched",
            "matched_init_sha256": self.local.CHECKPOINT_IDENTITY,
            "projected_spend_usd": 0.5,
            "output_dir": str(self.artifact / "bf16-modal-matched-01"),
            "eval_only": False, "flock_owner": "runner",
            "arms": [
                dict(common_arm, dtype_triple=dtype("fp32")),
                dict(common_arm, dtype_triple=dtype("bf16")),
            ],
        }

    def make_matrix(self):
        preparation_path = self.artifact / "preparation-seed123.json"
        return {
            "schema": "pod-arch-l4-job-matrix-v1",
            "status": "REGISTERED__AWAITING_INDEPENDENT_AND_LEAD_UNLOCK",
            "integration_head": HEAD,
            "envelope_sha256": adapter.ENVELOPE_SHA,
            "adapter_sha256": self.worktree["adapter_sha256"],
            "support_files": self.worktree["support_files"],
            "capacity_preparation_sha256": adapter.sha256_file(preparation_path),
            "track_usd_cap": 3.0,
            "max_submissions": 6,
            "jobs": [self.make_job("capacity-infer"), self.make_job("bf16-matched-train")],
        }

    def rewrite_preparation(self, record):
        path = self.artifact / "preparation-seed123.json"
        path.write_text(json.dumps(record, sort_keys=True))
        os.chmod(path, 0o600)
        matrix = copy.deepcopy(self.matrix)
        matrix["capacity_preparation_sha256"] = adapter.sha256_file(path)
        return matrix

    def assertBlocked(self, code, matrix=None):
        with self.assertRaises(self.local.Fail) as caught:
            adapter.validate_matrix(self.matrix if matrix is None else matrix,
                                    self.worktree)
        self.assertEqual(caught.exception.code, code)

    def test_install_preserves_pinned_wire_and_sets_artifact_root(self):
        self.assertEqual(adapter.sha256_file(ROOT / adapter.PINNED_RUNNER_REL),
                         adapter.PINNED_RUNNER_SHA)
        self.assertEqual(self.local.USD_CAP, 1.0)
        self.assertEqual(adapter.SUBMISSION_USD_CAP, 0.5)
        self.assertEqual(self.local.EXPECTED_ROOT, ROOT)

    def test_modified_file_pin_scope_is_complete(self):
        self.assertEqual(set(adapter.MODIFIED_FILE_PINS), adapter.EXPECTED_MODIFIED)
        for relative, pin in adapter.MODIFIED_FILE_PINS.items():
            with self.subTest(relative=relative):
                self.assertRegex(pin, r"^[0-9a-f]{64}$")

    def test_valid_two_job_matrix(self):
        result = adapter.validate_matrix(self.matrix, self.worktree)
        self.assertEqual(result, {"jobs": 2, "projected_spend_usd": 1.0})

    def test_matrix_scope_and_preparation_hash_fail_closed(self):
        changed = copy.deepcopy(self.matrix)
        changed["integration_head"] = "b" * 40
        self.assertBlocked("MATRIX_SCOPE", changed)
        changed = copy.deepcopy(self.matrix)
        changed["capacity_preparation_sha256"] = "0" * 64
        self.assertBlocked("MATRIX_PREPARATION_SHA", changed)

    def test_preparation_python_content_and_dry_run_fail_closed(self):
        cases = []

        def case(name, code, mutate):
            record = copy.deepcopy(self.preparation)
            mutate(record)
            cases.append((name, code, record))

        case("gpu-call", "MATRIX_PREPARATION_SCOPE",
             lambda record: record.update(gpu_calls=1))
        case("python", "MATRIX_PREPARATION_PYTHON",
             lambda record: record.update(python_sha256="0" * 64))
        case("shape", "MATRIX_PREPARATION_CONTENT",
             lambda record: record["pack"].update(token_shape=[16, 1024]))
        case("reference-rows", "MATRIX_PREPARATION_CONTENT",
             lambda record: record["reference"].update(rows_read=1))
        case("submitted-app", "MATRIX_PREPARATION_ARGV",
             lambda record: record["dry_run"].update(apps_submitted=1))

        def remove_eval_only(record):
            record["dry_run"]["argv"].remove("--eval-only")
            record["dry_run"]["argv_sha256"] = self.local.combined_sha(
                record["dry_run"]["argv"])
        case("dry-argv", "MATRIX_PREPARATION_ARGV", remove_eval_only)

        for name, code, record in cases:
            with self.subTest(name=name):
                self.assertBlocked(code, self.rewrite_preparation(record))

    def test_capacity_shape_and_execute_argv_substitution_blocked(self):
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][0]["token_shape"] = [16, 1024]
        self.assertBlocked("MATRIX_SHAPE", changed)
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][0]["argv"] = changed["jobs"][0]["argv"][:-1]
        changed["jobs"][0]["argv_sha256"] = self.local.combined_sha(
            changed["jobs"][0]["argv"])
        self.assertBlocked("CAPACITY_ARGV", changed)
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][0]["argv_sha256"] = "0" * 64
        self.assertBlocked("MATRIX_ARGV_SHA", changed)

    def test_matched_arm_gpu_dtype_and_init_fail_closed(self):
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][1]["arms"][1]["sm_major"] = 7
        self.assertBlocked("MATCHED_ARM_IDENTITY", changed)
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][1]["arms"][1]["dtype_triple"]["train_time_eval_compute_dtype"] = "fp32"
        self.assertBlocked("DTYPE_TRIPLE_MISMATCH", changed)
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][1]["arms"][1]["init_sha256"] = "0" * 64
        self.assertBlocked("MATCHED_ARM_IDENTITY", changed)
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][1]["valid_lengths"] = {"min": 36, "max": 1024}
        self.assertBlocked("TRAIN_ARGV", changed)

    def test_job_count_kind_output_and_spend_boundaries(self):
        self.assertBlocked("MATRIX_JOB_COUNT", dict(self.matrix, jobs=[]))
        self.assertBlocked("MATRIX_REQUIRED_KINDS",
                           dict(self.matrix, jobs=self.matrix["jobs"][:1]))
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][0]["output_dir"] = "/tmp/not-registered"
        self.assertBlocked("MATRIX_OUTPUT", changed)
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][0]["projected_spend_usd"] = 0.50001
        self.assertBlocked("MATRIX_PROJECTED_SPEND", changed)
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][1]["projected_spend_usd"] = True
        self.assertBlocked("MATRIX_PROJECTED_SPEND", changed)

    def test_review_binds_exact_matrix_and_support_files(self):
        matrix_path = self.artifact / "matrix.json"
        matrix_path.write_text(json.dumps(self.matrix, sort_keys=True))
        os.chmod(matrix_path, 0o600)
        review = {
            "envelope_sha256": adapter.ENVELOPE_SHA,
            "adapter_sha256": self.worktree["adapter_sha256"],
            "support_files": self.worktree["support_files"],
            "matrix_path": str(matrix_path),
            "matrix_sha256": adapter.sha256_file(matrix_path),
        }
        with mock.patch.object(adapter, "PINNED_VALIDATE_REVIEW", return_value=review):
            self.assertIs(adapter.validate_review(matrix_path, "0" * 64, self.worktree), review)
        changed = copy.deepcopy(review)
        changed["matrix_sha256"] = "0" * 64
        with mock.patch.object(adapter, "PINNED_VALIDATE_REVIEW", return_value=changed):
            with self.assertRaises(self.local.Fail) as caught:
                adapter.validate_review(matrix_path, "0" * 64, self.worktree)
        self.assertEqual(caught.exception.code, "REVIEW_MATRIX_SHA")


class SpendGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.local = adapter.install()

    def launcher(self, delta):
        launcher = mock.Mock()
        launcher.budget_before = {"observed_epoch": 1.0}
        launcher.log_dir = Path("/unused")
        launcher.record = {}
        launcher.require_budget_snapshot_fresh = mock.Mock()
        snapshot = {"credits_remaining_usd": 32.0, "live_containers": 0}
        reconciliation = {"spend_delta_usd": delta}
        return launcher, snapshot, reconciliation

    def test_submission_cap_boundary_and_reserve(self):
        for delta, reserve, blocked in (
            (0.0, 0.0, False), (0.5, 0.0, False), (0.4, 0.1, False),
            (0.50001, 0.0, True), (0.41, 0.1, True),
        ):
            with self.subTest(delta=delta, reserve=reserve):
                launcher, snapshot, reconciliation = self.launcher(delta)
                with mock.patch.object(self.local, "budget_snapshot", return_value=snapshot), \
                        mock.patch.object(self.local, "spend_reconciliation",
                                          return_value=reconciliation):
                    if blocked:
                        with self.assertRaises(self.local.Fail) as caught:
                            adapter.spend_check(launcher, "test", reserve)
                        self.assertEqual(caught.exception.code, "USD_CAP_EXCEEDED")
                    else:
                        self.assertIs(adapter.spend_check(launcher, "test", reserve), snapshot)

    def test_credits_cover_remaining_submission_cap(self):
        for delta, credits, reserve, blocked in (
            (0.0, 0.49, 0.0, True), (0.0, 0.5, 0.0, False),
            (0.25, 0.24, 0.0, True), (0.25, 0.25, 0.0, False),
            (0.5, 0.0, 0.0, False),
            (0.4, 0.09, 0.1, True), (0.4, 0.1, 0.1, False),
        ):
            with self.subTest(delta=delta, credits=credits, reserve=reserve):
                launcher, snapshot, reconciliation = self.launcher(delta)
                snapshot["credits_remaining_usd"] = credits
                with mock.patch.object(self.local, "budget_snapshot", return_value=snapshot), \
                        mock.patch.object(self.local, "spend_reconciliation",
                                          return_value=reconciliation):
                    if blocked:
                        with self.assertRaises(self.local.Fail) as caught:
                            adapter.spend_check(launcher, "test", reserve)
                        self.assertEqual(caught.exception.code, "USD_CAP_EXCEEDED")
                    else:
                        adapter.spend_check(launcher, "test", reserve)
                checkpoint = launcher.record["budget_checkpoints"][-1]
                self.assertAlmostEqual(checkpoint["credits_required_usd"], 0.5 - delta)

    def test_negative_reserve_and_final_cap(self):
        launcher, snapshot, reconciliation = self.launcher(0.0)
        with self.assertRaises(self.local.Fail) as caught:
            adapter.spend_check(launcher, "test", -0.1)
        self.assertEqual(caught.exception.code, "USD_RESERVE_INVALID")
        for delta, blocked in ((0.5, False), (0.50001, True)):
            with self.subTest(delta=delta):
                launcher = mock.Mock()
                launcher.record = {"spend_delta_usd": delta}
                with mock.patch.object(adapter, "PINNED_RECONCILE_FINAL_SPEND",
                                       return_value={"spend_delta_usd": delta}):
                    if blocked:
                        with self.assertRaises(self.local.Fail) as caught:
                            adapter.reconcile_final_spend(launcher)
                        self.assertEqual(caught.exception.code, "USD_CAP_EXCEEDED")
                    else:
                        adapter.reconcile_final_spend(launcher)


if __name__ == "__main__":
    unittest.main()
