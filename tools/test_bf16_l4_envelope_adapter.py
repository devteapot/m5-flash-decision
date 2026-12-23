#!/usr/bin/env python3
"""Hermetic tests for the L4 envelope adapter; no provider calls."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import bf16_l4_envelope_adapter as adapter  # noqa: E402
import test_l4_integration_prepare as prepare_fixtures  # noqa: E402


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
        self.prepare_fixture = prepare_fixtures.PreparationTests(
            methodName="test_verify_carry_forward_and_unchanged_pass")
        self.prepare_fixture.setUp()
        self.addCleanup(self.prepare_fixture.doCleanups)
        self.artifact = self.prepare_fixture.artifact
        self.carry, self.carry_manifest = self.prepare_fixture.verify()
        replacements = {
            "ARTIFACT_ROOT": self.artifact,
            "OLD_ARTIFACT_ROOT": self.prepare_fixture.old_artifact,
            "CARRY_BINDING_PATH": self.prepare_fixture.binding_path,
            "CARRY_PREPARATION_SHA": prepare_fixtures.prepare.CARRY_PREPARATION_SHA,
            "CARRY_BINDING_SHA": prepare_fixtures.prepare.CARRY_BINDING_SHA,
            "CARRY_PACK_MANIFEST_SHA": prepare_fixtures.prepare.CARRY_PACK_MANIFEST_SHA,
            "CARRY_INIT_SHA": prepare_fixtures.prepare.CARRY_INIT_SHA,
            "CARRY_INIT_BYTES": prepare_fixtures.prepare.CARRY_INIT_BYTES,
            "CARRY_CHECKPOINT_IDENTITY_SHA": prepare_fixtures.prepare.CARRY_CHECKPOINT_IDENTITY_SHA,
            "OLD_PREPARATION_SHA": prepare_fixtures.prepare.OLD_PREPARATION_SHA,
            "REFERENCE_VOCAB_SHA": prepare_fixtures.prepare.REFERENCE_VOCAB_SHA,
            "ROLE_IMAGE_SHA": prepare_fixtures.prepare.ROLE_IMAGE_SHA,
        }
        for name, value in replacements.items():
            patcher = mock.patch.object(adapter, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.worktree = {
            "head": HEAD,
            "adapter_sha256": adapter.sha256_file(ROOT / adapter.ADAPTER_REL),
            "support_files": adapter.support_file_map(),
            "remote_runner_sha256": adapter.SOURCE_PINS["tools/bf16_modal_remote.py"],
        }
        self.lead_pin_path, self.lead_pin = self.make_lead_pin()
        self.preparation = self.make_preparation()
        self.proposal_path, self.proposal = self.make_remote_proposal()
        self.matrix = self.make_matrix()

    def binding(self, path):
        return {"path": str(path), "sha256": adapter.sha256_file(path)}

    def write_json(self, path, record):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as handle:
            json.dump(record, handle, sort_keys=True)
        os.chmod(path, 0o600)
        return path

    def make_lead_pin(self):
        path = self.artifact / "lead-pin.json"
        record = {
            "schema": adapter.LEAD_PIN_SCHEMA,
            "status": "LEAD_HEAD_PINNED__FRESH_PREP_REQUIRED",
            "integration_head": HEAD,
            "adapter_sha256": self.worktree["adapter_sha256"],
            "base_head": adapter.CPU_BASE_HEAD,
            "add3_sha256": adapter.ADD3_SHA,
            "add4_sha256": adapter.ADD4_SHA,
            "artifact_root": str(adapter.ARTIFACT_ROOT),
            "envelope_sha256": adapter.ENVELOPE_SHA,
        }
        self.write_json(path, record)
        return path, self.binding(path)

    def make_preparation(self):
        namespace = adapter.capacity_namespace(HEAD)
        pack = adapter.carry_pack_path()
        carrier = adapter.carry_init_path()
        view = namespace / "reference-t2304-seed123"
        meta_path = self.write_json(view / "meta.json", {"max_seq_len": 2304})
        prepare_fixtures.write_private(view / "vocab.json",
                                       (pack / "vocab.json").read_bytes())
        host_log = prepare_fixtures.write_private(
            namespace / "host-preflight-seed123.log", b"host preflight\n")
        dry_log = prepare_fixtures.write_private(
            namespace / "modal-dry-run-seed123.log", b"modal dry run\n")
        argv = [
            str(self.local.MODAL_PYTHON), str(ROOT / "tools/l4_sm89_modal_run.py"),
            "--data-dir", str(pack), "--checkpoint", str(carrier),
            "--expect-head", HEAD, "--eval-only", "--a1-pool",
            "--num-examples", "16", "--seed", "123", "--budget", "600",
        ]
        record = {
            "schema": "pod-arch-l4-capacity-preparation-v2",
            "status": "CPU_PREPARATION_PASS__MODAL_DRY_RUN_ONLY__NO_PROVIDER_CALL",
            "integration_head": HEAD,
            "adapter_sha256": self.worktree["adapter_sha256"],
            "add3_sha256": adapter.ADD3_SHA,
            "add4_sha256": adapter.ADD4_SHA,
            "artifact_root": str(adapter.ARTIFACT_ROOT),
            "namespace": f"runs/{HEAD}/capacity-seed123",
            "namespace_path": str(namespace),
            "namespace_o_excl": True,
            "lead_pin": self.lead_pin,
            "python": str(self.local.MODAL_PYTHON),
            "python_sha256": self.local.MODAL_PYTHON_SHA,
            "seed": 123, "rows": 16, "budget_seconds": 600,
            "provider_calls": 0, "gpu_calls": 0, "training_processes": 0,
            "consumed_artifact_reuse": False,
            "reference": {
                "meta_sha256": adapter.REFERENCE_META_SHA,
                "vocab_sha256": adapter.REFERENCE_VOCAB_SHA,
                "role_image_sha256": adapter.ROLE_IMAGE_SHA,
                "changed_fields": {"max_seq_len": [1024, 2304]},
                "view_path": str(view),
                "derived_meta_sha256": adapter.sha256_file(meta_path),
                "rows_read": 0, "token_rows_copied": 0,
            },
            "carry_forward": copy.deepcopy(self.carry),
            "pack": {
                "path": str(pack), "manifest_sha256": adapter.CARRY_PACK_MANIFEST_SHA,
                "carried_in_place": True, "token_shape": [16, 2304],
                "valid_lengths": {"min": 36, "max": 2304},
                "synthetic": True, "allocation_stress_only": True,
                "quality_evidence": False,
            },
            "carrier": {
                "path": str(carrier), "checkpoint_sha256": adapter.CARRY_INIT_SHA,
                "checkpoint_bytes": adapter.CARRY_INIT_BYTES,
                "carried_in_place": True, "num_params": 3016576,
            },
            "logs": {
                "host_preflight": self.binding(host_log),
                "modal_dry_run": self.binding(dry_log),
            },
            "dry_run": {
                "argv": argv, "argv_sha256": self.local.combined_sha(argv),
                "provider_calls": 0, "apps_submitted": 0,
            },
        }
        self.write_json(namespace / "preparation-seed123.json", record)
        return record

    def make_remote_proposal(self):
        commands = []
        for index in range(4):
            precision = "fp32" if index % 2 == 0 else "bf16"
            command = [
                f"/root/work/{precision}-build/train",
                "--data", "/root/work/data",
                "--time-budget", "90",
                "--max-steps", "200",
                "--strict-seq-len", "--a1-pool",
                "--init-from", "/root/work/data/init_checkpoint.bin",
            ]
            if precision == "bf16":
                command.extend(["--compute-dtype", "bf16"])
            command.extend(["--output", f"/root/work/output/repeat-{index}-{precision}.bin"])
            commands.append(command)
        record = {
            "schema": "pod-arch-l4-remote-training-argv-proposal-v3",
            "status": "FRESH_PROPOSAL__AWAITING_ACTUAL_BUILD_RECOMPUTE",
            "integration_head": HEAD,
            "adapter_sha256": self.worktree["adapter_sha256"],
            "lead_pin": self.lead_pin,
            "envelope_sha256": adapter.ENVELOPE_SHA,
            "add3_sha256": adapter.ADD3_SHA,
            "add4_sha256": adapter.ADD4_SHA,
            "artifact_root": str(adapter.ARTIFACT_ROOT),
            "remote_runner_sha256": self.worktree["remote_runner_sha256"],
            "driver_sha256": adapter.SOURCE_PINS["tools/bf16_matched_driver.py"],
            "commands": commands,
            "commands_sha256": self.local.combined_sha(commands),
            "provider_calls": 0,
            "training_processes": 0,
        }
        path = self.artifact / "remote-proposal.json"
        self.write_json(path, record)
        return path, record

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
                "output_dir": self.preparation["pack"]["path"],
                "eval_only": True, "flock_owner": "gate",
                "dtype_triple": dtype("fp32"),
            }
        run_dir = adapter.training_run_dir(HEAD)
        template = {
            "argv": [
                str(self.local.MODAL_PYTHON), str(ROOT / adapter.ADAPTER_REL),
                "--prepare", "--run-dir", str(run_dir),
                "--review-json", {"bind": "review.path"},
                "--review-sha256", {"bind": "review.sha256"},
            ],
            "run_dir": str(run_dir),
            "mode": "--prepare",
            "adapter_path": str(ROOT / adapter.ADAPTER_REL),
            "review_json_binding": "independent-review-v1.path",
            "review_sha256_binding": "independent-review-v1.sha256",
        }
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
            "remote_command_proposal": self.binding(self.proposal_path),
            "remote_commands": self.proposal["commands"],
            "remote_commands_sha256": self.proposal["commands_sha256"],
            "prepare_template": template,
            "prepare_template_sha256": self.local.combined_sha(template),
            "execute_binding": adapter.UNLOCK_SCHEMA,
            "num_params": self.local.NUM_PARAMS, "token_shape": [1, 1024],
            "valid_lengths": {"min": 36, "max": 618},
            "steps": 200, "processes": 4,
            "matched_group": "arm1-control-matched",
            "matched_init_sha256": self.local.CHECKPOINT_IDENTITY,
            "projected_spend_usd": 0.5,
            "output_dir": str(run_dir),
            "eval_only": False, "flock_owner": "runner",
            "arms": [
                dict(common_arm, dtype_triple=dtype("fp32")),
                dict(common_arm, dtype_triple=dtype("bf16")),
            ],
        }

    def make_matrix(self):
        preparation_path = adapter.capacity_namespace(HEAD) / "preparation-seed123.json"
        return {
            "schema": adapter.MATRIX_SCHEMA,
            "status": "REGISTERED__AWAITING_INDEPENDENT_AND_LEAD_UNLOCK",
            "integration_head": HEAD,
            "envelope_sha256": adapter.ENVELOPE_SHA,
            "add3_sha256": adapter.ADD3_SHA,
            "add4_sha256": adapter.ADD4_SHA,
            "artifact_root": str(adapter.ARTIFACT_ROOT),
            "carry_forward": copy.deepcopy(self.carry),
            "adapter_sha256": self.worktree["adapter_sha256"],
            "support_files": self.worktree["support_files"],
            "run_root": str(adapter.run_root(HEAD)),
            "lead_pin": self.lead_pin,
            "capacity_preparation": self.binding(preparation_path),
            "remote_command_proposal": self.binding(self.proposal_path),
            "remote_commands": self.proposal["commands"],
            "remote_commands_sha256": self.proposal["commands_sha256"],
            "track_usd_cap": 3.0,
            "max_submissions": 6,
            "jobs": [self.make_job("capacity-infer"), self.make_job("bf16-matched-train")],
        }

    def rewrite_preparation(self, record):
        path = adapter.capacity_namespace(HEAD) / "preparation-seed123.json"
        path.write_text(json.dumps(record, sort_keys=True))
        os.chmod(path, 0o600)
        matrix = copy.deepcopy(self.matrix)
        matrix["capacity_preparation"] = self.binding(path)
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
        changed["capacity_preparation"]["sha256"] = "0" * 64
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
        self.assertBlocked("TRAIN_STATIC_PINS", changed)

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

    def test_v2_template_materializes_only_actual_review_identity(self):
        result = adapter.validate_matrix(self.matrix, self.worktree)
        self.assertEqual(result, {"jobs": 2, "projected_spend_usd": 1.0})
        review_path = self.artifact / "actual-independent-review.json"
        review_sha = "a" * 64
        argv = adapter.materialize_prepare_argv(self.matrix, review_path, review_sha)
        self.assertEqual(argv, [
            str(self.local.MODAL_PYTHON), str(ROOT / adapter.ADAPTER_REL),
            "--prepare", "--run-dir", str(adapter.training_run_dir(HEAD)),
            "--review-json", str(review_path), "--review-sha256", review_sha,
        ])
        self.assertNotIn("argv", self.matrix["jobs"][1])
        self.assertNotIn("argv_sha256", self.matrix["jobs"][1])

    def test_missing_invalid_and_placeholder_templates_rejected(self):
        changed = copy.deepcopy(self.matrix)
        del changed["jobs"][1]["prepare_template"]
        self.assertBlocked("TRAIN_TEMPLATE_SCHEMA", changed)
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][1]["argv"] = ["placeholder"]
        changed["jobs"][1]["argv_sha256"] = "0" * 64
        self.assertBlocked("TRAIN_EXECUTE_BINDING", changed)
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][1]["prepare_template"]["argv"][8] = "0" * 64
        changed["jobs"][1]["prepare_template_sha256"] = self.local.combined_sha(
            changed["jobs"][1]["prepare_template"])
        self.assertBlocked("TRAIN_TEMPLATE_PIN", changed)
        changed = copy.deepcopy(self.matrix)
        changed["jobs"][1]["execute_binding"] = "lead-unlock-v2"
        self.assertBlocked("TRAIN_EXECUTE_BINDING", changed)

    def test_base_5f32307_rejects_remote_template_matrix(self):
        source = subprocess.check_output([
            "git", "-C", str(ROOT), "show",
            "5f32307d502eb6c028474d7ea729cf454fff37bc:tools/bf16_l4_envelope_adapter.py",
        ])
        path = self.artifact / "base-5f32307-adapter.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("base_5f32307_adapter", path)
        base = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base)
        with self.assertRaises(base.AdapterFail) as caught:
            base.validate_matrix(self.matrix, self.worktree)
        self.assertIn("MATRIX_SCOPE", str(caught.exception))

    def test_review_binds_exact_matrix_and_support_files(self):
        matrix_path = self.artifact / "matrix.json"
        self.write_json(matrix_path, self.matrix)
        training = self.matrix["jobs"][1]
        review = {
            "envelope_sha256": adapter.ENVELOPE_SHA,
            "add3_sha256": adapter.ADD3_SHA,
            "add4_sha256": adapter.ADD4_SHA,
            "artifact_root": str(adapter.ARTIFACT_ROOT),
            "carry_forward": copy.deepcopy(self.carry),
            "adapter_sha256": self.worktree["adapter_sha256"],
            "support_files": self.worktree["support_files"],
            "matrix_schema": adapter.MATRIX_SCHEMA,
            "matrix_path": str(matrix_path),
            "matrix_sha256": adapter.sha256_file(matrix_path),
            "lead_pin": self.matrix["lead_pin"],
            "capacity_preparation": self.matrix["capacity_preparation"],
            "remote_command_proposal": self.matrix["remote_command_proposal"],
            "remote_commands_sha256": self.matrix["remote_commands_sha256"],
            "prepare_template_sha256": training["prepare_template_sha256"],
            "execute_binding": adapter.UNLOCK_SCHEMA,
        }
        with mock.patch.object(adapter, "PINNED_VALIDATE_REVIEW", return_value=review):
            self.assertIs(adapter.validate_review(matrix_path, "0" * 64, self.worktree), review)
        changed = copy.deepcopy(review)
        changed["matrix_sha256"] = "0" * 64
        with mock.patch.object(adapter, "PINNED_VALIDATE_REVIEW", return_value=changed):
            with self.assertRaises(self.local.Fail) as caught:
                adapter.validate_review(matrix_path, "0" * 64, self.worktree)
        self.assertEqual(caught.exception.code, "REVIEW_MATRIX_SHA")
        changed = copy.deepcopy(review)
        changed["prepare_template_sha256"] = "0" * 64
        with mock.patch.object(adapter, "PINNED_VALIDATE_REVIEW", return_value=changed):
            with self.assertRaises(self.local.Fail) as caught:
                adapter.validate_review(matrix_path, "0" * 64, self.worktree)
        self.assertEqual(caught.exception.code, "REVIEW_V2_BINDINGS")


    def test_add4_root_and_matrix_carry_mismatch_fail_closed(self):
        changed = copy.deepcopy(self.matrix)
        changed["add4_sha256"] = "0" * 64
        self.assertBlocked("MATRIX_SCOPE", changed)
        changed = copy.deepcopy(self.matrix)
        changed["artifact_root"] = str(adapter.OLD_ARTIFACT_ROOT)
        self.assertBlocked("MATRIX_SCOPE", changed)
        changed = copy.deepcopy(self.matrix)
        changed["carry_forward"] = {}
        self.assertBlocked("MATRIX_CARRY_FORWARD", changed)

    def test_carried_pack_content_and_extra_file_stop(self):
        (adapter.carry_pack_path() / "val_tokens.bin").write_bytes(b"tampered")
        self.assertBlocked("CARRY_PACK_FILE_MAP")

    def test_carried_pack_extra_file_stops(self):
        prepare_fixtures.write_private(adapter.carry_pack_path() / "extra.bin", b"extra")
        self.assertBlocked("CARRY_PACK_FILE_MAP")

    def test_carried_pack_mode_and_symlink_stop(self):
        os.chmod(adapter.carry_pack_path() / "val_tokens.bin", 0o644)
        self.assertBlocked("CARRY_FILE_MODE")

    def test_carried_pack_symlink_stops(self):
        path = adapter.carry_pack_path() / "val_tokens.bin"
        path.unlink()
        path.symlink_to(adapter.carry_init_path())
        self.assertBlocked("CARRY_SYMLINK")

    def test_carried_init_mismatch_stops(self):
        adapter.carry_init_path().write_bytes(b"tampered-init")
        self.assertBlocked("CARRY_INIT_MISMATCH")

    def test_candidate_nonzero_call_evidence_stops(self):
        source_path = adapter.carry_preparation_path()
        source = json.loads(source_path.read_text())
        source["provider_calls"] = 1
        source_path.write_text(json.dumps(source, sort_keys=True) + "\n")
        os.chmod(source_path, 0o600)
        with mock.patch.object(adapter, "CARRY_PREPARATION_SHA",
                               adapter.sha256_file(source_path)):
            with self.assertRaises(self.local.Fail) as caught:
                adapter._validate_source_records()
        self.assertEqual(caught.exception.code, "CARRY_SOURCE_PREPARATION_SCOPE")

    def test_review_carry_mismatch_stops(self):
        matrix_path = self.artifact / "matrix-carry-review.json"
        self.write_json(matrix_path, self.matrix)
        review = {
            "envelope_sha256": adapter.ENVELOPE_SHA,
            "add3_sha256": adapter.ADD3_SHA,
            "add4_sha256": adapter.ADD4_SHA,
            "artifact_root": str(adapter.ARTIFACT_ROOT),
            "carry_forward": {},
            "adapter_sha256": self.worktree["adapter_sha256"],
            "support_files": self.worktree["support_files"],
            "matrix_schema": adapter.MATRIX_SCHEMA,
            "matrix_path": str(matrix_path),
            "matrix_sha256": adapter.sha256_file(matrix_path),
            "lead_pin": self.matrix["lead_pin"],
            "capacity_preparation": self.matrix["capacity_preparation"],
            "remote_command_proposal": self.matrix["remote_command_proposal"],
            "remote_commands_sha256": self.matrix["remote_commands_sha256"],
            "prepare_template_sha256": self.matrix["jobs"][1]["prepare_template_sha256"],
            "execute_binding": adapter.UNLOCK_SCHEMA,
        }
        with mock.patch.object(adapter, "PINNED_VALIDATE_REVIEW", return_value=review):
            with self.assertRaises(self.local.Fail) as caught:
                adapter.validate_review(matrix_path, "0" * 64, self.worktree)
        self.assertEqual(caught.exception.code, "REVIEW_V2_BINDINGS")


class Add4AuthorityPinTests(unittest.TestCase):
    def test_hardcoded_pins_match_actual_add4_record(self):
        add4 = json.loads(adapter.ADD4_PATH.read_text())
        self.assertEqual(adapter.sha256_file(adapter.ADD4_PATH), adapter.ADD4_SHA)
        amendment = add4["artifact_root_amendment"]
        self.assertEqual(str(adapter.ARTIFACT_ROOT),
                         amendment["approved_root_for_next_new_head_only"])
        self.assertEqual(str(adapter.OLD_ARTIFACT_ROOT), amendment["old_root"])
        artifacts = add4["verified_candidate_artifacts"]
        self.assertEqual(adapter.CARRY_PREPARATION_SHA, artifacts["preparation"]["sha256"])
        self.assertEqual(adapter.CARRY_BINDING_SHA, artifacts["binding"]["sha256"])
        self.assertEqual(adapter.CARRY_BINDING_RECORD_REL, artifacts["binding"]["path"])
        self.assertEqual(adapter.OLD_PREPARATION_SHA, artifacts["old_preparation"]["sha256"])
        observed = artifacts["observed_candidate_state"]
        self.assertEqual(adapter.CARRY_PACK_MANIFEST_SHA, observed["pack_manifest_sha256"])
        self.assertEqual(adapter.CARRY_INIT_SHA, observed["init_checkpoint_sha256"])
        self.assertEqual(observed["provider_calls"], 0)
        self.assertEqual(observed["gpu_calls"], 0)
        self.assertEqual(observed["training_processes"], 0)
        self.assertIs(observed["consumed_artifact_reuse"], False)


class TwoPhaseGateTests(unittest.TestCase):
    """Exercise the real two-phase gate with zero real Modal/provider calls."""

    @classmethod
    def setUpClass(cls):
        cls.local = adapter.install()
        cls.pinned_review = adapter.PINNED_VALIDATE_REVIEW

    def setUp(self):
        self.fixture = EnvelopeAdapterTests(methodName="test_valid_two_job_matrix")
        self.fixture.local = self.local
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.f = self.fixture
        self.artifact = self.f.artifact
        self.matrix = self.f.matrix
        self.worktree = dict(self.f.worktree)
        for key, relative in (
            ("local_runner_sha256", self.local.LOCAL_REL),
            ("remote_runner_sha256", self.local.REMOTE_REL),
            ("local_test_sha256", self.local.LOCAL_TEST_REL),
            ("accounting_module_sha256", self.local.ACCOUNTING_REL),
            ("accounting_test_sha256", self.local.ACCOUNTING_TEST_REL),
        ):
            self.worktree[key] = adapter.sha256_file(ROOT / relative)
        self.authority = {
            "source_file_maps": {"fp32": {}, "bf16": {}},
            "manifest": {"files": {}},
        }
        adapter.ACTIVE_REVIEW = None
        adapter.ACTIVE_MATRIX = None
        self.addCleanup(self._clear_active)

    def _clear_active(self):
        adapter.ACTIVE_REVIEW = None
        adapter.ACTIVE_MATRIX = None

    def gate_patches(self, events=None):
        stack = contextlib.ExitStack()
        for module in (adapter, self.local):
            stack.enter_context(mock.patch.object(
                module, "validate_worktree", return_value=self.worktree))
            stack.enter_context(mock.patch.object(
                module, "validate_authority", return_value=self.authority))
        stack.enter_context(mock.patch.object(
            sys, "executable", str(self.local.MODAL_PYTHON)))
        if events is not None:
            def reviewed(path, expected_sha, worktree):
                events.append("independent-review")
                return type(self).pinned_review(path, expected_sha, worktree)
            stack.enter_context(mock.patch.object(
                adapter, "PINNED_VALIDATE_REVIEW", side_effect=reviewed))
        return stack

    def make_review(self):
        matrix_path = self.artifact / "matrix-v2.json"
        self.f.write_json(matrix_path, self.matrix)
        training = self.matrix["jobs"][1]
        files = {
            self.local.LOCAL_REL: self.worktree["local_runner_sha256"],
            self.local.REMOTE_REL: self.worktree["remote_runner_sha256"],
            self.local.LOCAL_TEST_REL: self.worktree["local_test_sha256"],
            self.local.ACCOUNTING_REL: self.worktree["accounting_module_sha256"],
            self.local.ACCOUNTING_TEST_REL: self.worktree["accounting_test_sha256"],
            self.local.MATCHER_REL: self.local.MATCHER_SHA,
            self.local.MATCHER_TEST_REL: self.local.MATCHER_TEST_SHA,
            self.local.DRIVER_REL: self.local.DRIVER_SHA,
            self.local.PINNED_REL: self.local.PINNED_RUNNER_SHA,
            self.local.PROPOSAL_DOC_REL: self.local.PROPOSAL_DOC_SHA,
        }
        review = {
            "schema": self.local.REVIEW_SCHEMA,
            "verdict": "PASS",
            "independent": True,
            "integration_head": HEAD,
            "worktree": str(ROOT),
            "ruling_sha256": self.local.RULING_SHA,
            "accounting_ruling_sha256": self.local.ACCOUNTING_RULING_SHA,
            "admission_amendment_sha256": self.local.ADMISSION_AMENDMENT_SHA,
            "files": files,
            "provider_calls": 0,
            "training_processes": 0,
            "envelope_sha256": adapter.ENVELOPE_SHA,
            "add3_sha256": adapter.ADD3_SHA,
            "add4_sha256": adapter.ADD4_SHA,
            "artifact_root": str(adapter.ARTIFACT_ROOT),
            "carry_forward": copy.deepcopy(self.matrix["carry_forward"]),
            "adapter_sha256": self.worktree["adapter_sha256"],
            "support_files": self.worktree["support_files"],
            "matrix_schema": adapter.MATRIX_SCHEMA,
            "matrix_path": str(matrix_path),
            "matrix_sha256": adapter.sha256_file(matrix_path),
            "lead_pin": self.matrix["lead_pin"],
            "capacity_preparation": self.matrix["capacity_preparation"],
            "remote_command_proposal": self.matrix["remote_command_proposal"],
            "remote_commands_sha256": self.matrix["remote_commands_sha256"],
            "prepare_template_sha256": training["prepare_template_sha256"],
            "execute_binding": adapter.UNLOCK_SCHEMA,
        }
        review_path = self.artifact / "independent-review.json"
        self.f.write_json(review_path, review)
        return matrix_path, review_path, review, adapter.sha256_file(review_path)

    def build_prepared(self, events=None):
        matrix_path, review_path, review, review_sha = self.make_review()
        runs_root = adapter.ARTIFACT_ROOT / "runs"
        run_root = adapter.run_root(HEAD)
        for path in (runs_root, run_root):
            if path.exists():
                os.chmod(path, 0o700)
            else:
                self.local.private_dir(path)
        prepare_args = adapter.materialize_prepare_argv(
            self.matrix, review_path, review_sha)
        prepare_script_args = prepare_args[2:]
        run_dir = adapter.training_run_dir(HEAD)
        commands = self.matrix["remote_commands"]
        commands_sha = self.matrix["remote_commands_sha256"]

        def build_package(actual_run_dir, worktree, authority, actual_review_sha):
            if events is not None:
                events.append("cpu-prepare")
            actual_run_dir = Path(actual_run_dir)
            self.local.private_dir(actual_run_dir)
            evidence = {
                "schema": "bf16-modal-evidence-v1",
                "integration_head": HEAD,
                "review_sha256": actual_review_sha,
                "expected_training_argv": commands,
                "expected_training_argv_sha256": commands_sha,
            }
            evidence_path = actual_run_dir / "evidence.json"
            self.local.atomic_json(evidence_path, evidence)
            package_path = actual_run_dir / "package.tar.gz"
            package_bytes = b"hermetic CPU package; no provider content\n"
            self.local.private_file(package_path, package_bytes)
            return {
                "evidence_path": evidence_path,
                "evidence_sha256": adapter.sha256_file(evidence_path),
                "evidence": evidence,
                "tarball": package_path,
                "tarball_sha256": adapter.sha256_file(package_path),
                "tarball_bytes": len(package_bytes),
                "package_files_sha256": self.local.combined_sha({}),
            }

        def modal_sdk():
            if events is not None:
                events.append("modal-sdk-mock")
            return mock.Mock(name="modal-sdk-mock")

        with self.gate_patches(events), \
                mock.patch.object(sys, "argv", [str(ROOT / adapter.ADAPTER_REL), *prepare_script_args]), \
                mock.patch.object(self.local, "build_package", side_effect=build_package), \
                mock.patch.object(self.local, "validate_modal_python", side_effect=modal_sdk), \
                contextlib.redirect_stdout(io.StringIO()):
            result = adapter.prepare_main(prepare_script_args)
        self.assertEqual(result, 0)

        prepare_path = adapter.prepare_record_path(run_dir)
        prepare_record = json.loads(prepare_path.read_text())
        launch_path = run_dir / "launch.json"
        launch = json.loads(launch_path.read_text())
        payload = launch["payload"]
        payload_sha = self.local.combined_sha(payload)
        execute_args = ["--execute", "--launch", str(launch_path),
                        "--launch-sha256", payload_sha]
        with mock.patch.object(sys, "argv", [str(ROOT / adapter.ADAPTER_REL), *execute_args]), \
                mock.patch.object(sys, "executable", str(self.local.MODAL_PYTHON)):
            execute_argv = self.local.full_shell_argv(execute_args)
        self.assertEqual(launch["execute_argv"], execute_argv)

        unlock = {
            "schema": adapter.UNLOCK_SCHEMA,
            "status": "LEAD_UNLOCKED__EXECUTE_REHASH_REQUIRED",
            "lead": "lead",
            "integration_head": HEAD,
            "adapter_sha256": self.worktree["adapter_sha256"],
            "envelope_sha256": adapter.ENVELOPE_SHA,
            "add3_sha256": adapter.ADD3_SHA,
            "add4_sha256": adapter.ADD4_SHA,
            "artifact_root": str(adapter.ARTIFACT_ROOT),
            "lead_pin": self.matrix["lead_pin"],
            "matrix_path": str(matrix_path),
            "matrix_sha256": adapter.sha256_file(matrix_path),
            "carry_forward": copy.deepcopy(self.matrix["carry_forward"]),
            "review": dict(self.f.binding(review_path), **adapter._file_stat(review_path)),
            "prepare": {
                "record_path": str(prepare_path),
                "record_sha256": adapter.sha256_file(prepare_path),
                "argv": prepare_record["argv"],
                "argv_sha256": prepare_record["argv_sha256"],
            },
            "preexec": {
                "path": payload["preexec_path"],
                "sha256": payload["preexec_sha256"],
            },
            "package": {
                "path": payload["package_path"],
                "sha256": payload["package_sha256"],
                "bytes": payload["package_bytes"],
            },
            "evidence": {
                "path": payload["evidence_path"],
                "sha256": payload["evidence_sha256"],
            },
            "launch": dict({
                "path": str(launch_path),
                "file_sha256": adapter.sha256_file(launch_path),
                "payload_sha256": payload_sha,
            }, **adapter._file_stat(launch_path)),
            "execute": {
                "argv": execute_argv,
                "argv_sha256": self.local.combined_sha(execute_argv),
            },
            "built_remote_commands": {
                "commands": commands,
                "commands_sha256": commands_sha,
            },
        }
        unlock_path = self.artifact / "lead-unlock.json"
        self.f.write_json(unlock_path, unlock)
        if events is not None:
            events.append("lead-unlock")
        return {
            "matrix_path": matrix_path,
            "review_path": review_path,
            "review": review,
            "review_sha": review_sha,
            "prepare_args": prepare_args,
            "prepare_script_args": prepare_script_args,
            "prepare_path": prepare_path,
            "run_dir": run_dir,
            "launch_path": launch_path,
            "launch": launch,
            "payload": payload,
            "payload_sha": payload_sha,
            "execute_args": execute_args,
            "execute_argv": execute_argv,
            "unlock_path": unlock_path,
            "unlock": unlock,
            "unlock_sha": adapter.sha256_file(unlock_path),
        }

    def rewrite_unlock(self, context, mutate, refresh=True):
        record = copy.deepcopy(context["unlock"])
        mutate(record)
        context["unlock_path"].write_text(json.dumps(record, sort_keys=True) + "\n")
        os.chmod(context["unlock_path"], 0o600)
        context["unlock"] = record
        if refresh:
            context["unlock_sha"] = adapter.sha256_file(context["unlock_path"])

    def execute_patches(self, context, events=None, main_side_effect=None):
        stack = contextlib.ExitStack()
        stack.enter_context(self.gate_patches(events))
        stack.enter_context(mock.patch.object(
            sys, "argv", [str(ROOT / adapter.ADAPTER_REL), *context["execute_args"]]))
        stack.enter_context(mock.patch.dict(os.environ, {
            adapter.UNLOCK_PATH_ENV: str(context["unlock_path"]),
            adapter.UNLOCK_SHA_ENV: context["unlock_sha"],
        }, clear=False))
        modal = stack.enter_context(mock.patch.object(
            self.local, "validate_modal_python", return_value=mock.Mock()))
        main = stack.enter_context(mock.patch.object(
            self.local, "main", side_effect=main_side_effect))
        return stack, modal, main

    def assert_execute_blocked(self, context, code):
        stack, modal, main = self.execute_patches(context)
        with stack:
            with self.assertRaises(self.local.Fail) as caught:
                adapter.execute_main(context["execute_args"])
            self.assertEqual(caught.exception.code, code)
            modal.assert_not_called()
            main.assert_not_called()

    def test_prepare_without_independent_review_stops_before_modal(self):
        missing = self.artifact / "missing-review.json"
        args = adapter.materialize_prepare_argv(self.matrix, missing, "0" * 64)[2:]
        with self.gate_patches(), \
                mock.patch.object(sys, "argv", [str(ROOT / adapter.ADAPTER_REL), *args]), \
                mock.patch.object(self.local, "validate_modal_python") as modal, \
                mock.patch.object(self.local, "main") as main:
            with self.assertRaises(self.local.Fail) as caught:
                adapter.prepare_main(args)
            self.assertEqual(caught.exception.code, "REVIEW_SHA")
            modal.assert_not_called()
            main.assert_not_called()

    def test_execute_without_lead_unlock_stops_before_modal(self):
        args = ["--execute", "--launch", str(self.artifact / "launch.json"),
                "--launch-sha256", "0" * 64]
        with self.gate_patches(), \
                mock.patch.object(sys, "argv", [str(ROOT / adapter.ADAPTER_REL), *args]), \
                mock.patch.dict(os.environ, {
                    adapter.UNLOCK_PATH_ENV: "", adapter.UNLOCK_SHA_ENV: ""}, clear=False), \
                mock.patch.object(self.local, "validate_modal_python") as modal, \
                mock.patch.object(self.local, "main") as main:
            with self.assertRaises(self.local.Fail) as caught:
                adapter.execute_main(args)
            self.assertEqual(caught.exception.code, "LEAD_UNLOCK_MISSING")
            modal.assert_not_called()
            main.assert_not_called()

    def assert_mismatch_blocked(self, code, mutate):
        context = self.build_prepared()
        self.rewrite_unlock(context, mutate)
        self.assert_execute_blocked(context, code)

    def test_review_sha_mismatch_stops(self):
        self.assert_mismatch_blocked(
            "REVIEW_SHA", lambda record: record["review"].update(sha256="0" * 64))

    def test_prepare_argv_mismatch_stops(self):
        self.assert_mismatch_blocked(
            "LEAD_UNLOCK_PREPARE_IDENTITY",
            lambda record: record["prepare"].update(argv=["stale"]))

    def test_launch_sha_mismatch_stops(self):
        self.assert_mismatch_blocked(
            "LEAD_UNLOCK_LAUNCH_FILE_SHA",
            lambda record: record["launch"].update(file_sha256="0" * 64))

    def test_execute_argv_mismatch_stops(self):
        self.assert_mismatch_blocked(
            "LEAD_UNLOCK_EXECUTE_ARGV",
            lambda record: record["execute"].update(argv=["stale"]))

    def test_launch_inode_mismatch_stops(self):
        self.assert_mismatch_blocked(
            "LEAD_UNLOCK_LAUNCH_INODE",
            lambda record: record["launch"].update(inode=record["launch"]["inode"] + 1))

    def test_built_command_mismatch_stops(self):
        self.assert_mismatch_blocked(
            "LEAD_UNLOCK_BUILT_COMMAND_MISMATCH",
            lambda record: record["built_remote_commands"].update(commands=[["stale"]]))

    def test_unlock_carry_forward_mismatch_stops(self):
        self.assert_mismatch_blocked(
            "LEAD_UNLOCK_MATRIX", lambda record: record.update(carry_forward={}))

    def test_stale_unlock_stops(self):
        context = self.build_prepared()
        self.rewrite_unlock(
            context, lambda record: record.update(status="STALE"), refresh=False)
        self.assert_execute_blocked(context, "LEAD_UNLOCK_SHA")

    def test_consumed_marker_replay_stops(self):
        context = self.build_prepared()
        stack, modal, main = self.execute_patches(context, main_side_effect=lambda args: 0)
        with stack:
            self.assertEqual(adapter.execute_main(context["execute_args"]), 0)
            self.assertEqual(main.call_count, 1)
        self.assertTrue((context["run_dir"] / "execute-gate-consumed.json").is_file())
        self.assert_execute_blocked(context, "EXECUTE_GATE_CONSUMED")

    def test_preparation_replay_and_run_dir_reuse_stop(self):
        context = self.build_prepared()
        with self.gate_patches(), \
                mock.patch.object(sys, "argv", [
                    str(ROOT / adapter.ADAPTER_REL), *context["prepare_script_args"]]), \
                mock.patch.object(self.local, "validate_modal_python") as modal, \
                mock.patch.object(self.local, "main") as main:
            with self.assertRaises(self.local.Fail) as caught:
                adapter.prepare_main(context["prepare_script_args"])
            self.assertEqual(caught.exception.code, "PREPARE_RUN_NAMESPACE")
            modal.assert_not_called()
            main.assert_not_called()

    def test_hermetic_success_order_and_zero_provider_calls(self):
        events = []
        context = self.build_prepared(events)
        consumed = context["run_dir"] / "execute-gate-consumed.json"
        provider_calls = []

        def execute_boundary(args):
            self.assertTrue(consumed.is_file())
            events.append("execute-gate-pass")
            self.local.validate_modal_python()
            provider_calls.append("mocked-boundary-only")
            events.append("execute-main-mock")
            return 0

        stack, modal, main = self.execute_patches(
            context, events, main_side_effect=execute_boundary)
        with stack, mock.patch.object(
                self.local, "Launcher",
                side_effect=AssertionError("real provider launcher forbidden")):
            self.assertEqual(adapter.execute_main(context["execute_args"]), 0)
        self.assertEqual(events[0], "independent-review")
        self.assertLess(events.index("independent-review"), events.index("cpu-prepare"))
        self.assertLess(events.index("cpu-prepare"), events.index("lead-unlock"))
        self.assertLess(events.index("lead-unlock"), events.index("execute-gate-pass"))
        self.assertEqual(provider_calls, ["mocked-boundary-only"])
        self.assertEqual(main.call_count, 1)
        self.assertEqual(modal.call_count, 1)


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
