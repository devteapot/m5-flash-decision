#!/usr/bin/env python3
"""Offline add4 preparation tests; no provider or real data writes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import l4_integration_prepare as prepare  # noqa: E402
import l4_sm89_make_synthetic as synthetic  # noqa: E402

HEAD = "a" * 40


def write_private(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
    os.chmod(path, 0o600)
    return path


def write_json(path, record):
    return write_private(path, (json.dumps(record, sort_keys=True) + "\n").encode())


class PrivateOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_private_file_modes_oexcl_and_symlink_refusal(self):
        directory = prepare.private_dir(self.root / "private")
        output = prepare.private_file(directory / "record.json", b"{}\n")
        self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
        with self.assertRaisesRegex(RuntimeError, "OUTPUT_EXISTS"):
            prepare.private_file(output, b"replacement")
        link = directory / "link"
        link.symlink_to(output)
        with self.assertRaisesRegex(RuntimeError, "OUTPUT_EXISTS"):
            prepare.private_file(link, b"replacement")

    def test_existing_private_dir_mode_is_enforced(self):
        directory = self.root / "mode"
        directory.mkdir(mode=0o755)
        os.chmod(directory, 0o755)
        with self.assertRaisesRegex(RuntimeError, "PRIVATE_DIR_INVALID"):
            prepare.private_dir(directory)
        os.chmod(directory, 0o700)
        self.assertEqual(prepare.private_dir(directory), directory)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.artifact = self.root / "artifact"
        self.old_artifact = self.root / "old-artifact"
        self.artifact.mkdir(mode=0o700)
        self.old_artifact.mkdir(mode=0o700)
        self.reference = self.root / "reference"
        self.pack = self.artifact / "capacity-t2304-seed123"
        self.carrier = self.artifact / "init-t2304-seed123.bin"
        self.preparation = self.artifact / "preparation.json"
        self.dry_log = self.artifact / "dry.log"
        self.host_log = self.artifact / "host.log"
        self.binding_path = self.root / "candidate-binding.json"
        patches = {
            "ARTIFACT_ROOT": self.artifact,
            "OLD_ARTIFACT_ROOT": self.old_artifact,
            "NAMESPACE_ROOT": self.artifact,
            "REFERENCE": self.reference,
            "REFERENCE_VIEW": self.artifact / "view",
            "PACK": self.pack,
            "CARRIER": self.carrier,
            "PREPARATION": self.preparation,
            "DRY_RUN_LOG": self.dry_log,
            "HOST_LOG": self.host_log,
            "CARRY_BINDING_PATH": self.binding_path,
        }
        for name, value in patches.items():
            patcher = mock.patch.object(prepare, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.make_carry_fixture()

    def _patch(self, name, value):
        patcher = mock.patch.object(prepare, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_carry_fixture(self):
        self.pack.mkdir(mode=0o700)
        vocab_sha = hashlib.sha256(b"vocab\n").hexdigest()
        role_sha = "r" * 64
        identity_sha = "c" * 64
        self._patch("REFERENCE_VOCAB_SHA", vocab_sha)
        self._patch("ROLE_IMAGE_SHA", role_sha)
        self._patch("CARRY_CHECKPOINT_IDENTITY_SHA", identity_sha)
        contents = {
            "meta.json": b"{}\n",
            "vocab.json": b"vocab\n",
            "val_tokens.bin": b"tokens",
            "val_len.bin": b"lengths",
            "val_k.bin": b"ks",
        }
        files = {}
        for name, data in contents.items():
            path = write_private(self.pack / name, data)
            files[name] = {"sha256": prepare.sha256_file(path), "bytes": len(data)}
        manifest = {
            "schema": "l4-sm89-synthetic-pack-v1", "aggregate_only": True,
            "synthetic": True, "allocation_stress_only": True, "quality_evidence": False,
            "seed": 123, "split": "val", "rows": 16,
            "T": synthetic.ARM2.t, "V": synthetic.ARM2.vocab_size,
            "K": synthetic.ARM2.k_max, "token_shape": [16, synthetic.ARM2.t],
            "len_min": 36, "len_max": synthetic.ARM2.t,
            "over_T": 0, "missing_decides": 0,
            "vocab_sha256": vocab_sha, "role_image_sha256": role_sha,
            "checkpoint_identity_sha256": identity_sha, "files": files,
        }
        manifest_path = write_json(self.pack / "manifest.json", manifest)
        self.manifest = manifest
        self._patch("CARRY_PACK_MANIFEST_SHA", prepare.sha256_file(manifest_path))
        init = write_private(self.carrier, b"carried-init")
        self._patch("CARRY_INIT_SHA", prepare.sha256_file(init))
        self._patch("CARRY_INIT_BYTES", len(b"carried-init"))
        old_prep = write_json(self.old_artifact / "preparation-seed123.json", {"old": True})
        self._patch("OLD_PREPARATION_SHA", prepare.sha256_file(old_prep))
        source = {
            "schema": "pod-arch-l4-capacity-preparation-v1",
            "status": "CPU_PREPARATION_PASS__MODAL_DRY_RUN_ONLY__NO_PROVIDER_CALL",
            "integration_head": prepare.CPU_BASE_HEAD,
            "provider_calls": 0, "gpu_calls": 0, "training_processes": 0,
            "consumed_artifact_reuse": False,
            "pack": {"path": str(self.pack), "manifest_sha256": prepare.CARRY_PACK_MANIFEST_SHA,
                     "token_shape": [16, 2304], "synthetic": True,
                     "allocation_stress_only": True, "quality_evidence": False},
            "carrier": {"checkpoint_sha256": prepare.CARRY_INIT_SHA,
                        "checkpoint_bytes": prepare.CARRY_INIT_BYTES},
        }
        source_path = write_json(self.artifact / "preparation-seed123.json", source)
        self.source = source
        self._patch("CARRY_PREPARATION_SHA", prepare.sha256_file(source_path))
        binding = {
            "schema": "pod-arch-l4-fresh-preparation-binding-v1",
            "integration_head": prepare.CPU_BASE_HEAD,
            "artifact_root": str(self.artifact),
            "preparation_path": str(source_path),
            "preparation_sha256": prepare.CARRY_PREPARATION_SHA,
            "pack_path": str(self.pack),
            "pack_manifest_sha256": prepare.CARRY_PACK_MANIFEST_SHA,
            "carrier_path": str(self.carrier), "carrier_sha256": prepare.CARRY_INIT_SHA,
            "provider_calls": 0, "gpu_calls": 0, "training_processes": 0,
            "stale_preparation": {"path": str(old_prep),
                                  "sha256": prepare.OLD_PREPARATION_SHA,
                                  "preserved_unchanged": True, "reused": False},
        }
        binding_path = write_json(self.binding_path, binding)
        self.binding = binding
        self._patch("CARRY_BINDING_SHA", prepare.sha256_file(binding_path))

    def verify(self):
        with mock.patch.object(prepare, "load_add4_authority", return_value={}):
            return prepare.verify_carry_forward()

    def make_lead_pin(self, adapter_sha=None):
        adapter_sha = adapter_sha or prepare.sha256_file(ROOT / prepare.ADAPTER_REL)
        path = self.root / "lead-pin.json"
        record = {
            "schema": prepare.LEAD_PIN_SCHEMA,
            "status": "LEAD_HEAD_PINNED__FRESH_PREP_REQUIRED",
            "integration_head": HEAD, "adapter_sha256": adapter_sha,
            "base_head": prepare.CPU_BASE_HEAD, "add3_sha256": prepare.ADD3_SHA,
            "add4_sha256": prepare.ADD4_SHA, "artifact_root": str(self.artifact),
            "envelope_sha256": prepare.ENVELOPE_SHA,
        }
        write_json(path, record)
        return path, prepare.sha256_file(path), adapter_sha

    def main_args(self, pin_path, pin_sha, adapter_sha, namespace=None):
        return ["--expect-head", HEAD, "--expect-adapter-sha256", adapter_sha,
                "--namespace", namespace or f"runs/{HEAD}/capacity-seed123",
                "--lead-pin-json", str(pin_path), "--lead-pin-sha256", pin_sha]

    def fake_clean_git(self, *args):
        if args == ("rev-parse", "HEAD"):
            return HEAD
        if args == ("status", "--porcelain", "--untracked-files=all"):
            return ""
        raise AssertionError(args)

    def test_verify_carry_forward_and_unchanged_pass(self):
        carry, manifest = self.verify()
        self.assertEqual(carry["schema"], prepare.CARRY_SCHEMA)
        self.assertEqual(len(carry["pack"]["files"]), 6)
        self.assertEqual(carry["init_checkpoint"]["bytes"], len(b"carried-init"))
        self.assertEqual(manifest["token_shape"], [16, 2304])
        prepare.require_carry_unchanged(carry)

    def test_pack_content_and_extra_file_tamper_refused(self):
        (self.pack / "val_tokens.bin").write_bytes(b"tampered")
        with self.assertRaisesRegex(RuntimeError, "CARRY_MANIFEST_CONTENT"):
            self.verify()

    def test_pack_extra_file_refused(self):
        write_private(self.pack / "extra.bin", b"extra")
        with self.assertRaisesRegex(RuntimeError, "CARRY_MANIFEST_CONTENT"):
            self.verify()

    def test_pack_mode_and_symlink_refused(self):
        os.chmod(self.pack / "val_tokens.bin", 0o644)
        with self.assertRaisesRegex(RuntimeError, "CARRY_FILE_MODE"):
            self.verify()

    def test_pack_symlink_refused(self):
        (self.pack / "val_tokens.bin").unlink()
        (self.pack / "val_tokens.bin").symlink_to(self.carrier)
        with self.assertRaisesRegex(RuntimeError, "CARRY_SYMLINK"):
            self.verify()

    def test_init_mismatch_refused(self):
        self.carrier.write_bytes(b"tampered-init")
        with self.assertRaisesRegex(RuntimeError, "CARRY_INIT_MISMATCH"):
            self.verify()

    def test_candidate_nonzero_call_refused(self):
        self.source["provider_calls"] = 1
        path = self.artifact / "preparation-seed123.json"
        path.write_text(json.dumps(self.source, sort_keys=True) + "\n")
        os.chmod(path, 0o600)
        self._patch("CARRY_PREPARATION_SHA", prepare.sha256_file(path))
        with self.assertRaisesRegex(RuntimeError, "CARRY_SOURCE_PREPARATION_SCOPE"):
            self.verify()

    def test_post_preflight_mutation_refused(self):
        carry, _ = self.verify()
        self.carrier.write_bytes(b"changed-after-preflight")
        with self.assertRaisesRegex(RuntimeError, "CARRY_CHANGED"):
            prepare.require_carry_unchanged(carry)

    def test_configure_namespace_is_oexcl_and_refuses_reuse(self):
        pin_path, pin_sha, adapter_sha = self.make_lead_pin()
        with mock.patch.object(prepare, "load_add4_authority", return_value={}):
            binding = prepare.configure_namespace(
                HEAD, adapter_sha, f"runs/{HEAD}/capacity-seed123", pin_path, pin_sha)
            namespace = self.artifact / "runs" / HEAD / "capacity-seed123"
            self.assertEqual(prepare.NAMESPACE_ROOT, namespace)
            self.assertEqual(prepare.PACK, self.pack)
            self.assertEqual(prepare.CARRIER, self.carrier)
            self.assertEqual(binding, {"path": str(pin_path), "sha256": pin_sha})
            with self.assertRaisesRegex(RuntimeError, "NAMESPACE_EXISTS"):
                prepare.configure_namespace(
                    HEAD, adapter_sha, f"runs/{HEAD}/capacity-seed123", pin_path, pin_sha)

    def test_namespace_mismatch_and_bad_pin_fail_before_creation(self):
        pin_path, pin_sha, adapter_sha = self.make_lead_pin()
        with mock.patch.object(prepare, "load_add4_authority", return_value={}):
            with self.assertRaisesRegex(RuntimeError, "NAMESPACE_MISMATCH"):
                prepare.configure_namespace(HEAD, adapter_sha, "runs/other", pin_path, pin_sha)
            self.assertFalse((self.artifact / "runs").exists())
            with self.assertRaisesRegex(RuntimeError, "ADAPTER_SHA"):
                prepare.configure_namespace(
                    HEAD, "0" * 64, f"runs/{HEAD}/capacity-seed123", pin_path, pin_sha)
            self.assertFalse((self.artifact / "runs").exists())

    def test_main_refuses_existing_namespace_before_outputs(self):
        pin_path, pin_sha, adapter_sha = self.make_lead_pin()
        namespace = self.artifact / "runs" / HEAD / "capacity-seed123"
        namespace.mkdir(parents=True, mode=0o700)
        os.chmod(namespace.parent, 0o700)
        os.chmod(namespace.parent.parent, 0o700)
        sentinel = namespace / "sentinel"
        sentinel.write_bytes(b"preserved")
        with mock.patch.object(prepare, "PYTHON", Path(sys.executable).resolve()), \
                mock.patch.object(prepare, "load_add4_authority", return_value={}), \
                mock.patch.object(prepare, "git_output", side_effect=self.fake_clean_git), \
                mock.patch.object(prepare, "verify_carry_forward") as verify:
            with self.assertRaisesRegex(RuntimeError, "NAMESPACE_EXISTS"):
                prepare.main(self.main_args(pin_path, pin_sha, adapter_sha))
        verify.assert_not_called()
        self.assertEqual(sentinel.read_bytes(), b"preserved")

    def test_main_writes_add4_carry_record_and_fresh_logs(self):
        pin_path, pin_sha, adapter_sha = self.make_lead_pin()
        carry, manifest = self.verify()
        write_private(self.host_log, b"host\n")
        write_private(self.dry_log, b"dry\n")
        carrier = {"path": str(self.carrier), "carried_in_place": True,
                   "checkpoint_sha256": prepare.CARRY_INIT_SHA,
                   "checkpoint_bytes": prepare.CARRY_INIT_BYTES, "num_params": 3016576}
        reference = {"view_path": str(self.artifact / "view"),
                     "derived_meta_sha256": "4" * 64}
        dry = {"argv": ["python", "dry"], "argv_sha256": "3" * 64,
               "provider_calls": 0, "apps_submitted": 0}
        with mock.patch.object(prepare, "PYTHON", Path(sys.executable).resolve()), \
                mock.patch.object(prepare, "git_output", side_effect=self.fake_clean_git), \
                mock.patch.object(prepare, "configure_namespace",
                                  return_value={"path": str(pin_path), "sha256": pin_sha}), \
                mock.patch.object(prepare, "verify_carry_forward",
                                  return_value=(carry, manifest)), \
                mock.patch.object(prepare, "write_reference_view", return_value=reference), \
                mock.patch.object(prepare, "preflight_carried", return_value=carrier), \
                mock.patch.object(prepare, "dry_run", return_value=dry), \
                mock.patch.object(prepare, "require_carry_unchanged"):
            self.assertEqual(prepare.main(self.main_args(pin_path, pin_sha, adapter_sha)), 0)
        record = json.loads(self.preparation.read_text())
        self.assertEqual(record["schema"], "pod-arch-l4-capacity-preparation-v2")
        self.assertEqual(record["add4_sha256"], prepare.ADD4_SHA)
        self.assertEqual(record["artifact_root"], str(self.artifact))
        self.assertEqual(record["carry_forward"], carry)
        self.assertTrue(record["pack"]["carried_in_place"])
        self.assertTrue(record["carrier"]["carried_in_place"])
        self.assertEqual(record["logs"]["host_preflight"]["sha256"],
                         prepare.sha256_file(self.host_log))
        self.assertEqual(record["logs"]["modal_dry_run"]["sha256"],
                         prepare.sha256_file(self.dry_log))
        self.assertEqual(record["provider_calls"], 0)
        self.assertIs(record["consumed_artifact_reuse"], False)

    def test_dry_run_has_no_execute_and_requires_marker(self):
        completed = subprocess.CompletedProcess(
            [], 0, stdout=b"MODAL_DRY_RUN_OK provider=modal gpu=L4 budget=600\nno app submitted\n",
            stderr=b"")
        with mock.patch.object(prepare, "PYTHON", Path("/python")), \
                mock.patch.object(prepare, "run_argv", return_value=completed) as run:
            result = prepare.dry_run(HEAD)
        self.assertNotIn("--execute", result["argv"])
        self.assertEqual(result["argv"][-2:], ["--budget", "600"])
        self.assertEqual(result["provider_calls"], 0)
        self.assertEqual(result["apps_submitted"], 0)
        self.assertEqual(run.call_args.kwargs["timeout"], 600)
        bad = subprocess.CompletedProcess([], 0, stdout=b"unexpected", stderr=b"")
        with mock.patch.object(prepare, "run_argv", return_value=bad):
            with self.assertRaisesRegex(RuntimeError, "DRY_RUN_MARKER"):
                prepare.dry_run(HEAD)

    def test_main_rejects_malformed_head(self):
        args = self.main_args("missing", "0" * 64, "0" * 64)
        args[1] = "not-a-sha"
        with mock.patch.object(prepare, "PYTHON", Path(sys.executable).resolve()):
            with self.assertRaisesRegex(RuntimeError, "HEAD_FORMAT"):
                prepare.main(args)


class Add4AuthorityPinTests(unittest.TestCase):
    def test_hardcoded_pins_match_actual_add4_record(self):
        add4 = json.loads(prepare.ADD4_PATH.read_text())
        self.assertEqual(prepare.sha256_file(prepare.ADD4_PATH), prepare.ADD4_SHA)
        self.assertEqual(prepare.ARTIFACT_ROOT,
                         Path(add4["artifact_root_amendment"]["approved_root_for_next_new_head_only"]))
        self.assertEqual(prepare.OLD_ARTIFACT_ROOT,
                         Path(add4["artifact_root_amendment"]["old_root"]))
        artifacts = add4["verified_candidate_artifacts"]
        self.assertEqual(prepare.CARRY_PREPARATION_SHA, artifacts["preparation"]["sha256"])
        self.assertEqual(prepare.CARRY_BINDING_SHA, artifacts["binding"]["sha256"])
        self.assertEqual(prepare.OLD_PREPARATION_SHA, artifacts["old_preparation"]["sha256"])
        observed = artifacts["observed_candidate_state"]
        self.assertEqual(prepare.CARRY_PACK_MANIFEST_SHA, observed["pack_manifest_sha256"])
        self.assertEqual(prepare.CARRY_INIT_SHA, observed["init_checkpoint_sha256"])
        self.assertEqual(observed["provider_calls"], 0)
        self.assertEqual(observed["gpu_calls"], 0)
        self.assertEqual(observed["training_processes"], 0)
        self.assertIs(observed["consumed_artifact_reuse"], False)


if __name__ == "__main__":
    unittest.main()
