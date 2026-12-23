#!/usr/bin/env python3
"""Offline tests for L4 preparation; provider execution is never imported."""
from __future__ import annotations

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


class PrivateOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_private_file_modes_oexcl_and_symlink_refusal(self):
        directory = prepare.private_dir(self.root / "private")
        self.assertEqual(stat.S_IMODE(directory.stat().st_mode), 0o700)
        output = prepare.private_file(directory / "record.json", b"{}\n")
        self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
        self.assertEqual(output.read_bytes(), b"{}\n")
        with self.assertRaisesRegex(RuntimeError, "OUTPUT_EXISTS"):
            prepare.private_file(output, b"replacement")
        self.assertEqual(output.read_bytes(), b"{}\n")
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
        linked = self.root / "linked"
        linked.symlink_to(directory, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, "PRIVATE_DIR_INVALID"):
            prepare.private_dir(linked)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.artifact = self.root / "artifact"
        self.reference = self.root / "reference"
        self.view = self.artifact / "view"
        self.pack = self.artifact / "pack"
        self.temp_pack = self.root / "temporary-pack"
        self.carrier = self.artifact / "carrier.bin"
        self.preparation = self.artifact / "preparation.json"
        self.dry_log = self.artifact / "dry.log"
        patches = {
            "ARTIFACT_ROOT": self.artifact,
            "REFERENCE": self.reference,
            "REFERENCE_VIEW": self.view,
            "PACK": self.pack,
            "TEMP_PACK": self.temp_pack,
            "CARRIER": self.carrier,
            "PREPARATION": self.preparation,
            "DRY_RUN_LOG": self.dry_log,
        }
        for name, value in patches.items():
            patcher = mock.patch.object(prepare, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def make_reference(self):
        self.reference.mkdir(mode=0o700)
        vocab = b'{"token":"value"}\n'
        vocab_path = self.reference / "vocab.json"
        vocab_path.write_bytes(vocab)
        vocab_sha = prepare.sha256_file(vocab_path)
        role_sha = "r" * 64
        meta = {
            "max_seq_len": 1024,
            "vocab_size": synthetic.ARM2.vocab_size,
            "k_max": synthetic.ARM2.k_max,
            "vocab_sha256": vocab_sha,
            "option_roles": {"role_image_sha256": role_sha},
            "private_source_field": "metadata only",
        }
        meta_path = self.reference / "meta.json"
        meta_path.write_text(json.dumps(meta, sort_keys=True))
        (self.reference / "token-rows-must-not-be-copied.bin").write_bytes(b"secret")
        for name, value in (("REFERENCE_META_SHA", prepare.sha256_file(meta_path)),
                            ("REFERENCE_VOCAB_SHA", vocab_sha),
                            ("ROLE_IMAGE_SHA", role_sha)):
            patcher = mock.patch.object(prepare, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return vocab

    def test_reference_view_derives_shape_without_token_rows(self):
        vocab = self.make_reference()
        result = prepare.write_reference_view()
        derived = json.loads((self.view / "meta.json").read_text())
        self.assertEqual(derived["max_seq_len"], synthetic.ARM2.t)
        self.assertEqual(derived["private_source_field"], "metadata only")
        self.assertEqual((self.view / "vocab.json").read_bytes(), vocab)
        self.assertFalse((self.view / "token-rows-must-not-be-copied.bin").exists())
        self.assertEqual(result["rows_read"], 0)
        self.assertEqual(result["token_rows_copied"], 0)
        self.assertEqual(result["changed_fields"], {"max_seq_len": [1024, synthetic.ARM2.t]})
        self.assertEqual(stat.S_IMODE(self.view.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((self.view / "meta.json").stat().st_mode), 0o600)
        with self.assertRaisesRegex(RuntimeError, "REFERENCE_VIEW_EXISTS"):
            prepare.write_reference_view()

    def test_reference_identity_mismatch_fails_before_view_creation(self):
        self.make_reference()
        with mock.patch.object(prepare, "REFERENCE_META_SHA", "0" * 64):
            with self.assertRaisesRegex(RuntimeError, "REFERENCE_SHA"):
                prepare.write_reference_view()
        self.assertFalse(self.view.exists())

    def test_pack_generation_moves_fresh_private_tree_and_refuses_rerun(self):
        self.artifact.mkdir(mode=0o700)
        self.view.mkdir(mode=0o700)

        def fake_build(reference, output, *, rows, seed, spec):
            self.assertEqual(reference, self.view)
            self.assertEqual((rows, seed, spec), (16, 123, synthetic.ARM2))
            output.mkdir()
            manifest = output / "manifest.json"
            manifest.write_bytes(b"{}\n")
            (output / "tokens.bin").write_bytes(b"new synthetic rows")
            return {"manifest_sha256": prepare.sha256_file(manifest)}

        with mock.patch.object(prepare.synthetic, "build_pack", side_effect=fake_build) as build:
            result = prepare.generate_pack()
            self.assertEqual(result["manifest_sha256"],
                             prepare.sha256_file(self.pack / "manifest.json"))
            self.assertFalse(self.temp_pack.exists())
            self.assertEqual((self.pack / "tokens.bin").read_bytes(), b"new synthetic rows")
            self.assertEqual(stat.S_IMODE(self.pack.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE((self.pack / "tokens.bin").stat().st_mode), 0o600)
            with self.assertRaisesRegex(RuntimeError, "PACK_OUTPUT_EXISTS"):
                prepare.generate_pack()
            self.assertEqual(build.call_count, 1)

    def test_dry_run_has_no_execute_and_requires_marker(self):
        head = HEAD
        completed = subprocess.CompletedProcess(
            [], 0, stdout=b"MODAL_DRY_RUN_OK provider=modal gpu=L4 budget=600\nno app submitted\n",
            stderr=b"")
        with mock.patch.object(prepare, "PYTHON", Path("/python")), \
                mock.patch.object(prepare, "ROWS", 16), \
                mock.patch.object(prepare, "SEED", 123), \
                mock.patch.object(prepare, "BUDGET", 600), \
                mock.patch.object(prepare, "run_argv", return_value=completed) as run:
            result = prepare.dry_run(head)
        argv = result["argv"]
        self.assertNotIn("--execute", argv)
        self.assertEqual(argv[-2:], ["--budget", "600"])
        self.assertEqual(result["provider_calls"], 0)
        self.assertEqual(result["apps_submitted"], 0)
        self.assertEqual(result["argv_sha256"], prepare.combined_sha(argv))
        self.assertEqual(run.call_args.kwargs["timeout"], 600)
        self.assertEqual(run.call_args.kwargs["log_path"], self.dry_log)
        bad = subprocess.CompletedProcess([], 0, stdout=b"unexpected", stderr=b"")
        with mock.patch.object(prepare, "run_argv", return_value=bad):
            with self.assertRaisesRegex(RuntimeError, "DRY_RUN_MARKER"):
                prepare.dry_run(head)

    def test_main_refuses_existing_preparation_before_outputs(self):
        self.artifact.mkdir(mode=0o700)
        self.preparation.write_bytes(b"preserved")

        def fake_git(*args):
            if args == ("rev-parse", "HEAD"):
                return HEAD
            if args == ("status", "--porcelain", "--untracked-files=all"):
                return ""
            raise AssertionError(args)

        with mock.patch.object(prepare, "PYTHON", Path(sys.executable).resolve()), \
                mock.patch.object(prepare, "git_output", side_effect=fake_git), \
                mock.patch.object(prepare, "write_reference_view") as reference:
            with self.assertRaisesRegex(RuntimeError, "PREPARATION_EXISTS"):
                prepare.main(["--expect-head", HEAD])
        reference.assert_not_called()
        self.assertEqual(self.preparation.read_bytes(), b"preserved")

    def test_main_rejects_malformed_head(self):
        with mock.patch.object(prepare, "PYTHON", Path(sys.executable).resolve()):
            with self.assertRaisesRegex(RuntimeError, "HEAD_FORMAT"):
                prepare.main(["--expect-head", "not-a-sha"])


if __name__ == "__main__":
    unittest.main()
