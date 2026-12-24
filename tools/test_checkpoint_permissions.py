#!/usr/bin/env python3
"""Regression tests for private checkpoint download/copy permissions."""

import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import colab_run  # noqa: E402
import modal_run  # noqa: E402


def mode_of(path):
    return stat.S_IMODE(os.stat(path).st_mode)


class CheckpointPermissionTest(unittest.TestCase):
    def setUp(self):
        # Reproduce the permissive umask that previously created 0644 files.
        self.old_umask = os.umask(0o022)

    def tearDown(self):
        os.umask(self.old_umask)

    def test_colab_download_enforces_private_modes(self):
        payload = b"colab-checkpoint\x00\xff"
        with tempfile.TemporaryDirectory() as tmp:
            parent = os.path.join(tmp, "private")
            os.mkdir(parent, 0o755)
            os.chmod(parent, 0o755)
            destination = os.path.join(parent, "checkpoint.bin")

            def fake_run(auth, args, timeout=120):
                self.assertEqual(args[0], "download")
                with open(destination, "wb") as handle:
                    handle.write(payload)
                return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

            with mock.patch.object(colab_run, "run_colab", fake_run):
                colab_run.download_checkpoint("adc", "session", destination)

            with open(destination, "rb") as handle:
                self.assertEqual(handle.read(), payload)
            self.assertEqual(mode_of(destination), 0o600)
            self.assertEqual(mode_of(parent), 0o700)

    def test_colab_verify_rejects_world_readable_checkpoint(self):
        payload = b"correct-bytes-wrong-mode"
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "checkpoint.bin")
            with open(path, "wb") as handle:
                handle.write(payload)
            os.chmod(path, 0o644)
            sha = hashlib.sha256(payload).hexdigest()
            self.assertFalse(colab_run.verify_checkpoint(path, len(payload), sha))

    def test_modal_fetch_enforces_private_modes_and_preserves_bytes(self):
        payload = b"modal-checkpoint\x00\xff"
        sha = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            parent = os.path.join(tmp, "private")
            os.mkdir(parent, 0o755)
            os.chmod(parent, 0o755)
            destination = os.path.join(parent, "checkpoint.bin")

            def fake_run(argv, **kwargs):
                self.assertEqual(argv[:3], ["modal", "volume", "get"])
                remote_path = argv[4]
                output_dir = argv[5]
                if remote_path.endswith("meta.json"):
                    with open(os.path.join(output_dir, "meta.json"), "w") as handle:
                        json.dump({"size": len(payload), "sha256": sha}, handle)
                else:
                    with open(os.path.join(output_dir, "checkpoint.bin"), "wb") as handle:
                        handle.write(payload)
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

            with mock.patch.object(modal_run.subprocess, "run", fake_run):
                ok = modal_run.fetch_from_volume(
                    "volume", "run/checkpoint.bin", destination,
                    expect_size=len(payload), expect_sha256=sha)

            self.assertTrue(ok)
            with open(destination, "rb") as handle:
                self.assertEqual(handle.read(), payload)
            self.assertEqual(mode_of(destination), 0o600)
            self.assertEqual(mode_of(parent), 0o700)


if __name__ == "__main__":
    unittest.main()
