#!/usr/bin/env python3
import subprocess
import types
import unittest
from unittest import mock

import colab_run


def completed(returncode=0, stdout="", stderr=""):
    return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class ColabRunUploadTest(unittest.TestCase):
    def test_small_and_threshold_uploads_keep_legacy_path(self):
        for size in (1, colab_run.LARGE_UPLOAD_THRESHOLD):
            with self.subTest(size=size):
                with mock.patch.object(colab_run.os.path, "getsize", return_value=size), \
                     mock.patch.object(colab_run, "run_colab", return_value=completed(stdout="ok")) as run:
                    colab_run.upload_tarball("adc", "session", "/tmp/small.tar.gz")
                run.assert_called_once_with(
                    "adc", ["upload", "-s", "session", "/tmp/small.tar.gz", colab_run.REMOTE_TARBALL],
                    timeout=600,
                )

    def test_large_upload_uses_chunked_path(self):
        with mock.patch.object(
            colab_run.os.path, "getsize", return_value=colab_run.LARGE_UPLOAD_THRESHOLD + 1
        ), mock.patch.object(colab_run, "_upload_large_tarball") as large:
            colab_run.upload_tarball("adc", "session", "/tmp/large.tar.gz")
        large.assert_called_once_with("adc", "session", "/tmp/large.tar.gz")

    def test_colab_python_reads_direct_and_env_shebangs(self):
        for shebang, expected in (
            ("#!/opt/colab/bin/python\n", "/opt/colab/bin/python"),
            ("#!/usr/bin/env python3\n", "python3"),
        ):
            with self.subTest(shebang=shebang):
                with mock.patch.object(colab_run.shutil, "which", return_value="/tmp/colab"), \
                     mock.patch("builtins.open", mock.mock_open(read_data=shebang)):
                    self.assertEqual(colab_run._colab_python(), expected)

    def test_large_upload_helper_argv_and_remote_sha(self):
        uploaded = completed(stdout='{"chunks": 2}')
        verified = completed(stdout="abc\n")
        with mock.patch.object(colab_run, "_colab_python", return_value="/opt/python"), \
             mock.patch.object(colab_run.subprocess, "run", return_value=uploaded) as subproc, \
             mock.patch.object(colab_run, "_sha256_file", return_value="abc"), \
             mock.patch.object(colab_run, "run_colab", return_value=verified) as run:
            colab_run._upload_large_tarball("adc", "session", "/tmp/large.tar.gz")
        root = colab_run.os.path.dirname(colab_run.os.path.abspath(colab_run.__file__))
        chunk_helper = colab_run.os.path.join(root, "tools", "colab_chunk_upload.py")
        self.assertEqual(subproc.call_args.args[0], [
            "/opt/python", chunk_helper,
            "--auth", "adc",
            "--session", "session",
            "--local-path", "/tmp/large.tar.gz",
            "--remote-path", colab_run.REMOTE_TARBALL,
        ])
        verify_helper = colab_run.os.path.join(root, "tools", "colab_remote_sha256.py")
        run.assert_called_once_with(
            "adc", [
                "exec", "-s", "session",
                "--env", f"REMOTE_PATH={colab_run.REMOTE_TARBALL}",
                "-f", verify_helper,
            ],
            timeout=120,
        )

    def test_helper_failure_exits_before_verification(self):
        with mock.patch.object(colab_run, "_colab_python", return_value="/opt/python"), \
             mock.patch.object(colab_run.subprocess, "run", return_value=completed(1, "out", "bad")), \
             mock.patch.object(colab_run, "run_colab") as run:
            with self.assertRaisesRegex(SystemExit, "chunked repo tarball upload failed"):
                colab_run._upload_large_tarball("adc", "session", "/tmp/large.tar.gz")
        run.assert_not_called()

    def test_helper_timeout_exits_cleanly(self):
        with mock.patch.object(colab_run, "_colab_python", return_value="/opt/python"), \
             mock.patch.object(
                 colab_run.subprocess, "run",
                 side_effect=subprocess.TimeoutExpired(cmd="helper", timeout=1200),
             ):
            with self.assertRaisesRegex(SystemExit, "upload timed out"):
                colab_run._upload_large_tarball("adc", "session", "/tmp/large.tar.gz")

    def test_sha_mismatch_exits_closed(self):
        with mock.patch.object(colab_run, "_colab_python", return_value="/opt/python"), \
             mock.patch.object(colab_run.subprocess, "run", return_value=completed()), \
             mock.patch.object(colab_run, "_sha256_file", return_value="expected"), \
             mock.patch.object(colab_run, "run_colab", return_value=completed(stdout="different")):
            with self.assertRaisesRegex(SystemExit, "SHA-256 mismatch"):
                colab_run._upload_large_tarball("adc", "session", "/tmp/large.tar.gz")


if __name__ == "__main__":
    unittest.main()
