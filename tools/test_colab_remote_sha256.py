#!/usr/bin/env python3
import contextlib
import hashlib
import io
import os
import tempfile
import unittest
from unittest import mock

from tools import colab_remote_sha256


class RemoteShaTest(unittest.TestCase):
    def test_env_path_and_bare_digest(self):
        payload = b"abc\x00xyz"
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "remote.bin")
            with open(path, "wb") as handle:
                handle.write(payload)
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, {"REMOTE_PATH": path}), \
                 contextlib.redirect_stdout(stdout):
                colab_remote_sha256.main()
            self.assertEqual(stdout.getvalue().strip(), hashlib.sha256(payload).hexdigest())

    def test_missing_env_fails_closed(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(SystemExit, "REMOTE_PATH"):
                colab_remote_sha256.main()


if __name__ == "__main__":
    unittest.main()
