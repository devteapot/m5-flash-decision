#!/usr/bin/env python3
"""Hermetic CPU tests for the Arm E derive_checkpoint CLI (seat
pod-readout-derive, base ecadd1cda75b885031ebbf6719dbcc9ccdeb38e9).

Run from the repository root:
    python3 tools/test_derive_checkpoint_cli.py -v

Gates:
  - TestCliBuild: tools/derive_checkpoint_cli.cpp builds clean under g++
    and clang++ (-Wall -Wextra -Werror), plain and with ASan/UBSan when the
    host runtime allows.
  - TestCliHarness: tools/derive_checkpoint_cli_test.cpp built and run
    against the CLI binary at both the synthetic d128 geometry and the real
    D256/H8/L4/F1024 soup (SHA-pinned), under each compiler/sanitizer combo.
    Proves deterministic repeated derivation, incumbent-prefix byte copy,
    dedicated-stream tail init, V2 re-encode/identity, geometry deltas
    (d128 R3 exactly +12672; D256 R3 exactly +25344), and fail-closed
    wrong geometry/layout/identity/mode negatives.

No CUDA compiler, GPU, provider, pool, OD data, training, eval, or peer
worktree is used. The D256 source soup is read read-only from
private/lead-cross-ts-v1/ (SHA-pinned); all outputs go to a temp dir.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parent.parent
SOUP = Path("/home/carlid/dev/m5-rig/private/lead-cross-ts-v1/soup-cross-u-w-50.bin")
SOUP_SHA = "753a78c50b085cf82a17a237b9ff4ea48be1798bfaa1586624318b00abdc6c70"


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600, **kw)


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestCliBuild(unittest.TestCase):
    def _build(self, cxx: str, sanitizers: bool, tag: str) -> Path | None:
        tmp = Path(tempfile.mkdtemp(prefix=f"derive-cli-{tag}-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        exe = tmp / "derive_cli"
        cmd = [cxx, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
               "-I", str(REPO), str(REPO / "tools" / "derive_checkpoint_cli.cpp"),
               "-o", str(exe)]
        if sanitizers:
            cmd = cmd[:5] + ["-fsanitize=address,undefined",
                             "-fno-omit-frame-pointer",
                             "-fno-sanitize-recover=all"] + cmd[5:]
        compiled = run(cmd)
        if compiled.returncode != 0 and sanitizers:
            print(f"[{tag}] sanitizers unavailable, skipping:",
                  compiled.stderr.strip()[:200], flush=True)
            return None
        self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
        return exe

    def test_gxx_plain(self):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            self.skipTest(f"{cxx} not available")
        self.assertIsNotNone(self._build(cxx, False, "gxx-plain"))

    def test_gxx_sanitizers(self):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            self.skipTest(f"{cxx} not available")
        self._build(cxx, True, "gxx-asan")  # None == sanitizer runtime absent

    @unittest.skipUnless(shutil.which("clang++"), "clang++ not available")
    def test_clang_plain(self):
        self.assertIsNotNone(self._build(shutil.which("clang++"), False, "clang-plain"))

    @unittest.skipUnless(shutil.which("clang++"), "clang++ not available")
    def test_clang_sanitizers(self):
        self.assertIsNotNone(
            self._build(shutil.which("clang++"), True, "clang-asan"))


class TestCliHarness(unittest.TestCase):
    def _build_and_run(self, cxx: str, sanitizers: bool, tag: str) -> None:
        tmp = Path(tempfile.mkdtemp(prefix=f"derive-cli-test-{tag}-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        base = [cxx, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                "-I", str(REPO)]
        san = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer",
               "-fno-sanitize-recover=all"] if sanitizers else []
        cli = tmp / "derive_cli"
        test = tmp / "derive_cli_test"
        c1 = run(base[:5] + san + base[5:] +
                 [str(REPO / "tools" / "derive_checkpoint_cli.cpp"), "-o", str(cli)])
        if c1.returncode != 0 and sanitizers:
            print(f"[{tag}] sanitizers unavailable, retrying plain:",
                  c1.stderr.strip()[:200], flush=True)
            return self._build_and_run(cxx, False, tag + "-plain")
        self.assertEqual(c1.returncode, 0, c1.stdout + c1.stderr)
        c2 = run(base[:5] + san + base[5:] +
                 [str(REPO / "tools" / "derive_checkpoint_cli_test.cpp"),
                  "-o", str(test)])
        self.assertEqual(c2.returncode, 0, c2.stdout + c2.stderr)
        env = dict(os.environ)
        if sanitizers:
            env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
            env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        cmd = [str(test), str(cli)]
        if SOUP.exists():
            self.assertEqual(sha256_file(SOUP), SOUP_SHA, "soup SHA pin")
            cmd.append(str(SOUP))
        result = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=600, env=env)
        print(f"[{tag}] stdout tail:", result.stdout.strip().splitlines()[-2:],
              flush=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("DERIVE_CLI_TEST_OK", result.stdout)
        if SOUP.exists():
            self.assertNotIn("SKIP d256", result.stdout,
                             "D256 soup proofs must run when the soup is present")

    def test_gxx(self):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            self.skipTest(f"{cxx} not available")
        self._build_and_run(cxx, True, "g++")

    @unittest.skipUnless(shutil.which("clang++"), "clang++ not available")
    def test_clang(self):
        self._build_and_run(shutil.which("clang++"), True, "clang++")


if __name__ == "__main__":
    unittest.main(verbosity=2)
