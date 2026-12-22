#!/usr/bin/env python3
"""Driver for evals/od-repr/arm_identity_cpu_test.cpp (SHARED FILE, identical
content on every arm branch).

Builds the C++ harness with ASan/UBSan and runs the checkpoint identity
fail-closed checks. The build compiler is probed: clang++ is preferred (this
rig's gcc 16 install lacks 64-bit sanitizer runtimes; verified 2026-12-22),
then g++; if no compiler can build+run a sanitizer probe, tests skip with a
clear reason. Arm-specific test files import `IdentityHarness` to drive REAL
arm identities (old pinned V=16384 word-vocab identity vs the arm's recomputed
identity); this file's own tests use synthetic identities only.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[1]
CPP = HERE / "arm_identity_cpu_test.cpp"

SYNTH_OLD = (162,
             "95b408ac11581e3bce3416ae2b1f02c5f29ce1d3ef87d9073e809e9bbd4066e4",
             "6694770a6dc46ea67fb407b25598acbf9bf65e2e48755c7da209eda9d036ab9a")
SYNTH_NEW = (180,
             "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
             "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210")

_PROBE_SRC = r'''
#include <vector>
#include <cstdio>
int main() { std::vector<int> v(8); v[2] = 42; std::printf("%d\n", v[2]); return 0; }
'''


def find_sanitizer_compiler():
    """Return a compiler that can build AND run an ASan+UBSan probe, else None."""
    for cxx in ("clang++", "g++"):
        path = shutil.which(cxx)
        if not path:
            continue
        with tempfile.TemporaryDirectory(prefix="od-repr-san-probe-") as tmp:
            src = Path(tmp) / "probe.cpp"
            binary = Path(tmp) / "probe"
            src.write_text(_PROBE_SRC)
            cmd = [path, "-std=c++17", "-fsanitize=address,undefined",
                   str(src), "-o", str(binary)]
            build = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if build.returncode != 0:
                continue
            run = subprocess.run([str(binary)], capture_output=True, text=True,
                                 timeout=60)
            if run.returncode == 0 and run.stdout.strip() == "42":
                return path
    return None


class IdentityHarness:
    """Compiled ASan/UBSan harness; run_identity_check drives one comparison."""

    def __init__(self):
        self.cxx = find_sanitizer_compiler()
        if self.cxx is None:
            raise unittest.SkipTest(
                "no compiler with working ASan/UBSan runtimes available")
        self._tmp = tempfile.TemporaryDirectory(prefix="od-repr-identity-build-")
        self.binary = Path(self._tmp.name) / "arm_identity_cpu_test"
        cmd = [self.cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
               "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
               "-I", str(REPO), str(CPP), "-o", str(self.binary)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            self._tmp.cleanup()
            raise RuntimeError("identity harness build failed:\n"
                               + result.stdout + result.stderr)

    def cleanup(self):
        self._tmp.cleanup()

    def run_identity_check(self, old_triple, new_triple):
        """Return (returncode, stdout, stderr) for one old-vs-new comparison."""
        cmd = [str(self.binary),
               str(old_triple[0]), old_triple[1], old_triple[2],
               str(new_triple[0]), new_triple[1], new_triple[2]]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return result.returncode, result.stdout, result.stderr


class TestArmIdentitySynthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.harness = IdentityHarness()

    @classmethod
    def tearDownClass(cls):
        cls.harness.cleanup()

    def test_synthetic_identities_fail_closed(self):
        rc, out, err = self.harness.run_identity_check(SYNTH_OLD, SYNTH_NEW)
        self.assertEqual(rc, 0, out + err)
        self.assertIn("identity fail-closed OK", out)

    def test_identical_identities_roundtrip_but_no_mismatch_signal(self):
        # Same triple on both sides: all four decodes succeed, so the harness
        # must exit 1 (the fail-closed mismatch checks fire) — proving the
        # check is sensitive, not vacuous.
        rc, out, err = self.harness.run_identity_check(SYNTH_OLD, SYNTH_OLD)
        self.assertEqual(rc, 1, out + err)
        self.assertIn("fail-open", err)


if __name__ == "__main__":
    unittest.main()
