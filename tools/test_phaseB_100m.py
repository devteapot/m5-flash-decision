#!/usr/bin/env python3
"""Driver for tools/phaseB_100m_shape_dispatch_flop_test.cpp (Phase B,
lead ruling RULING-A.md sha 19151670).

Builds the host-only shape/dispatch/FLOP test with g++/clang++ (ASan/UBSan
when available) and runs it. No CUDA compiler or device is used; every
value is [code-derived]; no fit/timing/numerics claim is made.

Run from the repo root: python3 tools/test_phaseB_100m.py
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "tools" / "phaseB_100m_shape_dispatch_flop_test.cpp"


class TestPhaseB100M(unittest.TestCase):
    def test_cpp_shape_dispatch_flop(self):
        if not shutil.which(os.environ.get("CXX", "g++")):
            self.skipTest("g++ not available")
        with tempfile.TemporaryDirectory(prefix="phaseB-100m-test-") as tmp:
            executable = Path(tmp) / "phaseB_test"
            command = [
                os.environ.get("CXX", "g++"), "-std=c++17", "-O1", "-g",
                "-Wall", "-Wextra", "-Werror", "-I", str(REPO),
                str(SRC), "-o", str(executable),
            ]
            sanitized = command[:5] + [
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                "-fno-sanitize-recover=all",
            ] + command[5:]
            compiled = subprocess.run(sanitized, capture_output=True,
                                      text=True, timeout=300)
            sanitizers = True
            if compiled.returncode != 0:
                clang = shutil.which("clang++")
                if clang:
                    compiled = subprocess.run([clang] + sanitized[1:],
                                             capture_output=True, text=True,
                                             timeout=300)
                if compiled.returncode != 0:
                    sanitizers = False
                    compiled = subprocess.run(command, capture_output=True,
                                              text=True, timeout=300)
            self.assertEqual(compiled.returncode, 0,
                             compiled.stdout + compiled.stderr)
            env = dict(os.environ)
            if sanitizers:
                env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
                env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            run = subprocess.run([str(executable)], capture_output=True,
                                 text=True, timeout=300, env=env)
            print(run.stdout, flush=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PHASEB_SHAPE_DISPATCH_FLOP_OK", run.stdout)
            # All three preregistered shapes at both B16 and B8.
            self.assertEqual(run.stdout.count("[code-derived] ==="), 6)
            # Param identities (production param_init).
            self.assertEqual(run.stdout.count("identity MATCH"), 6)
            # NS FLOP totals: d1024 class (4 runs) and d896 class (2 runs).
            self.assertEqual(run.stdout.count("2126008811520"), 4)
            self.assertEqual(run.stdout.count("1572234854400"), 2)
            # Default-off identity spot-check present per shape/B.
            self.assertEqual(run.stdout.count("default-off identity:"), 6)
            print("sanitizers:", "ASan+UBSan" if sanitizers else "unavailable",
                  flush=True)


if __name__ == "__main__":
    unittest.main()
