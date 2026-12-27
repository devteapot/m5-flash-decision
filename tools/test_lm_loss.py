#!/usr/bin/env python3
"""Driver for tools/lm_loss_cpu_test.cpp (pod-nl1-lm-design Option A).

Builds the host-only CPU reference LM loss + finite-difference gradient proof
with g++ and clang++ (plain and ASan/UBSan) and runs each build. No CUDA
compiler or device is used.

Run from the repo root: python3 tools/test_lm_loss.py
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "tools" / "lm_loss_cpu_test.cpp"


def _builds():
    cxx = os.environ.get("CXX", "g++")
    builds = [("plain-" + Path(cxx).name, [cxx], False)]
    clang = shutil.which("clang++")
    if clang and Path(clang).name != Path(cxx).name:
        builds.append(("plain-clang++", [clang], False))
    san_cxx = clang or cxx
    builds.append(("asan-ubsan-" + Path(san_cxx).name,
                   [san_cxx, "-fsanitize=address,undefined",
                    "-fno-omit-frame-pointer", "-fno-sanitize-recover=all",
                    "-g"], True))
    return builds


class TestLmLoss(unittest.TestCase):
    def test_cpp_cpu_controls(self):
        for tag, prefix, sanitized in _builds():
            with self.subTest(build=tag), tempfile.TemporaryDirectory(
                    prefix="lm-loss-test-") as tmp:
                executable = Path(tmp) / "lm_loss_cpu_test"
                command = prefix + [
                    "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
                    "-I", str(REPO), str(SRC), "-o", str(executable),
                ]
                compiled = subprocess.run(command, capture_output=True,
                                          text=True, timeout=300)
                self.assertEqual(compiled.returncode, 0,
                                 tag + ": " + compiled.stdout + compiled.stderr)
                env = dict(os.environ)
                if sanitized:
                    env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
                    env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
                run = subprocess.run([str(executable)], capture_output=True,
                                     text=True, timeout=300, env=env)
                print(f"[{tag}] {run.stdout.strip().splitlines()[-1]}", flush=True)
                self.assertEqual(run.returncode, 0,
                                 tag + ": " + run.stdout + run.stderr)
                self.assertIn("LM_LOSS_CPU_TEST_OK", run.stdout)


if __name__ == "__main__":
    unittest.main()
