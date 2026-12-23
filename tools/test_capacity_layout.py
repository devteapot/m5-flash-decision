#!/usr/bin/env python3
"""Driver for tools/capacity_layout_cpu_test.cpp (pod-arch capacity arm).

Builds the host-only capacity-config layout and FP32/BF16 storage-invariance
proof with g++/clang++ (ASan/UBSan when available) and runs it. No CUDA
compiler or device is used; no activation/VRAM/timing claim is made.

Run from the repo root: python3 tools/test_capacity_layout.py
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "tools" / "capacity_layout_cpu_test.cpp"


class TestCapacityLayout(unittest.TestCase):
    def test_cpp_cpu_controls(self):
        if not shutil.which(os.environ.get("CXX", "g++")):
            self.skipTest("g++ not available")
        with tempfile.TemporaryDirectory(prefix="capacity-layout-test-") as tmp:
            executable = Path(tmp) / "capacity_layout_cpu_test"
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
            if compiled.returncode != 0 and (
                "libasan" in compiled.stderr or "libubsan" in compiled.stderr
            ):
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
            self.assertIn("CAPACITY_LAYOUT_OK", run.stdout)
            # Every pinned probe config must match exactly.
            for line in ("baseline: num_params=3017856",
                         "C1-wide: num_params=7837952",
                         "C2-deep: num_params=3920768",
                         "C3-wide-deep: num_params=11446016",
                         "C4-ff: num_params=5377152"):
                self.assertIn(line, run.stdout)
            self.assertIn("checkpoint_bytes=12071516 dtype_storage=invariant",
                          run.stdout)
            self.assertIn("compute_dtype_storage=invariant", run.stdout)
            print("sanitizers:", "ASan+UBSan" if sanitizers else "unavailable",
                  flush=True)


if __name__ == "__main__":
    unittest.main()
