#!/usr/bin/env python3
"""Driver for tools/kmax16_layout_cpu_test.cpp (pod-arch arm B CPU evidence).

Builds the host-only layout proof with g++ (plain and ASan/UBSan) and runs it.
No CUDA compiler or device is used. Pattern follows tools/test_gem4_readout.py.

Run from the repo root: python3 tools/test_kmax16_layout.py
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "tools" / "kmax16_layout_cpu_test.cpp"


class TestKMax16Layout(unittest.TestCase):
    def test_cpp_cpu_controls(self):
        if not shutil.which(os.environ.get("CXX", "g++")):
            self.skipTest("g++ not available")
        with tempfile.TemporaryDirectory(prefix="kmax16-layout-test-") as tmp:
            executable = Path(tmp) / "kmax16_layout_cpu_test"
            command = [
                os.environ.get("CXX", "g++"), "-std=c++17", "-O1", "-g",
                "-Wall", "-Wextra", "-Werror", "-I", str(REPO),
                str(SRC), "-o", str(executable),
            ]
            sanitized_command = command[:5] + [
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                "-fno-sanitize-recover=all",
            ] + command[5:]
            print("CPU build command:", " ".join(sanitized_command), flush=True)
            compiled = subprocess.run(sanitized_command, capture_output=True,
                                      text=True, timeout=300)
            sanitizers = True
            if compiled.returncode != 0 and (
                "libasan" in compiled.stderr or "libubsan" in compiled.stderr
            ):
                # g++ runtime libasan missing on this host; retry sanitizers
                # with clang++ (verified available 2026-12-22), else plain.
                clang = shutil.which("clang++")
                if clang:
                    clang_cmd = [clang] + sanitized_command[1:]
                    print("g++ sanitizers unavailable; retrying with clang++:",
                          " ".join(clang_cmd), flush=True)
                    compiled = subprocess.run(clang_cmd, capture_output=True,
                                              text=True, timeout=300)
                if compiled.returncode != 0:
                    sanitizers = False
                    print("CPU sanitizers unavailable; retrying without them:",
                          compiled.stderr.strip(), flush=True)
                    print("CPU fallback build command:", " ".join(command), flush=True)
                    compiled = subprocess.run(command, capture_output=True,
                                              text=True, timeout=300)
            self.assertEqual(compiled.returncode, 0,
                             compiled.stdout + compiled.stderr)
            env = dict(os.environ)
            if sanitizers:
                env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
                env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            run = subprocess.run([str(executable)], capture_output=True,
                                 text=True, timeout=120, env=env)
            print(run.stdout, flush=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("KMAX16_LAYOUT_OK", run.stdout)
            # Evidence lines the arm record cites.
            self.assertIn("num_params: k_max=8 -> 3017856, k_max=16 -> 3018880",
                          run.stdout)
            self.assertIn("smem k_max=16: fwd=17344 B, bwd=34308 B", run.stdout)
            print("sanitizers:", "ASan+UBSan" if sanitizers else "unavailable (plain build)",
                  flush=True)


if __name__ == "__main__":
    unittest.main()
