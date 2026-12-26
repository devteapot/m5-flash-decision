#!/usr/bin/env python3
"""Driver for tools/d448_bf16_cpu_test.cpp (pod-d448-bf16 CPU package).

Builds the host-only D448 BF16 compute-path proof with g++/clang++ (ASan/UBSan
when available) and runs it against the read-only ORDER_R1 pack meta/vocab and
the preserved D448 Stage-2 init. No CUDA compiler or device is used; no
activation/VRAM/timing/quality claim is made; no GPU job is submitted.

Inputs (read-only, SHA-pinned inside the C++ test):
  D448_BF16_DATA_DIR  dir with meta.json + vocab.json
                      (default: this seat's evidence inputs)
  D448_BF16_INIT      preserved init checkpoint
                      (default: private/pod-d448-stage2/real/d448-best36864-v2.bin)

Run from the repo root: python3 tools/test_d448_bf16_cpu.py
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "tools" / "d448_bf16_cpu_test.cpp"

DEFAULT_DATA_DIR = "/home/carlid/dev/m5-rig/private/pod-d448-bf16/cpu-package/inputs"
DEFAULT_INIT = "/home/carlid/dev/m5-rig/private/pod-d448-stage2/real/d448-best36864-v2.bin"


class TestD448Bf16Cpu(unittest.TestCase):
    def test_cpp_cpu_proof(self):
        if not shutil.which(os.environ.get("CXX", "g++")):
            self.skipTest("g++ not available")
        data_dir = os.environ.get("D448_BF16_DATA_DIR", DEFAULT_DATA_DIR)
        init = os.environ.get("D448_BF16_INIT", DEFAULT_INIT)
        for path in (Path(data_dir) / "meta.json", Path(data_dir) / "vocab.json",
                     Path(init)):
            if not path.is_file():
                self.skipTest(f"read-only input missing: {path}")
        with tempfile.TemporaryDirectory(prefix="d448-bf16-cpu-test-") as tmp:
            executable = Path(tmp) / "d448_bf16_cpu_test"
            command = [
                os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-g",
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
            run = subprocess.run([str(executable), data_dir, init],
                                 capture_output=True, text=True, timeout=300,
                                 env=env)
            print(run.stdout, flush=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("D448_BF16_CPU_PASS", run.stdout)
            # Every pinned identity must match exactly.
            for line in (
                "params=35315392",
                "layout=8fee689a18b0651e8a3785ec817e98c7faf8dc9127da75ee9c3c16959ab3aa23",
                "v2_identity=0beebd692f6431b439db72c86564a27d8688ed541b475702362eaeee2af2d036",
                "v1_identity=50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874",
                "sha256=641e737a77158fc97e77bb5e0d4c48ea37941a6b07e657217eedb112ac016cf5",
                "nonfinite_fp32=0 nonfinite_bf16=0 nan_bf16=0",
                "gemm_forward:", "gemm_backward_a:", "gemm_backward_b:",
            ):
                self.assertIn(line, run.stdout)
            print("sanitizers:", "ASan+UBSan" if sanitizers else "unavailable",
                  flush=True)


if __name__ == "__main__":
    unittest.main()
