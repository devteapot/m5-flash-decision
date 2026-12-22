#!/usr/bin/env python3
"""Driver for tools/kmax16_train_path_cpu_test.cpp — pod-arch Arm B evidence.

Builds a SYNTHETIC k_max=16 data pack with the LANDED format.py CLI
(--k-max 16 --emit-option-roles, rig/main a3987d5), then compiles and runs the
host C++ test that replicates train.cpp's pre-init path (load_meta ->
Dataset::load(expected_k_max=meta.k_max) -> model_config_from_meta ->
compute_layout) against that pack. No CUDA compiler or device is used; no OD
rows — synthetic items only.

Run from the repo root: python3 tools/test_kmax16_train_path.py
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "tools" / "kmax16_train_path_cpu_test.cpp"
FORMAT_PY = REPO / "evals" / "od-adapter" / "format.py"


def make_score_item(n_options: int, item_id: str) -> dict:
    """Synthetic score-type item (NOT real OD data); plain-prose state."""
    return {
        "id": item_id,
        "state": f"Synthetic plain prose state for {item_id} with no header lines.",
        "question": {
            "type": "score",
            "instructions": "Rate the synthetic task difficulty.",
            "criteria": [f"level {i} synthetic criterion text {i}"
                         for i in range(n_options)],
        },
        "labels": [str(i) for i in range(n_options)],
        "expected": "0",
        "tier": "standard",
    }


class TestKMax16TrainPath(unittest.TestCase):
    def test_synthetic_pack_through_train_host_path(self):
        with tempfile.TemporaryDirectory(prefix="kmax16-train-path-") as tmp:
            root = Path(tmp)
            items_path = root / "items.jsonl"
            items = [make_score_item(16, "syn-k16-a"),
                     make_score_item(10, "syn-k10-b"),
                     make_score_item(2, "syn-k2-c")]
            with open(items_path, "w") as f:
                for it in items:
                    f.write(json.dumps(it) + "\n")

            pack = root / "pack"
            pack.mkdir()
            # Landed format.py CLI (rig/main a3987d5): build train + val splits
            # at k_max=16 with role-complete vocab and option_roles metadata.
            for split in ("train", "val"):
                proc = subprocess.run(
                    [sys.executable, str(FORMAT_PY), "--items", str(items_path),
                     "--out", str(pack), "--split", split, "--k-max", "16",
                     "--emit-option-roles"],
                    capture_output=True, text=True, timeout=120)
                self.assertEqual(proc.returncode, 0, proc.stderr)

            meta = json.loads((pack / "meta.json").read_text())
            self.assertEqual(meta["k_max"], 16)
            self.assertIn("16", meta["option_roles"]["option_number_ids"])

            # Negative CLI control: the landed fail-closed cap rejects k_max=17.
            bad = subprocess.run(
                [sys.executable, str(FORMAT_PY), "--items", str(items_path),
                 "--out", str(root / "bad"), "--split", "train", "--k-max", "17"],
                capture_output=True, text=True, timeout=120)
            self.assertNotEqual(bad.returncode, 0, "k_max=17 must fail closed")

            # Compile + run the host C++ train-path test (ASan/UBSan when available).
            exe = root / "kmax16_train_path_cpu_test"
            cxx = os.environ.get("CXX", "g++")
            if not shutil.which(cxx):
                self.skipTest("g++ not available")
            base_cmd = [cxx, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra",
                        "-Werror", "-I", str(REPO), str(SRC), "-o", str(exe)]
            san_cmd = base_cmd[:1] + ["-fsanitize=address,undefined",
                                      "-fno-omit-frame-pointer",
                                      "-fno-sanitize-recover=all"] + base_cmd[1:]
            compiled = subprocess.run(san_cmd, capture_output=True, text=True,
                                      timeout=300)
            sanitizers = True
            if compiled.returncode != 0 and ("libasan" in compiled.stderr
                                             or "libubsan" in compiled.stderr):
                clang = shutil.which("clang++")
                if clang:
                    compiled = subprocess.run([clang] + san_cmd[1:],
                                              capture_output=True, text=True,
                                              timeout=300)
                if compiled.returncode != 0:
                    sanitizers = False
                    compiled = subprocess.run(base_cmd, capture_output=True,
                                              text=True, timeout=300)
            self.assertEqual(compiled.returncode, 0,
                             compiled.stdout + compiled.stderr)
            env = dict(os.environ)
            if sanitizers:
                env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
                env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            run = subprocess.run([str(exe), str(pack)], capture_output=True,
                                 text=True, timeout=120, env=env)
            print(run.stdout, flush=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("KMAX16_TRAIN_PATH_OK", run.stdout)
            self.assertIn("load_meta: k_max=16", run.stdout)
            self.assertIn("Dataset::load:", run.stdout)
            self.assertIn("max_K=16", run.stdout)
            self.assertIn("cfg.k_max=16", run.stdout)
            print("sanitizers:", "ASan+UBSan" if sanitizers else "unavailable",
                  flush=True)


if __name__ == "__main__":
    unittest.main()
