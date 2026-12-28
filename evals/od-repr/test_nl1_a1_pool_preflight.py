#!/usr/bin/env python3
"""test_nl1_a1_pool_preflight.py — mandatory --a1-pool preflight rejection
(lead ruling 2026-12-27).

Layers proven (all CPU-only, synthetic fixtures):
  1. Data declaration: format_nl1.build_split emits meta.a1_pool_required=1
     (covered in test_format_nl1.py::TestGuardIntersection).
  2. CPU harness preflight mode (nl1_transfer_cpu_test a1-pool-preflight):
     production load_meta reads the declaration; required-and-flag-missing ->
     exit 1; flag set -> exit 0; legacy meta (field absent) -> exit 0
     (unchanged); malformed value (2) -> load_meta throws -> exit 1.
  3. Runner-level enforcement through the REAL src/train.cpp main
     (nl1_fresh_load_cpu_test.cpp FakeModel backend): data declaring
     a1_pool_required=1 without --a1-pool -> exit 1 with the data error
     BEFORE any model init/step; with --a1-pool -> exit 0; legacy meta
     without the field and no flag -> exit 0 (incumbent behavior unchanged).
  4. src/infer.cpp carries the same meta-gated check (source anchor; the
     infer driver cannot be instantiated on CPU without a GPU, so the
     train.cpp runtime proof + identical check code is the evidence).
  5. rig-argv-preflight (untracked rig-root tool, outside this worktree)
     should mirror the check at submit time — flagged to lead in the
     package-D report; not modified here (out of worktree scope).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "od-adapter"))

import format_nl1 as f1  # noqa: E402
import nl1_transfer_proof as proof  # noqa: E402
import test_nl1_fresh_load as tfl  # noqa: E402  (fixture builder + constants)

GEN_CPP = HERE / "nl1_transfer_cpu_test.cpp"
FRESH_CPP = HERE / "nl1_fresh_load_cpu_test.cpp"


def compile_cpp(src: Path, out: Path, sanitize: bool = False) -> None:
    base = ["-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
            "-I", str(REPO)]
    san = (["-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-fno-omit-frame-pointer"] if sanitize else [])
    last = ""
    for cxx in ("g++", "clang++"):
        p = subprocess.run([cxx] + base + san + [str(src), "-o", str(out)],
                           capture_output=True, text=True, timeout=300)
        if p.returncode == 0:
            return
        last = p.stderr[-300:]
    raise RuntimeError(f"build failed for {src}: {last}")


class TestA1PoolPreflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="nl1-a1pool-")
        root = Path(cls._tmp.name)
        cls.harness = root / "harness"
        cls.fresh = root / "fresh"
        cls.gen = root / "gen"
        compile_cpp(GEN_CPP, cls.harness, sanitize=True)   # ASan/UBSan build
        compile_cpp(FRESH_CPP, cls.fresh, sanitize=True)
        compile_cpp(GEN_CPP, cls.gen, sanitize=False)
        cls.fixture = tfl.build_fixture(root, cls.gen)
        # legacy variant: same data, meta without the a1_pool_required field
        cls.legacy = root / "legacy_data"
        shutil.copytree(cls.fixture["data"], cls.legacy)
        meta_path = cls.legacy / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta.pop("a1_pool_required", None)
        meta.pop("guard_intersection", None)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                             encoding="utf-8")
        # malformed variant: a1_pool_required=2 must fail load_meta
        cls.malformed = root / "malformed_data"
        shutil.copytree(cls.fixture["data"], cls.malformed)
        mp = cls.malformed / "meta.json"
        m2 = json.loads(mp.read_text())
        m2["a1_pool_required"] = 2
        mp.write_text(json.dumps(m2, indent=2, ensure_ascii=False),
                      encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _preflight(self, data: Path, flag: int) -> subprocess.CompletedProcess:
        return subprocess.run([str(self.harness), "a1-pool-preflight",
                               str(data), str(flag)],
                              capture_output=True, text=True, timeout=60,
                              env={"ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                                   "UBSAN_OPTIONS": "halt_on_error=1",
                                   **__import__("os").environ})

    def _run_train(self, data: Path, *extra: str) -> subprocess.CompletedProcess:
        root = Path(self._tmp.name)
        cmd = [str(self.fresh), "--data", str(data),
               "--time-budget", "60", "--max-steps", "2",
               "--batch-size", "1", "--seq-len", str(tfl.MAX_SEQ_LEN),
               "--d-model", str(tfl.D_MODEL), "--n-heads", str(tfl.N_HEADS),
               "--n-layers", str(tfl.N_LAYERS), "--d-ff", str(tfl.D_FF),
               "--seed", "42", "--eval-every", "1", "--val-every", "1",
               "--output", str(root / "final_preflight.bin"), *extra]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                              env={"ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                                   "UBSAN_OPTIONS": "halt_on_error=1",
                                   **__import__("os").environ})

    def test_harness_rejects_required_without_flag(self):
        p = self._preflight(self.fixture["data"], 0)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("A1_POOL_PREFLIGHT_REJECT", p.stderr)
        self.assertIn("declared=1", p.stdout)

    def test_harness_accepts_required_with_flag(self):
        p = self._preflight(self.fixture["data"], 1)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("A1_POOL_PREFLIGHT_OK", p.stdout)

    def test_harness_legacy_meta_unchanged(self):
        for flag in (0, 1):
            p = self._preflight(self.legacy, flag)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("declared=0", p.stdout)

    def test_harness_malformed_value_fails_closed(self):
        p = self._preflight(self.malformed, 1)
        self.assertEqual(p.returncode, 1)
        self.assertIn("a1_pool_required must be 0 or 1", p.stderr)

    def test_runner_rejects_required_without_flag(self):
        """REAL train.cpp main: meta declares a1_pool_required=1, no flag ->
        exit 1 at preflight, before any model init or step."""
        p = self._run_train(self.fixture["data"])
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("a1_pool_required=1", p.stderr)
        self.assertNotIn("FAKE_EVENT init", p.stdout)
        self.assertNotIn("FAKE_EVENT train_batch", p.stdout)

    def test_runner_accepts_required_with_flag(self):
        p = self._run_train(self.fixture["data"], "--a1-pool")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("FAKE_EVENT init", p.stdout)
        self.assertIn("FAKE_EVENT step", p.stdout)

    def test_runner_legacy_meta_unchanged(self):
        """Incumbent behavior unchanged: legacy meta (field absent) without
        --a1-pool still runs."""
        p = self._run_train(self.legacy)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("FAKE_EVENT step", p.stdout)

    def test_runner_malformed_meta_fails_closed(self):
        p = self._run_train(self.malformed, "--a1-pool")
        self.assertEqual(p.returncode, 1)
        self.assertIn("meta load error", p.stderr)

    def test_infer_cpp_carries_same_check(self):
        text = (REPO / "src" / "infer.cpp").read_text()
        self.assertIn("meta.a1_pool_required == 1 && !args.a1_pool", text)
        self.assertIn("a1_pool_required=1 but --a1-pool was not passed", text)
        train = (REPO / "src" / "train.cpp").read_text()
        self.assertIn("meta.a1_pool_required == 1 && !args.a1_pool", train)
        # the check sits at preflight: after load_meta, before data load/model init
        for name, src in (("train.cpp", train), ("infer.cpp", text)):
            lines = src.splitlines()
            check = next(i for i, l in enumerate(lines)
                         if "meta.a1_pool_required == 1" in l)
            load = next(i for i, l in enumerate(lines) if "load_meta(args.data_dir)" in l)
            init = next(i for i, l in enumerate(lines) if "create_model()" in l)
            self.assertLess(load, check, name)
            self.assertLess(check, init, name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
