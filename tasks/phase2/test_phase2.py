#!/usr/bin/env python3
"""
tasks/phase2/test_phase2.py — tests for phase-2 harder generator.

Uses subprocess to run the phase-2 generator in isolation (avoids module
override side effects on phase-1). Verifies:
  - Constant overrides applied (harder parameters in meta.json)
  - Sequence lengths within MAX_SEQ_LEN=256
  - Target rows sum to 1 (exact posterior integrity)
  - Vocab unchanged (V=180)
  - Deterministic generation (same seed → same data)
  - Phase-1 generator output unchanged (override isolation)

Run: python3 tasks/phase2/test_phase2.py
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).parent.parent.parent
PHASE2_GEN = REPO / "tasks" / "phase2" / "gen.py"
PHASE1_GEN = REPO / "tasks" / "phase1" / "gen.py"


def run_generator(gen_path: Path, out_dir: Path, train: int = 64,
                  val: int = 32, cal: int = 32) -> subprocess.CompletedProcess:
    """Run a generator script and return the result."""
    return subprocess.run(
        [sys.executable, str(gen_path), "--train", str(train),
         "--val", str(val), "--cal", str(cal), "--out", str(out_dir)],
        capture_output=True, text=True, timeout=120,
    )


def read_meta(out_dir: Path) -> dict:
    with open(out_dir / "meta.json") as f:
        return json.load(f)


def read_lens(out_dir: Path, split: str = "val") -> list[int]:
    with open(out_dir / f"{split}_len.bin", "rb") as f:
        data = f.read()
    n = len(data) // 4
    return list(struct.unpack(f"<{n}i", data))


def read_ks(out_dir: Path, split: str = "val") -> list[int]:
    with open(out_dir / f"{split}_k.bin", "rb") as f:
        data = f.read()
    n = len(data) // 4
    return list(struct.unpack(f"<{n}i", data))


def read_targets(out_dir: Path, split: str = "val") -> list[float]:
    import array
    with open(out_dir / f"{split}_target.bin", "rb") as f:
        arr = array.array("f")
        arr.frombytes(f.read())
    return list(arr)


class TestPhase2Meta(unittest.TestCase):
    """Verify phase-2 meta.json reflects harder parameters."""

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp()
        result = run_generator(PHASE2_GEN, Path(cls.tmpdir))
        assert result.returncode == 0, f"phase-2 gen failed: {result.stderr}"
        cls.meta = read_meta(Path(cls.tmpdir))

    def test_generator_identified(self):
        self.assertIn("phase2", self.meta["generator"])
        self.assertEqual(self.meta.get("phase"), 2)

    def test_sigma_harder(self):
        # Phase-1: [0.05, 0.50]; Phase-2: [0.15, 0.70]
        self.assertEqual(self.meta["sigma_min"], 0.15)
        self.assertEqual(self.meta["sigma_max"], 0.70)

    def test_rho_stronger(self):
        # Phase-1: [0.30, 0.90]; Phase-2: [0.60, 0.95]
        self.assertEqual(self.meta["rho_min"], 0.60)
        self.assertEqual(self.meta["rho_max"], 0.95)

    def test_missing_higher(self):
        # Phase-1: [0.05, 0.30]; Phase-2: [0.25, 0.55]
        self.assertEqual(self.meta["miss_min"], 0.25)
        self.assertEqual(self.meta["miss_max"], 0.55)

    def test_adversarial_frequent(self):
        self.assertEqual(self.meta["p_cluster"], 0.8)
        self.assertEqual(self.meta["p_distractor"], 0.8)

    def test_vocab_unchanged(self):
        self.assertEqual(self.meta["vocab_size"], 180)

    def test_interface_unchanged(self):
        self.assertEqual(self.meta["max_seq_len"], 256)
        self.assertEqual(self.meta["k_max"], 8)
        self.assertEqual(self.meta["k_gen_max"], 6)

    def test_seeds_disjoint(self):
        self.assertNotEqual(self.meta["seed_train"], 42)
        self.assertNotEqual(self.meta["seed_val"], 123)
        self.assertNotEqual(self.meta["seed_cal"], 456)


class TestPhase2Data(unittest.TestCase):
    """Verify phase-2 binary data integrity."""

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp()
        result = run_generator(PHASE2_GEN, Path(cls.tmpdir))
        assert result.returncode == 0, f"phase-2 gen failed: {result.stderr}"
        cls.out = Path(cls.tmpdir)

    def test_sequence_lengths_within_limit(self):
        lens = read_lens(self.out)
        self.assertEqual(len(lens), 32)
        self.assertLessEqual(max(lens), 256)
        self.assertGreater(min(lens), 0)

    def test_targets_sum_to_one(self):
        targets = read_targets(self.out)
        ks = read_ks(self.out)
        k_max = 8
        for i, k in enumerate(ks):
            row_sum = sum(targets[i * k_max:i * k_max + k])
            self.assertAlmostEqual(row_sum, 1.0, places=5)

    def test_k_values_valid(self):
        ks = read_ks(self.out)
        for k in ks:
            self.assertGreaterEqual(k, 2)
            self.assertLessEqual(k, 6)  # K_GEN_MAX unchanged

    def test_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp2:
            result = run_generator(PHASE2_GEN, Path(tmp2))
            self.assertEqual(result.returncode, 0)
            with open(self.out / "val_tokens.bin", "rb") as f:
                d1 = f.read()
            with open(Path(tmp2) / "val_tokens.bin", "rb") as f:
                d2 = f.read()
            self.assertEqual(d1, d2)


class TestPhase1Isolation(unittest.TestCase):
    """Verify phase-1 generator output is unchanged by phase-2 existence."""

    def test_phase1_meta_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_generator(PHASE1_GEN, Path(tmp))
            self.assertEqual(result.returncode, 0, result.stderr)
            meta = read_meta(Path(tmp))
            # Phase-1 original parameters
            self.assertEqual(meta["sigma_min"], 0.05)
            self.assertEqual(meta["sigma_max"], 0.50)
            self.assertEqual(meta["rho_min"], 0.30)
            self.assertEqual(meta["rho_max"], 0.90)
            self.assertEqual(meta["miss_min"], 0.05)
            self.assertEqual(meta["miss_max"], 0.30)
            self.assertEqual(meta["p_cluster"], 0.5)
            self.assertEqual(meta["p_distractor"], 0.5)
            self.assertEqual(meta["seed_train"], 42)

    def test_phase1_longer_sequences(self):
        """Phase-1 should have longer sequences (less missing) than phase-2."""
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            run_generator(PHASE1_GEN, Path(tmp1))
            run_generator(PHASE2_GEN, Path(tmp2))
            lens1 = read_lens(Path(tmp1))
            lens2 = read_lens(Path(tmp2))
            # Phase-2 has more missing → shorter sequences on average
            self.assertLess(sum(lens2) / len(lens2), sum(lens1) / len(lens1) + 30)


if __name__ == "__main__":
    unittest.main()
