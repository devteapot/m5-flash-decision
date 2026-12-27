#!/usr/bin/env python3
"""Driver-proof suite for the Option A LM driver path (pod-nl1-lm-device).

Builds the deterministic synthetic pack generator
(tools/lm_pack_fixture_gen.cpp), the real-train.cpp FakeModel harness
(tools/lm_driver_cpu_test.cpp), and the real-infer.cpp FakeModel harness
(tools/lm_infer_driver_cpu_test.cpp), then asserts:

  argv gates:
    - --lm-mode 2 / non-integer values rejected at parse time
  meta gates (both directions):
    - LM pack (lm_mode_required=1) + --lm-mode 1 -> runs the LM path
    - LM pack without the flag -> rejected (decision entry rejects LM packs)
    - decision pack + --lm-mode 1 -> rejected (flag requires lm_mode_required=1)
  decision-only flags rejected in LM mode:
    --fit-temperature, --best-output, --val-every, --brier-aux, --a1-pool,
    --strict-seq-len
  LM path behavior:
    - loads data through LmDataset (tokens+len only; no decision files)
    - corpus val_lm_nll is token-weighted (total loss sum / total predicted
      count over all batches), NOT a mean of per-batch means (the fixture's
      varying row lengths make the two differ)
    - val_lm_ppl == exp(val_lm_nll) derived on the host
    - zero-predicted val split fails closed
  checkpoint identity:
    - LM-mode run saves a checkpoint that loads in a second LM-mode run
    - LM checkpoint rejected in a decision-mode run (--init-from) and vice
      versa (cross-mode num_params fail-closed)
  infer reciprocal gate:
    - LM pack rejected by the decision infer entry before any data access
    - decision pack + valid decision checkpoint runs (default-off intact)
  default-off:
    - decision pack without --lm-mode runs the incumbent decision path

No CUDA, no GPU, no OD/PMC/external data. Run from the repo root:
    python3 tools/test_lm_driver.py
"""

import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GEN_SRC = REPO / "tools" / "lm_pack_fixture_gen.cpp"
TRAIN_SRC = REPO / "tools" / "lm_driver_cpu_test.cpp"
INFER_SRC = REPO / "tools" / "lm_infer_driver_cpu_test.cpp"

ARCH = ["--d-model", "16", "--n-heads", "4", "--n-layers", "2", "--d-ff", "32"]


def _cxx():
    return os.environ.get("CXX", "g++")


def _build(src: Path, out: Path) -> None:
    cmd = [_cxx(), "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
           "-I", str(REPO), str(src), "-o", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"build failed for {src}:\n{r.stdout}{r.stderr}"


def _run(argv, timeout=120):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)


class TestLmDriver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="lm-driver-test-")
        root = Path(cls.tmp.name)
        cls.gen = root / "gen"
        cls.train = root / "train_harness"
        cls.infer = root / "infer_harness"
        _build(GEN_SRC, cls.gen)
        _build(TRAIN_SRC, cls.train)
        _build(INFER_SRC, cls.infer)
        cls.lm_pack = root / "lm_pack"
        cls.dec_pack = root / "dec_pack"
        for pack, kind in ((cls.lm_pack, "lm"), (cls.dec_pack, "decision")):
            r = _run([str(cls.gen), "--out", str(pack), "--kind", kind])
            assert r.returncode == 0, r.stderr

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _train_argv(self, data, out, *extra):
        return [str(self.train), "--data", str(data), "--time-budget", "60",
                "--max-steps", "3", "--batch-size", "2", *ARCH,
                "--seed", "42", "--output", str(out), *extra]

    def test_01_lm_path_runs_and_aggregates_token_weighted(self):
        out = Path(self.tmp.name) / "lm_ckpt.bin"
        r = _run(self._train_argv(self.lm_pack, out, "--lm-mode", "1"))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("lm_mode:          1", r.stdout)
        self.assertIn("FAKE_LM_EVENT train_lm_batch", r.stdout)
        # Parse per-batch eval events and recompute the corpus aggregation.
        events = re.findall(
            r"FAKE_LM_EVENT eval_lm_nll steps=\d+ batch=\d+ predicted=(\d+) "
            r"loss_sum=([0-9.eE+-]+)", r.stdout)
        self.assertGreaterEqual(len(events), 2, r.stdout)
        total_sum = sum(float(s) for _, s in events)
        total_cnt = sum(int(p) for p, _ in events)
        batch_means = [float(s) / int(p) for p, s in events]
        mean_of_means = sum(batch_means) / len(batch_means)
        token_weighted = total_sum / total_cnt
        m = re.search(r"val_lm_nll:\s+([0-9.]+)", r.stdout)
        self.assertIsNotNone(m, r.stdout)
        printed = float(m.group(1))
        # Printed value == token-weighted corpus value (within print precision).
        self.assertAlmostEqual(printed, token_weighted, places=5,
                               msg=f"printed={printed} tw={token_weighted}")
        # ... and NOT the mean of per-batch means (fixture makes them differ).
        self.assertGreater(abs(token_weighted - mean_of_means), 1e-4,
                           f"tw={token_weighted} mom={mean_of_means}")
        self.assertGreater(abs(printed - mean_of_means), 1e-4)
        # Perplexity derived on the host from the printed nll.
        mp = re.search(r"val_lm_ppl:\s+([0-9.]+)", r.stdout)
        self.assertIsNotNone(mp, r.stdout)
        self.assertAlmostEqual(float(mp.group(1)), math.exp(printed), places=4)
        # Predicted count line consistent with the events.
        mc = re.search(r"val_predicted:\s+(\d+)", r.stdout)
        self.assertEqual(int(mc.group(1)), total_cnt)
        # Checkpoint saved.
        self.assertTrue(out.exists())

    def test_02_lm_pack_without_flag_rejected(self):
        r = _run(self._train_argv(self.lm_pack,
                                  Path(self.tmp.name) / "x.bin"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("lm_mode_required=1", r.stderr)
        self.assertIn("rejects LM packs", r.stderr)

    def test_03_decision_pack_with_flag_rejected(self):
        r = _run(self._train_argv(self.dec_pack,
                                  Path(self.tmp.name) / "x.bin",
                                  "--lm-mode", "1"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("requires meta.json to declare lm_mode_required=1",
                      r.stderr)

    def test_04_lm_mode_arg_validation(self):
        for bad in ("2", "-1", "abc"):
            r = _run([str(self.train), "--data", str(self.lm_pack),
                      "--lm-mode", bad, "--time-budget", "60"])
            self.assertEqual(r.returncode, 1, f"--lm-mode {bad}")
            self.assertIn("arg error", r.stderr)

    def test_05_decision_only_flags_rejected_in_lm_mode(self):
        cases = [
            (["--fit-temperature"], "--fit-temperature is decision-only"),
            # --best-output requires --val-every > 0 at parse time; pass both
            # so parse succeeds and the LM-mode rejection fires (best-output
            # is checked before val-every in the LM path).
            (["--best-output", str(Path(self.tmp.name) / "best.bin"),
              "--val-every", "1"], "--best-output is decision-only"),
            (["--val-every", "1"], "--val-every is decision-only"),
            (["--brier-aux", "0.1"], "--brier-aux is decision-only"),
            (["--a1-pool"], "--a1-pool is decision-only"),
            (["--strict-seq-len"], "--strict-seq-len runs decision-only"),
        ]
        for extra, msg in cases:
            with self.subTest(flag=extra[0]):
                r = _run(self._train_argv(self.lm_pack,
                                          Path(self.tmp.name) / "x.bin",
                                          "--lm-mode", "1", *extra))
                self.assertEqual(r.returncode, 1, f"{extra}: {r.stdout}")
                self.assertIn(msg, r.stderr)

    def test_06_zero_predicted_fails_closed(self):
        # Rewrite both splits as all-len-1 rows with proper PAD-right
        # structure: every row contributes zero predicted positions.
        pack = Path(self.tmp.name) / "zero_pack"
        shutil.copytree(self.lm_pack, pack)
        n_train = 6
        n_val = 5
        T = 8
        for split, n in (("train", n_train), ("val", n_val)):
            tokens = []
            for i in range(n):
                row = [5 + (i % 50)] + [0] * (T - 1)  # valid token, then PAD
                tokens.extend(row)
            (pack / f"{split}_tokens.bin").write_bytes(
                struct.pack(f"<{len(tokens)}H", *tokens))
            (pack / f"{split}_len.bin").write_bytes(
                struct.pack(f"<{n}i", *([1] * n)))
        r = _run(self._train_argv(pack, Path(self.tmp.name) / "x.bin",
                                  "--lm-mode", "1"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("zero predicted positions", r.stderr)

    def test_07_cross_mode_checkpoint_rejection(self):
        root = Path(self.tmp.name)
        lm_ckpt = root / "lm_mode_ckpt.bin"
        dec_ckpt = root / "dec_mode_ckpt.bin"
        # LM-mode run saves an LM checkpoint.
        r = _run(self._train_argv(self.lm_pack, lm_ckpt, "--lm-mode", "1"))
        self.assertEqual(r.returncode, 0, r.stderr)
        # Decision-mode run saves a decision checkpoint (default-off path).
        r = _run(self._train_argv(self.dec_pack, dec_ckpt))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("FAKE_EVENT train_batch", r.stdout)  # decision path ran
        # LM checkpoint loads in a second LM-mode run (same mode).
        r = _run(self._train_argv(self.lm_pack, root / "y.bin",
                                  "--lm-mode", "1",
                                  "--init-from", str(lm_ckpt)))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("FAKE_EVENT load_ok", r.stdout)
        # LM checkpoint rejected in a decision-mode run.
        r = _run(self._train_argv(self.dec_pack, root / "y.bin",
                                  "--init-from", str(lm_ckpt)))
        self.assertEqual(r.returncode, 1)
        self.assertIn("init-from load error", r.stderr)
        # Decision checkpoint rejected in an LM-mode run.
        r = _run(self._train_argv(self.lm_pack, root / "y.bin",
                                  "--lm-mode", "1",
                                  "--init-from", str(dec_ckpt)))
        self.assertEqual(r.returncode, 1)
        self.assertIn("init-from load error", r.stderr)

    def test_08_infer_reciprocal_gate(self):
        root = Path(self.tmp.name)
        # LM pack rejected by the decision infer entry before data access.
        r = _run([str(self.infer), "--data", str(self.lm_pack),
                   "--checkpoint", str(root / "nonexistent.bin")])
        self.assertEqual(r.returncode, 1)
        self.assertIn("lm_mode_required=1", r.stderr)
        self.assertIn("decision infer entry rejects LM packs", r.stderr)
        # Decision pack + valid decision checkpoint runs (default-off intact).
        dec_ckpt = root / "dec_mode_ckpt.bin"
        if not dec_ckpt.exists():
            r = _run(self._train_argv(self.dec_pack, dec_ckpt))
            self.assertEqual(r.returncode, 0, r.stderr)
        r = _run([str(self.infer), "--data", str(self.dec_pack),
                  "--checkpoint", str(dec_ckpt), *ARCH,
                  "--num-examples", "2"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("FAKE_EVENT eval", r.stdout)

    def test_09_default_off_decision_path_unchanged_shape(self):
        r = _run(self._train_argv(self.dec_pack,
                                  Path(self.tmp.name) / "dec.bin"))
        self.assertEqual(r.returncode, 0, r.stderr)
        for line in ("val_nll:", "val_brier:", "val_acc:", "num_steps:",
                     "FAKE_EVENT train_batch", "FAKE_EVENT eval"):
            self.assertIn(line, r.stdout)
        self.assertNotIn("val_lm_nll", r.stdout)
        self.assertNotIn("lm_mode:          1", r.stdout)


if __name__ == "__main__":
    unittest.main()
