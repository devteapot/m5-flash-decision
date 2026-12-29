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

M64 = (1 << 64) - 1


class _Rng:
    """Exact Python mirror of src/common.h Rng (xorshift64*) so tests can
    simulate the driver's deterministic draw schedule for RNG/step accounting.
    """

    def __init__(self, seed):
        self.state = (seed if seed else 0x9E3779B97F4A7C15) & M64

    def next_u64(self):
        s = self.state
        s = (s ^ (s >> 12)) & M64
        s = (s ^ ((s << 25) & M64)) & M64
        s = (s ^ (s >> 27)) & M64
        self.state = s
        return (s * 0x2545F4914F6CDD1D) & M64

    def next_int(self, n):
        return self.next_u64() % n


T_FIX = 8   # fixture pack max_seq_len (tools/lm_pack_fixture_gen.cpp)
PAD = 0     # fixture pack pad_token


def _row(tokens):
    """One PAD-right fixture row; valid-region tokens must be 2..63 (not the
    pad 0 / unk 1 specials) and length in [1, T_FIX]."""
    assert 1 <= len(tokens) <= T_FIX
    assert all(2 <= t < 64 for t in tokens)
    return list(tokens) + [PAD] * (T_FIX - len(tokens))


def _write_split(pack, split, rows):
    toks, lens = [], []
    for r in rows:
        toks.extend(_row(r))
        lens.append(len(r))
    (pack / f"{split}_tokens.bin").write_bytes(
        struct.pack(f"<{len(toks)}H", *toks))
    (pack / f"{split}_len.bin").write_bytes(
        struct.pack(f"<{len(lens)}i", *lens))


def _write_split_raw(pack, split, rows_full, lens):
    """Raw split writer for malformed-negative fixtures (no validation)."""
    toks = [t for r in rows_full for t in r]
    (pack / f"{split}_tokens.bin").write_bytes(
        struct.pack(f"<{len(toks)}H", *toks))
    (pack / f"{split}_len.bin").write_bytes(
        struct.pack(f"<{len(lens)}i", *lens))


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

    def _train_argv_z(self, data, out, batch, max_steps, *extra):
        return [str(self.train), "--data", str(data), "--time-budget", "60",
                "--max-steps", str(max_steps), "--batch-size", str(batch),
                *ARCH, "--seed", "42", "--output", str(out), *extra]

    def _make_pack(self, name, train_rows, val_rows):
        pack = Path(self.tmp.name) / name
        shutil.copytree(self.lm_pack, pack)
        _write_split(pack, "train", train_rows)
        _write_split(pack, "val", val_rows)
        return pack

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

    # ----- opt-in valid zero-predicted LM rows (lead assignment fix 1) -----

    def test_10_zero_predicted_flag_gates(self):
        out = Path(self.tmp.name) / "x.bin"
        for bad in ("2", "-1", "abc"):
            r = _run([str(self.train), "--data", str(self.lm_pack),
                      "--lm-mode", "1", "--lm-allow-zero-predicted", bad,
                      "--time-budget", "60"])
            self.assertEqual(r.returncode, 1, f"--lm-allow-zero-predicted {bad}")
            self.assertIn("arg error", r.stderr)
        # LM-path-only opt-in rejected on the decision path
        r = _run(self._train_argv(self.dec_pack, out,
                                  "--lm-allow-zero-predicted", "1"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("LM-path-only opt-in", r.stderr)

    def test_11_mixed_len1_eval_full_corpus_equivalence(self):
        # val lengths [1, 1, 3, 5, 2, 1, 4]: zero-predicted rows at indices
        # 0, 1, 5; with B=2 the FIRST eval batch is all-len1 (the exact crash
        # shape the opt-in fixes); the last row is len=4 so every proper
        # prefix metric differs from the full-corpus metric.
        val_rows = [[2], [3], [4, 5, 6], [7, 8, 9, 10, 11], [12, 13],
                    [14], [15, 16, 17, 18]]
        train_rows = [[20, 21], [22, 23, 24], [25, 26, 27, 28]]
        pack = self._make_pack("mixed_pack", train_rows, val_rows)
        lens = [len(r) for r in val_rows]
        n = len(val_rows)
        total_predicted = sum(max(0, l - 1) for l in lens)
        zero_rows = sum(1 for l in lens if l < 2)
        self.assertEqual((total_predicted, zero_rows), (10, 3))

        printed_by_tag = {}
        for tag, batch in (("b1", 1), ("b2", 2), ("b8", 8)):
            out = Path(self.tmp.name) / f"mixed_{tag}.bin"
            r = _run(self._train_argv_z(pack, out, batch, 2, "--lm-mode", "1",
                                         "--lm-allow-zero-predicted", "1",
                                         "--eval-every", "1"))
            self.assertEqual(r.returncode, 0, f"{tag}: {r.stderr}")
            events = re.findall(
                r"FAKE_LM_EVENT eval_lm_nll steps=\d+ batch=\d+ predicted=(\d+) "
                r"loss_sum=([0-9.eE+-]+)", r.stdout)
            # every eval batch visited, in fixed order
            self.assertEqual(len(events), (n + batch - 1) // batch,
                             f"{tag}: {r.stdout}")
            total_sum = sum(float(s) for _, s in events)
            total_cnt = sum(int(p) for p, _ in events)
            self.assertEqual(total_cnt, total_predicted, f"{tag}")
            m = re.search(r"val_lm_nll:\s+([0-9.]+)", r.stdout)
            printed = float(m.group(1))
            # printed metric == independent recomputation over the COMPLETE
            # event stream (full corpus, never a prefix)
            self.assertAlmostEqual(printed, total_sum / total_cnt, places=5,
                                   msg=f"{tag}: {r.stdout}")
            mz = re.search(r"val_zero_predicted_rows:\s+(\d+)", r.stdout)
            self.assertEqual(int(mz.group(1)), zero_rows, f"{tag}")
            mc = re.search(r"val_predicted:\s+(\d+)", r.stdout)
            self.assertEqual(int(mc.group(1)), total_predicted, f"{tag}")
            printed_by_tag[tag] = printed
            if tag == "b1":
                # B=1: every val row is its own batch -> per-row visitation
                # proof, with zero-predicted rows present as predicted=0
                # events contributing 0/0.
                self.assertEqual(len(events), n)
                zero_events = [(p, s) for p, s in events if int(p) == 0]
                self.assertEqual(len(zero_events), zero_rows)
                for _, s in zero_events:
                    self.assertEqual(float(s), 0.0)
                # not a prefix metric: every proper prefix recomputation
                # (with nonzero predicted count) differs from the full value
                full = total_sum / total_cnt
                for k in range(1, n):
                    ps = sum(float(s) for _, s in events[:k])
                    pc = sum(int(p) for p, _ in events[:k])
                    if pc > 0:
                        self.assertGreater(abs(full - ps / pc), 1e-9,
                                           f"prefix {k} must differ")
        # batching-independent: identical corpus metric across batch sizes
        # (B=1 per-row, B=2 with an all-len1 batch, B=8 single full batch)
        self.assertAlmostEqual(printed_by_tag["b1"], printed_by_tag["b2"],
                               places=5)
        self.assertAlmostEqual(printed_by_tag["b1"], printed_by_tag["b8"],
                               places=5)

        # default-off on the same mixed pack still fails closed (the crash
        # shape the opt-in fixes): all-len1 batch (B=2) and len=1 row (B=1)
        for batch in (2, 1):
            r = _run(self._train_argv_z(pack, Path(self.tmp.name) /
                                         f"mixed_off{batch}.bin", batch, 2,
                                         "--lm-mode", "1"))
            self.assertNotEqual(r.returncode, 0, f"default-off B={batch}")
            self.assertIn("zero predicted positions", r.stderr)

    def test_12_all_len1_splits_under_opt_in(self):
        out = Path(self.tmp.name) / "x.bin"
        # all-len1 VAL split: every row visited+validated, total predicted == 0
        # -> the driver fails closed (fail if total predicted is zero)
        pack = self._make_pack("alllen1_val_pack",
                               [[20, 21], [22, 23, 24]],
                               [[2], [3], [4], [5]])
        r = _run(self._train_argv_z(pack, out, 2, 2, "--lm-mode", "1",
                                     "--lm-allow-zero-predicted", "1"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("zero predicted positions across the val split",
                      r.stderr)
        # all-len1 TRAIN split: every draw is a counted no-op; the optimizer
        # never runs; the run still completes and evaluates normally
        pack2 = self._make_pack("alllen1_train_pack",
                                [[2], [3], [4]],
                                [[20, 21, 22], [23, 24]])
        r = _run(self._train_argv_z(pack2, Path(self.tmp.name) / "y.bin", 1, 4,
                                     "--lm-mode", "1",
                                     "--lm-allow-zero-predicted", "1",
                                     "--eval-every", "1"))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.count("ZERO-POSITION draw no-op"), 4)
        m = re.search(r"num_steps:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), 4)
        m = re.search(r"train_zero_position_draws:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), 4)
        m = re.search(r"train_zero_position_rows:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), 4)
        m = re.search(r"train_predicted:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), 0)
        self.assertEqual(r.stdout.count("FAKE_EVENT step"), 0)

    def test_13_zero_position_train_draws_rng_accounting(self):
        # train lengths [2, 1, 3, 1, 4, 1]: len=1 rows at indices 1, 3, 5
        train_rows = [[20, 21], [22], [23, 24, 25], [26],
                      [27, 28, 29, 30], [31]]
        train_lens = [len(r) for r in train_rows]
        val_rows = [[40, 41, 42], [43, 44], [45, 46, 47, 48]]
        pack = self._make_pack("rng_pack", train_rows, val_rows)
        n_train = len(train_rows)
        max_steps, batch, seed = 16, 1, 42

        # Exact mirror of the driver's draw schedule: Rng(seed+1), B draws
        # per scheduled step, in order.
        rng = _Rng(seed + 1)
        draws = [[rng.next_int(n_train) for _ in range(batch)]
                 for _ in range(max_steps)]
        noop_steps = [i for i, d in enumerate(draws)
                      if all(train_lens[idx] < 2 for idx in d)]
        self.assertTrue(noop_steps, "fixture must yield zero-position draws")
        step_predicted = {}
        for i, d in enumerate(draws):
            if i in noop_steps:
                continue
            step_predicted[i + 1] = sum(max(0, train_lens[idx] - 1)
                                         for idx in d)

        out = Path(self.tmp.name) / "rng.bin"
        r = _run(self._train_argv_z(pack, out, batch, max_steps, "--lm-mode", "1",
                                     "--lm-allow-zero-predicted", "1",
                                     "--eval-every", "1", "--seed", str(seed)))
        self.assertEqual(r.returncode, 0, r.stderr)
        # every scheduled step called the model entry (visited + validated)
        self.assertEqual(r.stdout.count("FAKE_LM_EVENT train_lm_batch"),
                         max_steps)
        # no-op markers == simulated zero-position draws, in step order,
        # sequentially numbered, one zero-position row each (B=1)
        markers = re.findall(
            r"step (\d+) \([0-9.]+s\): ZERO-POSITION draw no-op #(\d+) "
            r"\(rows=(\d+)", r.stdout)
        self.assertEqual(len(markers), len(noop_steps))
        self.assertEqual([int(m[0]) for m in markers],
                         [i + 1 for i in noop_steps])
        for k, m in enumerate(markers):
            self.assertEqual(int(m[1]), k + 1)
            self.assertEqual(int(m[2]), batch)
        # optimizer ran exactly max_steps - noops times (skipped on no-ops)
        self.assertEqual(r.stdout.count("FAKE_EVENT step"),
                         max_steps - len(noop_steps))
        # per-step printed predicted counts match the simulated draws exactly
        # (this also pins the Python Rng mirror against the C++ Rng)
        printed = {int(s): int(p) for s, p in re.findall(
            r"step (\d+) \([0-9.]+s\): train_lm_nll=[0-9.]+ "
            r"train_predicted=(\d+)", r.stdout)}
        self.assertEqual(printed, step_predicted)
        # disclosed totals
        m = re.search(r"num_steps:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), max_steps)
        m = re.search(r"train_zero_position_draws:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), len(noop_steps))
        m = re.search(r"train_zero_position_rows:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), len(noop_steps) * batch)
        m = re.search(r"train_predicted:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), sum(step_predicted.values()))
        # default-off on the same fixture still crashes on the first
        # zero-position draw (fail-closed default preserved)
        r = _run(self._train_argv_z(pack, Path(self.tmp.name) / "rng_off.bin",
                                     batch, max_steps, "--lm-mode", "1",
                                     "--seed", str(seed)))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("zero predicted positions", r.stderr)

    def test_14_malformed_negatives_under_opt_in(self):
        out = Path(self.tmp.name) / "x.bin"
        train_rows = [[20, 21], [22, 23, 24]]
        base_val = [[40, 41, 42], [43, 44]]

        def run_case(name, rows_full, lens, expect):
            pack = Path(self.tmp.name) / name
            shutil.copytree(self.lm_pack, pack)
            _write_split(pack, "train", train_rows)
            _write_split_raw(pack, "val", rows_full, lens)
            r = _run(self._train_argv_z(pack, out, 2, 1, "--lm-mode", "1",
                                         "--lm-allow-zero-predicted", "1"))
            self.assertNotEqual(r.returncode, 0, f"{name}: {r.stdout}")
            self.assertIn(expect, r.stderr, f"{name}: {r.stderr}")

        pad_row = lambda toks: list(toks) + [PAD] * (T_FIX - len(toks))
        # len=0 (load-time fail-closed)
        run_case("bad_len0", [pad_row([40]), pad_row([41, 42])], [0, 2],
                 "out of range")
        # len>T (load-time)
        run_case("bad_lenT", [pad_row([40, 41, 42]), pad_row([43, 44])],
                 [9, 2], "out of range")
        # token >= vocab in the valid region (load-time)
        run_case("bad_tok", [pad_row([40, 64]), pad_row([41, 42])], [2, 2],
                 "vocab_size")
        # non-PAD token in the padding region (load-time)
        run_case("bad_pad", [pad_row([40, 41, 5]), pad_row([42, 43])], [2, 2],
                 "PAD-right")
        # PAD label at a predicted position (batch-time, load passes)
        run_case("bad_padlabel", [pad_row([40, 0]), pad_row([41, 42])],
                 [2, 2], "invalid LM label")
        # UNK label at a predicted position (batch-time, load passes)
        run_case("bad_unklabel", [pad_row([40, 1]), pad_row([41, 42])],
                 [2, 2], "invalid LM label")
        # sanity: the well-formed base val split runs clean under the opt-in
        pack = self._make_pack("good_pack", train_rows, base_val)
        r = _run(self._train_argv_z(pack, out, 2, 1, "--lm-mode", "1",
                                     "--lm-allow-zero-predicted", "1"))
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_15_default_off_output_identity(self):
        # flag off on a clean LM pack: no new output lines, incumbent shape
        out = Path(self.tmp.name) / "off.bin"
        r = _run(self._train_argv(self.lm_pack, out, "--lm-mode", "1"))
        self.assertEqual(r.returncode, 0, r.stderr)
        for absent in ("val_zero_predicted_rows", "train_zero_position_draws",
                       "train_zero_position_rows", "ZERO-POSITION",
                       "lm_allow_zero_predicted", "eval_zero_predicted",
                       "LM_PROBE_", "LM_SANITY_PROBE"):
            self.assertNotIn(absent, r.stdout)

    def test_16_sanity_probe_initial_final_markers_and_counters(self):
        out = Path(self.tmp.name) / "sanity.bin"
        r = _run(self._train_argv(self.lm_pack, out, "--lm-mode", "1",
                                  "--lm-sanity-probe", "1", "--eval-every", "1"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("LM_SANITY_PROBE_MARKERS_OK=1", r.stdout)
        loaded = re.search(r"loaded \(LM\): (\d+) train examples, (\d+) val examples",
                           r.stdout)
        self.assertIsNotNone(loaded, r.stdout)
        val_rows = int(loaded.group(2))
        for split in ("TRAIN", "VAL"):
            initial = re.search(rf"LM_PROBE_INITIAL_{split}_NLL=([0-9.]+)", r.stdout)
            final = re.search(rf"LM_PROBE_FINAL_{split}_NLL=([0-9.]+)", r.stdout)
            self.assertIsNotNone(initial, r.stdout)
            self.assertIsNotNone(final, r.stdout)
            # FakeModel.step deliberately leaves parameters unchanged.
            self.assertEqual(float(initial.group(1)), float(final.group(1)))
            ip = re.search(rf"LM_PROBE_INITIAL_{split}_PREDICTED=(\d+)", r.stdout)
            fp = re.search(rf"LM_PROBE_FINAL_{split}_PREDICTED=(\d+)", r.stdout)
            self.assertGreater(int(ip.group(1)), 0)
            self.assertEqual(int(ip.group(1)), int(fp.group(1)))
        self.assertEqual(int(re.search(r"LM_PROBE_INITIAL_TRAIN_ROWS=(\d+)", r.stdout).group(1)), 1)
        self.assertEqual(int(re.search(r"LM_PROBE_FINAL_TRAIN_ROWS=(\d+)", r.stdout).group(1)), 1)
        self.assertEqual(int(re.search(r"LM_PROBE_INITIAL_VAL_ROWS=(\d+)", r.stdout).group(1)), val_rows)
        self.assertEqual(int(re.search(r"LM_PROBE_FINAL_VAL_ROWS=(\d+)", r.stdout).group(1)), val_rows)
        self.assertEqual(int(re.search(r"num_steps:\s+(\d+)", r.stdout).group(1)), 3)

    def test_17_sanity_probe_rejects_capped_val(self):
        r = _run(self._train_argv(self.lm_pack, Path(self.tmp.name) / "cap.bin",
                                  "--lm-mode", "1", "--lm-sanity-probe", "1",
                                  "--eval-batches", "1"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("full probe-pack val", r.stderr)

    def test_18_sanity_probe_requires_fresh_init_and_positive_steps(self):
        cases = [
            (self._train_argv(self.lm_pack, Path(self.tmp.name) / "init.bin",
                              "--lm-mode", "1", "--lm-sanity-probe", "1",
                              "--init-from", "missing.bin"), "fresh random initialization"),
            (self._train_argv_z(self.lm_pack, Path(self.tmp.name) / "steps.bin",
                                2, 0, "--lm-mode", "1", "--lm-sanity-probe", "1"),
             "--max-steps > 0"),
            (self._train_argv(self.lm_pack, Path(self.tmp.name) / "bad.bin",
                              "--lm-mode", "1", "--lm-sanity-probe", "2"),
             "--lm-sanity-probe must be exactly 0 or 1"),
        ]
        for argv, message in cases:
            with self.subTest(message=message):
                r = _run(argv)
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertIn(message, r.stderr)

    def test_19_sanity_probe_is_lm_only(self):
        r = _run(self._train_argv(self.dec_pack, Path(self.tmp.name) / "dec.bin",
                                  "--lm-sanity-probe", "1"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("LM-path-only", r.stderr)

    # ------------------------------------------------------------------
    # Gradient-accumulation production-loop tests (--grad-accum N>1)
    # ------------------------------------------------------------------

    def test_20_grad_accum_window_unequal_predicted_scale(self):
        """N=3 window: microbatches draw different rows -> unequal P_i.
        scale_grads must be called exactly once per window with factor
        == 1/P_total (NOT 1/N, NOT per-microbatch 1/P_i). step() once per
        window. train_lm_batch_accum called N times per window."""
        # Fixture train rows: lengths [2,3,4,5,6,7] -> predicted [1,2,3,4,5,6]
        # 6 train examples. B=2, N=3, max_steps=2 -> 2 windows x 3 micros x 2
        # draws = 12 total draws from Rng(43).
        train_lens = [2, 3, 4, 5, 6, 7]
        n_train = len(train_lens)
        B, N, max_steps, seed = 2, 3, 2, 42

        rng = _Rng(seed + 1)
        # Simulate the exact draw schedule: per window, N microbatches x B draws
        windows = []
        for _w in range(max_steps):
            micros = []
            for _m in range(N):
                draws = [rng.next_int(n_train) for _ in range(B)]
                micros.append(sum(max(0, train_lens[i] - 1) for i in draws))
            windows.append(micros)

        out = Path(self.tmp.name) / "ga20.bin"
        r = _run(self._train_argv_z(self.lm_pack, out, B, max_steps,
                                     "--lm-mode", "1", "--grad-accum", str(N),
                                     "--eval-every", "1", "--seed", str(seed)))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

        # train_lm_batch_accum called N*max_steps times; train_lm_batch (the
        # non-accum entry) never called on the N>1 path
        self.assertEqual(r.stdout.count("FAKE_LM_EVENT train_lm_batch_accum"),
                         N * max_steps)
        self.assertEqual(r.stdout.count("FAKE_LM_EVENT train_lm_batch "), 0)

        # scale_grads called exactly once per window (max_steps times)
        scale_events = re.findall(
            r"FAKE_EVENT scale_grads factor=([0-9.eE+-]+)", r.stdout)
        self.assertEqual(len(scale_events), max_steps)

        # step() called exactly once per window
        self.assertEqual(r.stdout.count("FAKE_EVENT step"), max_steps)

        # Each window's scale factor == 1/P_total for that window
        for w, micros in enumerate(windows):
            p_total = sum(micros)
            expected_scale = 1.0 / p_total
            got = float(scale_events[w])
            self.assertAlmostEqual(got, expected_scale, places=6,
                                   msg=f"window {w}: micros={micros} "
                                       f"P_total={p_total} scale={got}")

        # Per-window printed predicted counts match the simulation
        printed = [int(p) for p in re.findall(
            r"train_predicted=(\d+) \(grad_accum=", r.stdout)]
        self.assertEqual(printed, [sum(m) for m in windows])

        # num_steps == max_steps (step_idx advances once per WINDOW)
        m = re.search(r"num_steps:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), max_steps)

    def test_21_grad_accum_zero_pred_microbatches_mixed(self):
        """N=2 with some zero-predicted microbatches (len=1 rows drawn) and
        some non-zero: window still runs the optimizer with scale 1/P_total
        where P_total sums only the non-zero microbatches."""
        # Custom pack: train rows with lengths [1, 1, 4, 4] -> predicted
        # [0, 0, 3, 3]. B=1, N=2. Some windows will draw a len=1 row (P=0
        # microbatch) alongside a len=4 row (P=3 microbatch).
        train_rows = [[20], [21], [22, 23, 24, 25], [26, 27, 28, 29]]
        train_lens = [len(r) for r in train_rows]
        val_rows = [[40, 41, 42], [43, 44]]
        pack = self._make_pack("ga21_pack", train_rows, val_rows)
        n_train = len(train_rows)
        B, N, max_steps, seed = 1, 2, 8, 42

        rng = _Rng(seed + 1)
        windows = []
        for _w in range(max_steps):
            micros = []
            for _m in range(N):
                idx = rng.next_int(n_train)
                micros.append(max(0, train_lens[idx] - 1))
            windows.append(micros)

        out = Path(self.tmp.name) / "ga21.bin"
        r = _run(self._train_argv_z(pack, out, B, max_steps,
                                     "--lm-mode", "1", "--grad-accum", str(N),
                                     "--lm-allow-zero-predicted", "1",
                                     "--eval-every", "1", "--seed", str(seed)))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

        # Every microbatch called the accum entry (visited + validated)
        self.assertEqual(r.stdout.count("FAKE_LM_EVENT train_lm_batch_accum"),
                         N * max_steps)

        # Windows where BOTH micros are zero-predicted -> optimizer skipped,
        # ZERO-POSITION window marker. Windows with at least one non-zero
        # micro -> scale_grads + step.
        all_zero = [w for w, m in enumerate(windows) if sum(m) == 0]
        non_zero = [w for w, m in enumerate(windows) if sum(m) > 0]

        markers = re.findall(r"ZERO-POSITION grad-accum window no-op", r.stdout)
        self.assertEqual(len(markers), len(all_zero))
        self.assertEqual(r.stdout.count("FAKE_EVENT step"), len(non_zero))
        scale_events = re.findall(
            r"FAKE_EVENT scale_grads factor=([0-9.eE+-]+)", r.stdout)
        self.assertEqual(len(scale_events), len(non_zero))
        for k, w in enumerate(non_zero):
            p_total = sum(windows[w])
            self.assertAlmostEqual(float(scale_events[k]), 1.0 / p_total,
                                   places=6)

    def test_22_grad_accum_all_zero_window_skips_optimizer(self):
        """All microbatches in a window return P=0 -> optimizer skipped,
        step counted, prominent marker. Same semantics as incumbent
        zero-position draw at window granularity."""
        # All train rows are len=1 -> every microbatch is zero-predicted
        train_rows = [[20], [21], [22]]
        val_rows = [[40, 41, 42]]
        pack = self._make_pack("ga22_pack", train_rows, val_rows)
        B, N, max_steps = 1, 3, 4

        out = Path(self.tmp.name) / "ga22.bin"
        r = _run(self._train_argv_z(pack, out, B, max_steps,
                                     "--lm-mode", "1", "--grad-accum", str(N),
                                     "--lm-allow-zero-predicted", "1",
                                     "--eval-every", "1"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # All windows are all-zero: no scale_grads, no step, all markers
        self.assertEqual(r.stdout.count("FAKE_EVENT scale_grads"), 0)
        self.assertEqual(r.stdout.count("FAKE_EVENT step"), 0)
        self.assertEqual(r.stdout.count("ZERO-POSITION grad-accum window"),
                         max_steps)
        m = re.search(r"num_steps:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), max_steps)
        m = re.search(r"train_zero_position_draws:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), max_steps)

        # Without the opt-in, the same pack fails closed on the first
        # zero-predicted microbatch
        r = _run(self._train_argv_z(pack, Path(self.tmp.name) / "ga22_off.bin",
                                     B, max_steps, "--lm-mode", "1",
                                     "--grad-accum", str(N)))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("zero predicted", r.stderr)

    def test_23_grad_accum_rng_step_accounting(self):
        """A window of N microbatches x B draws consumes exactly N*B
        consecutive RNG draws — identical stream to N incumbent steps.
        step_idx advances once per window; scheduled_lr uses window step."""
        train_lens = [2, 3, 4, 5, 6, 7]
        n_train = len(train_lens)
        B, N, max_steps, seed = 2, 2, 5, 42

        # Incumbent equivalent: max_steps*N steps x B draws from Rng(seed+1)
        rng_inc = _Rng(seed + 1)
        inc_draws = [rng_inc.next_int(n_train)
                     for _ in range(max_steps * N * B)]
        # Grad-accum: max_steps windows x N micros x B draws
        rng_ga = _Rng(seed + 1)
        ga_draws = [rng_ga.next_int(n_train)
                    for _ in range(max_steps * N * B)]
        self.assertEqual(inc_draws, ga_draws,
                         "RNG stream: N*B window draws == N incumbent steps")

        # Predicted totals: grad-accum window w sums N microbatches, which
        # equals the sum of incumbent steps [w*N, (w+1)*N)
        inc_step_pred = []
        for s in range(max_steps * N):
            batch = inc_draws[s * B:(s + 1) * B]
            inc_step_pred.append(sum(max(0, train_lens[i] - 1) for i in batch))
        ga_window_pred = [sum(inc_step_pred[w * N:(w + 1) * N])
                          for w in range(max_steps)]

        out = Path(self.tmp.name) / "ga23.bin"
        r = _run(self._train_argv_z(self.lm_pack, out, B, max_steps,
                                     "--lm-mode", "1", "--grad-accum", str(N),
                                     "--eval-every", "1", "--seed", str(seed)))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        printed = [int(p) for p in re.findall(
            r"train_predicted=(\d+) \(grad_accum=", r.stdout)]
        self.assertEqual(printed, ga_window_pred)
        # Total predicted across the run == incumbent N*max_steps equivalent
        m = re.search(r"train_predicted:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), sum(inc_step_pred))
        m = re.search(r"num_steps:\s+(\d+)", r.stdout)
        self.assertEqual(int(m.group(1)), max_steps)

    def test_24_grad_accum_fail_paths(self):
        """Fail-closed rejections for invalid --grad-accum combinations."""
        out = Path(self.tmp.name) / "ga24.bin"
        cases = [
            # N < 1
            (self._train_argv(self.lm_pack, out, "--lm-mode", "1",
                              "--grad-accum", "0"),
             "--grad-accum must be >= 1"),
            (self._train_argv(self.lm_pack, out, "--lm-mode", "1",
                              "--grad-accum", "-3"),
             "--grad-accum must be >= 1"),
            # N>1 with --lm-mode 0 (decision path)
            (self._train_argv(self.dec_pack, out, "--grad-accum", "2"),
             "requires --lm-mode 1"),
            # N>1 with --ab-mode 1 (ab-mode requires max_steps=0, so use
            # the _z helper with max_steps=0 to reach the grad-accum gate)
            (self._train_argv_z(self.lm_pack, out, 2, 0,
                                "--lm-mode", "1",
                                "--grad-accum", "2", "--ab-mode", "1",
                                "--ab-blocks", "3"),
             "incompatible with --ab-mode"),
            # N>1 with --lm-sanity-probe
            (self._train_argv(self.lm_pack, out, "--lm-mode", "1",
                              "--grad-accum", "2", "--lm-sanity-probe", "1"),
             "incompatible with --lm-sanity-probe"),
        ]
        for argv, msg in cases:
            with self.subTest(msg=msg):
                r = _run(argv)
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertIn(msg, r.stderr)

    def test_25_grad_accum_default_1_identity(self):
        """Explicit --grad-accum 1 must produce byte-identical output to
        omitting the flag entirely (default-1 preservation)."""
        out_a = Path(self.tmp.name) / "ga25_a.bin"
        out_b = Path(self.tmp.name) / "ga25_b.bin"
        base_argv = self._train_argv(self.lm_pack, out_a, "--lm-mode", "1",
                                      "--eval-every", "1")
        r_a = _run(base_argv)
        self.assertEqual(r_a.returncode, 0, r_a.stderr)

        argv_b = self._train_argv(self.lm_pack, out_b, "--lm-mode", "1",
                                   "--eval-every", "1", "--grad-accum", "1")
        r_b = _run(argv_b)
        self.assertEqual(r_b.returncode, 0, r_b.stderr)

        # Strip the output-path line (differs between the two runs) and
        # compare everything else byte-for-byte
        def normalize(text, path):
            return text.replace(str(path), "<OUT>")
        self.assertEqual(normalize(r_a.stdout, out_a),
                         normalize(r_b.stdout, out_b))
        # No accum-specific markers on the default path
        self.assertNotIn("train_lm_batch_accum", r_a.stdout)
        self.assertNotIn("scale_grads", r_a.stdout)
        self.assertNotIn("grad_accum=", r_a.stdout)


if __name__ == "__main__":
    unittest.main()
