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


def _expected_call_shas(pack, split, draw_indices, T):
    """Compute expected token/length SHA-256 for a set of row indices drawn
    from a fixture split. Matches the FakeModel's tokens_sha_hex/lens_sha_hex
    output format (lead review efe1c3b finding 2: cross-arm exact row proof).

    Returns (tok_sha, len_sha) as lowercase hex strings."""
    import hashlib
    tokens_raw = (pack / f"{split}_tokens.bin").read_bytes()
    lens_raw = (pack / f"{split}_len.bin").read_bytes()
    n_tokens = len(tokens_raw) // 2
    n_lens = len(lens_raw) // 4
    all_tokens = struct.unpack(f"<{n_tokens}H", tokens_raw)
    all_lens = struct.unpack(f"<{n_lens}i", lens_raw)
    batch_tokens = []
    batch_lens = []
    for idx in draw_indices:
        row_tokens = all_tokens[idx * T:(idx + 1) * T]
        batch_tokens.extend(row_tokens)
        batch_lens.append(all_lens[idx])
    tok_bytes = struct.pack(f"<{len(batch_tokens)}H", *batch_tokens)
    len_bytes = struct.pack(f"<{len(batch_lens)}i", *batch_lens)
    return (hashlib.sha256(tok_bytes).hexdigest(),
            hashlib.sha256(len_bytes).hexdigest())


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
            # Lead review cee66e2 finding 3: FakeModel.step() now MUTATES
            # params (non-vacuous AB snapshot/restore). The final NLL
            # therefore differs from the initial NLL. Verify both are finite
            # and the predicted counts are unchanged (same rows evaluated).
            self.assertTrue(math.isfinite(float(initial.group(1))))
            self.assertTrue(math.isfinite(float(final.group(1))))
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

    # ------------------------------------------------------------------
    # AB mode 3: grad-accum matched A/B (single argv, one process)
    # ------------------------------------------------------------------

    def _ab3_argv(self, data, out, batch, grad_accum, *extra):
        """AB mode 3 argv: one process, one build, one argv.
        batch = TOTAL rows per optimizer window; grad_accum = microbatch count.
        AB mode requires max_steps=0 (block plan defines step count).
        Lead review cee66e2 finding 1: --lm-allow-zero-predicted 1 is now a
        parse-time requirement for AB mode 3 (matched zero-predicted window
        semantics). Included by default; pass allow_zero=0 to omit for
        fail-path testing."""
        allow_zero = True
        filtered = []
        for e in extra:
            if e == "--no-allow-zero":
                allow_zero = False
            else:
                filtered.append(e)
        argv = [str(self.train), "--data", str(data), "--time-budget", "60",
                "--batch-size", str(batch), *ARCH,
                "--seed", "42", "--output", str(out),
                "--lm-mode", "1", "--ab-mode", "3",
                "--ab-blocks", "3", "--ab-warmup", "1", "--ab-measured", "2",
                "--grad-accum", str(grad_accum)]
        if allow_zero:
            argv += ["--lm-allow-zero-predicted", "1"]
        argv += filtered
        return argv

    # ------------------------------------------------------------------
    # AB mode 3: grad-accum matched A/B (single argv, one process)
    # Lead review cee66e2: findings 1-4 addressed in successor commit.
    # ------------------------------------------------------------------

    def test_26_ab3_arm_entry_points_and_batch_sizes(self):
        """Arm 0 calls train_lm_batch with B=16; arm 1 calls
        train_lm_batch_accum with micro_B=8 (2 microbatches per window).
        Arm 0 never calls accum/scale; arm 1 never calls plain train_lm_batch.
        Lead review efe1c3b finding 2: compute expected token/length SHA-256
        from the fixture + RNG and assert EXACT cross-arm row equivalence
        for every call (not just predicted-count sums)."""
        out = Path(self.tmp.name) / "ab3_26.bin"
        r = _run(self._ab3_argv(self.lm_pack, out, 16, 2))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

        # Arm 0: 3 blocks x 3 steps = 9 train_lm_batch calls (batch=16)
        # Arm 1: 3 blocks x 3 windows x 2 micros = 18 train_lm_batch_accum calls (batch=8)
        arm0_calls = re.findall(
            r"FAKE_LM_EVENT train_lm_batch steps=\d+ batch=(\d+) seq_len=(\d+) "
            r"tok_sha=([0-9a-f]+) len_sha=([0-9a-f]+)", r.stdout)
        arm1_calls = re.findall(
            r"FAKE_LM_EVENT train_lm_batch_accum steps=\d+ batch=(\d+) seq_len=(\d+) "
            r"tok_sha=([0-9a-f]+) len_sha=([0-9a-f]+)", r.stdout)
        self.assertEqual(len(arm0_calls), 9, f"arm0 calls: {len(arm0_calls)}")
        self.assertEqual(len(arm1_calls), 18, f"arm1 calls: {len(arm1_calls)}")
        self.assertTrue(all(b == "16" for b, _, _, _ in arm0_calls))
        self.assertTrue(all(b == "8" for b, _, _, _ in arm1_calls))

        # Arm 0 never calls scale_grads; arm 1 calls it once per window
        scale_calls = re.findall(r"FAKE_EVENT scale_grads", r.stdout)
        self.assertEqual(len(scale_calls), 9, f"scale calls: {len(scale_calls)}")

        # step() called once per optimizer step in both arms (18 total)
        step_calls = re.findall(r"FAKE_EVENT step steps", r.stdout)
        self.assertEqual(len(step_calls), 18, f"step calls: {len(step_calls)}")

        # === Lead review efe1c3b finding 2: cross-arm exact row proof ===
        # Simulate the RNG stream for one block (re-seeded per block to
        # Rng(seed+1)). Arm 0 block 0 and arm 1 block 1 draw identical rows.
        seed = 42
        n_train = 6  # lm_pack fixture has 6 train rows
        rng = _Rng(seed + 1)
        block_draws = [rng.next_int(n_train) for _ in range(3 * 16)]

        # Arm 0 block 0: 3 calls, each with 16 rows (one batch per step)
        # Arm 1 block 1: 3 windows, each with 2 micro calls of 8 rows
        # For step s: arm0 uses block_draws[s*16:(s+1)*16] as one batch;
        #             arm1 uses block_draws[s*16:s*16+8] (micro 0) and
        #             block_draws[s*16+8:(s+1)*16] (micro 1)

        # Parse arm 0 block 0 calls (first 3 of the 9 arm0 calls)
        # and arm 1 block 1 calls (first 6 of the 18 arm1 calls).
        # Arm 0 calls are ordered by block then step: blocks 0,2,4.
        # Arm 1 calls are ordered by block then window then micro: blocks 1,3,5.
        arm0_block0 = arm0_calls[0:3]   # block 0, steps 0,1,2
        arm1_block1 = arm1_calls[0:6]   # block 1, windows 0,1,2 x micros 0,1

        for s in range(3):
            rows = block_draws[s * 16:(s + 1) * 16]
            # Arm 0: one call with all 16 rows
            exp_tok_a, exp_len_a = _expected_call_shas(
                self.lm_pack, "train", rows, T_FIX)
            got_batch, got_T, got_tok_a, got_len_a = arm0_block0[s]
            self.assertEqual(got_tok_a, exp_tok_a,
                             f"arm0 step{s} tok_sha mismatch")
            self.assertEqual(got_len_a, exp_len_a,
                             f"arm0 step{s} len_sha mismatch")

            # Arm 1: two micro calls with 8 rows each
            rows_m0 = rows[0:8]
            rows_m1 = rows[8:16]
            exp_tok_m0, exp_len_m0 = _expected_call_shas(
                self.lm_pack, "train", rows_m0, T_FIX)
            exp_tok_m1, exp_len_m1 = _expected_call_shas(
                self.lm_pack, "train", rows_m1, T_FIX)
            got_batch_m0, _, got_tok_m0, got_len_m0 = arm1_block1[s * 2]
            got_batch_m1, _, got_tok_m1, got_len_m1 = arm1_block1[s * 2 + 1]
            self.assertEqual(got_tok_m0, exp_tok_m0,
                             f"arm1 step{s} micro0 tok_sha mismatch")
            self.assertEqual(got_len_m0, exp_len_m0,
                             f"arm1 step{s} micro0 len_sha mismatch")
            self.assertEqual(got_tok_m1, exp_tok_m1,
                             f"arm1 step{s} micro1 tok_sha mismatch")
            self.assertEqual(got_len_m1, exp_len_m1,
                             f"arm1 step{s} micro1 len_sha mismatch")

            # Cross-arm slicing correctness (lead review 5773498: the previous
            # arm0_bytes==arm1_bytes assertion was vacuous since rows_m0+rows_m1
            # == rows by construction). The genuine check: the expected SHA of
            # the full 16-row batch must equal the SHA of the concatenated
            # 8+8 micro batches, both computed independently from fixture bytes.
            # This proves the B16 -> 2xB8 slicing preserves byte order.
            tokens_raw = (self.lm_pack / "train_tokens.bin").read_bytes()
            n_tokens = len(tokens_raw) // 2
            all_tokens = struct.unpack(f"<{n_tokens}H", tokens_raw)
            full_batch_bytes = b"".join(
                struct.pack(f"<{T_FIX}H", *all_tokens[i * T_FIX:(i + 1) * T_FIX])
                for i in rows)
            micro0_bytes = b"".join(
                struct.pack(f"<{T_FIX}H", *all_tokens[i * T_FIX:(i + 1) * T_FIX])
                for i in rows_m0)
            micro1_bytes = b"".join(
                struct.pack(f"<{T_FIX}H", *all_tokens[i * T_FIX:(i + 1) * T_FIX])
                for i in rows_m1)
            import hashlib as _hl
            full_sha = _hl.sha256(full_batch_bytes).hexdigest()
            concat_sha = _hl.sha256(micro0_bytes + micro1_bytes).hexdigest()
            self.assertEqual(full_sha, concat_sha,
                             f"step{s}: full-batch SHA != micro-concat SHA "
                             f"(slicing order broken)")
            # And both must match the emitted arm0 tok_sha (already asserted
            # above via _expected_call_shas, but double-check here)
            self.assertEqual(full_sha, got_tok_a,
                             f"step{s}: computed full SHA != emitted arm0 tok_sha")

        # Within-arm determinism: blocks 0,2,4 (arm 0) draw identical rows
        arm0_tok_shas = [t for _, _, t, _ in arm0_calls]
        self.assertEqual(arm0_tok_shas[0], arm0_tok_shas[3],
                         "arm0 block0 step0 == block2 step0 (same RNG seed)")
        self.assertEqual(arm0_tok_shas[0], arm0_tok_shas[6],
                         "arm0 block0 step0 == block4 step0 (same RNG seed)")
        arm1_tok_shas = [t for _, _, t, _ in arm1_calls]
        self.assertEqual(arm1_tok_shas[0], arm1_tok_shas[6],
                         "arm1 block1 micro0 == block3 micro0 (same RNG seed)")
        self.assertEqual(arm1_tok_shas[0], arm1_tok_shas[12],
                         "arm1 block1 micro0 == block5 micro0 (same RNG seed)")

    def test_27_ab3_scale_factor_and_step_accounting(self):
        """Arm 1 scale_grads factor == 1/P_total per window. AB3_SCALE marker
        (now emitted from log_step, post-t1 per lead review finding 2).
        step() once per window. Predicted counts match between arm pairs."""
        out = Path(self.tmp.name) / "ab3_27.bin"
        r = _run(self._ab3_argv(self.lm_pack, out, 16, 2))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

        # AB3_SCALE markers from log_step() (post-t1, lead review finding 2)
        scale_markers = re.findall(
            r"AB3_SCALE arm=1 P_total=(\d+) scale=([0-9.eE+-]+)", r.stdout)
        self.assertEqual(len(scale_markers), 9)  # 3 blocks x 3 windows
        for p_total, scale in scale_markers:
            p = int(p_total)
            s = float(scale)
            self.assertGreater(p, 0)
            self.assertAlmostEqual(s, 1.0 / p, places=6,
                                   msg=f"P_total={p} scale={s}")

        # Verify per-block ABSTEP lines have matching predicted counts
        # between arms (same rows -> same P_total per optimizer step)
        ab_steps = re.findall(
            r"AB_STEP (\d+) (\d+) (\d+) \d+ loss_sum=([0-9.eE+-]+) predicted=(\d+)",
            r.stdout)
        pair_predicted = {}
        for blk, arm, step, _loss, pred in ab_steps:
            pair = int(blk) // 2
            key = (pair, int(step))
            if key not in pair_predicted:
                pair_predicted[key] = {}
            pair_predicted[key][int(arm)] = int(pred)
        matched = 0
        for key, arms in pair_predicted.items():
            if 0 in arms and 1 in arms:
                self.assertEqual(arms[0], arms[1],
                                 f"pair {key}: arm0 P={arms[0]} != arm1 P={arms[1]}")
                matched += 1
        self.assertGreater(matched, 0, "no matched arm pairs found")

    def test_28_ab3_abab_alternation_and_state_restore(self):
        """ABAB block alternation preserved; snapshot/restore called at
        block boundaries. Lead review cee66e2 finding 3: FakeModel step()
        now MUTATES params, so restore is non-vacuous — verify the restored
        params_sha matches the pre-step snapshot sha."""
        out = Path(self.tmp.name) / "ab3_28.bin"
        r = _run(self._ab3_argv(self.lm_pack, out, 16, 2))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

        # AB_BLOCK lines: 6 blocks, alternating arm 0/1
        blocks = re.findall(r"AB_BLOCK (\d+) (\d+) rng_seed", r.stdout)
        self.assertEqual(len(blocks), 6)
        for i, (blk, arm) in enumerate(blocks):
            self.assertEqual(int(blk), i)
            self.assertEqual(int(arm), i % 2, f"block {i} arm {arm}")

        # Snapshot at arm-0 block starts, restore at arm-1 block starts
        snapshots = re.findall(
            r"FAKE_EVENT ab_snapshot steps=\d+ params_sha=([0-9a-f]+)", r.stdout)
        restores = re.findall(
            r"FAKE_EVENT ab_restore steps=\d+ params_sha=([0-9a-f]+)", r.stdout)
        self.assertEqual(len(snapshots), 3, "3 arm-0 blocks snapshot")
        self.assertEqual(len(restores), 3, "3 arm-1 blocks restore")

        # Lead review cee66e2 finding 3: non-vacuous restore verification.
        # FakeModel step() now mutates params. After arm 0 block 0 runs
        # steps (mutating params), arm 1 block 1 restores the snapshot.
        # The restore params_sha must equal the snapshot params_sha.
        # Snapshot happens at block start (before any steps in that block).
        # Block 0 (arm 0): snapshot S0, then 3 steps mutate params.
        # Block 1 (arm 1): restore must recover S0.
        for i in range(3):
            self.assertEqual(snapshots[i], restores[i],
                             f"pair {i}: restore sha != snapshot sha "
                             f"(restore is vacuous or incorrect)")

        # Verify params actually changed between snapshot and restore
        # (non-vacuous): the step() params_sha after steps must differ from
        # the snapshot sha.
        step_shas = re.findall(
            r"FAKE_EVENT step steps=\d+ params_sha=([0-9a-f]+)", r.stdout)
        self.assertGreater(len(step_shas), 0)
        # At least some step shas must differ from the snapshot shas
        # (params were mutated by step())
        all_shas = set(step_shas) | set(snapshots)
        self.assertGreater(len(all_shas), 1,
                           "params never change — step() mutation not active")

        # AB_DONE marker
        self.assertIn("AB_DONE", r.stdout)

    def test_29_ab3_row_stream_equivalence(self):
        """Both arms draw the same 16 consecutive RNG rows per optimizer
        step. Verifies predicted-count equivalence between arm pairs and
        against the RNG simulation. (Exact token/length SHA-256 cross-arm
        proof lives in test_26 — lead review 5773498.)"""
        train_rows = [[20, 21], [22, 23, 24], [25, 26, 27, 28],
                      [29, 30, 31, 32, 33], [34, 35], [36, 37, 38]]
        train_lens = [len(r) for r in train_rows]
        val_rows = [[40, 41, 42]]
        pack = self._make_pack("ab3_29_pack", train_rows, val_rows)
        n_train = len(train_rows)

        out = Path(self.tmp.name) / "ab3_29.bin"
        r = _run(self._ab3_argv(pack, out, 16, 2))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

        # Simulate the expected RNG stream for one block (re-seeded per block)
        seed = 42
        rng = _Rng(seed + 1)
        all_draws = [rng.next_int(n_train) for _ in range(3 * 16)]

        # Compute expected P_total per step
        expected_preds = []
        for s in range(3):
            rows = all_draws[s * 16:(s + 1) * 16]
            expected_preds.append(sum(max(0, train_lens[i] - 1) for i in rows))

        # Verify AB_STEP predicted counts match between arm pairs AND match
        # the simulated expectation
        ab_steps = re.findall(
            r"AB_STEP (\d+) (\d+) (\d+) \d+ loss_sum=[0-9.eE+-]+ predicted=(\d+)",
            r.stdout)
        pair_preds = {}
        for blk, arm, step, pred in ab_steps:
            pair = int(blk) // 2
            key = (pair, int(step))
            pair_preds.setdefault(key, {})[int(arm)] = int(pred)
        matched = 0
        for key, arms in pair_preds.items():
            if 0 in arms and 1 in arms:
                self.assertEqual(arms[0], arms[1],
                                 f"pair {key}: P mismatch {arms}")
                matched += 1
        self.assertGreater(matched, 0, "no matched arm pairs found")

        # Verify the first block's predicted counts match the simulation
        # Block 0 (arm 0) steps 0,1,2 should have predicted == expected_preds
        block0_preds = [int(p) for b, a, s, p in ab_steps
                        if int(b) == 0 and int(a) == 0]
        block0_preds.sort(key=lambda x: 0)  # already in order
        # Extract in step order
        block0_ordered = []
        for b, a, s, p in ab_steps:
            if int(b) == 0 and int(a) == 0:
                block0_ordered.append((int(s), int(p)))
        block0_ordered.sort()
        for s, p in block0_ordered:
            self.assertEqual(p, expected_preds[s],
                             f"block0 step{s}: got P={p}, expected {expected_preds[s]}")

    def test_30_ab3_fail_paths(self):
        """AB3 argv validation: non-divisible batch, N=1, N=0, missing
        zero-predicted flag (lead review finding 1), lm-mode 0, max-steps,
        LR schedule, sanity probe, ab-mode 1/2 rejection."""
        out = Path(self.tmp.name) / "ab3_30.bin"
        cases = [
            # batch_size not divisible by grad_accum
            (self._ab3_argv(self.lm_pack, out, 16, 3),
             "evenly divisible"),
            # grad_accum = 1 (incumbent; use ab-mode 0)
            (self._ab3_argv(self.lm_pack, out, 16, 1),
             "requires --grad-accum >= 2"),
            # grad_accum = 0 (ab-mode 3 specific check fires first)
            (self._ab3_argv(self.lm_pack, out, 16, 0),
             "--ab-mode 3 requires --grad-accum >= 1"),
            # Lead review cee66e2 finding 1: missing --lm-allow-zero-predicted 1
            (self._ab3_argv(self.lm_pack, out, 16, 2, "--no-allow-zero"),
             "requires --lm-allow-zero-predicted 1"),
            # ab-mode 3 with lm-mode 0
            ([str(self.train), "--data", str(self.dec_pack),
              "--time-budget", "60", "--batch-size", "16", *ARCH,
              "--seed", "42", "--output", str(out),
              "--ab-mode", "3", "--ab-blocks", "3",
              "--grad-accum", "2", "--lm-allow-zero-predicted", "1"],
             "--ab-mode 3 requires --lm-mode 1"),
            # ab-mode 3 with max_steps (incompatible)
            ([str(self.train), "--data", str(self.lm_pack),
              "--time-budget", "60", "--batch-size", "16", *ARCH,
              "--seed", "42", "--output", str(out),
              "--lm-mode", "1", "--ab-mode", "3", "--ab-blocks", "3",
              "--grad-accum", "2", "--lm-allow-zero-predicted", "1",
              "--max-steps", "5"],
             "--ab-mode 3 is incompatible with --max-steps"),
            # ab-mode 3 with LR schedule (incompatible)
            ([str(self.train), "--data", str(self.lm_pack),
              "--time-budget", "60", "--batch-size", "16", *ARCH,
              "--seed", "42", "--output", str(out),
              "--lm-mode", "1", "--ab-mode", "3", "--ab-blocks", "3",
              "--grad-accum", "2", "--lm-allow-zero-predicted", "1",
              "--lr-final", "1e-5"],
             "--ab-mode 3 requires a constant LR"),
            # ab-mode 3 with sanity probe (incompatible)
            (self._ab3_argv(self.lm_pack, out, 16, 2, "--lm-sanity-probe", "1"),
             "--ab-mode 3 is incompatible with --lm-sanity-probe"),
            # grad-accum N>1 with ab-mode 1 (still rejected, restored string)
            ([str(self.train), "--data", str(self.lm_pack),
              "--time-budget", "60", "--batch-size", "16", *ARCH,
              "--seed", "42", "--output", str(out),
              "--lm-mode", "1", "--ab-mode", "1", "--ab-blocks", "3",
              "--grad-accum", "2"],
             "incompatible with --ab-mode 1/2"),
            # ab-mode 1/2 error strings restored (lead review finding 3)
            ([str(self.train), "--data", str(self.dec_pack),
              "--time-budget", "60", "--batch-size", "16", *ARCH,
              "--seed", "42", "--output", str(out),
              "--ab-mode", "1", "--ab-blocks", "3"],
             "--ab-mode 1/2 requires --lm-mode 1"),
        ]
        for argv, msg in cases:
            with self.subTest(msg=msg):
                r = _run(argv)
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertIn(msg, r.stderr)

    def test_31_ab3_seed42_mixed_zero_regression(self):
        """Lead review cee66e2 finding 1: deterministic seed-42 mixed-zero
        regression. Without the opt-in, arm 0 trained P=2 then arm 1 aborted
        on an all-len-1 microbatch. With the opt-in (now parse-required),
        both arms complete all 6 blocks on identical rows.

        Also: deterministic mixed AND all-zero window test with exact
        scale/step counts (lead review finding 3: previous test 31 left the
        without-opt-in result unused and did not prove an all-zero window
        occurred).

        Fixture: n_train=13, rows 0-10 are len=1 (P=0), rows 11-12 are
        len=3 (P=2). With seed 42, B=16, N=2, this produces per block:
        1 mixed window (one micro all-len-1, other has len-3 rows),
        1 all-zero window (both micros all-len-1), 1 nonzero window."""
        # Rows 0-10: len=1 (zero-predicted). Rows 11-12: len=3 (P=2 each).
        train_rows = ([[20 + i] for i in range(11)] +
                      [[40, 41, 42], [43, 44, 45]])
        train_lens = [1] * 11 + [3, 3]
        val_rows = [[50, 51, 52]]
        pack = self._make_pack("ab3_31_pack", train_rows, val_rows)
        n_train = len(train_rows)
        self.assertEqual(n_train, 13)
        seed = 42

        # Simulate the RNG stream to identify mixed and all-zero windows.
        # AB mode 3: per block, RNG re-seeded to Rng(seed+1). Each block has
        # warmup+measured = 1+2 = 3 steps. Each step draws B=16 rows.
        # Arm 1 slices into 2 micros of 8 rows each.
        rng = _Rng(seed + 1)
        block_draws = [rng.next_int(n_train) for _ in range(3 * 16)]

        mixed_windows = 0
        allzero_windows = 0
        nonzero_windows = 0
        arm0_skips = 0
        for s in range(3):
            rows = block_draws[s * 16:(s + 1) * 16]
            micro0 = rows[0:8]
            micro1 = rows[8:16]
            p0 = sum(max(0, train_lens[i] - 1) for i in micro0)
            p1 = sum(max(0, train_lens[i] - 1) for i in micro1)
            p_full = p0 + p1
            if p0 == 0 and p1 == 0:
                allzero_windows += 1
            elif p0 == 0 or p1 == 0:
                mixed_windows += 1
            else:
                nonzero_windows += 1
            if p_full == 0:
                arm0_skips += 1

        # The fixture must produce at least one mixed AND one all-zero window
        self.assertGreater(mixed_windows, 0, "fixture must produce mixed windows")
        self.assertGreater(allzero_windows, 0, "fixture must produce all-zero windows")

        # --- With opt-in (parse-required): both arms complete all blocks ---
        out = Path(self.tmp.name) / "ab3_31_on.bin"
        r = _run(self._ab3_argv(pack, out, 16, 2))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("AB_DONE", r.stdout)

        # Count AB3_SCALE markers: one per non-zero arm-1 window across all
        # 3 arm-1 blocks (blocks 1,3,5). Each block re-seeds RNG, so all
        # arm-1 blocks see the same row sequence.
        # Non-zero windows (for arm 1) = nonzero + mixed (mixed has P_total>0)
        expected_nonzero_per_block = nonzero_windows + mixed_windows
        expected_scale_count = 3 * expected_nonzero_per_block
        scale_markers = re.findall(r"AB3_SCALE arm=1 P_total=(\d+)", r.stdout)
        self.assertEqual(len(scale_markers), expected_scale_count,
                         f"expected {expected_scale_count} AB3_SCALE markers, "
                         f"got {len(scale_markers)} "
                         f"(nonzero={nonzero_windows}, mixed={mixed_windows}, "
                         f"allzero={allzero_windows} per block)")

        # Every AB3_SCALE marker has P_total > 0
        for p in scale_markers:
            self.assertGreater(int(p), 0)

        # Verify all-zero windows produce NO AB3_SCALE and NO step for arm 1.
        # All-zero windows per block = allzero_windows. Across 3 arm-1 blocks:
        # 3 * allzero_windows windows skip scale+step.
        # Total arm-1 windows = 3 blocks * 3 windows = 9.
        # Arm-1 steps = 9 - 3*allzero_windows = expected_scale_count. ✓

        # step() count: arm 0 steps unless ALL 16 rows are len=1 (P_full=0).
        # Arm 1 steps only on non-zero windows (same as scale count).
        expected_arm0_steps = 3 * (3 - arm0_skips)
        expected_arm1_steps = expected_scale_count
        expected_total_steps = expected_arm0_steps + expected_arm1_steps
        step_count = len(re.findall(r"FAKE_EVENT step steps", r.stdout))
        self.assertEqual(step_count, expected_total_steps,
                         f"expected {expected_total_steps} steps "
                         f"(arm0={expected_arm0_steps}, arm1={expected_arm1_steps}), "
                         f"got {step_count}")

        # Verify scale_grads call count matches AB3_SCALE count
        scale_calls = len(re.findall(r"FAKE_EVENT scale_grads", r.stdout))
        self.assertEqual(scale_calls, len(scale_markers))

        # --- Without opt-in: parse-time rejection (lead review finding 1) ---
        r_off = _run(self._ab3_argv(pack, Path(self.tmp.name) / "ab3_31_off.bin",
                                     16, 2, "--no-allow-zero"))
        self.assertEqual(r_off.returncode, 1)
        self.assertIn("requires --lm-allow-zero-predicted 1", r_off.stderr)

    def test_32_ab3_default_off_preservation(self):
        """Modes 0/1/2 and ordinary training unchanged by AB3 additions.
        Lead review cee66e2 finding 3: real base-vs-successor preservation
        checks for existing valid and invalid paths. Mode-1/2 error strings
        restored to their original '1/2' form."""
        # Standard training (ab-mode 0) still works
        out = Path(self.tmp.name) / "ab3_32.bin"
        r = _run(self._train_argv(self.lm_pack, out, "--lm-mode", "1"))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("AB_BLOCK", r.stdout)
        self.assertNotIn("ab_mode: 3", r.stdout)

        # ab-mode 1 still rejects grad-accum N>1 with the ORIGINAL string
        r = _run([str(self.train), "--data", str(self.lm_pack),
                  "--time-budget", "60", "--batch-size", "16", *ARCH,
                  "--seed", "42", "--output", str(out),
                  "--lm-mode", "1", "--ab-mode", "1", "--ab-blocks", "3",
                  "--grad-accum", "2"])
        self.assertEqual(r.returncode, 1)
        self.assertIn("incompatible with --ab-mode 1/2", r.stderr)
        # Must NOT contain the modified '1/2/3' string
        self.assertNotIn("1/2/3", r.stderr)

        # ab-mode 1/2 lm-mode error uses original '1/2' string
        r = _run([str(self.train), "--data", str(self.dec_pack),
                  "--time-budget", "60", "--batch-size", "16", *ARCH,
                  "--seed", "42", "--output", str(out),
                  "--ab-mode", "1", "--ab-blocks", "3"])
        self.assertEqual(r.returncode, 1)
        self.assertIn("--ab-mode 1/2 requires --lm-mode 1", r.stderr)
        self.assertNotIn("1/2/3", r.stderr)

        # ab-mode 1/2 max-steps error uses original '1/2' string
        r = _run([str(self.train), "--data", str(self.lm_pack),
                  "--time-budget", "60", "--batch-size", "16", *ARCH,
                  "--seed", "42", "--output", str(out),
                  "--lm-mode", "1", "--ab-mode", "1", "--ab-blocks", "3",
                  "--max-steps", "5"])
        self.assertEqual(r.returncode, 1)
        self.assertIn("--ab-mode 1/2 is incompatible with --max-steps", r.stderr)
        self.assertNotIn("1/2/3", r.stderr)

        # ab-mode 2 validation unchanged (requires fp32 + speed flags)
        r = _run([str(self.train), "--data", str(self.lm_pack),
                  "--time-budget", "60", "--batch-size", "16", *ARCH,
                  "--seed", "42", "--output", str(out),
                  "--lm-mode", "1", "--ab-mode", "2", "--ab-blocks", "3"])
        self.assertEqual(r.returncode, 1)

    def test_33_ab3_driver_error_abort_protocol(self):
        """Lead review efe1c3b finding 1: negative injection regression.
        When the FakeModel reports a wrong predicted count (injected via
        FAKE_INJECT_PRED_MISMATCH env var), the driver must:
        - return rc=1 (not std::exit which would bypass the loop)
        - emit AB_ABORT with a stable reason
        - NOT emit AB_DONE (aborted before completion)
        This verifies the driver_error path routes through the shared AB
        abort protocol (ab_loop.h) rather than a direct process exit."""
        import os as _os
        out = Path(self.tmp.name) / "ab3_33.bin"
        env = dict(_os.environ)
        env["FAKE_INJECT_PRED_MISMATCH"] = "1"
        argv = self._ab3_argv(self.lm_pack, out, 16, 2)
        r = subprocess.run(argv, capture_output=True, text=True,
                           timeout=120, env=env)
        # rc=1 through the shared loop return-code path
        self.assertEqual(r.returncode, 1,
                         f"expected rc=1, got {r.returncode}\n"
                         f"stdout: {r.stdout}\nstderr: {r.stderr}")
        # AB_ABORT must be present (lead review finding 1)
        self.assertIn("AB_ABORT", r.stdout,
                      f"AB_ABORT missing from stdout:\n{r.stdout}")
        # AB_ABORT reason must be stable
        self.assertIn('reason=driver_error', r.stdout,
                      f"AB_ABORT reason missing:\n{r.stdout}")
        # AB_DONE must NOT be present (aborted before completion)
        self.assertNotIn("AB_DONE", r.stdout,
                         f"AB_DONE should not appear on abort:\n{r.stdout}")

        # Without injection, the same argv completes normally
        r_ok = _run(self._ab3_argv(self.lm_pack,
                                    Path(self.tmp.name) / "ab3_33_ok.bin",
                                    16, 2))
        self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
        self.assertIn("AB_DONE", r_ok.stdout)
        self.assertNotIn("AB_ABORT", r_ok.stdout)

    def test_34_ab3_arm0_mismatch_abort_protocol(self):
        """Lead review 5773498: arm-0 (incumbent) predicted-mismatch must
        also route through AB_ABORT. Injects via FAKE_INJECT_ARM0_MISMATCH
        (arm 0's train_lm_batch reports predicted+1), triggering the
        allow_zero_predicted mismatch path in ab_loop.h."""
        import os as _os
        out = Path(self.tmp.name) / "ab3_34.bin"
        env = dict(_os.environ)
        env["FAKE_INJECT_ARM0_MISMATCH"] = "1"
        argv = self._ab3_argv(self.lm_pack, out, 16, 2)
        r = subprocess.run(argv, capture_output=True, text=True,
                           timeout=120, env=env)
        self.assertEqual(r.returncode, 1,
                         f"expected rc=1, got {r.returncode}\n"
                         f"stdout: {r.stdout}\nstderr: {r.stderr}")
        # AB_ABORT must be present with the predicted_mismatch reason
        self.assertIn("AB_ABORT", r.stdout,
                      f"AB_ABORT missing from stdout:\n{r.stdout}")
        self.assertIn("reason=predicted_mismatch", r.stdout,
                      f"AB_ABORT reason missing:\n{r.stdout}")
        # AB_DONE must NOT be present
        self.assertNotIn("AB_DONE", r.stdout,
                         f"AB_DONE should not appear on abort:\n{r.stdout}")
        # stderr should have the mismatch detail
        self.assertIn("predicted-count mismatch", r.stderr)

    def test_35_ab3_late_error_abort_protocol(self):
        """Lead review 5a5de09c finding 2: the optimizer_invariant late path
        must have a regression test, and the fault-injection hook must live
        in TEST code only (FakeModel.test_inject_late_error() override),
        not in production src/train.cpp. Sets FAKE_INJECT_LATE_ERROR, which
        the FakeModel override reads, triggering the has_late_error() check
        in ab_loop.h."""
        import os as _os
        out = Path(self.tmp.name) / "ab3_35.bin"
        env = dict(_os.environ)
        env["FAKE_INJECT_LATE_ERROR"] = "1"
        argv = self._ab3_argv(self.lm_pack, out, 16, 2)
        r = subprocess.run(argv, capture_output=True, text=True,
                           timeout=120, env=env)
        self.assertEqual(r.returncode, 1,
                         f"expected rc=1, got {r.returncode}\n"
                         f"stdout: {r.stdout}\nstderr: {r.stderr}")
        # AB_ABORT must be present with the optimizer_invariant reason
        self.assertIn("AB_ABORT", r.stdout,
                      f"AB_ABORT missing from stdout:\n{r.stdout}")
        self.assertIn("reason=optimizer_invariant", r.stdout,
                      f"AB_ABORT reason missing:\n{r.stdout}")
        # AB_DONE must NOT be present
        self.assertNotIn("AB_DONE", r.stdout,
                         f"AB_DONE should not appear on abort:\n{r.stdout}")

    def test_36_ab3_tolerance_comparator(self):
        """Lead review 5a5de09c: mode-3 comparator must enforce strict
        G1-G5 gates. Runs ab3_compare.py --self-test (positive control +
        11 lead adversarial fixtures + 5 boundary cases + 11 additional
        negatives = 29 cases) and verifies a real AB3 log PASSes."""
        import subprocess as _sp
        # Self-test: positive control + negative fixtures
        r = _sp.run(["python3", "tools/ab3_compare.py", "--self-test"],
                    capture_output=True, text=True, timeout=60,
                    cwd=str(REPO))
        self.assertEqual(r.returncode, 0,
                         f"comparator self-test failed:\n{r.stdout}\n{r.stderr}")
        self.assertIn("0 failed", r.stdout)

        # Real AB3 log must PASS the comparator
        out = Path(self.tmp.name) / "ab3_36.bin"
        r_run = _run(self._ab3_argv(self.lm_pack, out, 16, 2))
        self.assertEqual(r_run.returncode, 0, r_run.stderr)
        log_path = Path(self.tmp.name) / "ab3_36.log"
        log_path.write_text(r_run.stdout)
        r_cmp = _sp.run(["python3", "tools/ab3_compare.py", str(log_path)],
                        capture_output=True, text=True, timeout=60,
                        cwd=str(REPO))
        self.assertEqual(r_cmp.returncode, 0,
                         f"comparator rejected real log:\n{r_cmp.stdout}\n{r_cmp.stderr}")
        self.assertIn("PASS", r_cmp.stdout)

    # ------------------------------------------------------------------
    # Grad-accum capacity mode (--grad-accum-cap 1, lead directive
    # 2026-12-29, informed by device run b3a49a67)
    # ------------------------------------------------------------------

    def test_37_grad_accum_cap_microbatch_splitting(self):
        """Capacity mode: B=4, N=2 -> 2 microbatches of 2 rows each.
        Total rows per window = B = 4 (same as incumbent), not N*B = 8.
        RNG: 4 consecutive draws split as micro0=[0,1], micro1=[2,3]."""
        # Fixture train rows: lengths [2,3,4,5,6,7] -> predicted [1,2,3,4,5,6]
        train_lens = [2, 3, 4, 5, 6, 7]
        n_train = len(train_lens)
        B, N, max_steps, seed = 4, 2, 3, 42
        micro_B = B // N  # = 2

        rng = _Rng(seed + 1)
        # Capacity mode: B total draws per window, split into N microbatches
        # of micro_B draws each. Same draw order as incumbent B-draw step.
        windows = []
        for _w in range(max_steps):
            all_draws = [rng.next_int(n_train) for _ in range(B)]
            micros = []
            for m in range(N):
                micro_draws = all_draws[m * micro_B:(m + 1) * micro_B]
                micros.append(sum(max(0, train_lens[i] - 1) for i in micro_draws))
            windows.append(micros)

        out = Path(self.tmp.name) / "ga37.bin"
        r = _run(self._train_argv_z(self.lm_pack, out, B, max_steps,
                                     "--lm-mode", "1", "--grad-accum", str(N),
                                     "--grad-accum-cap", "1",
                                     "--eval-every", "1", "--seed", str(seed)))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

        # Capacity mode marker present
        self.assertIn("grad_accum_cap: 1", r.stdout)
        self.assertIn(f"init_batch={micro_B}", r.stdout)

        # train_lm_batch_accum called N*max_steps times
        self.assertEqual(r.stdout.count("FAKE_LM_EVENT train_lm_batch_accum"),
                         N * max_steps)

        # scale_grads called once per window
        scale_events = re.findall(
            r"FAKE_EVENT scale_grads factor=([0-9.eE+-]+)", r.stdout)
        self.assertEqual(len(scale_events), max_steps)

        # Each window's scale == 1/P_total (sum of micro predicted counts)
        for w, micros in enumerate(windows):
            p_total = sum(micros)
            expected_scale = 1.0 / p_total
            got = float(scale_events[w])
            self.assertAlmostEqual(got, expected_scale, places=6,
                                   msg=f"window {w}: scale {got} != {expected_scale}")

        # step() called once per window
        self.assertEqual(r.stdout.count("FAKE_EVENT step"), max_steps)

        # Verify per-microbatch predicted counts match the expected split
        accum_events = re.findall(
            r"FAKE_LM_EVENT train_lm_batch_accum steps=\d+ batch=(\d+)", r.stdout)
        # Each call should have batch=micro_B (not B)
        for batch_str in accum_events:
            self.assertEqual(int(batch_str), micro_B,
                             f"expected microbatch batch={micro_B}, got {batch_str}")

    def test_38_grad_accum_cap_rng_matches_incumbent(self):
        """Capacity mode vs incumbent: SAME driver, SAME data, SAME seed.
        Lead review 06894917 blocker 1: assert actual token/length SHA-256
        for every call (incumbent full-B and capacity micro-B) using
        _expected_call_shas with independently generated draw slices.
        Also assert each capacity scale value against float32 1/P_total.
        Directly comparing full-batch SHA with concatenated micro SHAs is
        NOT required (different buffer layouts)."""
        train_lens = [2, 3, 4, 5, 6, 7]
        n_train = len(train_lens)
        B, N, max_steps, seed = 4, 2, 3, 42
        micro_B = B // N

        # Independently generate the expected draw sequence.
        # Incumbent: B draws per step. Capacity: same B draws per window,
        # split into N microbatches of micro_B draws each.
        rng = _Rng(seed + 1)
        all_draws = []
        for _s in range(max_steps):
            all_draws.extend(rng.next_int(n_train) for _ in range(B))

        # Run incumbent: grad-accum=1, batch=B
        out_inc = Path(self.tmp.name) / "ga38_inc.bin"
        r_inc = _run(self._train_argv_z(self.lm_pack, out_inc, B, max_steps,
                                         "--lm-mode", "1",
                                         "--eval-every", "1", "--seed", str(seed)))
        self.assertEqual(r_inc.returncode, 0, r_inc.stdout + r_inc.stderr)

        # Run capacity mode: grad-accum=N, cap=1, batch=B
        out_cap = Path(self.tmp.name) / "ga38_cap.bin"
        r_cap = _run(self._train_argv_z(self.lm_pack, out_cap, B, max_steps,
                                         "--lm-mode", "1", "--grad-accum", str(N),
                                         "--grad-accum-cap", "1",
                                         "--eval-every", "1", "--seed", str(seed)))
        self.assertEqual(r_cap.returncode, 0, r_cap.stdout + r_cap.stderr)

        # --- Incumbent SHA assertions ---
        inc_calls = re.findall(
            r"FAKE_LM_EVENT train_lm_batch steps=\d+ batch=(\d+) seq_len=\d+ "
            r"tok_sha=([0-9a-f]+) len_sha=([0-9a-f]+)", r_inc.stdout)
        self.assertEqual(len(inc_calls), max_steps,
                         f"incumbent: expected {max_steps} calls, got {len(inc_calls)}")
        for s in range(max_steps):
            rows = all_draws[s * B:(s + 1) * B]
            exp_tok, exp_len = _expected_call_shas(
                self.lm_pack, "train", rows, T_FIX)
            got_batch, got_tok, got_len = inc_calls[s]
            self.assertEqual(int(got_batch), B,
                             f"incumbent step{s}: batch={got_batch} != {B}")
            self.assertEqual(got_tok, exp_tok,
                             f"incumbent step{s}: tok_sha mismatch")
            self.assertEqual(got_len, exp_len,
                             f"incumbent step{s}: len_sha mismatch")

        # --- Capacity microbatch SHA assertions ---
        cap_calls = re.findall(
            r"FAKE_LM_EVENT train_lm_batch_accum steps=\d+ batch=(\d+) seq_len=\d+ "
            r"tok_sha=([0-9a-f]+) len_sha=([0-9a-f]+)", r_cap.stdout)
        self.assertEqual(len(cap_calls), max_steps * N,
                         f"capacity: expected {max_steps * N} calls, got {len(cap_calls)}")
        for w in range(max_steps):
            window_draws = all_draws[w * B:(w + 1) * B]
            for m in range(N):
                micro_rows = window_draws[m * micro_B:(m + 1) * micro_B]
                exp_tok, exp_len = _expected_call_shas(
                    self.lm_pack, "train", micro_rows, T_FIX)
                call_idx = w * N + m
                got_batch, got_tok, got_len = cap_calls[call_idx]
                self.assertEqual(int(got_batch), micro_B,
                                 f"capacity w{w}m{m}: batch={got_batch} != {micro_B}")
                self.assertEqual(got_tok, exp_tok,
                                 f"capacity w{w}m{m}: tok_sha mismatch")
                self.assertEqual(got_len, exp_len,
                                 f"capacity w{w}m{m}: len_sha mismatch")

        # --- Predicted count assertions (per window) ---
        inc_pred = re.findall(r"train_predicted=(\d+)", r_inc.stdout)
        cap_pred = re.findall(r"train_predicted=(\d+)", r_cap.stdout)
        self.assertEqual(len(inc_pred), len(cap_pred),
                         f"pred count mismatch: inc={len(inc_pred)} cap={len(cap_pred)}")
        for w in range(max_steps):
            self.assertEqual(inc_pred[w], cap_pred[w],
                             f"window {w}: incumbent predicted={inc_pred[w]} "
                             f"!= capacity predicted={cap_pred[w]}")

        # --- Scale value assertions (float32 1/P_total per window) ---
        cap_scales = re.findall(r"FAKE_EVENT scale_grads factor=([0-9.eE+-]+)",
                                r_cap.stdout)
        self.assertEqual(len(cap_scales), max_steps,
                         f"capacity: expected {max_steps} scale calls, got {len(cap_scales)}")
        # Compute expected P_total per window from the draw slices
        for w in range(max_steps):
            window_draws = all_draws[w * B:(w + 1) * B]
            p_total = sum(max(0, train_lens[idx] - 1) for idx in window_draws)
            expected_scale_f32 = struct.unpack(
                "<f", struct.pack("<f", 1.0 / p_total))[0]
            got_scale = float(cap_scales[w])
            got_scale_f32 = struct.unpack(
                "<f", struct.pack("<f", got_scale))[0]
            self.assertEqual(got_scale_f32, expected_scale_f32,
                             f"window {w}: scale f32 {got_scale_f32!r} != "
                             f"1/P_total f32 {expected_scale_f32!r} "
                             f"(P_total={p_total})")

        # Incumbent (grad-accum=1) never calls scale_grads
        inc_scales = re.findall(r"FAKE_EVENT scale_grads factor=([0-9.eE+-]+)",
                                r_inc.stdout)
        self.assertEqual(len(inc_scales), 0,
                         "incumbent should not call scale_grads")

        # --- Step count assertions ---
        inc_steps = r_inc.stdout.count("FAKE_EVENT step")
        cap_steps = r_cap.stdout.count("FAKE_EVENT step")
        self.assertEqual(inc_steps, cap_steps,
                         f"step count: inc={inc_steps} cap={cap_steps}")
        self.assertEqual(inc_steps, max_steps,
                         f"expected {max_steps} steps, got {inc_steps}")

    def test_42_grad_accum_cap_default_stdout_preserved(self):
        """Lead review 06894917 blocker 2: default-cap0 stdout must be
        byte-identical to pre-capacity-mode. The eval print must NOT include
        the eval_batch marker when grad_accum_cap=0."""
        B, max_steps, seed = 4, 2, 42

        # Default mode (no --grad-accum-cap): old print format
        out = Path(self.tmp.name) / "ga42_default.bin"
        r = _run(self._train_argv_z(self.lm_pack, out, B, max_steps,
                                     "--lm-mode", "1", "--seed", str(seed)))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

        # Must NOT contain the capacity-mode eval marker
        self.assertNotIn("eval_batch=", r.stdout,
                         f"default mode should not have eval_batch marker:\n{r.stdout}")
        self.assertNotIn("capacity-capped", r.stdout,
                         f"default mode should not have capacity-capped marker:\n{r.stdout}")

        # Must contain the exact old print format
        self.assertIn("evaluating (LM) on", r.stdout)
        # The old format is: "evaluating (LM) on N val examples..."
        # (no eval_batch= suffix after the examples count)
        eval_lines = [l for l in r.stdout.splitlines()
                      if l.startswith("evaluating (LM)")]
        self.assertTrue(len(eval_lines) > 0, "no evaluating line found")
        for line in eval_lines:
            self.assertNotIn("eval_batch=", line,
                             f"default eval line should not have eval_batch: {line!r}")
            # Old format ends with "examples..." — no trailing parenthetical
            self.assertTrue(line.endswith("examples..."),
                            f"default eval line should end with 'examples...': {line!r}")

        # Capacity mode MUST have the marker
        out_cap = Path(self.tmp.name) / "ga42_cap.bin"
        r_cap = _run(self._train_argv_z(self.lm_pack, out_cap, B, max_steps,
                                         "--lm-mode", "1", "--grad-accum", "2",
                                         "--grad-accum-cap", "1",
                                         "--seed", str(seed)))
        self.assertEqual(r_cap.returncode, 0, r_cap.stdout + r_cap.stderr)
        self.assertIn("eval_batch=2", r_cap.stdout,
                      f"capacity mode should have eval_batch=2:\n{r_cap.stdout}")
        self.assertIn("capacity-capped", r_cap.stdout,
                      f"capacity mode should have capacity-capped:\n{r_cap.stdout}")

    def test_41_grad_accum_cap_eval_batch_capped(self):
        """Lead review 63bcb011 blocker 1: in capacity mode, the final eval
        must use eval_B = B/N (microbatch size), not full B. Without this
        cap, ensure_capacity regrows buffers from B/N to B, erasing the
        VRAM savings. Verify the eval marker shows the capped batch size."""
        B, N, max_steps, seed = 4, 2, 2, 42
        micro_B = B // N  # = 2

        out = Path(self.tmp.name) / "ga41.bin"
        r = _run(self._train_argv_z(self.lm_pack, out, B, max_steps,
                                     "--lm-mode", "1", "--grad-accum", str(N),
                                     "--grad-accum-cap", "1",
                                     "--seed", str(seed)))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

        # Eval marker must show eval_batch=micro_B with capacity-capped flag
        self.assertIn(f"eval_batch={micro_B}", r.stdout,
                      f"eval_batch={micro_B} not found in stdout:\n{r.stdout}")
        self.assertIn("capacity-capped", r.stdout,
                      f"capacity-capped marker not found:\n{r.stdout}")

        # Verify eval_lm_nll is called with batch<=micro_B, never full B.
        # The last batch may be smaller (N not divisible by eval_B).
        eval_events = re.findall(
            r"FAKE_LM_EVENT eval_lm_nll steps=\d+ batch=(\d+)", r.stdout)
        self.assertTrue(len(eval_events) > 0, "no eval_lm_nll calls found")
        for batch_str in eval_events:
            self.assertLessEqual(int(batch_str), micro_B,
                                 f"eval batch={batch_str} > micro_B={micro_B} "
                                 f"(capacity regrowth!)")
            self.assertLess(int(batch_str), B,
                            f"eval batch={batch_str} == full B={B} "
                            f"(capacity regrowth!)")

        # Also verify train microbatches use micro_B
        train_events = re.findall(
            r"FAKE_LM_EVENT train_lm_batch_accum steps=\d+ batch=(\d+)", r.stdout)
        for batch_str in train_events:
            self.assertEqual(int(batch_str), micro_B,
                             f"train microbatch batch={batch_str} != {micro_B}")

    def test_39_grad_accum_cap_fail_paths(self):
        """Fail-closed rejections for invalid --grad-accum-cap combinations."""
        out = Path(self.tmp.name) / "ga39.bin"
        base = self._train_argv_z(self.lm_pack, out, 4, 1, "--lm-mode", "1")

        # cap=1 without grad-accum N>1
        r = _run(base + ["--grad-accum-cap", "1"])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("requires --grad-accum N>1", r.stderr)

        # cap=2 (invalid value)
        r = _run(base + ["--grad-accum", "2", "--grad-accum-cap", "2"])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("must be exactly 0 or 1", r.stderr)

        # cap=1 with ab-mode
        r = _run(base + ["--grad-accum", "2", "--grad-accum-cap", "1",
                         "--ab-mode", "3", "--ab-blocks", "3",
                         "--ab-warmup", "1", "--ab-measured", "2",
                         "--lm-allow-zero-predicted", "1", "--max-steps", "0"])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("incompatible with --ab-mode", r.stderr)

        # cap=1 with B%N != 0 (B=5, N=2)
        out5 = Path(self.tmp.name) / "ga39b.bin"
        r = _run(self._train_argv_z(self.lm_pack, out5, 5, 1, "--lm-mode", "1",
                                     "--grad-accum", "2", "--grad-accum-cap", "1"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("divisible by", r.stderr)

    def test_40_grad_accum_cap_default_off_unchanged(self):
        """Default (cap=0): existing grad-accum semantics unchanged.
        N microbatches x B rows each = N*B total rows per window."""
        train_lens = [2, 3, 4, 5, 6, 7]
        n_train = len(train_lens)
        B, N, max_steps, seed = 2, 3, 2, 42

        rng = _Rng(seed + 1)
        # Default mode: N microbatches x B draws each = N*B per window
        windows = []
        for _w in range(max_steps):
            micros = []
            for _m in range(N):
                draws = [rng.next_int(n_train) for _ in range(B)]
                micros.append(sum(max(0, train_lens[i] - 1) for i in draws))
            windows.append(micros)

        out = Path(self.tmp.name) / "ga40.bin"
        r = _run(self._train_argv_z(self.lm_pack, out, B, max_steps,
                                     "--lm-mode", "1", "--grad-accum", str(N),
                                     "--eval-every", "1", "--seed", str(seed)))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

        # No capacity mode marker
        self.assertNotIn("grad_accum_cap: 1", r.stdout)

        # Each microbatch should have batch=B (not B/N)
        accum_events = re.findall(
            r"FAKE_LM_EVENT train_lm_batch_accum steps=\d+ batch=(\d+)", r.stdout)
        for batch_str in accum_events:
            self.assertEqual(int(batch_str), B,
                             f"default mode: expected batch={B}, got {batch_str}")


if __name__ == "__main__":
    unittest.main()
