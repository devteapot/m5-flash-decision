#!/usr/bin/env python3
"""
tasks/phase1/test_phase1.py — unit tests for the phase-1 generator.

Run: python3 -m unittest discover -s tasks/phase1 -p 'test_*.py' -v
(or: python3 tasks/phase1/test_phase1.py)
"""

import json
import math
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen  # noqa: E402


def mc_target(info, K, n, rng):
    """Monte Carlo P(k best | x) by sampling the exact posterior
    p(f|x) * prod_k p(z_k|f,x). Validates the quadrature end-to-end."""
    f = rng.normal(info["m_f"], info["s_f"], n)
    z = (info["alpha"][None, :] * f[:, None] + info["beta"][None, :]
         + info["s"][None, :] * rng.standard_normal((n, K)))
    best = z.argmax(axis=1)
    return np.bincount(best, minlength=K) / n


def random_params(seed, flags=None):
    rng = np.random.default_rng(seed)
    return gen.sample_params(rng, flags or gen.Flags())


class TestNumerics(unittest.TestCase):
    def test_simpson_weights_exact_for_cubics(self):
        # Simpson is exact for polynomials up to degree 3.
        g = 2
        w = gen.simpson_weights(g) * (1.0 / g) / 3.0
        x = np.linspace(0.0, 1.0, g + 1)
        self.assertAlmostEqual(float(w @ (x ** 3)), 0.25, places=15)
        self.assertAlmostEqual(float(w @ (x ** 2)), 1.0 / 3.0, places=15)

    def test_simpson_rejects_odd(self):
        with self.assertRaises(ValueError):
            gen.simpson_weights(3)

    def test_phi_cdf_against_erfc(self):
        xs = np.linspace(-10, 10, 401)
        ref = 0.5 * np.array([math.erfc(-x / math.sqrt(2.0)) for x in xs])
        err = np.abs(gen.phi_cdf(xs) - ref).max()
        self.assertLess(err, 1e-10)


class TestPosteriorIdentities(unittest.TestCase):
    def test_reliability_weighting_closed_form(self):
        # K=2 independent options; option 0 has two observed attributes with
        # different sigmas; option 1 has one. Check conjugate-update formulas.
        obs = np.array([0.30, -0.10, 0.50])
        obs_option = np.array([0, 0, 1])
        obs_sigma = np.array([0.10, 0.40, 0.20])
        a = np.zeros(2)
        b2 = np.ones(2)
        _, info = gen.compute_targets_phase1(obs, obs_option, obs_sigma, a, b2)
        s2_0 = 1.0 / (1.0 + 1.0 / 0.01 + 1.0 / 0.16)
        self.assertAlmostEqual(info["s2"][0], s2_0, places=12)
        self.assertAlmostEqual(info["beta"][0],
                               s2_0 * (0.30 / 0.01 - 0.10 / 0.16), places=12)
        self.assertAlmostEqual(info["alpha"][0], 0.0, places=15)
        s2_1 = 1.0 / (1.0 + 1.0 / 0.04)
        self.assertAlmostEqual(info["s2"][1], s2_1, places=12)
        self.assertAlmostEqual(info["beta"][1], s2_1 * (0.50 / 0.04), places=12)

    def test_missing_marginalization(self):
        # An option with no observations keeps its f-conditional prior:
        # alpha_k = a_k, beta_k = 0, s_k^2 = b_k^2.
        obs = np.array([0.20, 0.10])
        obs_option = np.array([0, 0])
        obs_sigma = np.array([0.15, 0.25])
        a = np.array([0.0, math.sqrt(0.64)])
        b2 = 1.0 - a ** 2
        _, info = gen.compute_targets_phase1(obs, obs_option, obs_sigma, a, b2)
        self.assertAlmostEqual(info["alpha"][1], a[1], places=12)
        self.assertAlmostEqual(info["beta"][1], 0.0, places=15)
        self.assertAlmostEqual(info["s2"][1], b2[1], places=12)

    def test_f_posterior_shrinks_with_evidence(self):
        a = np.array([math.sqrt(0.5), math.sqrt(0.5)])
        b2 = 1.0 - a ** 2
        obs1 = np.array([0.3])
        oo1 = np.array([0])
        os1 = np.array([0.2])
        _, i1 = gen.compute_targets_phase1(obs1, oo1, os1, a, b2)
        obs2 = np.array([0.3, -0.2, 0.1, 0.4])
        oo2 = np.array([0, 0, 1, 1])
        os2 = np.array([0.2, 0.2, 0.2, 0.2])
        _, i2 = gen.compute_targets_phase1(obs2, oo2, os2, a, b2)
        self.assertLess(i2["s_f"], i1["s_f"])
        self.assertLessEqual(i2["s_f"], 1.0 + 1e-12)

    def test_distractor_exclusion(self):
        # Distractor values never enter the posterior: changing only the
        # distractor draws leaves the target bit-identical.
        params = None
        for seed in range(40):
            p = random_params(seed)
            if p["d_name"] is not None:
                params = p
                break
        self.assertIsNotNone(params, "no distractor fixture in 40 seeds")
        t1, _ = gen.example_target(params)
        params2 = dict(params)
        params2["d_cents"] = params["d_cents"] + 37  # arbitrary different values
        t2, _ = gen.example_target(params2)
        np.testing.assert_array_equal(t1, t2)


class TestQuadratureAccuracy(unittest.TestCase):
    def test_highres_reference(self):
        # Production grids vs a much finer reference on random fixtures.
        for seed in range(6):
            params = random_params(1000 + seed)
            t_prod, _ = gen.example_target(params)
            t_ref, _ = gen.example_target(
                params, g_f=1024, h_res=48.0, g_z_min=4096, g_z_max=131072,
                batch_f=2)
            err = np.abs(t_prod - t_ref).max()
            self.assertLess(err, 1e-5, f"seed {seed}: err {err}")

    def test_monte_carlo_agreement(self):
        # Sample the exact posterior; empirical P(k best) must match the
        # quadrature target within MC noise.
        rng = np.random.default_rng(999)
        n_mc = 100000
        for seed in range(8):
            params = random_params(2000 + seed)
            t, info = gen.example_target(params)
            K = params["K"]
            emp = mc_target(info, K, n_mc, rng)
            err = np.abs(t[:K] - emp).max()
            # per-entry MC se <= 0.5/sqrt(n_mc) ~ 0.0016; 0.02 is >12 sigma.
            self.assertLess(err, 0.02, f"seed {seed}: err {err}")


class TestIIAViolation(unittest.TestCase):
    # Fixture: three options with identical marginals in both arms; the only
    # difference is whether the decoy (option 3) shares a factor with option 1.
    # Option 1 has weak noisy evidence, option 2 moderate, and option 3 is a
    # precise strongly-negative decoy: in the correlated arm its evidence
    # drags the shared factor down and moves option 1's share materially.
    OBS = np.array([0.10, 0.00, -1.20, -1.10])
    OO = np.array([0, 1, 2, 2])
    OS = np.array([0.40, 0.30, 0.10, 0.10])
    RHO = 0.81

    def _targets(self):
        a_ind = np.zeros(3)
        t_ind, _ = gen.compute_targets_phase1(self.OBS, self.OO, self.OS,
                                              a_ind, np.ones(3))
        a_cor = np.array([math.sqrt(self.RHO), 0.0, math.sqrt(self.RHO)])
        t_cor, info_cor = gen.compute_targets_phase1(
            self.OBS, self.OO, self.OS, a_cor, 1.0 - a_cor ** 2)
        return t_ind, t_cor, info_cor

    def test_correlated_decoy_changes_share(self):
        # Identical marginals; only the correlation differs. Any
        # independent-error (IIA-type) model gives the same shares in both
        # arms; the shared factor must move option 1's share materially.
        t_ind, t_cor, info_cor = self._targets()
        delta = abs(float(t_cor[0] - t_ind[0]))
        self.assertGreater(delta, 0.02,
                           f"correlation had no material effect: {delta}")
        # Quadrature must match Monte Carlo on the correlated arm.
        rng = np.random.default_rng(5)
        emp = mc_target(info_cor, 3, 200000, rng)
        self.assertLess(np.abs(t_cor - emp).max(), 0.02)

    def test_posterior_violates_iia_ratio(self):
        # Base set {1, 2} vs augmented set {1, 2, 3} with option 3 correlated
        # to option 1. The P1/P2 ratio moves materially (IIA/Luce invariance
        # fails), so the benchmark supports real IIA testing.
        obs2 = self.OBS[:2]
        oo2 = self.OO[:2]
        os2 = self.OS[:2]
        t_base, _ = gen.compute_targets_phase1(obs2, oo2, os2,
                                               np.zeros(2), np.ones(2))
        _, t_cor, _ = self._targets()
        ratio_base = float(t_base[0] / t_base[1])
        ratio_aug = float(t_cor[0] / t_cor[1])
        rel = abs(ratio_aug - ratio_base) / ratio_base
        self.assertGreater(rel, 0.05,
                           f"IIA ratio moved only {rel:.4f}")


class TestGeneration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="phase1test")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _gen(self, n, seed, name="train", flags=None, out=None):
        vocab = gen.build_vocab()
        out = out or self.tmp
        stats = gen.generate_split(name, n, seed, vocab, out,
                                   flags or gen.Flags())
        return stats, vocab, out

    def test_determinism(self):
        out2 = tempfile.mkdtemp(prefix="phase1test2")
        try:
            self._gen(8, 42, out=self.tmp)
            self._gen(8, 42, out=out2)
            for fn in sorted(os.listdir(self.tmp)):
                with open(os.path.join(self.tmp, fn), "rb") as f:
                    b1 = f.read()
                with open(os.path.join(out2, fn), "rb") as f:
                    b2 = f.read()
                self.assertEqual(b1, b2, f"file {fn} differs")
        finally:
            shutil.rmtree(out2, ignore_errors=True)

    def test_rowsom_and_padding(self):
        n = 32
        self._gen(n, 123)
        K = np.fromfile(os.path.join(self.tmp, "train_k.bin"), dtype="<i4")
        T = np.fromfile(os.path.join(self.tmp, "train_target.bin"),
                        dtype="<f4").reshape(n, gen.K_MAX)
        for i in range(n):
            k = int(K[i])
            self.assertGreaterEqual(k, gen.K_MIN)
            self.assertLessEqual(k, gen.K_GEN_MAX)
            row = T[i]
            self.assertAlmostEqual(float(row[:k].sum()), 1.0, places=5)
            self.assertTrue((row[:k] >= 0.0).all())
            self.assertTrue((row[:k] <= 1.0).all())
            self.assertTrue((row[k:] == 0.0).all())

    def test_length_bound_and_vocab_closure(self):
        n = 64
        stats, vocab, _ = self._gen(n, 456)
        self.assertLessEqual(stats["max_len"], gen.MAX_SEQ_LEN)
        tokens = np.fromfile(os.path.join(self.tmp, "train_tokens.bin"),
                             dtype="<u2").reshape(n, gen.MAX_SEQ_LEN)
        lens = np.fromfile(os.path.join(self.tmp, "train_len.bin"), dtype="<i4")
        for i in range(n):
            valid = tokens[i, :lens[i]]
            self.assertNotIn(gen.UNK_ID, set(valid.tolist()),
                             f"example {i} contains [UNK]")
            self.assertEqual(int(valid[-1]), gen.DECIDE_ID)
            self.assertTrue((tokens[i, lens[i]:] == gen.PAD_ID).all())

    def test_format_compat(self):
        n = 8
        self._gen(n, 42)
        vocab = gen.build_vocab()
        with open(os.path.join(self.tmp, "vocab.json"), "w") as f:
            json.dump(vocab, f)
        gen.write_meta(self.tmp, vocab, (n, 0, 0), (42, 123, 456),
                       gen.Flags())
        # meta.json fields the trainer reads (docs/implementation-spec.md §1)
        with open(os.path.join(self.tmp, "meta.json")) as f:
            meta = json.load(f)
        for field in ["vocab_size", "max_seq_len", "k_max", "pad_token",
                      "unk_token", "cls_token", "sep_token", "decide_token"]:
            self.assertIn(field, meta)
        self.assertEqual(meta["max_seq_len"], gen.MAX_SEQ_LEN)
        self.assertEqual(meta["k_max"], gen.K_MAX)
        # binary shapes and dtypes
        self.assertEqual(os.path.getsize(os.path.join(self.tmp, "train_tokens.bin")),
                         n * gen.MAX_SEQ_LEN * 2)
        self.assertEqual(os.path.getsize(os.path.join(self.tmp, "train_len.bin")),
                         n * 4)
        self.assertEqual(os.path.getsize(os.path.join(self.tmp, "train_target.bin")),
                         n * gen.K_MAX * 4)
        self.assertEqual(os.path.getsize(os.path.join(self.tmp, "train_k.bin")), n * 4)
        self.assertEqual(os.path.getsize(os.path.join(self.tmp, "train_outcome.bin")),
                         n * 4)
        outcome = np.fromfile(os.path.join(self.tmp, "train_outcome.bin"),
                              dtype="<i4")
        K = np.fromfile(os.path.join(self.tmp, "train_k.bin"), dtype="<i4")
        self.assertTrue((outcome >= 0).all())
        self.assertTrue((outcome < K).all())
        with open(os.path.join(self.tmp, "vocab.json")) as f:
            vocab = json.load(f)
        self.assertEqual(len(vocab), meta["vocab_size"])
        for tok, idx in [("[PAD]", 0), ("[UNK]", 1), ("[CLS]", 2),
                         ("[SEP]", 3), ("[DECIDE]", 4)]:
            self.assertEqual(vocab[tok], idx)

    def test_zero_size_split(self):
        # reviewer-2 audit finding (non-blocking): n=0 must not crash;
        # writes valid empty binaries and zeroed stats.
        stats, vocab, out = self._gen(0, 42)
        self.assertEqual(stats["n"], 0)
        self.assertEqual(stats["max_len"], 0)
        self.assertEqual(stats["avg_len"], 0.0)
        self.assertEqual(stats["rowsum_err"], 0.0)
        for fn in ["train_tokens.bin", "train_len.bin", "train_target.bin",
                   "train_k.bin", "train_outcome.bin"]:
            self.assertEqual(os.path.getsize(os.path.join(out, fn)), 0)

    def test_ablation_flags(self):
        # --no-clusters: no example draws a cluster; --no-missing: no unknowns;
        # --no-distractors: no distractor attribute; --no-hetero: fixed sigma.
        flags = gen.Flags(clusters=False, missing=False, distractors=False,
                          hetero=False)
        rng = np.random.default_rng(31)
        for _ in range(16):
            p = gen.sample_params(rng, flags)
            self.assertIsNone(p["members"])
            self.assertFalse(p["miss"].any())
            self.assertIsNone(p["d_name"])
            self.assertTrue((p["sig_c"] == 25).all())
            self.assertTrue((p["a"] == 0.0).all())

    def test_feature_coverage(self):
        # Default flags must actually exercise every phase-1 phenomenon.
        rng = np.random.default_rng(77)
        n_cluster = n_miss = n_dist = 0
        n_hetero = 0
        for _ in range(64):
            p = gen.sample_params(rng, gen.Flags())
            n_cluster += p["members"] is not None
            n_miss += bool(p["miss"].any())
            n_dist += p["d_name"] is not None
            n_hetero += len(set(p["sig_c"].tolist())) > 1
        self.assertGreater(n_cluster, 8)
        self.assertGreater(n_miss, 8)
        self.assertGreater(n_dist, 8)
        self.assertGreater(n_hetero, 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
