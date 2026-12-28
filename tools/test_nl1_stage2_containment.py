#!/usr/bin/env python3
"""tools/test_nl1_stage2_containment.py — unit tests for the WS-B2 PHASE 1
containment-aware criterion-impact analysis code
(tools/nl1_stage2_containment_common.py + tools/nl1_stage2_containment_impact.py).

Run: python3 tools/test_nl1_stage2_containment.py   (exit 0 = all OK)
"""
from __future__ import annotations

import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C
import nl1_stage2_containment_impact as I


def rand_words(rng: random.Random, n: int, vocab: int = 500) -> list[str]:
    return [f"w{rng.randrange(vocab)}" for _ in range(n)]


def arrays_of(words: list[str]):
    cache: dict = {}
    wids = C.word_ids_of(words, cache)
    P = C.prefix_hashes(wids)
    ids = C.shingle_ids64(words)
    return wids, P, ids


class TestHelpers(unittest.TestCase):
    def test_perm_coeffs_deterministic(self):
        a1, b1 = C.perm_coeffs("nl1-stage1-contain-v3/table0/perm0")
        a2, b2 = C.perm_coeffs("nl1-stage1-contain-v3/table0/perm0")
        self.assertEqual((a1, b1), (a2, b2))
        self.assertTrue(0 < a1 < C.P_PRIME)
        self.assertTrue(0 <= b1 < C.P_PRIME)
        # distinct seeds give distinct coeffs (overwhelmingly likely)
        a3, _ = C.perm_coeffs("nl1-stage1-contain-v3/table0/perm1")
        self.assertNotEqual(a1, a3)

    def test_mh_and_cperm_coeffs_shapes(self):
        mh = C.mh_coeffs()
        self.assertEqual(mh.shape, (C.MH_TABLES, C.MH_PERMS, 2))
        cp = C.cperm_coeffs()
        self.assertEqual(cp.shape, (C.C_PERMS, 2))

    def test_pack_pair_roundtrip(self):
        for a, b in ((0, 0), (5, 3), (77811, 2), (100000, 99999)):
            p = C.pack_pair_int(a, b)
            self.assertEqual(p >> 32, min(a, b))
            self.assertEqual(p & 0xFFFFFFFF, max(a, b))
        arr = C.pack_pair(np.array([5, 9], dtype=np.uint32),
                          np.array([3, 9], dtype=np.uint32))
        self.assertEqual(int(arr[0]), C.pack_pair_int(5, 3))
        self.assertEqual(int(arr[1]), C.pack_pair_int(9, 9))

    def test_union_find(self):
        uf = C.UnionFind(10)
        uf.union(1, 2)
        uf.union(2, 3)
        uf.union(5, 6)
        self.assertEqual(uf.find(1), uf.find(3))
        self.assertNotEqual(uf.find(1), uf.find(5))
        self.assertEqual(uf.find(9), 9)

    def test_size_bucket(self):
        self.assertEqual(I.size_bucket(1), "1")
        self.assertEqual(I.size_bucket(2), "2")
        self.assertEqual(I.size_bucket(4), "3-5")
        self.assertEqual(I.size_bucket(501), "501-1000")
        self.assertEqual(I.size_bucket(5000), ">1000")

    def test_word_ids_cache_clear_determinism(self):
        rng = random.Random(42)
        words = rand_words(rng, 3000, vocab=100)
        cache: dict = {}
        ids1 = C.word_ids_of(words, cache)
        cache.clear()
        ids2 = C.word_ids_of(words, cache)
        self.assertTrue(np.array_equal(ids1, ids2))
        # forced clear mid-stream (cache cap path)
        cache2: dict = {}
        ids3 = np.empty(len(words), dtype=np.uint64)
        for i, w in enumerate(words):
            if len(cache2) >= 10:
                cache2.clear()
            v = cache2.get(w)
            if v is None:
                import hashlib
                v = int.from_bytes(hashlib.sha256(w.encode()).digest()[:8], "little")
                cache2[w] = v
            ids3[i] = v
        self.assertTrue(np.array_equal(ids1, ids3))


class TestMetrics(unittest.TestCase):
    def test_intersect_count_vs_brute(self):
        rng = np.random.default_rng(7)
        for _ in range(200):
            na = int(rng.integers(0, 60))
            nb = int(rng.integers(0, 60))
            xa = np.unique(rng.integers(0, 100, size=na).astype(np.uint64))
            xb = np.unique(rng.integers(0, 100, size=nb).astype(np.uint64))
            got = C.intersect_count(xa, xb)
            want = len(set(xa.tolist()) & set(xb.tolist()))
            self.assertEqual(got, want)

    def test_pair_j_cov(self):
        j, ca, cb = C.pair_j_cov(10, 20, 5)
        self.assertAlmostEqual(j, 5 / 25)
        self.assertAlmostEqual(ca, 5 / 10)
        self.assertAlmostEqual(cb, 5 / 20)
        self.assertEqual(C.pair_j_cov(0, 5, 0), (0.0, 0.0, 0.0))
        self.assertEqual(C.pair_j_cov(5, 0, 0), (0.0, 0.0, 0.0))

    def test_prefix_and_window_hashes(self):
        rng = random.Random(11)
        words = rand_words(rng, 300)
        wids, P, _ = arrays_of(words)
        # direct prefix check
        p = 0
        for i in range(wids.size):
            p = (p * C.ROLL_BASE + int(wids[i])) & C.MASK64
            self.assertEqual(int(P[i]), p)
        # window hash vs direct polynomial
        for L in (1, 5, 64, 64, 299, 300):
            pw = C.pow_base(L)
            H = C.window_hashes(P, L, pw)
            self.assertEqual(H.size, wids.size - L + 1)
            for i in (0, H.size // 2, H.size - 1):
                h = 0
                for k in range(L):
                    h = (h * C.ROLL_BASE + int(wids[i + k])) & C.MASK64
                self.assertEqual(int(H[i]), h)
        self.assertEqual(C.window_hashes(P, 0, 1).size, 0)
        self.assertEqual(C.window_hashes(P, 301, C.pow_base(301)).size, 0)

    def test_gram_hashes64_vs_direct(self):
        rng = random.Random(13)
        words = rand_words(rng, 200, vocab=50)  # small vocab -> repeats
        wids, P, _ = arrays_of(words)
        g = C.gram_hashes64(P)
        direct = set()
        for i in range(wids.size - C.GRAM_W + 1):
            h = 0
            for k in range(C.GRAM_W):
                h = (h * C.ROLL_BASE + int(wids[i + k])) & C.MASK64
            direct.add(h)
        self.assertEqual(set(g.tolist()), direct)
        # short doc
        w2, P2, _ = arrays_of(rand_words(rng, 30))
        self.assertEqual(C.gram_hashes64(P2).size, 0)

    def test_longest_span_vs_brute_random(self):
        rng = random.Random(17)
        powb_cache = {0: 1}

        def powb(L):
            if L not in powb_cache:
                powb_cache[L] = C.pow_base(L)
            return powb_cache[L]

        for trial in range(120):
            n1 = rng.randrange(0, 120)
            n2 = rng.randrange(0, 120)
            vocab = rng.choice([5, 20, 100])
            w1 = rand_words(rng, n1, vocab)
            w2 = rand_words(rng, n2, vocab)
            if trial % 3 == 0 and n1 > 20 and n2 > 20:
                # plant a shared block
                L = rng.randrange(1, min(n1, n2) - 5)
                i = rng.randrange(0, n1 - L)
                j = rng.randrange(0, n2 - L)
                block = w1[i:i + L]
                w2[j:j + L] = block
            a1, P1, _ = arrays_of(w1)
            a2, P2, _ = arrays_of(w2)
            got = C.longest_span(P1, a1, P2, a2, powb)
            want = C.brute_longest_span(a1, a2)
            self.assertEqual(got, want, f"trial {trial}")

    def test_longest_span_periodic_and_identical(self):
        powb_cache = {0: 1}

        def powb(L):
            if L not in powb_cache:
                powb_cache[L] = C.pow_base(L)
            return powb_cache[L]

        # periodic text (repeated 2-word pattern)
        w1 = ["a", "b"] * 100
        w2 = ["x"] + ["a", "b"] * 80 + ["y"]
        a1, P1, _ = arrays_of(w1)
        a2, P2, _ = arrays_of(w2)
        got = C.longest_span(P1, a1, P2, a2, powb)
        want = C.brute_longest_span(a1, a2)
        self.assertEqual(got, want)
        self.assertEqual(got, 160)
        # identical docs
        w3 = rand_words(random.Random(5), 500)
        a3, P3, _ = arrays_of(w3)
        self.assertEqual(C.longest_span(P3, a3, P3, a3, powb), 500)
        # disjoint
        w4 = rand_words(random.Random(6), 500, vocab=10**6)
        w5 = rand_words(random.Random(7), 500, vocab=10**6)
        a4, P4, _ = arrays_of(w4)
        a5, P5, _ = arrays_of(w5)
        self.assertEqual(C.longest_span(P4, a4, P5, a5, powb),
                         C.brute_longest_span(a4, a5))
        # empty
        e = np.zeros(0, dtype=np.uint64)
        self.assertEqual(C.longest_span(e, e, P4, a4, powb), 0)
        # single-word docs
        s1, Q1, _ = arrays_of(["hello"])
        s2, Q2, _ = arrays_of(["hello"])
        self.assertEqual(C.longest_span(Q1, s1, Q2, s2, powb), 1)

    def test_brute_top_blocks_matches_longest(self):
        rng = random.Random(23)
        for _ in range(30):
            n1 = rng.randrange(10, 150)
            n2 = rng.randrange(10, 150)
            w1 = rand_words(rng, n1, vocab=30)
            w2 = rand_words(rng, n2, vocab=30)
            if n1 > 30 and n2 > 30:
                L = rng.randrange(5, 40)
                w2[10:10 + L] = w1[5:5 + L]
            a1, _, _ = arrays_of(w1)
            a2, _, _ = arrays_of(w2)
            blocks = C.brute_top_blocks(a1, a2, 5)
            if blocks:
                self.assertEqual(blocks[0], C.brute_longest_span(a1, a2))
                self.assertEqual(blocks, sorted(blocks, reverse=True))

    def test_shingle_ids64(self):
        words = "the quick brown fox jumps over the lazy dog".split()
        ids = C.shingle_ids64(words)
        # 9 words -> 5 distinct 5-shingles
        self.assertEqual(ids.size, 5)
        self.assertEqual(C.shingle_ids64(words[:4]).size, 0)
        # determinism
        ids2 = C.shingle_ids64(words)
        self.assertTrue(np.array_equal(ids, ids2))


class TestGenerators(unittest.TestCase):
    def test_minhash_determinism_and_band_recall(self):
        coeffs = C.mh_coeffs()
        rng = random.Random(31)
        base = rand_words(rng, 3000, vocab=2000)
        # near-dup variant: replace every 25th word -> J high (~0.8)
        variant = list(base)
        for pos in range(24, len(variant), 25):
            variant[pos] = "zzqcontrol"
        _, _, ia = arrays_of(base)
        _, _, ib = arrays_of(variant)
        inter = C.intersect_count(ia, ib)
        j, _, _ = C.pair_j_cov(int(ia.size), int(ib.size), inter)
        self.assertGreater(j, 0.5)
        ha = (ia & np.uint64(C.H31_MASK)).astype(np.uint64)
        hb = (ib & np.uint64(C.H31_MASK)).astype(np.uint64)
        sa = C.minhash_signatures(ha, coeffs)
        sb = C.minhash_signatures(hb, coeffs)
        sa2 = C.minhash_signatures(ha, coeffs)
        self.assertTrue(np.array_equal(sa, sa2))
        # band match under at least one banding (recall sanity at this J)
        matched = False
        for t in range(C.MH_TABLES):
            for rows, bands in C.BANDINGS:
                for k in range(bands):
                    if np.array_equal(sa[t, k * rows:(k + 1) * rows],
                                      sb[t, k * rows:(k + 1) * rows]):
                        matched = True
        self.assertTrue(matched, f"no band match at J={j}")
        # disjoint docs: no band match expected
        other = rand_words(rng, 3000, vocab=10**6)
        _, _, io = arrays_of(other)
        ho = (io & np.uint64(C.H31_MASK)).astype(np.uint64)
        so = C.minhash_signatures(ho, coeffs)
        matched_disjoint = False
        for t in range(C.MH_TABLES):
            for rows, bands in C.BANDINGS:
                for k in range(bands):
                    if np.array_equal(sa[t, k * rows:(k + 1) * rows],
                                      so[t, k * rows:(k + 1) * rows]):
                        matched_disjoint = True
        self.assertFalse(matched_disjoint)

    def test_gen_sim_g2_votes_track_coverage(self):
        ccoeffs = C.cperm_coeffs()
        rng = random.Random(37)
        # containment: block embedded in carrier
        block = rand_words(rng, 2000, vocab=5000)
        carrier = block + [f"zzqfiller{i}" for i in range(10000)]
        _, _, ib = arrays_of(block)
        _, _, ic = arrays_of(carrier)
        inter = C.intersect_count(ib, ic)
        j, cov_b2c, cov_c2b = C.pair_j_cov(int(ib.size), int(ic.size), inter)
        self.assertGreater(cov_b2c, 0.99)   # block almost fully in carrier
        self.assertLess(j, 0.3)             # but Jaccard low
        vab, vba = I.gen_sim_g2(ib, ic, ccoeffs)
        # votes_a2b estimates cov(block->carrier) ~ 1.0 -> expect ~8/8
        self.assertGreaterEqual(vab, 6)
        # votes_b2a estimates cov(carrier->block) ~ 0.17 -> expect low
        self.assertLessEqual(vba, 4)
        # disjoint
        d1 = rand_words(rng, 2000, vocab=10**6)
        d2 = rand_words(rng, 2000, vocab=10**6)
        _, _, i1 = arrays_of(d1)
        _, _, i2 = arrays_of(d2)
        v1, v2 = I.gen_sim_g2(i1, i2, ccoeffs)
        self.assertEqual((v1, v2), (0, 0))

    def test_gen_sim_g3_shared_gram(self):
        rng = random.Random(41)
        shared = [f"zzqshared{i}" for i in range(100)]
        wa = [f"zzqfa{i}" for i in range(500)] + shared + [f"zzqfa2{i}" for i in range(500)]
        wb = [f"zzqfb{i}" for i in range(500)] + shared + [f"zzqfb2{i}" for i in range(500)]
        a1, P1, _ = arrays_of(wa)
        a2, P2, _ = arrays_of(wb)
        self.assertTrue(I.gen_sim_g3(P1, P2))
        wc = rand_words(rng, 1100, vocab=10**6)
        a3, P3, _ = arrays_of(wc)
        self.assertFalse(I.gen_sim_g3(P1, P3))
        # span < 64 words -> no shared 64-gram
        short_shared = [f"zzqshared{i}" for i in range(40)]
        wd = [f"zzqfd{i}" for i in range(500)] + short_shared
        a4, P4, _ = arrays_of(wd)
        we = [f"zzqfe{i}" for i in range(500)] + short_shared
        a5, P5, _ = arrays_of(we)
        self.assertFalse(I.gen_sim_g3(P4, P5))

    def test_synth_span_control_deterministic(self):
        class FakeSc:
            n = 10
            meta = {"docs": [{"n_words": 5000}] * 10}
        wa1, wb1 = I.synth_doc_words("span", 0, FakeSc(), [])
        wa2, wb2 = I.synth_doc_words("span", 0, FakeSc(), [])
        self.assertEqual(wa1, wa2)
        self.assertEqual(wb1, wb2)
        # k=0 -> S=64 shared words
        shared = set(wa1) & set(wb1)
        self.assertEqual(len(shared), 64)
        a1, P1, ia = arrays_of(wa1)
        a2, P2, ib = arrays_of(wb1)
        sp = C.brute_longest_span(a1, a2)
        self.assertEqual(sp, 64)
        inter = C.intersect_count(ia, ib)
        j, ca, cb = C.pair_j_cov(int(ia.size), int(ib.size), inter)
        self.assertLess(j, 0.1)
        self.assertLess(max(ca, cb), 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
