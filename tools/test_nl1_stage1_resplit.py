#!/usr/bin/env python3
"""tools/test_nl1_stage1_resplit.py — lean CPU tests for the Workstream B
resplit tooling: tools/nl1_stage1_neardup_groups.py (component level) and
tools/nl1_stage1_resplit_verify.py (rolling hash, window masking, pack
reading). Synthetic fixtures only; no OD, no GPU, no network, no real
corpus access.

Run: python3 tools/test_nl1_stage1_resplit.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT / "tools"))

import nl1_stage1_neardup_groups as G  # noqa: E402
import nl1_stage1_resplit_verify as V  # noqa: E402


class PermCoeffTests(unittest.TestCase):
    def test_deterministic_and_independent_recomputation(self):
        for t in range(G.N_TABLES):
            for i in (0, 1, 63, 127):
                a1, b1 = G.perm_coeffs(t, i)
                a2, b2 = G.perm_coeffs(t, i)
                self.assertEqual((a1, b1), (a2, b2))
                # independent inline recomputation from the declared seed
                seed = hashlib.sha256(
                    G.PERM_SEED_FMT.format(t=t, i=i).encode("utf-8")).digest()
                a = (int.from_bytes(seed[:8], "little") | 1) % G.P_PRIME
                if a == 0:
                    a = 1
                b = int.from_bytes(seed[8:16], "little") % G.P_PRIME
                self.assertEqual((a1, b1), (a, b))
                self.assertTrue(0 < a1 < G.P_PRIME)
                self.assertTrue(0 <= b1 < G.P_PRIME)

    def test_tables_differ(self):
        self.assertNotEqual(G.perm_coeffs(0, 5), G.perm_coeffs(1, 5))


class ShingleTests(unittest.TestCase):
    def test_known_shingles(self):
        words = "the quick brown fox jumps over".split()
        ids = G.shingle_ids64(words)
        # 6 words -> 2 five-gram shingles
        self.assertEqual(ids.size, 2)
        expect = set()
        for gram in ("the quick brown fox jumps", "quick brown fox jumps over"):
            expect.add(int.from_bytes(
                hashlib.sha256(gram.encode("utf-8")).digest()[:8], "little"))
        self.assertEqual(set(int(x) for x in ids.tolist()), expect)

    def test_short_doc_empty(self):
        self.assertEqual(G.shingle_ids64(["a", "b", "c", "d"]).size, 0)

    def test_dedup(self):
        ids = G.shingle_ids64(["a"] * 10)  # every 5-gram is "a a a a a"
        self.assertEqual(ids.size, 1)


class MinHashTests(unittest.TestCase):
    def setUp(self):
        self.coeffs = G.all_perm_coeffs()

    def test_identical_sets_same_signature(self):
        words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()
        ids = G.shingle_ids64(words)
        h31 = (ids & np.uint64(G.H31_MASK)).astype(np.uint64)
        s1 = G.minhash_signatures(h31, self.coeffs)
        s2 = G.minhash_signatures(h31.copy(), self.coeffs)
        self.assertTrue(np.array_equal(s1, s2))
        self.assertEqual(s1.shape, (G.N_TABLES, G.N_PERMS))
        self.assertTrue(int(s1.max()) < G.P_PRIME)

    def test_near_dup_pair_band_candidate(self):
        """Mechanics control: two long texts differing in a few words must
        share at least one LSH band (the proven-pair class: the real
        PMC6962033.1/PMC6884198.1 pair differs in 6 of 8368 bytes)."""
        base = [f"w{i}" for i in range(600)]  # 596 distinct 5-gram shingles
        variant = list(base)
        variant[3] = "zzqcontrol"
        variant[317] = "zzqcontrol"
        id_a = G.shingle_ids64(base)
        id_b = G.shingle_ids64(variant)
        self.assertEqual(id_a.size, 596)
        j = G.jaccard_sorted(id_a, id_b)
        self.assertGreaterEqual(j, G.J_THRESHOLD)
        h_a = (id_a & np.uint64(G.H31_MASK)).astype(np.uint64)
        h_b = (id_b & np.uint64(G.H31_MASK)).astype(np.uint64)
        sa = G.minhash_signatures(h_a, self.coeffs)
        sb = G.minhash_signatures(h_b, self.coeffs)
        shared = any(
            tuple(int(v) for v in sa[t][k * G.ROWS_PER_BAND:(k + 1) * G.ROWS_PER_BAND])
            == tuple(int(v) for v in sb[t][k * G.ROWS_PER_BAND:(k + 1) * G.ROWS_PER_BAND])
            for t in range(G.N_TABLES) for k in range(G.BANDS))
        self.assertTrue(shared, "near-dup pair must be a band candidate")

    def test_disjoint_texts_no_shared_band(self):
        a = G.shingle_ids64("alpha bravo charlie delta echo foxtrot".split())
        b = G.shingle_ids64("xray yankee zulu wang vista union tango".split())
        self.assertEqual(G.jaccard_sorted(a, b), 0.0)
        ha = (a & np.uint64(G.H31_MASK)).astype(np.uint64)
        hb = (b & np.uint64(G.H31_MASK)).astype(np.uint64)
        sa = G.minhash_signatures(ha, self.coeffs)
        sb = G.minhash_signatures(hb, self.coeffs)
        shared = any(
            tuple(int(v) for v in sa[t][k * G.ROWS_PER_BAND:(k + 1) * G.ROWS_PER_BAND])
            == tuple(int(v) for v in sb[t][k * G.ROWS_PER_BAND:(k + 1) * G.ROWS_PER_BAND])
            for t in range(G.N_TABLES) for k in range(G.BANDS))
        self.assertFalse(shared)

    def test_empty_set_signature_zero(self):
        s = G.minhash_signatures(np.zeros(0, dtype=np.uint64), self.coeffs)
        self.assertTrue((s == 0).all())


class JaccardTests(unittest.TestCase):
    def test_known_values(self):
        a = np.array([1, 2, 3, 4], dtype=np.uint64)
        b = np.array([3, 4, 5, 6], dtype=np.uint64)
        self.assertAlmostEqual(G.jaccard_sorted(a, b), 2 / 6)
        self.assertEqual(G.jaccard_sorted(a, a), 1.0)
        self.assertEqual(G.jaccard_sorted(a, np.zeros(0, dtype=np.uint64)), 0.0)


class RowKeyTests(unittest.TestCase):
    def test_chunking(self):
        ids = list(range(5000))
        keys = G._row_keys(ids)
        self.assertEqual(len(keys), 2)
        self.assertEqual(keys[0][1], 4096)
        self.assertEqual(keys[1][1], 904)
        import array
        expect0 = hashlib.sha256(array.array("H", ids[:4096]).tobytes()).digest()
        self.assertEqual(keys[0][0], expect0)

    def test_exact_boundary(self):
        keys = G._row_keys(list(range(4096)))
        self.assertEqual(len(keys), 1)
        self.assertEqual(keys[0][1], 4096)


class UnionFindTests(unittest.TestCase):
    def test_transitive(self):
        uf = G.UnionFind(6)
        uf.union(0, 1)
        uf.union(1, 2)
        uf.union(3, 4)
        self.assertEqual(uf.find(0), uf.find(2))
        self.assertNotEqual(uf.find(0), uf.find(3))
        self.assertEqual(uf.find(5), 5)


class RollingHashTests(unittest.TestCase):
    def test_self_test_passes(self):
        self.assertTrue(V.self_test_rolling_hash())

    def test_brute_force_random(self):
        rng = np.random.default_rng(12345)
        tokens = rng.integers(0, 65536, size=1000, dtype=np.uint16)
        for w in (64, 256):
            fast = V.rolling_window_hashes(tokens, w)
            slow = V.rolling_window_hashes_brute(
                [int(x) for x in tokens.tolist()], w)
            self.assertEqual(fast.size, len(slow))
            self.assertEqual([int(x) for x in fast.tolist()], slow)

    def test_multi_block_matches_single_block(self):
        rng = np.random.default_rng(999)
        tokens = rng.integers(0, 65536, size=5000, dtype=np.uint16)
        for w in (64, 256):
            single = V.rolling_window_hashes(tokens, w, block=1 << 23)
            for block in (1, 7, 100, 1000):
                multi = V.rolling_window_hashes(tokens, w, block=block)
                self.assertTrue(np.array_equal(single, multi),
                                f"w={w} block={block}")

    def test_sorted_helpers(self):
        a = np.array([5, 1, 3, 3, 2], dtype=np.uint64)
        u = V.sorted_unique_inplace(a.copy())
        self.assertEqual(u.tolist(), [1, 2, 3, 5])
        b = np.array([0, 2, 4, 5, 9], dtype=np.uint64)
        self.assertEqual(V.sorted_intersect_count(u, b), 2)  # {2, 5}
        self.assertEqual(V.sorted_intersect_count(u, b, chunk=2), 2)
        self.assertEqual(V.sorted_intersect_count(u, np.zeros(0, np.uint64)), 0)

    def test_short_input(self):
        toks = np.zeros(10, dtype=np.uint16)
        self.assertEqual(V.rolling_window_hashes(toks, 64).size, 0)


class WindowMaskTests(unittest.TestCase):
    def test_row_boundary_masking(self):
        # rows of lengths 100, 50, 200 -> total 350; W=64
        lens = np.array([100, 50, 200], dtype=np.int64)
        total = int(lens.sum())
        bad = V.invalid_window_starts(lens, total, 64)
        self.assertEqual(bad.size, total - 64 + 1)
        # window start 99 covers [99,163) crossing row end 100 -> invalid
        self.assertTrue(bad[99])
        # window start 36 covers [36,100) exactly within row 0 -> valid
        self.assertFalse(bad[36])
        # window start 100 is row 1 start; covers [100,164) crossing end 150
        self.assertTrue(bad[100])
        # window start 87 covers [87,151) crossing 100 -> invalid
        self.assertTrue(bad[87])
        # window start 150 (row 2 start) covers [150,214) within row 2 -> valid
        self.assertFalse(bad[150])
        # last valid start = total - W = 286 covers [286,350) -> valid
        self.assertFalse(bad[286])


class PackReadingTests(unittest.TestCase):
    def test_read_split_valid_tokens(self):
        tmp = Path(tempfile.mkdtemp(prefix="nl1verify-pack-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        shard = tmp / "train-shard-000"
        shard.mkdir()
        import array
        import struct
        rows = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
        lens = [len(r) for r in rows]
        toks = array.array("H")
        for r in rows:
            padded = r + [0] * (V.T_SEQ - len(r))
            toks.extend(padded)
        (shard / "train_tokens.bin").write_bytes(toks.tobytes())
        (shard / "train_len.bin").write_bytes(
            b"".join(struct.pack("<i", n) for n in lens))
        out_toks, out_lens = V.read_split_valid_tokens(str(tmp), "train")
        self.assertEqual(out_toks.tolist(), [1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(out_lens.tolist(), lens)


class VerifySigTests(unittest.TestCase):
    def test_verify_table_differs_from_build_tables(self):
        # the independent third table must use different coefficients
        words = "alpha bravo charlie delta echo foxtrot golf hotel".split()
        ids = G.shingle_ids64(words)
        build = G.minhash_signatures(
            (ids & np.uint64(G.H31_MASK)).astype(np.uint64), G.all_perm_coeffs())
        verify = V.v_signatures(ids)
        self.assertEqual(verify.shape, (V.N_PERMS,))
        self.assertFalse(np.array_equal(build[0], verify))
        self.assertFalse(np.array_equal(build[1], verify))

    def test_verify_sig_deterministic(self):
        words = "alpha bravo charlie delta echo foxtrot golf hotel".split()
        ids = G.shingle_ids64(words)
        self.assertTrue(np.array_equal(V.v_signatures(ids), V.v_signatures(ids)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
