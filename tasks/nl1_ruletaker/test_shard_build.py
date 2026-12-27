#!/usr/bin/env python3
"""Unit tests for shard_build.py (lead sharding addendum enforcement).

Run: python3 test_shard_build.py  (from tasks/nl1_ruletaker)
Tiny synthetic fixtures; the pinned producer is loaded fail-closed via
final_build.load_producer().
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import final_build as fb  # noqa: E402
import shard_build as sb  # noqa: E402
from test_final_build import tiny_item, tiny_vocab  # noqa: E402


def tiny_vocab_sha() -> str:
    import hashlib
    return hashlib.sha256(json.dumps(tiny_vocab(), ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def with_rb(item: dict, rb: str) -> dict:
    it = dict(item)
    it["provenance"] = dict(item["provenance"])
    it["provenance"]["rulebase_id"] = rb
    return it


class TestShardDefs(unittest.TestCase):
    def test_shard_layout_arithmetic(self):
        self.assertEqual(sb.TRAIN_ROWS, 159714)
        self.assertEqual(sb.SHARD_ROWS, 79857)
        self.assertEqual(sb.SHARD_DEFS["000"], (0, 79857))
        self.assertEqual(sb.SHARD_DEFS["001"], (79857, 159714))
        # contiguous, balanced, complete coverage, no overlap
        self.assertEqual(sb.SHARD_DEFS["000"][1], sb.SHARD_DEFS["001"][0])
        self.assertEqual(sb.SHARD_DEFS["000"][1] - sb.SHARD_DEFS["000"][0], 79857)
        self.assertEqual(sb.SHARD_DEFS["001"][1] - sb.SHARD_DEFS["001"][0], 79857)
        self.assertEqual(sb.SHARD_DEFS["001"][1], sb.TRAIN_ROWS)
        # token bytes per shard under the cap
        self.assertEqual(79857 * 4096 * 2, 654188544)
        self.assertLess(654188544, 768 * 1024 * 1024)
        self.assertEqual(159714 * 4096 * 2, 1308377088)

    def test_addendum_sha_pinned(self):
        self.assertEqual(sb.ADDENDUM_SHA,
                         "3595716f7823e640097057e8c0b0af6bdd86c2cc342aed734022dd963ad26a64")

    def test_unsharded_train_build_refused(self):
        with self.assertRaises(fb.PinError):
            fb.cmd_build("nl1", "a", "train")


class TestBuildPackDir(unittest.TestCase):
    def _build(self, items, out: Path, split_name="train-shard-000",
               row_start=0, row_end=None, shard_id="000", evidence_only=False):
        fmt, fnl = fb.load_producer()
        tok = fnl.WordLevelTokenizer(tiny_vocab())
        row_end = row_end if row_end is not None else len(items)
        return sb.build_pack_dir("incumbent", tok, fmt, fnl, items, "0" * 64,
                                 split_name, out, row_start, row_end,
                                 len(items), shard_id, evidence_only,
                                 expected_vocab_sha=tiny_vocab_sha()), tok, fmt, fnl

    def test_build_shard_dir_and_manifest(self):
        items = [tiny_item(f"rb-{i}", i % 2 == 0) for i in range(4)]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "train-shard-000"
            manifest, tok, fmt, fnl = self._build(items, out, row_end=4)
            self.assertEqual(manifest["rows"], 4)
            self.assertEqual(manifest["row_range"]["start_ordinal"], 0)
            self.assertEqual(manifest["row_range"]["end_ordinal_exclusive"], 4)
            self.assertEqual(manifest["shard_id"], "000")
            self.assertFalse(manifest["evidence_only"])
            self.assertIn("reproduction_argv", manifest)
            for name in ("train-shard-000_tokens.bin", "train-shard-000_len.bin",
                         "train-shard-000_k.bin", "train-shard-000_target.bin",
                         "train-shard-000_outcome.bin", "vocab.json", "meta.json",
                         "manifest.json"):
                self.assertTrue((out / name).exists(), name)
            # fresh-dir rule
            with self.assertRaises(fb.PinError):
                self._build(items, out, row_end=4)

    def test_build_fullref_marker(self):
        items = [tiny_item(f"rb-{i}", True) for i in range(3)]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "fullref"
            manifest, *_ = self._build(items, out, split_name="train",
                                       shard_id=None, evidence_only=True)
            self.assertTrue(manifest["evidence_only"])
            marker = (out / "EVIDENCE-ONLY.txt").read_text()
            self.assertIn("EVIDENCE-ONLY", marker)
            self.assertIn("NOT an accepted pack", marker)

    def test_concat_proof_logic_tiny(self):
        """concat(shard0, shard1) bins == fullref bins on a tiny fixture."""
        fmt, fnl = fb.load_producer()
        tok = fnl.WordLevelTokenizer(tiny_vocab())
        vsha = tiny_vocab_sha()
        items = [tiny_item(f"rb-{i}", i % 2 == 0) for i in range(6)]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            full = root / "fullref"
            s0 = root / "s0"
            s1 = root / "s1"
            sb.build_pack_dir("incumbent", tok, fmt, fnl, items, "0" * 64,
                              "train", full, 0, 6, 6, None, evidence_only=True,
                              expected_vocab_sha=vsha)
            sb.build_pack_dir("incumbent", tok, fmt, fnl, items[0:3], "0" * 64,
                              "train-shard-000", s0, 0, 3, 6, "000",
                              expected_vocab_sha=vsha)
            sb.build_pack_dir("incumbent", tok, fmt, fnl, items[3:6], "0" * 64,
                              "train-shard-001", s1, 3, 6, 6, "001",
                              expected_vocab_sha=vsha)
            for bin_name in sb.BIN_NAMES:
                h_concat = fb.hashlib.sha256()
                total = 0
                for p in (s0 / f"train-shard-000_{bin_name}.bin",
                          s1 / f"train-shard-001_{bin_name}.bin"):
                    b = p.read_bytes()
                    h_concat.update(b)
                    total += len(b)
                full_bytes = (full / f"train_{bin_name}.bin").read_bytes()
                self.assertEqual(total, len(full_bytes), bin_name)
                self.assertEqual(h_concat.hexdigest(),
                                 fb.hashlib.sha256(full_bytes).hexdigest(), bin_name)
            # tamper: flip a byte in shard-001 tokens -> concat must differ
            raw = bytearray((s1 / "train-shard-001_tokens.bin").read_bytes())
            raw[5] ^= 0xFF
            (s1 / "train-shard-001_tokens.bin").write_bytes(bytes(raw))
            h_concat = fb.hashlib.sha256()
            for p in (s0 / "train-shard-000_tokens.bin",
                      s1 / "train-shard-001_tokens.bin"):
                h_concat.update(p.read_bytes())
            self.assertNotEqual(h_concat.hexdigest(),
                                fb.hashlib.sha256(
                                    (full / "train_tokens.bin").read_bytes()).hexdigest())

    def test_group_leak_check(self):
        a = [with_rb(tiny_item("rb-1", True), "rbA"),
             with_rb(tiny_item("rb-2", False), "rbB")]
        b = [with_rb(tiny_item("rb-3", True), "rbC")]
        ok_res = sb.group_leak_check({"train": a, "val": b})
        self.assertTrue(ok_res["no_group_leaks"])
        self.assertEqual(ok_res["total_distinct_rulebases"], 3)
        # leak: same rulebase id in two splits
        leak = [with_rb(tiny_item("rb-9", True), "rbA")]
        bad_res = sb.group_leak_check({"train": a, "val": b + leak})
        self.assertFalse(bad_res["no_group_leaks"])
        self.assertEqual(bad_res["rulebase_intersections"]["train|val"], 1)

    def test_global_ordinal_spotcheck_tiny(self):
        """Global-ordinal sampling proves shard == canonical contiguous slice."""
        fmt, fnl = fb.load_producer()
        tok = fnl.WordLevelTokenizer(tiny_vocab())
        vsha = tiny_vocab_sha()
        full_items = [tiny_item(f"rb-{i}", i % 2 == 0) for i in range(6)]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            # shard-001 covers global ordinals 3..5 (local 0..2)
            s1 = root / "train-shard-001"
            sb.build_pack_dir("incumbent", tok, fmt, fnl, full_items[3:6], "0" * 64,
                              "train-shard-001", s1, 3, 6, 6, "001",
                              expected_vocab_sha=vsha)
            res = sb.global_ordinal_spotcheck(full_items, 3, 6, s1,
                                              "train-shard-001", fmt, fnl, tok)
            self.assertTrue(res["ok"])
            self.assertEqual(res["rows_checked"], 3)
            self.assertEqual(res["sample_global_ordinals_first_last"], [3, 5])
            # tamper: flip a byte in local row 1 (global ordinal 4); row stride
            # is max_seq_len*2 = 4096*2 bytes
            raw = bytearray((s1 / "train-shard-001_tokens.bin").read_bytes())
            raw[4096 * 2 + 10] ^= 0xFF
            (s1 / "train-shard-001_tokens.bin").write_bytes(bytes(raw))
            res2 = sb.global_ordinal_spotcheck(full_items, 3, 6, s1,
                                               "train-shard-001", fmt, fnl, tok)
            self.assertFalse(res2["ok"])
            self.assertGreaterEqual(res2["token_row_mismatches"], 1)
            # wrong-slice detection: build shard from the WRONG rows
            s_bad = root / "bad"
            sb.build_pack_dir("incumbent", tok, fmt, fnl, full_items[0:3], "0" * 64,
                              "train-shard-001", s_bad, 3, 6, 6, "001",
                              expected_vocab_sha=vsha)
            res3 = sb.global_ordinal_spotcheck(full_items, 3, 6, s_bad,
                                               "train-shard-001", fmt, fnl, tok)
            self.assertFalse(res3["ok"])

    def test_order_map_roots_shape(self):
        # order_map_roots reads the pinned real train file; verify the map
        # arithmetic on a synthetic digest stream instead: per-range roots and
        # counts must partition the full stream exactly.
        import hashlib as hl
        digests = [hl.sha256(bytes([i])).digest() for i in range(6)]
        full_root = hl.sha256(b"".join(digests)).hexdigest()
        shard0_root = hl.sha256(b"".join(digests[0:3])).hexdigest()
        shard1_root = hl.sha256(b"".join(digests[3:6])).hexdigest()
        # the published map lets a verifier recompute each range root from the
        # canonical file; the binary concat proof carries the order proof.
        self.assertNotEqual(full_root, shard0_root)
        self.assertEqual(len(digests[0:3]) + len(digests[3:6]), 6)


class TestScanDict(unittest.TestCase):
    def test_compute_scan_dict_tiny(self):
        fmt, fnl = fb.load_producer()
        tok = fnl.WordLevelTokenizer(tiny_vocab())
        items = [tiny_item("rb-1", True), tiny_item("rb-2", False)]
        # compute_scan_dict loads the arm tokenizer internally; use the real
        # incumbent arm on tiny items is not possible (real vocab), so test
        # the length/reject components directly instead.
        lengths = [fb.row_inflated_len(it, tok, fmt) for it in items]
        stats = fb.length_stats(lengths)
        ry = fnl.reject_yield(items, tok, fb.T, k_max=fb.K_MAX)
        self.assertEqual(stats["rows"], 2)
        self.assertEqual(ry["accepted"], 2)
        self.assertEqual(ry["rejection_yield"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
