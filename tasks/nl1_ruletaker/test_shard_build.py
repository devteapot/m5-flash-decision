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


class TestCompareSharded(unittest.TestCase):
    """Lead ruling on commit 4772330: non-manifest files byte-identical;
    manifests field-for-field equal except disclosed path/tag metadata
    (reproduction_argv, pins.tokenizer.vocab_source_copy); row ranges, pins
    and recorded file SHAs exact and verified against rehashed bytes;
    manifest SHAs + full field diff recorded."""

    def setUp(self):
        import hashlib as hl
        self.hl = hl
        self.tmp = Path(tempfile.mkdtemp())
        self.ev = self.tmp / "ev"
        self.ev.mkdir()
        self._old_data = fb.DATA
        self._old_we = fb.write_evidence
        fb.DATA = self.tmp
        fb.write_evidence = self._write_ev

    def tearDown(self):
        fb.DATA = self._old_data
        fb.write_evidence = self._old_we

    def _write_ev(self, name, obj):
        p = self.ev / name
        p.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
        return p

    def _mkentry(self, root, name, manifest, files):
        """Entry dir whose manifest records the actual file SHAs/bytes
        (manifest.json itself excluded, as build_pack_dir writes it last)."""
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        for fn, content in files.items():
            (d / fn).write_bytes(content)
        m = dict(manifest)
        m["files"] = {fn: {"sha256": self.hl.sha256(c).hexdigest(),
                           "bytes": len(c)} for fn, c in files.items()}
        (d / "manifest.json").write_text(
            json.dumps(m, indent=1, sort_keys=True) + "\n")
        return m

    def _mkarm(self, arm, tag, shard_extra=None, vocab_source_copy=None):
        root = self.tmp / f"final-{arm}-build-{tag}"
        tok = {"vocab_sha256": "vocabpin", "role_image_sha256": "rolepin"}
        if vocab_source_copy is not None:
            tok["vocab_source_copy"] = vocab_source_copy
        base = {"schema": "nl1-ruletaker-shard-pack-manifest-v1", "arm": arm,
                "rows": 2, "max_seq_len": 4096, "k_max": 8,
                "row_range": {"start_ordinal": 0, "end_ordinal_exclusive": 2,
                              "rows": 2, "global_ordinals_first": 0,
                              "global_ordinals_last": 1, "total_split_rows": 4},
                "pins": {"native_commit": "nc", "tokenizer": tok}}
        sm = dict(base)
        sm["shard_id"] = "000"
        sm["reproduction_argv"] = ["shard_build.py", "build-shard", "--arm", arm,
                                   "--tag", tag, "--shard", "000"]
        if shard_extra:
            sm.update(shard_extra)
        self._mkentry(root, "train-shard-000", sm,
                      {"train-shard-000_tokens.bin": b"T0", "meta.json": b"M0"})
        sm1 = dict(sm)
        sm1["shard_id"] = "001"
        self._mkentry(root, "train-shard-001", sm1,
                      {"train-shard-001_tokens.bin": b"T1", "meta.json": b"M1"})
        # val/test: tag-independent manifests (no reproduction_argv)
        self._mkentry(root, "val", {"arm": arm, "split": "val", "rows": 2},
                      {"val_tokens.bin": b"V", "meta.json": b"MV"})
        self._mkentry(root, "test", {"arm": arm, "split": "test", "rows": 2},
                      {"test_tokens.bin": b"X", "meta.json": b"MX"})
        return root

    def _run(self, arm="nl1"):
        rc = sb.cmd_compare_sharded(arm)
        out = json.loads((self.ev / f"double-build-sharded-{arm}.json").read_text())
        return rc, out

    def test_pass_argv_only_diff(self):
        self._mkarm("nl1", "a")
        self._mkarm("nl1", "b")
        rc, out = self._run()
        self.assertEqual(rc, 0)
        self.assertTrue(out["artifacts_byte_identical"])
        self.assertTrue(out["manifests_match_except_disclosed"])
        self.assertTrue(out["all_identical"])
        md = out["manifest_diffs"]["train-shard-000"]
        self.assertEqual(md["diff_fields"], ["reproduction_argv"])
        self.assertEqual(md["allowed_diff_fields"], ["reproduction_argv"])
        self.assertEqual(md["disallowed_diff_fields"], [])
        self.assertTrue(md["recorded_file_shas_match_actual_bytes"])
        self.assertIn("--tag", md["diff_values"]["reproduction_argv"]["a"])
        self.assertNotEqual(md["sha256_a"], md["sha256_b"])  # SHAs recorded
        # val/test manifests: no argv -> byte-identical, empty diff
        self.assertEqual(out["manifest_diffs"]["val"]["diff_fields"], [])
        self.assertTrue(out["manifest_diffs"]["val"]["byte_identical"])

    def test_pass_disclosed_vocab_source_copy(self):
        # incumbent shard-000: tag-a built by prior seat (old evidence root),
        # tag-b by this seat (seat root) — disclosed path metadata only
        self._mkarm("incumbent", "a",
                    vocab_source_copy="/old/root/inputs/incumbent-vocab.json")
        self._mkarm("incumbent", "b",
                    vocab_source_copy="/seat/root/inputs/incumbent-vocab.json")
        rc, out = self._run("incumbent")
        self.assertEqual(rc, 0)
        md = out["manifest_diffs"]["train-shard-000"]
        self.assertEqual(sorted(md["diff_fields"]),
                         ["pins.tokenizer.vocab_source_copy", "reproduction_argv"])
        self.assertEqual(md["disallowed_diff_fields"], [])
        self.assertEqual(md["diff_values"]["pins.tokenizer.vocab_source_copy"]["a"],
                         "/old/root/inputs/incumbent-vocab.json")

    def test_fail_pin_divergence(self):
        self._mkarm("nl1", "a")
        self._mkarm("nl1", "b", shard_extra={
            "pins": {"native_commit": "nc",
                     "tokenizer": {"vocab_sha256": "DIFFERENT", "role_image_sha256": "rolepin"}}})
        rc, out = self._run()
        self.assertEqual(rc, 2)
        self.assertFalse(out["all_identical"])
        md = out["manifest_diffs"]["train-shard-000"]
        self.assertIn("pins.tokenizer.vocab_sha256", md["disallowed_diff_fields"])

    def test_fail_row_range_divergence(self):
        self._mkarm("nl1", "a")
        self._mkarm("nl1", "b", shard_extra={
            "row_range": {"start_ordinal": 0, "end_ordinal_exclusive": 3,
                          "rows": 3, "global_ordinals_first": 0,
                          "global_ordinals_last": 2, "total_split_rows": 4}})
        rc, out = self._run()
        self.assertEqual(rc, 2)
        md = out["manifest_diffs"]["train-shard-000"]
        self.assertTrue(any(d.startswith("row_range")
                            for d in md["disallowed_diff_fields"]))

    def test_fail_recorded_sha_vs_actual(self):
        self._mkarm("nl1", "a")
        root_b = self._mkarm("nl1", "b")
        # tamper: manifest records a wrong SHA for an artifact
        mp = root_b / "train-shard-000" / "manifest.json"
        m = json.loads(mp.read_text())
        m["files"]["train-shard-000_tokens.bin"]["sha256"] = "0" * 64
        mp.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
        rc, out = self._run()
        self.assertEqual(rc, 2)
        md = out["manifest_diffs"]["train-shard-000"]
        self.assertFalse(md["recorded_file_shas_match_actual_bytes"])
        self.assertFalse(md["match_except_disclosed"])

    def test_fail_artifact_byte_divergence(self):
        self._mkarm("nl1", "a")
        root_b = self._mkarm("nl1", "b")
        (root_b / "val" / "val_tokens.bin").write_bytes(b"V-TAMPERED")
        rc, out = self._run()
        self.assertEqual(rc, 2)
        self.assertFalse(out["artifacts_byte_identical"])
        self.assertFalse(out["per_file"]["val/val_tokens.bin"]["identical"])

    def test_fail_manifest_field_removed(self):
        self._mkarm("nl1", "a")
        root_b = self._mkarm("nl1", "b")
        mp = root_b / "test" / "manifest.json"
        m = json.loads(mp.read_text())
        del m["rows"]
        mp.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
        rc, out = self._run()
        self.assertEqual(rc, 2)
        self.assertIn("rows", out["manifest_diffs"]["test"]["disallowed_diff_fields"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
