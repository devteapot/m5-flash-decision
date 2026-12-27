#!/usr/bin/env python3
"""Unit tests for final_build.py / incumbent_tokenizer_module.py (CPU-only).

Run: python3 test_final_build.py  (from tasks/nl1_ruletaker)
Uses tiny synthetic vocabs/items plus the pinned producer loaded fail-closed
from this seat's exact read-only native worktree.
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


def tiny_vocab() -> dict[str, int]:
    toks = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]",
            "option", ":", "-", ".", "0", "1", "2", "3", "4", "5", "6", "7",
            "8", "9", "true", "false", "given", "the", "rulebase", ",", "is",
            "following", "statement", "?", "or", "mouse", "cat", "young", "big"]
    return {t: i for i, t in enumerate(toks)}


def tiny_item(qid: str = "rb-1", label_true: bool = True) -> dict:
    return {
        "id": f"rt-{qid}",
        "state": "The mouse is young. The cat is big.",
        "question": {
            "type": "choice",
            "instructions": ("Given the rulebase, is the following statement "
                             "true or false? Statement: The mouse is young."),
            "criteria": {"1": "true", "2": "false"},
        },
        "labels": ["1", "2"],
        "expected": "1" if label_true else "2",
        "tier": "ruletaker-depth-0",
        "target": [1.0, 0.0] if label_true else [0.0, 1.0],
        "outcome": 0 if label_true else 1,
        "provenance": {"variant": "depth-0", "official_split": "train",
                       "rulebase_id": "rb", "label_provenance": "official-cwa"},
    }


class TestPercentiles(unittest.TestCase):
    def test_type7_known_values(self):
        s = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(fb.percentile_type7(s, 0), 1.0)
        self.assertEqual(fb.percentile_type7(s, 50), 2.5)
        self.assertAlmostEqual(fb.percentile_type7(s, 95), 3.85)
        self.assertEqual(fb.percentile_type7(s, 100), 4.0)
        self.assertEqual(fb.percentile_type7([7.0], 99.9), 7.0)
        self.assertEqual(fb.percentile_type7([1.0, 3.0], 50), 2.0)

    def test_length_stats(self):
        st = fb.length_stats([10, 20, 30, 5000, 3000])
        self.assertEqual(st["rows"], 5)
        self.assertEqual(st["min"], 10)
        self.assertEqual(st["max"], 5000)
        self.assertEqual(st["gt2048"], 2)
        self.assertEqual(st["gt4096"], 1)
        self.assertEqual(st["p50"], 30)


class TestProducerLoading(unittest.TestCase):
    def test_pinned_producer_loads_fail_closed(self):
        fmt, fnl = fb.load_producer()
        self.assertEqual(fb.FMT_SHA, fb.sha256_file(Path(fmt.__file__)))
        self.assertEqual(fb.FMT_NL1_SHA, fb.sha256_file(Path(fnl.__file__)))

    def test_expect_sha_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.bin"
            p.write_bytes(b"abc")
            fb.expect_sha(p, fb.hashlib.sha256(b"abc").hexdigest(), "ok")
            with self.assertRaises(fb.PinError):
                fb.expect_sha(p, "0" * 64, "bad")


class TestArmTokenizers(unittest.TestCase):
    def test_wordlevel_matches_legacy_format_py(self):
        fmt, fnl = fb.load_producer()
        vocab = tiny_vocab()
        tok = fnl.WordLevelTokenizer(vocab)
        fnl.validate_tokenizer_protocol(tok)
        text = "The mouse is young. OOVWORD here!"
        self.assertEqual(tok.encode_text(text), fmt._text_token_ids(text, vocab))
        self.assertEqual(tok.base_tokenize(text), fmt.tokenize(text))

    def test_incumbent_module_protocol(self):
        import incumbent_tokenizer_module as icm
        tok = icm.build_tokenizer(tiny_vocab())
        self.assertEqual(tok.encode_text("the mouse"), [tiny_vocab()["the"],
                                                        tiny_vocab()["mouse"]])
        with self.assertRaises(ValueError):
            icm.build_tokenizer(None)

    def test_real_arms_load_with_pinned_role_images(self):
        for arm in fb.ARMS:
            fmt, fnl, tok, vocab_sha, role_image = fb.load_arm(arm)
            self.assertEqual(vocab_sha, fb.ARM_VOCAB_SHA[arm])
            self.assertEqual(role_image, fb.ARM_ROLE_IMAGE[arm])
            self.assertEqual(len(tok.vocab), fb.ARM_VOCAB_SIZE[arm])


class TestRowLengthFormula(unittest.TestCase):
    def test_formula_equals_format_a1_row(self):
        fmt, fnl = fb.load_producer()
        tok = fnl.WordLevelTokenizer(tiny_vocab())
        for label_true in (True, False):
            item = tiny_item(label_true=label_true)
            n = fb.row_inflated_len(item, tok, fmt)
            _, valid_len = fnl.format_a1_row(item, tok, 4096)
            self.assertEqual(n, valid_len)

    def test_pack_item_a1_fields(self):
        fmt, _ = fb.load_producer()
        item = tiny_item()
        fields = fb.pack_item_a1_fields(item, fmt)
        self.assertEqual(len(fields), 4)
        self.assertEqual(fields[0], item["state"])
        self.assertEqual(fields[1], item["question"]["instructions"])
        self.assertEqual(fields[2], "1: true")
        self.assertEqual(fields[3], "2: false")


class TestBuildAndScan(unittest.TestCase):
    def _build(self, fnl, tok, items, out: Path, split: str = "val", t: int = 64):
        targets = [list(it["target"]) for it in items]
        outcomes = [it["outcome"] for it in items]
        meta = fnl.build_split(items, tok, t, split, out,
                               targets=targets, outcomes=outcomes, k_max=8)
        fnl.write_vocab_json(tok, out)
        with open(out / "meta.json", "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2, ensure_ascii=False)
        return meta

    def test_double_build_byte_identity_tiny(self):
        fmt, fnl = fb.load_producer()
        tok = fnl.WordLevelTokenizer(tiny_vocab())
        items = [tiny_item("rb-1", True), tiny_item("rb-2", False)]
        with tempfile.TemporaryDirectory() as da, tempfile.TemporaryDirectory() as db:
            ma = self._build(fnl, tok, items, Path(da))
            mb = self._build(fnl, tok, items, Path(db))
            self.assertEqual(ma, mb)
            for name in ("val_tokens.bin", "val_len.bin", "val_k.bin",
                         "val_target.bin", "val_outcome.bin", "vocab.json",
                         "meta.json"):
                self.assertEqual((Path(da) / name).read_bytes(),
                                 (Path(db) / name).read_bytes(), name)

    def test_targets_and_outcomes_bound(self):
        fmt, fnl = fb.load_producer()
        tok = fnl.WordLevelTokenizer(tiny_vocab())
        items = [tiny_item("rb-1", True), tiny_item("rb-2", False)]
        with tempfile.TemporaryDirectory() as d:
            self._build(fnl, tok, items, Path(d))
            raw = (Path(d) / "val_target.bin").read_bytes()
            vals = struct.unpack("<16f", raw)
            self.assertEqual(list(vals[:8]), [1.0, 0.0, 0, 0, 0, 0, 0, 0])
            self.assertEqual(list(vals[8:]), [0.0, 1.0, 0, 0, 0, 0, 0, 0])
            outcomes = struct.unpack("<2i", (Path(d) / "val_outcome.bin").read_bytes())
            self.assertEqual(list(outcomes), [0, 1])
            ks = struct.unpack("<2i", (Path(d) / "val_k.bin").read_bytes())
            self.assertEqual(list(ks), [2, 2])

    def test_strict_overlong_raises_no_truncation(self):
        fmt, fnl = fb.load_producer()
        tok = fnl.WordLevelTokenizer(tiny_vocab())
        item = tiny_item()
        n = fb.row_inflated_len(item, tok, fmt)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                fnl.build_split([item], tok, n - 1, "val", Path(d), k_max=8)
            # no partial output written on rejection
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_reject_yield_layers(self):
        fmt, fnl = fb.load_producer()
        tok = fnl.WordLevelTokenizer(tiny_vocab())
        items = [tiny_item("rb-1", True), tiny_item("rb-2", False)]
        ry = fnl.reject_yield(items, tok, 4096, k_max=8)
        self.assertEqual(ry["rows_total"], 2)
        self.assertEqual(ry["accepted"], 2)
        self.assertEqual(ry["rejection_yield"], 0.0)
        n = fb.row_inflated_len(items[0], tok, fmt)
        ry2 = fnl.reject_yield(items, tok, n - 1, k_max=8)
        self.assertEqual(ry2["rejected_seq_len"], 2)
        self.assertEqual(ry2["accepted"], 0)

    def test_scan_length_stats_on_tiny(self):
        fmt, fnl = fb.load_producer()
        tok = fnl.WordLevelTokenizer(tiny_vocab())
        items = [tiny_item("rb-1", True), tiny_item("rb-2", False)]
        lengths = [fb.row_inflated_len(it, tok, fmt) for it in items]
        st = fb.length_stats(lengths)
        self.assertEqual(st["rows"], 2)
        self.assertEqual(st["gt4096"], 0)
        self.assertEqual(st["max"], max(lengths))

    def test_split_manifest_tag_independent(self):
        """Regression: the per-split manifest must not embed the build tag,
        so every file in a split dir is byte-identical across double builds."""
        fmt, fnl = fb.load_producer()
        tok = fnl.WordLevelTokenizer(tiny_vocab())
        items = [tiny_item("rb-1", True)]
        with tempfile.TemporaryDirectory() as d:
            meta = fnl.build_split(items, tok, 64, "val", Path(d), k_max=8)
            files = {p.name: {"sha256": fb.sha256_file(p), "bytes": p.stat().st_size}
                     for p in sorted(Path(d).iterdir()) if p.is_file()}
            m = fb.build_split_manifest("incumbent", "val", meta, "0" * 64,
                                        fb.INCUMBENT_VOCAB_SHA,
                                        fb.INCUMBENT_ROLE_IMAGE, files)
            self.assertNotIn("build_tag", m)
            self.assertNotIn("tag", json.dumps(m))
            m2 = fb.build_split_manifest("incumbent", "val", meta, "0" * 64,
                                         fb.INCUMBENT_VOCAB_SHA,
                                         fb.INCUMBENT_ROLE_IMAGE, files)
            self.assertEqual(json.dumps(m, sort_keys=True),
                             json.dumps(m2, sort_keys=True))

    def test_spotcheck_dir_tiny(self):
        fmt, fnl = fb.load_producer()
        tok = fnl.WordLevelTokenizer(tiny_vocab())
        items = [tiny_item("rb-1", True), tiny_item("rb-2", False),
                 tiny_item("rb-3", True)]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            targets = [list(it["target"]) for it in items]
            outcomes = [it["outcome"] for it in items]
            fnl.build_split(items, tok, 64, "val", out, targets=targets,
                            outcomes=outcomes, k_max=8)
            fnl.write_vocab_json(tok, out)
            with open(out / "meta.json", "w", encoding="utf-8") as handle:
                json.dump({"max_seq_len": 64}, handle)
            res = fb.spotcheck_dir("incumbent", "val", items, "0" * 64, out,
                                   fmt, fnl, tok)
            self.assertTrue(res["ok"])
            self.assertEqual(res["rows_checked"], 3)
            self.assertEqual(res["max_seq_len"], 64)
            # tamper detection: flip one token byte in row 0
            raw = bytearray((out / "val_tokens.bin").read_bytes())
            raw[10] ^= 0xFF
            (out / "val_tokens.bin").write_bytes(bytes(raw))
            res2 = fb.spotcheck_dir("incumbent", "val", items, "0" * 64, out,
                                    fmt, fnl, tok)
            self.assertFalse(res2["ok"])
            self.assertGreaterEqual(res2["token_row_mismatches"], 1)


class TestEvidenceWrites(unittest.TestCase):
    def test_write_evidence_permissions(self):
        import os
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "ev"
            old = fb.EVIDENCE
            fb.EVIDENCE = root
            try:
                path = fb.write_evidence("t.json", {"a": 1})
                self.assertEqual(oct(os.stat(path).st_mode & 0o777), "0o600")
                self.assertEqual(oct(os.stat(root).st_mode & 0o777), "0o700")
                self.assertEqual(json.loads(path.read_text()), {"a": 1})
            finally:
                fb.EVIDENCE = old


if __name__ == "__main__":
    unittest.main(verbosity=2)
