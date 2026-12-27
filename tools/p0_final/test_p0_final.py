#!/usr/bin/env python3
"""test_p0_final.py — unit tests for the P0 final data-track helpers.

Synthetic fixtures only; no P0/OD rows, no GPU. Run:
  python3 -m unittest -v tools.p0_final.test_p0_final
(from the seat worktree root; tools/p0_final is a package via namespace)
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evals" / "od-adapter"))

import p0_common as C  # noqa: E402
import format as fmt  # noqa: E402
import format_nl1 as f1  # noqa: E402
import incumbent_wordlevel_tokenizer as inc_mod  # noqa: E402


def make_item(state="the door is open", instructions="choose one",
              criteria=None):
    return {
        "state": state,
        "question": {
            "type": "choice",
            "instructions": instructions,
            "criteria": criteria or {"stay": "remains closed",
                                     "open": "opens the door"},
        },
        "group": "synthetic/group/0001",
        "external_qtype": "choice",
    }


def small_vocab(items):
    return fmt.build_vocab(items, include_option_roles=True, k_max=8)


class TestPercentile(unittest.TestCase):
    def test_linear_interpolation(self):
        vals = [0, 10, 20, 30, 40]
        self.assertEqual(C.percentile(vals, 0), 0.0)
        self.assertEqual(C.percentile(vals, 50), 20.0)
        self.assertEqual(C.percentile(vals, 100), 40.0)
        self.assertAlmostEqual(C.percentile(vals, 25), 10.0)
        # even count interpolates between middle values
        self.assertAlmostEqual(C.percentile([0, 10, 20, 30], 50), 15.0)

    def test_edge_cases(self):
        self.assertIsNone(C.percentile([], 50))
        self.assertEqual(C.percentile([7], 99.9), 7.0)
        self.assertAlmostEqual(C.percentile([1, 2, 3], 99.9), 2.998)


class TestLengthStats(unittest.TestCase):
    def test_thresholds_strictly_above(self):
        stats = C.length_stats([2048, 2049, 4096, 4097, 100])
        self.assertEqual(stats["count_above_2048"], 3)   # 2049,4096,4097
        self.assertEqual(stats["count_above_4096"], 1)   # 4097 only
        self.assertEqual(stats["min"], 100)
        self.assertEqual(stats["max"], 4097)
        self.assertEqual(stats["measured"], 5)

    def test_empty(self):
        self.assertEqual(C.length_stats([]), {"measured": 0})


class TestRowReading(unittest.TestCase):
    def test_u2028_inside_string_does_not_split_rows(self):
        rows = [
            {"state": "a\u2028b", "question": {"type": "choice",
             "instructions": "x\u2029y", "criteria": {"a": "1"}}},
            {"state": "c", "question": {"type": "choice",
             "instructions": "z", "criteria": {"b": "2"}}},
        ]
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n"
                          for r in rows).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "items.jsonl"
            path.write_bytes(payload)
            sha = hashlib.sha256(payload).hexdigest()
            got = C._read_rows(path, sha, 2, "synthetic")
            self.assertEqual(len(got), 2)
            self.assertEqual(got[0][1]["state"], "a\u2028b")
            self.assertEqual(got[1][1]["state"], "c")
            # raw line bytes exclude the trailing newline
            self.assertEqual(got[0][0], payload.split(b"\n")[0])

    def test_sha_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "items.jsonl"
            path.write_bytes(b'{"a": 1}\n')
            with self.assertRaises(ValueError):
                C._read_rows(path, "0" * 64, 1, "synthetic")

    def test_row_count_mismatch_fails_closed(self):
        payload = b'{"a": 1}\n{"a": 2}\n'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "items.jsonl"
            path.write_bytes(payload)
            sha = hashlib.sha256(payload).hexdigest()
            with self.assertRaises(ValueError):
                C._read_rows(path, sha, 3, "synthetic")


class TestIncumbentModule(unittest.TestCase):
    def test_protocol_and_legacy_equivalence(self):
        items = [make_item()]
        vocab = small_vocab(items)
        tok = inc_mod.build_tokenizer(vocab)
        f1.validate_tokenizer_protocol(tok)
        text = "Option 1 : Stay 0.72"
        # byte-exact incumbent producer semantics (format.py encoder)
        legacy = [vocab.get(t, fmt.UNK_ID) for t in fmt.tokenize(text)]
        self.assertEqual(tok.encode_text(text), legacy)
        self.assertEqual(tok.base_tokenize(text), fmt.tokenize(text))
        # OOV -> [UNK]
        self.assertEqual(tok.encode_text("zzzqqq"), [fmt.UNK_ID])

    def test_requires_vocab(self):
        with self.assertRaises(ValueError):
            inc_mod.build_tokenizer(None)


class TestA1RowLengthMirror(unittest.TestCase):
    def test_mirrors_format_a1_row_valid_len(self):
        items = [make_item(),
                 make_item(state="a longer state line with more words",
                           criteria={"a": "x", "b": "y", "c": "z"})]
        vocab = small_vocab(items)
        tok = f1.WordLevelTokenizer(vocab)
        for item in items:
            ids, valid_len = f1.format_a1_row(item, tok, 4096)
            self.assertEqual(C.a1_row_length(item, tok, fmt), valid_len)
            self.assertEqual(len(ids), 4096)

    def test_overlong_row_measurable_without_raise(self):
        item = make_item(state="word " * 5000)
        vocab = small_vocab([item])
        tok = f1.WordLevelTokenizer(vocab)
        length = C.a1_row_length(item, tok, fmt)
        self.assertGreater(length, 4096)
        with self.assertRaises(ValueError):
            f1.format_a1_row(item, tok, 4096)  # strict producer still raises


class TestDomainViolations(unittest.TestCase):
    def test_counts_namespace_chars_and_surrogates(self):
        from p0_schema_check import domain_violations
        self.assertEqual(domain_violations("clean text"), 0)
        self.assertEqual(domain_violations("a\x01b\x02c\x03"), 3)
        self.assertEqual(domain_violations("x\ud800y"), 1)


if __name__ == "__main__":
    unittest.main()
