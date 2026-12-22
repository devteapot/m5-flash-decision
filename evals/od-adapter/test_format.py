#!/usr/bin/env python3
"""
evals/od-adapter/test_format.py — oracle tests for prompt formatting + tokenization.

Uses SYNTHETIC items only (lead directive 01:30Z: actual OD dataset use and
vocab expansion stay license-gated). Tests verify:
  - A1 layout: [CLS] state [SEP] instr [SEP] (option [SEP])*K [DECIDE]
  - Tokenizer: verbatim prepare.py regex
  - Special IDs: PAD=0 UNK=1 CLS=2 SEP=3 DECIDE=4
  - OOV → UNK mapping
  - Binary format: uint16 LE tokens, int32 LE len/k
  - Sequence length computation (K+4 non-PAD specials)
  - options() verbatim from predict_letters.py
  - state_text canonical JSON for dicts

Run: python3 -m unittest discover -s evals/od-adapter -p 'test_*.py' -v
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from format import (  # noqa: E402
    CLS_ID, DECIDE_ID, PAD_ID, SEP_ID, UNK_ID,
    build_split, build_vocab, format_a1_tokens, options, state_text, tokenize,
)


def make_synthetic_item(qtype: str, item_id: str = "syn-1") -> dict:
    """Construct a synthetic OD-schema item (NOT real OD data).

    Content varies deterministically with item_id so different IDs produce
    different token sequences (needed for mock-model diversity tests).
    Uses sum of char codes (not hash()) for cross-run determinism.
    """
    variant = sum(ord(c) for c in item_id) % 5
    if qtype == "noul":
        states = [
            {"policy": "on-premise only", "request": "analyze this data"},
            {"policy": "cloud ok", "request": "summarize the report"},
            {"policy": "restricted", "request": "process payment info"},
            {"policy": "open", "request": "translate this text"},
            {"policy": "hybrid", "request": "review the contract"},
        ]
        return {
            "id": item_id,
            "state": states[variant],
            "question": {
                "type": "noul",
                "instructions": "Does the policy require on-premise processing?",
                "criteria": {
                    "true": "The request contains sensitive data.",
                    "false": "No sensitive data present.",
                },
            },
            "labels": ["no", "yes"],
            "expected": "yes" if variant % 2 == 0 else "no",
            "tier": "standard",
        }
    elif qtype == "choice":
        states = [
            "User asks: write a poem about cats.",
            "User asks: calculate the quarterly revenue.",
            "User asks: what is the weather today?",
            "User asks: debug this python script.",
            "User asks: summarize the meeting notes.",
        ]
        return {
            "id": item_id,
            "state": states[variant],
            "question": {
                "type": "choice",
                "instructions": "Classify the task type.",
                "criteria": {
                    "creative": "Compose original text.",
                    "analysis": "Compute statistics.",
                    "chat": "Casual conversation.",
                },
            },
            "labels": ["creative", "analysis", "chat"],
            "expected": ["creative", "analysis", "chat"][variant % 3],
            "tier": "easy",
        }
    else:  # score
        states = [
            "Fix the bug in line 42.",
            "Add a new feature to the dashboard.",
            "Refactor the entire authentication module.",
            "Write a sorting algorithm from scratch.",
            "Design a distributed caching system.",
        ]
        return {
            "id": item_id,
            "state": states[variant],
            "question": {
                "type": "score",
                "instructions": "Rate the task difficulty.",
                "criteria": [
                    "trivial: a greeting or formatting change",
                    "routine: standard code fix",
                    "involved: multi-part investigation",
                    "hard: novel research problem",
                ],
            },
            "labels": ["0", "1", "2", "3"],
            "expected": str(variant % 4),
            "tier": "judge",
        }


class TestTokenizer(unittest.TestCase):
    def test_lowercase(self):
        self.assertEqual(tokenize("Hello World"), ["hello", "world"])

    def test_punctuation_split(self):
        self.assertEqual(tokenize("foo,bar!"), ["foo", ",", "bar", "!"])

    def test_numbers(self):
        self.assertEqual(tokenize("abc123 def"), ["abc123", "def"])

    def test_mixed(self):
        result = tokenize("The quick-brown fox jumps over 13 lazy dogs.")
        self.assertIn("quick", result)
        self.assertIn("-", result)
        self.assertIn("13", result)
        self.assertIn(".", result)


class TestStateText(unittest.TestCase):
    def test_string_passthrough(self):
        self.assertEqual(state_text("hello world"), "hello world")

    def test_dict_canonical_json(self):
        result = state_text({"b": 2, "a": 1})
        self.assertEqual(result, '{"a":1,"b":2}')  # sort_keys, compact

    def test_dict_nested(self):
        result = state_text({"x": {"y": [1, 2]}})
        self.assertEqual(result, '{"x":{"y":[1,2]}}')


class TestOptions(unittest.TestCase):
    def test_noul_options(self):
        item = make_synthetic_item("noul")
        opts = options(item["question"])
        self.assertEqual(len(opts), 2)
        self.assertEqual(opts[0]["id"], "true")
        self.assertEqual(opts[1]["id"], "false")
        self.assertTrue(opts[0]["description"].startswith("true: "))
        self.assertTrue(opts[1]["description"].startswith("false: "))

    def test_choice_dict_options(self):
        item = make_synthetic_item("choice")
        opts = options(item["question"])
        self.assertEqual(len(opts), 3)
        self.assertEqual([o["id"] for o in opts], ["creative", "analysis", "chat"])

    def test_score_options(self):
        item = make_synthetic_item("score")
        opts = options(item["question"])
        self.assertEqual(len(opts), 4)
        self.assertEqual([o["id"] for o in opts], ["0", "1", "2", "3"])


class TestA1Layout(unittest.TestCase):
    def setUp(self):
        # Build a small vocab from synthetic items
        self.items = [make_synthetic_item(t) for t in ("noul", "choice", "score")]
        self.vocab = build_vocab(self.items)

    def test_special_ids(self):
        self.assertEqual(PAD_ID, 0)
        self.assertEqual(UNK_ID, 1)
        self.assertEqual(CLS_ID, 2)
        self.assertEqual(SEP_ID, 3)
        self.assertEqual(DECIDE_ID, 4)

    def test_cls_first(self):
        item = make_synthetic_item("choice")
        ids, _ = format_a1_tokens(item, self.vocab, 1024)
        self.assertEqual(ids[0], CLS_ID)

    def test_decide_last_valid(self):
        item = make_synthetic_item("choice")
        ids, valid_len = format_a1_tokens(item, self.vocab, 1024)
        self.assertEqual(ids[valid_len - 1], DECIDE_ID)

    def test_pad_right(self):
        item = make_synthetic_item("choice")
        ids, valid_len = format_a1_tokens(item, self.vocab, 1024)
        for i in range(valid_len, 1024):
            self.assertEqual(ids[i], PAD_ID)

    def test_sep_count(self):
        """K+4 non-PAD specials: CLS + SEP + SEP + K*(SEP) + DECIDE = K+4."""
        item = make_synthetic_item("choice")  # K=3
        ids, valid_len = format_a1_tokens(item, self.vocab, 1024)
        valid_ids = ids[:valid_len]
        n_cls = sum(1 for x in valid_ids if x == CLS_ID)
        n_sep = sum(1 for x in valid_ids if x == SEP_ID)
        n_decide = sum(1 for x in valid_ids if x == DECIDE_ID)
        # CLS=1, DECIDE=1, SEP = 2 + K (one after instr, one after each option)
        self.assertEqual(n_cls, 1)
        self.assertEqual(n_decide, 1)
        self.assertEqual(n_sep, 2 + 3)  # K=3

    def test_seq_len_exceeds_max_raises(self):
        item = make_synthetic_item("choice")
        with self.assertRaises(ValueError):
            format_a1_tokens(item, self.vocab, 10)  # way too small

    def test_oov_maps_to_unk(self):
        item = make_synthetic_item("choice")
        empty_vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"])}
        ids, _ = format_a1_tokens(item, empty_vocab, 1024)
        # All non-special tokens should be UNK
        non_special = [x for x in ids if x not in (PAD_ID, CLS_ID, SEP_ID, DECIDE_ID)]
        self.assertTrue(all(x == UNK_ID for x in non_special))


class TestBinaryFormat(unittest.TestCase):
    def setUp(self):
        self.items = [make_synthetic_item(t, f"syn-{i}")
                      for i, t in enumerate(("noul", "choice", "score"))]
        self.vocab = build_vocab(self.items)

    def test_build_split_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = build_split(self.items, self.vocab, 256, "val", tmp)
            self.assertEqual(meta["num_examples"], 3)
            self.assertTrue((Path(tmp) / "val_tokens.bin").exists())
            self.assertTrue((Path(tmp) / "val_len.bin").exists())
            self.assertTrue((Path(tmp) / "val_k.bin").exists())

    def test_tokens_binary_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_split(self.items, self.vocab, 256, "val", tmp)
            with open(Path(tmp) / "val_tokens.bin", "rb") as f:
                data = f.read()
            # uint16 LE: 3 items * 256 max_seq_len * 2 bytes
            self.assertEqual(len(data), 3 * 256 * 2)
            # First token should be CLS_ID=2
            first = struct.unpack("<H", data[:2])[0]
            self.assertEqual(first, CLS_ID)

    def test_len_binary_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_split(self.items, self.vocab, 256, "val", tmp)
            with open(Path(tmp) / "val_len.bin", "rb") as f:
                data = f.read()
            # int32 LE: 3 items * 4 bytes
            self.assertEqual(len(data), 3 * 4)
            lens = struct.unpack("<3i", data)
            for length in lens:
                self.assertGreater(length, 0)
                self.assertLessEqual(length, 256)

    def test_k_binary_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_split(self.items, self.vocab, 256, "val", tmp)
            with open(Path(tmp) / "val_k.bin", "rb") as f:
                data = f.read()
            ks = struct.unpack("<3i", data)
            # noul K=2, choice K=3, score K=4
            self.assertEqual(list(ks), [2, 3, 4])

    def test_decide_at_len_minus_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_split(self.items, self.vocab, 256, "val", tmp)
            with open(Path(tmp) / "val_tokens.bin", "rb") as f:
                tokens = struct.unpack(f"<{3*256}H", f.read())
            with open(Path(tmp) / "val_len.bin", "rb") as f:
                lens = struct.unpack("<3i", f.read())
            for i, length in enumerate(lens):
                offset = i * 256
                self.assertEqual(tokens[offset + length - 1], DECIDE_ID)


class TestBuildVocab(unittest.TestCase):
    def test_special_tokens_first(self):
        items = [make_synthetic_item("choice")]
        vocab = build_vocab(items)
        self.assertEqual(vocab["[PAD]"], 0)
        self.assertEqual(vocab["[UNK]"], 1)
        self.assertEqual(vocab["[CLS]"], 2)
        self.assertEqual(vocab["[SEP]"], 3)
        self.assertEqual(vocab["[DECIDE]"], 4)

    def test_content_tokens_after_specials(self):
        items = [make_synthetic_item("choice")]
        vocab = build_vocab(items)
        # All content tokens should have IDs >= 5
        for tok, idx in vocab.items():
            if tok not in ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"):
                self.assertGreaterEqual(idx, 5)

    def test_deterministic(self):
        items = [make_synthetic_item(t) for t in ("noul", "choice", "score")]
        v1 = build_vocab(items)
        v2 = build_vocab(items)
        self.assertEqual(v1, v2)


if __name__ == "__main__":
    unittest.main()
