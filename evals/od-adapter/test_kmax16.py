#!/usr/bin/env python3
"""
evals/od-adapter/test_kmax16.py — k_max16 readout-head format contract tests.

Pod-arch arm B (k_max16 readout head to unlock K>8 rows). SYNTHETIC items
only; no OD rows, IDs, or text. Verifies the default-preserving k_max
parameterization of format.py:
  - default k_max=8 is byte-identical to explicit k_max=8 (legacy preserved)
  - k_max=16 packs build: meta k_max=16, target row width 16, K=16 accepted
  - fail-closed: K=17 rows rejected at k_max=16; k_max outside [1,16] rejected
    (model cap src/model.h kOptionPoolMaxK=16, src/model.cu init guard)
  - vocab contract: role tokens "1".."16" required/appended at k_max=16;
    build_option_roles(vocab, 16) fails closed when "16" is missing
  - CLI --k-max 16 end-to-end on a synthetic items file

Run: python3 evals/od-adapter/test_kmax16.py
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from format import (  # noqa: E402
    K_MAX, K_MAX_MODEL_CAP, _checked_k_max, build_metadata, build_option_roles,
    build_split, build_vocab, complete_option_roles_vocab, option_number_tokens,
    option_role_tokens, options,
)

FORMAT_PY = Path(__file__).with_name("format.py")


def make_score_item(n_options: int, item_id: str = "syn-k16") -> dict:
    """Synthetic score-type item with n_options levels (NOT real OD data)."""
    criteria = [f"level {i}: synthetic criterion text {i}" for i in range(n_options)]
    return {
        "id": item_id,
        "state": f"Synthetic state prose for {item_id}; no option headers here.",
        "question": {
            "type": "score",
            "instructions": "Rate the synthetic task difficulty.",
            "criteria": criteria,
        },
        "labels": [str(i) for i in range(n_options)],
        "expected": "0",
        "tier": "standard",
    }


def vocab_with_numbers(upto: int) -> dict[str, int]:
    """Minimal valid OD vocab: specials 0-4 + content tokens + '1'..str(upto)."""
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[DECIDE]": 4}
    next_id = 5
    for tok in ("Synthetic", "state", "prose", "for", "no", "option", "headers",
                "here", "Rate", "the", "task", "difficulty", "level", ":",
                "criterion", "text", "syn-k16", ".", ";"):
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1
    for i in range(16):
        tok = str(i)
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1
    for k in range(1, upto + 1):
        tok = str(k)
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1
    # contiguous ids required by _validate_od_vocab
    assert sorted(vocab.values()) == list(range(len(vocab)))
    return vocab


class CheckedKMaxTest(unittest.TestCase):
    def test_cap_matches_model_header(self):
        # src/model.h: inline constexpr int kOptionPoolMaxK = 16;
        self.assertEqual(K_MAX_MODEL_CAP, 16)
        self.assertEqual(K_MAX, 8)

    def test_accepts_1_through_16(self):
        for k in (1, 8, 9, 16):
            self.assertEqual(_checked_k_max(k), k)

    def test_rejects_out_of_range_and_non_int(self):
        for bad in (0, -1, 17, 100, True, False, 8.0, "16", None):
            with self.assertRaises(ValueError):
                _checked_k_max(bad)

    def test_option_number_tokens_scale(self):
        self.assertEqual(option_number_tokens(8), frozenset(str(k) for k in range(1, 9)))
        self.assertEqual(option_number_tokens(16), frozenset(str(k) for k in range(1, 17)))
        self.assertIn("16", option_role_tokens(16))
        self.assertNotIn("16", option_role_tokens(8))
        with self.assertRaises(ValueError):
            option_role_tokens(17)


class VocabContractTest(unittest.TestCase):
    def test_build_vocab_default8_vs_16(self):
        items = [make_score_item(4)]
        v8 = build_vocab(items, include_option_roles=True)          # default k_max=8
        v8_explicit = build_vocab(items, include_option_roles=True, k_max=8)
        self.assertEqual(v8, v8_explicit)                            # legacy identical
        self.assertNotIn("16", v8)
        v16 = build_vocab(items, include_option_roles=True, k_max=16)
        for k in range(1, 17):
            self.assertIn(str(k), v16)
        # existing ids unchanged; only appends
        for tok, vid in v8.items():
            self.assertEqual(v16[tok], vid)

    def test_complete_option_roles_vocab_appends_9_to_16(self):
        base = vocab_with_numbers(8)
        self.assertNotIn("16", base)
        completed = complete_option_roles_vocab(base, 16)
        for k in range(9, 17):
            self.assertIn(str(k), completed)
        for tok, vid in base.items():
            self.assertEqual(completed[tok], vid)
        # default remains 8-wide
        completed8 = complete_option_roles_vocab(base)
        self.assertNotIn("16", completed8)

    def test_build_option_roles_fail_closed_on_missing_16(self):
        vocab = vocab_with_numbers(8)  # has '1'..'15' but not '16'
        # format.py wraps the generator's RuntimeError in ValueError (fail-closed)
        with self.assertRaises(ValueError):
            build_option_roles(vocab, 16)
        roles = build_option_roles(vocab)  # default 8 still works
        self.assertEqual(roles["option_number_ids"].get("8") is not None, True)
        full = vocab_with_numbers(16)
        roles16 = build_option_roles(full, 16)
        self.assertIn("16", roles16["option_number_ids"])
        self.assertEqual(roles16["option_number_values"][str(roles16["option_number_ids"]["16"])], 16)


class BuildSplitKMaxTest(unittest.TestCase):
    def _build(self, items, vocab, k_max=None, validate_k_bounds=True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        kwargs = dict(validate_k_bounds=validate_k_bounds)
        if k_max is not None:
            kwargs["k_max"] = k_max
        meta = build_split(items, vocab, 1024, "val", tmp.name, **kwargs)
        return meta, Path(tmp.name)

    def test_default8_byte_identical_to_explicit8(self):
        items = [make_score_item(4, "syn-a"), make_score_item(3, "syn-b")]
        vocab = vocab_with_numbers(8)
        meta_d, out_d = self._build(items, vocab, k_max=None)
        meta_e, out_e = self._build(items, vocab, k_max=8)
        for name in ("val_tokens.bin", "val_len.bin", "val_k.bin",
                     "val_target.bin", "val_outcome.bin"):
            self.assertEqual((out_d / name).read_bytes(), (out_e / name).read_bytes(),
                             f"{name} differs between default and explicit k_max=8")
        self.assertEqual(meta_d["k_max"] if "k_max" in meta_d else 8, 8)

    def test_kmax16_accepts_k16_row_width_16(self):
        items = [make_score_item(16)]
        vocab = vocab_with_numbers(16)
        meta, out = self._build(items, vocab, k_max=16)
        self.assertEqual(len(options(items[0]["question"])), 16)
        # target bin: 1 row x 16 float32
        target_bytes = (out / "val_target.bin").read_bytes()
        self.assertEqual(len(target_bytes), 16 * 4)
        vals = struct.unpack("<16f", target_bytes)
        self.assertAlmostEqual(sum(vals), 1.0, places=5)
        self.assertAlmostEqual(vals[0], 1.0 / 16, places=5)
        # k bin records K=16
        k_bytes = (out / "val_k.bin").read_bytes()
        self.assertEqual(struct.unpack("<i", k_bytes)[0], 16)

    def test_kmax16_rejects_k17_row(self):
        items = [make_score_item(17)]
        vocab = vocab_with_numbers(16)
        with self.assertRaises(ValueError):
            self._build(items, vocab, k_max=16)

    def test_kmax17_rejected_fail_closed(self):
        items = [make_score_item(4)]
        vocab = vocab_with_numbers(16)
        with self.assertRaises(ValueError):
            self._build(items, vocab, k_max=17)

    def test_default8_still_rejects_k9_row(self):
        # legacy behavior preserved: K>8 rows rejected at default width
        items = [make_score_item(9)]
        vocab = vocab_with_numbers(16)
        with self.assertRaises(ValueError):
            self._build(items, vocab, k_max=None)

    def test_metadata_kmax16_roundtrip(self):
        items = [make_score_item(16)]
        vocab = vocab_with_numbers(16)
        meta, _ = self._build(items, vocab, k_max=16)
        roles = build_option_roles(vocab, 16)
        full = build_metadata(meta, vocab, k_max=16, roles=roles)
        self.assertEqual(full["k_max"], 16)
        self.assertIn("16", full["option_roles"]["option_number_ids"])
        with self.assertRaises(ValueError):
            build_metadata(meta, vocab, k_max=17, roles=roles)


class CliKMaxTest(unittest.TestCase):
    def test_cli_kmax16_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            items_path = td / "items.jsonl"
            with open(items_path, "w") as f:
                f.write(json.dumps(make_score_item(16)) + "\n")
            out = td / "out"
            proc = subprocess.run(
                [sys.executable, str(FORMAT_PY), "--items", str(items_path),
                 "--out", str(out), "--split", "val", "--k-max", "16",
                 "--emit-option-roles"],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            meta = json.loads((out / "meta.json").read_text())
            self.assertEqual(meta["k_max"], 16)
            self.assertIn("16", meta["option_roles"]["option_number_ids"])
            target_bytes = (out / "val_target.bin").read_bytes()
            self.assertEqual(len(target_bytes), 16 * 4)

    def test_cli_kmax17_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            items_path = td / "items.jsonl"
            with open(items_path, "w") as f:
                f.write(json.dumps(make_score_item(4)) + "\n")
            proc = subprocess.run(
                [sys.executable, str(FORMAT_PY), "--items", str(items_path),
                 "--out", str(td / "out"), "--split", "val", "--k-max", "17"],
                capture_output=True, text=True, timeout=120)
            self.assertNotEqual(proc.returncode, 0)

    def test_cli_default_kmax8_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            items_path = td / "items.jsonl"
            with open(items_path, "w") as f:
                f.write(json.dumps(make_score_item(4)) + "\n")
            out = td / "out"
            out.mkdir()  # legacy CLI writes vocab.json before build_split creates out
            proc = subprocess.run(
                [sys.executable, str(FORMAT_PY), "--items", str(items_path),
                 "--out", str(out), "--split", "val"],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            meta = json.loads((out / "meta.json").read_text())
            self.assertEqual(meta["k_max"], 8)
            # target row width = k_max (8), zero-padded beyond K=4
            self.assertEqual(len((out / "val_target.bin").read_bytes()), 8 * 4)


if __name__ == "__main__":
    unittest.main()
