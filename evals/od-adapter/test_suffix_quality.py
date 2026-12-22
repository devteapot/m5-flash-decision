"""Synthetic P1 suffix-sensitivity fixture and aggregate mock-eval checks.

T512 is a unit fixture only. The mock scorer proves that the evaluation design
can detect a decisive dropped suffix; it is not a model or real-OD quality result.
"""

from __future__ import annotations

import json
import math
import unittest

from format import (
    DECIDE_ID,
    build_vocab,
    format_a1_tokens,
    format_a1_tokens_stats,
    validate_verbatim_option_lines,
)

UNIT_T = 512
STATE_TOKENS = 650


def make_item(name: str, state_tokens: list[str]) -> dict:
    return {
        "id": name,
        "state": " ".join(state_tokens),
        "question": {
            "type": "choice",
            "instructions": "choose",
            "criteria": {"a": "first", "b": "second"},
        },
        "labels": ["a", "b"],
        "expected": "a",
        "tier": "synthetic",
    }


def build_fixture():
    base_tokens = [f"w{index}" for index in range(STATE_TOKENS)]
    initial = make_item("synthetic-cutoff", base_tokens)
    initial_vocab = build_vocab([initial], include_option_roles=True)
    _, _, cutoff = format_a1_tokens_stats(
        initial, initial_vocab, UNIT_T, truncate_state=True)
    kept = cutoff["state_tokens_kept"]
    if not 0 < kept < STATE_TOKENS - 20:
        raise AssertionError("synthetic cutoff does not split the state suffix")
    if cutoff["original_len"] <= UNIT_T:
        raise AssertionError("synthetic fixture must exercise P1 at T512")

    retained_tokens = list(base_tokens)
    retained_tokens[kept // 2] = "zzdecisive"
    dropped_tokens = list(base_tokens)
    dropped_tokens[kept + 10] = "zzdecisive"
    neutral_tokens = list(base_tokens)
    neutral_tokens[kept + 10] = "zzneutral"
    items = {
        "retained": make_item("synthetic-retained", retained_tokens),
        "dropped": make_item("synthetic-dropped", dropped_tokens),
        "neutral": make_item("synthetic-neutral", neutral_tokens),
    }
    vocab = build_vocab(list(items.values()), include_option_roles=True)
    rows = {}
    for name, item in items.items():
        full_ids, full_len = format_a1_tokens(item, vocab, 1024)
        full_ids = full_ids[:full_len]
        p1_ids, p1_len, stats = format_a1_tokens_stats(
            item, vocab, UNIT_T, truncate_state=True)
        rows[name] = {
            "item": item,
            "full_ids": full_ids,
            "full_len": full_len,
            "p1_ids": p1_ids[:p1_len],
            "p1_len": p1_len,
            "stats": stats,
        }
    return items, vocab, kept, rows


def mock_probs(token_ids: list[int], vocab: dict) -> list[float]:
    """Deterministic synthetic scorer; decisive evidence maps to option zero."""
    if vocab["zzdecisive"] in token_ids:
        return [0.9, 0.1]
    return [0.2, 0.8]


def mock_metrics(token_ids: list[int], vocab: dict) -> dict:
    probs = mock_probs(token_ids, vocab)
    return {
        "accuracy": float(max(range(len(probs)), key=probs.__getitem__) == 0),
        "nll": -math.log(probs[0]),
        "probs": probs,
    }


class TestSuffixQualityFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items, cls.vocab, cls.kept, cls.rows = build_fixture()

    def test_t512_shape_and_verbatim_nonstate(self):
        for name, row in self.rows.items():
            with self.subTest(case=name):
                self.assertGreater(row["full_len"], UNIT_T)
                self.assertEqual(row["p1_len"], UNIT_T)
                self.assertEqual(row["stats"]["original_len"], row["full_len"])
                self.assertEqual(row["stats"]["state_tokens_kept"], self.kept)
                self.assertEqual(
                    row["stats"]["state_tokens_dropped"],
                    row["full_len"] - UNIT_T,
                )
                self.assertEqual(row["p1_ids"][-1], DECIDE_ID)
                self.assertTrue(validate_verbatim_option_lines(
                    row["item"], self.vocab, row["p1_ids"], row["p1_len"],
                    truncate_state=True,
                ))
                with self.assertRaises(ValueError):
                    format_a1_tokens(row["item"], self.vocab, UNIT_T)

    def test_retained_decisive_suffix_has_no_mock_quality_delta(self):
        row = self.rows["retained"]
        marker = self.vocab["zzdecisive"]
        self.assertIn(marker, row["full_ids"])
        self.assertIn(marker, row["p1_ids"])
        full = mock_metrics(row["full_ids"], self.vocab)
        p1 = mock_metrics(row["p1_ids"], self.vocab)
        self.assertEqual(full, p1)
        self.assertEqual(full["accuracy"], 1.0)

    def test_dropped_decisive_suffix_is_detected_by_mock_eval(self):
        row = self.rows["dropped"]
        marker = self.vocab["zzdecisive"]
        self.assertIn(marker, row["full_ids"])
        self.assertNotIn(marker, row["p1_ids"])
        full = mock_metrics(row["full_ids"], self.vocab)
        p1 = mock_metrics(row["p1_ids"], self.vocab)
        self.assertEqual(full["accuracy"], 1.0)
        self.assertEqual(p1["accuracy"], 0.0)
        self.assertGreater(p1["nll"] - full["nll"], 1.0)

    def test_neutral_suffix_has_no_mock_quality_delta(self):
        row = self.rows["neutral"]
        full = mock_metrics(row["full_ids"], self.vocab)
        p1 = mock_metrics(row["p1_ids"], self.vocab)
        self.assertEqual(full, p1)
        self.assertNotIn(self.vocab["zzdecisive"], row["full_ids"])
        self.assertNotIn(self.vocab["zzdecisive"], row["p1_ids"])

    def test_quality_report_is_aggregate_only(self):
        dropped = self.rows["dropped"]
        full = mock_metrics(dropped["full_ids"], self.vocab)
        p1 = mock_metrics(dropped["p1_ids"], self.vocab)
        report = {
            "schema": "synthetic-p1-suffix-quality-v1",
            "unit_T": UNIT_T,
            "cohort_rows": 1,
            "full_accuracy": full["accuracy"],
            "p1_accuracy": p1["accuracy"],
            "nll_delta": p1["nll"] - full["nll"],
            "model_quality_claim": False,
        }
        serialized = json.dumps(report, sort_keys=True)
        self.assertNotIn("zzdecisive", serialized)
        self.assertNotIn("zzneutral", serialized)
        for item in self.items.values():
            self.assertNotIn(item["id"], serialized)
            self.assertNotIn(item["state"], serialized)


if __name__ == "__main__":
    unittest.main()
