#!/usr/bin/env python3
"""
evals/od-adapter/test_adapter.py — oracle tests for the OD eval adapter.

Verifies the position-probs → score.py label-probs conversion against the
pre-registered conventions (GATE-B-GAPS.md section 1, reviewer-2 GO'd):
  - noul: P(yes) = P(position 0), P(no) = P(position 1)
  - choice: position i ↔ labels[i]
  - score: position i ↔ str(i)
  - normalization over valid K positions
  - score.py accepts adapter output and computes metrics
  - 6-row omitted target_probs label '3' → target.get(label, 0.0) convention

Run: python3 -m unittest discover -s evals/od-adapter -p 'test_*.py' -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from adapter import (  # noqa: E402
    build_predictions,
    load_items,
    position_probs_to_label_probs,
)

CACHE = Path(__file__).parent.parent / "phase0" / ".cache" / "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe"
ITEMS_PATH = CACHE / "opendecisions.jsonl"
SCORE_PY = CACHE / "score.py"


def make_item(qtype: str, labels: list[str], item_id: str = "test-1") -> dict:
    """Construct a minimal OD item for testing."""
    if qtype == "noul":
        criteria = {"true": "Proposition holds.", "false": "Proposition does not hold."}
    elif qtype == "choice":
        criteria = {label: f"Description of {label}." for label in labels}
    else:  # score
        criteria = [f"Level {label} description." for label in labels]
    return {
        "id": item_id,
        "question": {"type": qtype, "criteria": criteria},
        "labels": labels,
        "state": "test state",
        "tier": "easy",
    }


class TestNoulMapping(unittest.TestCase):
    """noul: P(yes) = P(position 0 = true), P(no) = P(position 1 = false)."""

    def test_noul_basic(self):
        item = make_item("noul", ["no", "yes"])
        # Model says position 0 (true) = 0.7, position 1 (false) = 0.3
        result = position_probs_to_label_probs(item, [0.7, 0.3])
        self.assertAlmostEqual(result["yes"], 0.7)
        self.assertAlmostEqual(result["no"], 0.3)

    def test_noul_swapped(self):
        item = make_item("noul", ["no", "yes"])
        # Model says position 0 (true) = 0.2, position 1 (false) = 0.8
        result = position_probs_to_label_probs(item, [0.2, 0.8])
        self.assertAlmostEqual(result["yes"], 0.2)
        self.assertAlmostEqual(result["no"], 0.8)

    def test_noul_certainty(self):
        item = make_item("noul", ["no", "yes"])
        result = position_probs_to_label_probs(item, [1.0, 0.0])
        self.assertAlmostEqual(result["yes"], 1.0)
        self.assertAlmostEqual(result["no"], 0.0)

    def test_noul_wrong_labels_rejected(self):
        item = make_item("noul", ["yes", "no"])  # wrong order
        with self.assertRaises(ValueError):
            position_probs_to_label_probs(item, [0.5, 0.5])

    def test_noul_wrong_k_rejected(self):
        item = make_item("noul", ["no", "yes", "maybe"])  # K=3
        with self.assertRaises(ValueError):
            position_probs_to_label_probs(item, [0.3, 0.3, 0.4])


class TestChoiceMapping(unittest.TestCase):
    """choice: position i ↔ labels[i]."""

    def test_choice_basic(self):
        labels = ["a", "b", "c", "d"]
        item = make_item("choice", labels)
        result = position_probs_to_label_probs(item, [0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(result["a"], 0.1)
        self.assertAlmostEqual(result["b"], 0.2)
        self.assertAlmostEqual(result["c"], 0.3)
        self.assertAlmostEqual(result["d"], 0.4)

    def test_choice_two_options(self):
        labels = ["x", "y"]
        item = make_item("choice", labels)
        result = position_probs_to_label_probs(item, [0.6, 0.4])
        self.assertAlmostEqual(result["x"], 0.6)
        self.assertAlmostEqual(result["y"], 0.4)

    def test_choice_normalization(self):
        """Position probs not summing to 1 are normalized over valid K."""
        labels = ["a", "b", "c"]
        item = make_item("choice", labels)
        # Raw logits-like values (sum=6.0), should normalize to [1/6, 2/6, 3/6]
        result = position_probs_to_label_probs(item, [1.0, 2.0, 3.0])
        self.assertAlmostEqual(result["a"], 1.0 / 6.0)
        self.assertAlmostEqual(result["b"], 2.0 / 6.0)
        self.assertAlmostEqual(result["c"], 3.0 / 6.0)

    def test_choice_kmax_padding_ignored(self):
        """Positions beyond K (K_MAX padding) are ignored."""
        labels = ["a", "b"]
        item = make_item("choice", labels)
        # 8 positions (K_MAX), only first 2 valid
        result = position_probs_to_label_probs(item, [0.5, 0.5, 0, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(result["a"], 0.5)
        self.assertAlmostEqual(result["b"], 0.5)
        self.assertEqual(len(result), 2)


class TestScoreMapping(unittest.TestCase):
    """score: position i ↔ str(i)."""

    def test_score_basic(self):
        labels = ["0", "1", "2", "3"]
        item = make_item("score", labels)
        result = position_probs_to_label_probs(item, [0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(result["0"], 0.1)
        self.assertAlmostEqual(result["1"], 0.2)
        self.assertAlmostEqual(result["2"], 0.3)
        self.assertAlmostEqual(result["3"], 0.4)

    def test_score_five_levels(self):
        labels = ["0", "1", "2", "3", "4"]
        item = make_item("score", labels)
        result = position_probs_to_label_probs(item, [0.2, 0.2, 0.2, 0.2, 0.2])
        for label in labels:
            self.assertAlmostEqual(result[label], 0.2)


class TestErrorHandling(unittest.TestCase):
    def test_insufficient_positions(self):
        item = make_item("choice", ["a", "b", "c"])
        with self.assertRaises(ValueError):
            position_probs_to_label_probs(item, [0.5, 0.5])  # only 2 for K=3

    def test_zero_sum(self):
        item = make_item("choice", ["a", "b"])
        with self.assertRaises(ValueError):
            position_probs_to_label_probs(item, [0.0, 0.0])

    def test_missing_item_probs(self):
        items = [make_item("choice", ["a", "b"], item_id="x")]
        with self.assertRaises(ValueError):
            build_predictions(items, {})  # no probs for "x"

    def test_duplicate_ids(self):
        items = [
            make_item("choice", ["a", "b"], item_id="dup"),
            make_item("choice", ["a", "b"], item_id="dup"),
        ]
        probs = {"dup": [0.5, 0.5]}
        with self.assertRaises(ValueError):
            build_predictions(items, probs)


@unittest.skipUnless(ITEMS_PATH.exists(), "OD cache not available")
class TestRealData(unittest.TestCase):
    """Oracle tests against the real pinned OD cache."""

    @classmethod
    def setUpClass(cls):
        cls.items = load_items(ITEMS_PATH)

    def test_all_items_have_valid_types(self):
        valid = {"choice", "noul", "score"}
        for item in self.items:
            self.assertIn(item["question"]["type"], valid)

    def test_noul_labels_convention(self):
        """All noul items have labels ('no', 'yes') — measured 586/586."""
        noul_items = [i for i in self.items if i["question"]["type"] == "noul"]
        self.assertEqual(len(noul_items), 586)
        for item in noul_items:
            self.assertEqual(item["labels"], ["no", "yes"])

    def test_choice_labels_match_criteria_keys(self):
        """Choice items: labels == criteria dict keys (in order)."""
        choice_items = [i for i in self.items if i["question"]["type"] == "choice"]
        for item in choice_items:
            criteria = item["question"]["criteria"]
            if isinstance(criteria, dict):
                self.assertEqual(item["labels"], list(criteria.keys()))

    def test_score_labels_are_stringified_integers(self):
        """Score items: labels are stringified integers starting from '0'."""
        score_items = [i for i in self.items if i["question"]["type"] == "score"]
        for item in score_items:
            labels = item["labels"]
            for i, label in enumerate(labels):
                self.assertEqual(label, str(i))

    def test_uniform_position_probs_produce_valid_predictions(self):
        """Uniform position probs → valid score.py predictions for all items."""
        probs = {}
        for item in self.items:
            k = len(item["labels"])
            probs[item["id"]] = [1.0 / k] * k
        predictions = build_predictions(self.items, probs)
        self.assertEqual(len(predictions), len(self.items))
        for pred in predictions:
            total = sum(pred["probs"].values())
            self.assertAlmostEqual(total, 1.0, places=6)

    def test_score_py_accepts_adapter_output(self):
        """End-to-end: adapter output → score.py → metrics compute."""
        probs = {}
        for item in self.items:
            k = len(item["labels"])
            probs[item["id"]] = [1.0 / k] * k
        predictions = build_predictions(self.items, probs)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for pred in predictions:
                f.write(json.dumps(pred) + "\n")
            pred_path = f.name

        result = subprocess.run(
            [sys.executable, str(SCORE_PY), pred_path, "--data", str(ITEMS_PATH), "--json"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, f"score.py failed: {result.stderr}")
        metrics = json.loads(result.stdout)
        # Uniform predictions should produce finite metrics
        self.assertIn("capability", metrics)
        self.assertIsInstance(metrics["capability"], (int, float))

    def test_omitted_target_probs_label_convention(self):
        """6 score rows omit label '3' from target_probs; score.py uses target.get(label, 0.0).

        Verifies the adapter doesn't need special handling — score.py's own
        convention handles omitted keys. We confirm which rows have the omission.
        """
        omitted = []
        for item in self.items:
            tp = item.get("target_probs")
            if tp is None:
                continue
            labels = item["labels"]
            for label in labels:
                if label not in tp:
                    omitted.append((item["id"], label))
        # Measured: exactly 6 rows omit label '3' (all score type, calibration_gen)
        self.assertEqual(len(omitted), 6)
        for item_id, label in omitted:
            self.assertEqual(label, "3")


if __name__ == "__main__":
    unittest.main()
