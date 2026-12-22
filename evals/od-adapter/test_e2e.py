#!/usr/bin/env python3
"""
evals/od-adapter/test_e2e.py — end-to-end integration test (synthetic data only).

Verifies the full pipeline works end-to-end:
  synthetic OD-schema items
    → format.py (A1 layout → binary tokens)
    → mock model (deterministic position probs from binary data)
    → adapter.py (position probs → score.py label probs)
    → score.py (official scorer → metrics)

The mock model is a deterministic Python function that reads the binary format
and produces position probs. It simulates what the CUDA model's readout head
does (softmax over K_MAX logits at the [DECIDE] position), enabling end-to-end
testing without GPU or a trained checkpoint.

Lead directive (01:30Z + 01:37Z): code + synthetic tests only; actual OD
dataset use and vocab expansion stay license-gated.

Run: python3 -m unittest discover -s evals/od-adapter -p 'test_*.py' -v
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
from adapter import build_predictions, load_items  # noqa: E402
from format import (  # noqa: E402
    DECIDE_ID, build_split, build_vocab, format_a1_tokens, options,
)
from test_format import make_synthetic_item  # noqa: E402

# Pinned score.py for end-to-end scoring
CACHE = Path(__file__).parent.parent / "phase0" / ".cache" / "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe"
SCORE_PY = CACHE / "score.py"
ITEMS_PATH = CACHE / "opendecisions.jsonl"


def mock_model_position_probs(tokens: list[int], valid_len: int, k: int,
                              item_id: str = "") -> list[float]:
    """Deterministic mock model: produces position probs from binary token data.

    Simulates the CUDA model's readout head: K_MAX logits at [DECIDE], softmax
    over valid K positions. Uses a simple hash-based deterministic function of
    the token sequence + item_id so different items get different (but
    reproducible) probs.

    This is NOT a trained model — it's a deterministic test fixture that
    exercises the binary format → position probs → adapter → score.py pipeline.
    """
    # Hash the valid token sequence + item_id to get deterministic "logits"
    import hashlib
    payload = struct.pack(f"<{valid_len}H", *tokens[:valid_len]) + item_id.encode()
    h = hashlib.sha256(payload).digest()
    logits = []
    for i in range(k):
        # Use 4 bytes of hash per logit, scaled to [-5, 5]
        offset = i * 4
        val = int.from_bytes(h[offset:offset + 4], "big") / 0xFFFFFFFF
        logits.append((val - 0.5) * 10.0)  # scale to [-5, 5]

    # Softmax over valid K positions
    import math
    max_logit = max(logits)
    exps = [math.exp(x - max_logit) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def run_mock_inference(items: list[dict], vocab: dict[str, int],
                       max_seq_len: int) -> dict[str, list[float]]:
    """Run mock model over all items, returning {item_id: position_probs}."""
    result = {}
    for item in items:
        ids, valid_len = format_a1_tokens(item, vocab, max_seq_len)
        k = len(options(item["question"]))
        result[item["id"]] = mock_model_position_probs(ids, valid_len, k, item["id"])
    return result


class TestEndToEnd(unittest.TestCase):
    """Full pipeline: format → mock model → adapter → score.py."""

    @classmethod
    def setUpClass(cls):
        # Create a diverse synthetic dataset (varied IDs → varied content)
        cls.items = []
        for i in range(20):
            for qtype in ("noul", "choice", "score"):
                item = make_synthetic_item(qtype, f"e2e-{qtype}-{i}-variant-{i * 7 + 3}")
                cls.items.append(item)
        cls.vocab = build_vocab(cls.items)
        cls.max_seq_len = 512

    def test_format_produces_valid_binary(self):
        """format.py produces valid binary files for all synthetic items."""
        with tempfile.TemporaryDirectory() as tmp:
            meta = build_split(self.items, self.vocab, self.max_seq_len, "val", tmp)
            self.assertEqual(meta["num_examples"], len(self.items))
            self.assertGreater(meta["max_observed_len"], 0)
            self.assertLessEqual(meta["max_observed_len"], self.max_seq_len)

            # Verify binary files are readable
            with open(Path(tmp) / "val_tokens.bin", "rb") as f:
                data = f.read()
            expected_bytes = len(self.items) * self.max_seq_len * 2
            self.assertEqual(len(data), expected_bytes)

    def test_mock_model_produces_valid_probs(self):
        """Mock model produces valid probability distributions."""
        probs = run_mock_inference(self.items, self.vocab, self.max_seq_len)
        self.assertEqual(len(probs), len(self.items))
        for item in self.items:
            p = probs[item["id"]]
            k = len(options(item["question"]))
            self.assertEqual(len(p), k)
            self.assertAlmostEqual(sum(p), 1.0, places=6)
            for prob in p:
                self.assertGreaterEqual(prob, 0.0)
                self.assertLessEqual(prob, 1.0)

    def test_mock_model_deterministic(self):
        """Same input → same output (determinism check)."""
        p1 = run_mock_inference(self.items, self.vocab, self.max_seq_len)
        p2 = run_mock_inference(self.items, self.vocab, self.max_seq_len)
        self.assertEqual(p1, p2)

    def test_adapter_converts_mock_output(self):
        """adapter.py correctly converts mock model output to score.py format."""
        probs = run_mock_inference(self.items, self.vocab, self.max_seq_len)
        predictions = build_predictions(self.items, probs)
        self.assertEqual(len(predictions), len(self.items))
        for pred in predictions:
            total = sum(pred["probs"].values())
            self.assertAlmostEqual(total, 1.0, places=6)
            # All labels present
            item = next(i for i in self.items if i["id"] == pred["id"])
            self.assertEqual(set(pred["probs"].keys()), set(item["labels"]))

    @unittest.skipUnless(SCORE_PY.exists(), "score.py not available")
    def test_full_pipeline_with_score_py(self):
        """Full pipeline: format → mock model → adapter → score.py → metrics."""
        probs = run_mock_inference(self.items, self.vocab, self.max_seq_len)
        predictions = build_predictions(self.items, probs)

        # Write items to a temporary JSONL (synthetic, not real OD data)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for item in self.items:
                f.write(json.dumps(item) + "\n")
            items_path = f.name

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            for pred in predictions:
                f.write(json.dumps(pred) + "\n")
            pred_path = f.name

        result = subprocess.run(
            [sys.executable, str(SCORE_PY), pred_path, "--data", items_path, "--json"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, f"score.py failed: {result.stderr}")
        metrics = json.loads(result.stdout)
        self.assertIn("capability", metrics)
        self.assertIsInstance(metrics["capability"], (int, float))
        # Capability should be finite and in a reasonable range
        self.assertGreaterEqual(metrics["capability"], -100)
        self.assertLessEqual(metrics["capability"], 100)

    def test_binary_roundtrip(self):
        """Binary format → read back → same tokens (roundtrip integrity)."""
        item = self.items[0]
        ids, valid_len = format_a1_tokens(item, self.vocab, self.max_seq_len)

        with tempfile.TemporaryDirectory() as tmp:
            build_split([item], self.vocab, self.max_seq_len, "val", tmp)
            with open(Path(tmp) / "val_tokens.bin", "rb") as f:
                data = f.read()
            recovered = list(struct.unpack(f"<{self.max_seq_len}H", data))
            self.assertEqual(recovered, ids)

            with open(Path(tmp) / "val_len.bin", "rb") as f:
                recovered_len = struct.unpack("<i", f.read())[0]
            self.assertEqual(recovered_len, valid_len)

    def test_different_items_different_probs(self):
        """Different items should produce different mock model outputs."""
        probs = run_mock_inference(self.items, self.vocab, self.max_seq_len)
        # Collect all prob vectors
        vectors = [tuple(probs[item["id"]]) for item in self.items]
        unique = set(vectors)
        # With 60 items and hash-based logits, we expect many unique vectors
        self.assertGreater(len(unique), len(vectors) // 2)

    def test_noul_mapping_end_to_end(self):
        """Verify noul items get correct yes/no label probs through the pipeline."""
        noul_items = [i for i in self.items if i["question"]["type"] == "noul"]
        probs = run_mock_inference(noul_items, self.vocab, self.max_seq_len)
        predictions = build_predictions(noul_items, probs)

        for pred in predictions:
            self.assertIn("yes", pred["probs"])
            self.assertIn("no", pred["probs"])
            self.assertAlmostEqual(
                pred["probs"]["yes"] + pred["probs"]["no"], 1.0, places=6
            )


if __name__ == "__main__":
    unittest.main()
