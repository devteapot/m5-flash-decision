#!/usr/bin/env python3
"""
evals/od-adapter/adapter.py — OpenDecisions eval adapter: model position probs → score.py format.

Converts the Jev-style model's readout head output (K_MAX position logits/probs over
option positions 0..K-1) into the predictions.jsonl format expected by the pinned
OpenDecisions score.py.

Mapping conventions (pre-registered in evals/od-measure/GATE-B-GAPS.md section 1,
reviewer-2 GO'd):

  choice:  position i ↔ labels[i] (criteria dict key order = labels order, measured
           586/586 noul + all choice rows: len(options()) == len(labels)).
  noul:    predict_letters.py options() emits [true (A), false (B)]; labels are
           ("no", "yes"). Mapping: P(label="yes") = P(position 0 = "true"),
           P(label="no") = P(position 1 = "false"). Both keys emitted explicitly
           (matches score.py normalized() which synthesizes omitted "no" as 1-P(yes)).
  score:   options are str(i) for i in range(len(criteria)); labels are the same
           stringified integers. Position i ↔ labels[i] = str(i).

Omitted target_probs keys (6 score rows, all calibration_gen family, disclosed in
results.json M8): the adapter follows the pinned score.py convention
target.get(label, 0.0) — an omitted label is 0.0 on the target side. Rows are NOT
repaired or rejected; predictions still cover every label.

Usage:
  python3 evals/od-adapter/adapter.py --items opendecisions.jsonl \
      --probs model_position_probs.jsonl --out predictions.jsonl

model_position_probs.jsonl: one line per item {"id": ..., "position_probs": [p0..p_{K-1}]}
(the model's softmax over valid K positions from the readout head).

Output: predictions.jsonl — one line per item {"id": ..., "probs": {label: prob}}
ready for `python score.py predictions.jsonl`.

Eval-only: OpenDecisions is eval-only (cc-by-sa-4.0). This adapter performs
inference + aggregate scoring only; no training, no converted-dataset publication.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

K_MAX = 8  # model readout head width (src/model.h: k_max = 8)


def load_items(path: str | Path) -> list[dict]:
    """Load OpenDecisions items from JSONL."""
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_position_probs(path: str | Path) -> dict[str, list[float]]:
    """Load model position probs: {item_id: [p0, p1, ..., p_{K-1}]}."""
    probs = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                probs[d["id"]] = d["position_probs"]
    return probs


def position_probs_to_label_probs(item: dict, position_probs: list[float]) -> dict[str, float]:
    """Convert model position probs to score.py label probs for one item.

    Args:
        item: OpenDecisions item dict (has "question", "labels").
        position_probs: model softmax over valid K option positions [p0..p_{K-1}].

    Returns:
        dict mapping label -> probability, ready for score.py.
    """
    qtype = item["question"]["type"]
    labels = item["labels"]
    k = len(labels)

    if len(position_probs) < k:
        raise ValueError(
            f"item {item['id']}: need >= {k} position probs, got {len(position_probs)}"
        )

    # Normalize over valid K positions (model may emit K_MAX=8; only first K valid)
    valid = position_probs[:k]
    total = sum(valid)
    if total <= 0:
        raise ValueError(f"item {item['id']}: position probs sum to {total}")
    valid = [p / total for p in valid]

    if qtype == "noul":
        # labels are ("no", "yes"); positions are [true(A), false(B)].
        # P(yes) = P(position 0 = "true"); P(no) = P(position 1 = "false").
        # Measured 586/586: labels ("no","yes"), criteria keys ("false","true"),
        # options() emits [true, false].
        if labels != ["no", "yes"]:
            raise ValueError(f"item {item['id']}: noul labels {labels} != ['no','yes']")
        if k != 2:
            raise ValueError(f"item {item['id']}: noul K={k} != 2")
        return {"no": valid[1], "yes": valid[0]}

    # choice and score: position i ↔ labels[i] (measured: len(options()) == len(labels))
    return {label: valid[i] for i, label in enumerate(labels)}


def build_predictions(items: list[dict], position_probs: dict[str, list[float]]) -> list[dict]:
    """Build score.py-ready predictions for all items."""
    predictions = []
    seen = set()
    for item in items:
        item_id = item["id"]
        if item_id in seen:
            raise ValueError(f"duplicate item id: {item_id}")
        seen.add(item_id)
        if item_id not in position_probs:
            raise ValueError(f"missing position probs for item {item_id}")
        label_probs = position_probs_to_label_probs(item, position_probs[item_id])
        predictions.append({"id": item_id, "probs": label_probs})
    return predictions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, help="opendecisions.jsonl path")
    parser.add_argument("--probs", required=True, help="model position probs JSONL")
    parser.add_argument("--out", required=True, help="output predictions.jsonl")
    args = parser.parse_args()

    items = load_items(args.items)
    probs = load_position_probs(args.probs)
    predictions = build_predictions(items, probs)

    with open(args.out, "w") as f:
        for pred in predictions:
            f.write(json.dumps(pred) + "\n")

    print(f"wrote {len(predictions)} predictions to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
