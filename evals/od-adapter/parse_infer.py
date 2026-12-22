#!/usr/bin/env python3
"""
evals/od-adapter/parse_infer.py — parse infer.cpp stdout into position probs JSONL.

infer.cpp output formats (src/infer.cpp):
  example <idx>: K=<k> len=<len> pred=<p> target=<t> outcome=<o> probs= <pos>:<prob> ...
  example <idx>: K=<k> len=<len> pred=<p> probs= <pos>:<prob> ...  (--eval-only)

The probs are printed sorted by probability (descending), with position indices.
Example: "probs= 2:0.4500 0:0.3000 1:0.2500" means position 2 has prob 0.45,
position 0 has 0.30, position 1 has 0.25.

This parser extracts {example_idx: [p0, p1, ..., p_{K-1}]} and writes JSONL:
  {"id": "<item_id>", "position_probs": [p0, p1, ...]}

Item IDs are mapped from example index via the items JSONL (same order as the
binary data, which format.py writes in item order).

Usage:
  python3 evals/od-adapter/parse_infer.py --infer-output infer.log \
      --items items.jsonl --out position_probs.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Labeled and predictions-only forms; target/outcome are optional as a pair.
EXAMPLE_RE = re.compile(
    r"example (\d+): K=(\d+) len=(\d+) pred=(\d+)"
    r"(?: target=(\d+) outcome=(\d+))? probs=(?P<probs>.*)"
)
# Matches individual "pos:prob" pairs
PROB_RE = re.compile(r"(\d+):([0-9.]+)")


def parse_infer_output(log_text: str) -> dict[int, list[float]]:
    """Parse infer.cpp stdout into {example_idx: [p0, p1, ..., p_{K-1}]}."""
    result = {}
    for line in log_text.splitlines():
        m = EXAMPLE_RE.match(line.strip())
        if not m:
            continue
        idx = int(m.group(1))
        k = int(m.group(2))
        probs_str = m.group("probs")

        # Parse "pos:prob" pairs
        pos_probs = {}
        for pm in PROB_RE.finditer(probs_str):
            pos = int(pm.group(1))
            prob = float(pm.group(2))
            pos_probs[pos] = prob

        # Reconstruct position-ordered array [p0, p1, ..., p_{K-1}]
        probs = [0.0] * k
        for pos, prob in pos_probs.items():
            if pos < k:
                probs[pos] = prob
        result[idx] = probs

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infer-output", required=True, help="infer.cpp stdout log")
    parser.add_argument("--items", required=True, help="items JSONL (for ID mapping)")
    parser.add_argument("--out", required=True, help="output position probs JSONL")
    args = parser.parse_args()

    with open(args.infer_output) as f:
        log_text = f.read()

    idx_probs = parse_infer_output(log_text)

    # Load item IDs (same order as binary data)
    item_ids = []
    with open(args.items) as f:
        for line in f:
            line = line.strip()
            if line:
                item_ids.append(json.loads(line)["id"])

    # Map example index -> item ID -> position probs
    with open(args.out, "w") as f:
        for idx, probs in sorted(idx_probs.items()):
            if idx < len(item_ids):
                item_id = item_ids[idx]
            else:
                item_id = f"unknown-{idx}"
            f.write(json.dumps({"id": item_id, "position_probs": probs}) + "\n")

    print(f"parsed {len(idx_probs)} examples -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
