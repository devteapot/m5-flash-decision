#!/usr/bin/env python3
"""Smoke/aggregate runner for the independent prover over extracted meta files.

Emits AGGREGATE counts only (no row text, no IDs). Usage:
  python3 run_prover.py <variant> <split> [limit]
"""
from __future__ import annotations

import collections
import json
import sys
import time

from common import EXTRACTED, iter_jsonl
from prover import prove


def main() -> int:
    variant, split = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    path = EXTRACTED / "original" / variant / f"meta-{split}.jsonl"
    t0 = time.time()
    stats = collections.Counter()
    reasons = collections.Counter()
    match = mismatch = nq = 0
    agree = disagree = 0
    owa_dist = collections.Counter()
    n = 0
    for row in iter_jsonl(path):
        n += 1
        if limit and n > limit:
            break
        r = prove(row)
        stats[r.status] += 1
        if r.status != "ok":
            reasons[r.reason] += 1
        match += r.cwa_match
        mismatch += r.cwa_mismatch
        nq += r.n_questions
        agree += r.strategy_agree
        disagree += r.strategy_disagree
        for v in r.owa_labels.values():
            owa_dist[v] += 1
    out = {
        "file": str(path), "rulebases_scanned": n,
        "status": dict(stats), "reasons": dict(reasons),
        "questions": nq, "cwa_match": match, "cwa_mismatch": mismatch,
        "strategy_agree": agree, "strategy_disagree": disagree,
        "owa_label_dist": dict(owa_dist),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
