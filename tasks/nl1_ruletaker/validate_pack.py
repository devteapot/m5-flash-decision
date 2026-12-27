#!/usr/bin/env python3
"""Full-pack validation: every item consumable by evals/od-adapter/format.py.

Checks per item: A1 text extraction, options() K, labels==option ids,
expected in labels, target one-hot, outcome consistency, rig-tokenizer A1
length within a bound. Emits AGGREGATE JSON only (no row text/IDs).

Usage: python3 validate_pack.py <pack_dir> [--max-tokens 1024]
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "evals" / "od-adapter"))
import format as fmt  # noqa: E402


def main() -> int:
    pack = Path(sys.argv[1])
    max_tokens = 1024
    if "--max-tokens" in sys.argv:
        max_tokens = int(sys.argv[sys.argv.index("--max-tokens") + 1])
    agg = collections.Counter()
    lens = []
    ks = collections.Counter()
    files = sorted(pack.glob("*.jsonl"))
    if not files:
        print("no jsonl files", file=sys.stderr)
        return 2
    for p in files:
        if p.name == "manifest.json":
            continue
        with open(p) as f:
            for line in f:
                it = json.loads(line)
                agg["rows"] += 1
                try:
                    texts = list(fmt._item_texts(it))
                    opts = fmt.options(it["question"])
                    k = len(opts)
                    ks[k] += 1
                    if it["labels"] != [o["id"] for o in opts]:
                        agg["err_labels"] += 1
                    if it["expected"] not in it["labels"]:
                        agg["err_expected"] += 1
                    if abs(sum(it["target"]) - 1.0) > 1e-9:
                        agg["err_target"] += 1
                    if it["outcome"] != it["labels"].index(it["expected"]):
                        agg["err_outcome"] += 1
                    if len(it["target"]) != k:
                        agg["err_target_len"] += 1
                    n = sum(len(fmt.tokenize(t)) for t in texts)
                    lens.append(n)
                    if n > max_tokens:
                        agg["over_max_tokens"] += 1
                    prov = it.get("provenance") or {}
                    agg[f"label_prov:{prov.get('label_provenance')}"] += 1
                except Exception:
                    agg["err_exception"] += 1
    lens.sort()
    out = {
        "pack_dir": str(pack),
        "files": [p.name for p in files if p.name != "manifest.json"],
        "aggregate": dict(agg),
        "k_dist": {str(k): v for k, v in sorted(ks.items())},
        "a1_tokens": {"min": lens[0], "median": lens[len(lens) // 2],
                      "max": lens[-1], "max_bound": max_tokens},
        "errors_total": sum(v for k, v in agg.items() if k.startswith("err")),
    }
    print(json.dumps(out, indent=1))
    return 0 if out["errors_total"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
