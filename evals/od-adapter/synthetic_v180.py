#!/usr/bin/env python3
"""
evals/od-adapter/synthetic_v180.py — generate V=180-compatible synthetic OD-schema items.

Creates synthetic OpenDecisions-schema items whose text content uses ONLY tokens
from the phase-1 V=180 vocab (frozen panel vocab, built repo-locally from
tasks/phase1/gen.py — byte-identical to the historical m5-p1-ref/data/vocab.json).
This enables real-model inference without OD data (zero license exposure).

V=180 vocab coverage:
  - Numbers: 0-99 (single + double digit tokens)
  - Attribute names: quality, cost, safety, speed, size, power, reliability, etc.
  - Function words: the, with, is, has, not, one, which, per, best, highest
  - Domain terms: option, options, choice, choose, select, decision, task
  - Punctuation: + , - . : = ?

NOT in vocab (map to [UNK]): true, false, yes, no, and, a, an, to, of, for, in, on, at.
For noul items, the "true:"/"false:" option prefixes map to [UNK] — acceptable
for pipeline testing (the model sees [UNK] at those positions).

Role-complete compatibility: pre-SEP state prose says "choice N has ...", never
"option N ...". The word "option" followed by a number or colon pre-SEP is an
option-header candidate that format.py --emit-option-roles and the C++ span
validator (src/option_roles.h validate_sequence_spans) both reject fail-closed.
With "choice N" phrasing no header candidate exists, so every row keeps the
ordinary A1 [DECIDE] fallback readout — the same readout path the historical
real-model e2e benchmark (commit c92fc43) exercised.

Usage:
  python3 evals/od-adapter/synthetic_v180.py --out items.jsonl --num-per-type 10
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def _phase1_gen_module():
    """Load the repo-local phase-1 generator (source of the frozen V=180 vocab)."""
    path = Path(__file__).resolve().parents[2] / "tasks" / "phase1" / "gen.py"
    spec = importlib.util.spec_from_file_location("_synthetic_v180_phase1_gen", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load phase-1 generator from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def default_v180_vocab() -> dict[str, int]:
    """Frozen V=180 vocab from the repo-local phase-1 generator contract.

    Verified byte-identical to the historical m5-p1-ref/data/vocab.json; building
    it from tasks/phase1/gen.py removes the machine-local absolute-path dependency.
    """
    return _phase1_gen_module().build_vocab()

# Attribute names available in V=180 vocab
ATTRIBUTES = ["quality", "cost", "safety", "speed", "size", "power",
              "reliability", "durability", "efficiency", "capacity",
              "comfort", "stability", "precision", "warranty"]

# Value tokens available (0-99 as single/double digits, plus decimal parts)
# We use values like "0.8" which tokenize as ["0", ".", "8"] — all in vocab.


def _val(v: int) -> str:
    """Format an integer 0-99 as a decimal string (e.g., 80 -> '0.8')."""
    return f"0.{v}"


def make_choice_item(idx: int) -> dict:
    """Create a V=180-compatible choice item.

    State: 'choice 1 has quality 0.X cost 0.Y . choice 2 has quality 0.Z cost 0.W .'
    Instructions: 'which option is best'
    Criteria: {'1': 'quality 0.X cost 0.Y', '2': 'quality 0.Z cost 0.W'}
    """
    # Deterministic variation based on idx
    q1 = 50 + (idx * 7) % 50  # 50-99
    c1 = 10 + (idx * 3) % 40  # 10-49
    q2 = 50 + (idx * 11 + 5) % 50
    c2 = 10 + (idx * 13 + 7) % 40
    attr = ATTRIBUTES[idx % len(ATTRIBUTES)]
    attr2 = ATTRIBUTES[(idx + 3) % len(ATTRIBUTES)]

    state = (f"choice 1 has {attr} {_val(q1)} {attr2} {_val(c1)} . "
             f"choice 2 has {attr} {_val(q2)} {attr2} {_val(c2)} .")
    crit1 = f"{attr} {_val(q1)} {attr2} {_val(c1)}"
    crit2 = f"{attr} {_val(q2)} {attr2} {_val(c2)}"

    # Expected: option with higher primary attribute value
    expected = "1" if q1 >= q2 else "2"

    return {
        "id": f"v180-choice-{idx}",
        "state": state,
        "question": {
            "type": "choice",
            "instructions": "which option is best",
            "criteria": {"1": crit1, "2": crit2},
        },
        "labels": ["1", "2"],
        "expected": expected,
        "tier": "easy" if idx % 2 == 0 else "standard",
    }


def make_score_item(idx: int) -> dict:
    """Create a V=180-compatible score item.

    State: 'choice 1 has quality 0.X'
    Instructions: 'select the quality standard'
    Criteria: ['quality 0.A', 'quality 0.B', 'quality 0.C'] (3 levels)
    """
    q = 10 + (idx * 7) % 90  # 10-99
    attr = ATTRIBUTES[idx % len(ATTRIBUTES)]
    # Three levels: low, mid, high
    low = max(1, q - 30)
    mid = q
    high = min(99, q + 30)

    state = f"choice 1 has {attr} {_val(q)} ."
    criteria = [
        f"{attr} {_val(low)}",
        f"{attr} {_val(mid)}",
        f"{attr} {_val(high)}",
    ]
    # Expected: closest level to the observed value
    expected = "1"  # mid is always the observed value

    return {
        "id": f"v180-score-{idx}",
        "state": state,
        "question": {
            "type": "score",
            "instructions": f"select the {attr} standard",
            "criteria": criteria,
        },
        "labels": ["0", "1", "2"],
        "expected": expected,
        "tier": "standard" if idx % 2 == 0 else "judge",
    }


def make_noul_item(idx: int) -> dict:
    """Create a V=180-compatible noul item.

    Note: 'true'/'false' prefix tokens map to [UNK] (not in V=180 vocab).
    The rest of the text uses only V=180 tokens.

    State: 'choice 1 has safety 0.X'
    Instructions: 'is option 1 the best'
    Criteria: {'true': 'option 1 is best', 'false': 'option 1 is not best'}

    The instructions/criteria prose sits after the first SEP in the A1 layout,
    where neither the format.py opt-in guard nor the C++ span validator scans
    (both stop at the first SEP), so it cannot activate option-header roles.
    """
    q = 50 + (idx * 7) % 50
    attr = ATTRIBUTES[idx % len(ATTRIBUTES)]

    state = f"choice 1 has {attr} {_val(q)} ."
    # The criteria descriptions use only V=180 tokens.
    # The 'true:'/'false:' prefixes (added by options()) map to [UNK].
    crit_true = f"option 1 is best"
    crit_false = f"option 1 is not best"

    # Expected: 'yes' if quality is high (>= 0.7), else 'no'
    expected = "yes" if q >= 70 else "no"

    return {
        "id": f"v180-noul-{idx}",
        "state": state,
        "question": {
            "type": "noul",
            "instructions": "is option 1 the best",
            "criteria": {"true": crit_true, "false": crit_false},
        },
        "labels": ["no", "yes"],
        "expected": expected,
        "tier": "standard",
    }


def generate_items(num_per_type: int = 10) -> list[dict]:
    """Generate synthetic V=180-compatible OD-schema items."""
    items = []
    for i in range(num_per_type):
        items.append(make_choice_item(i))
        items.append(make_score_item(i))
        items.append(make_noul_item(i))
    return items


def verify_v180_compatible(items: list[dict], vocab: dict[str, int] | None = None) -> dict:
    """Verify all item text tokens are in the V=180 vocab. Returns coverage stats.

    Defaults to the repo-local phase-1 generator vocab (see default_v180_vocab).
    """
    if vocab is None:
        vocab = default_v180_vocab()
    vocab_tokens = set(vocab.keys())

    import re
    TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")

    total_tokens = 0
    oov_tokens = set()
    oov_counts = {}

    def check_text(text: str, context: str):
        nonlocal total_tokens
        for tok in TOKEN_RE.findall(text.lower()):
            total_tokens += 1
            if tok not in vocab_tokens:
                oov_tokens.add(tok)
                oov_counts[tok] = oov_counts.get(tok, 0) + 1

    from format import options, state_text
    for item in items:
        check_text(state_text(item["state"]), "state")
        check_text(str(item["question"]["instructions"]), "instructions")
        for opt in options(item["question"]):
            check_text(opt["description"], "option")

    return {
        "total_tokens": total_tokens,
        "oov_unique": len(oov_tokens),
        "oov_tokens": sorted(oov_tokens),
        "oov_counts": oov_counts,
        "coverage": 1.0 - (sum(oov_counts.values()) / total_tokens if total_tokens else 0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output JSONL path")
    parser.add_argument("--num-per-type", type=int, default=10)
    parser.add_argument("--verify", action="store_true", help="verify V=180 compatibility")
    parser.add_argument("--vocab", help="optional vocab.json override for --verify "
                                        "(default: repo-local phase-1 generator vocab)")
    args = parser.parse_args()

    items = generate_items(args.num_per_type)

    with open(args.out, "w") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")

    print(f"wrote {len(items)} items to {args.out}", file=sys.stderr)

    if args.verify:
        vocab = None
        if args.vocab:
            with open(args.vocab) as f:
                vocab = json.load(f)
        stats = verify_v180_compatible(items, vocab)
        print(f"V=180 coverage: {stats['coverage']:.4f} "
              f"({stats['total_tokens']} tokens, {stats['oov_unique']} unique OOV)",
              file=sys.stderr)
        if stats["oov_tokens"]:
            print(f"OOV tokens: {stats['oov_tokens']}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
