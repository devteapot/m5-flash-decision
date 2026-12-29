#!/usr/bin/env python3
"""line3_synth_emission_over_pack.py — write a deterministic SYNTHETIC
M5LPEMIT1 emission over an existing pack (pod-eval-line3; CPU-only; labeled
lp_provenance=synthetic — can never satisfy canonical evidence).

Used for the real-pack aggregation SCALE proof: the exact censused T=1752
pack (2,311 canonical rows) through the exact aggregator with a synthetic
emission standing in for the CUDA runner. NOT scored with score.py; NOT an
eval result; NO submit/GPU/Modal authority.

Usage:
  python3 tools/line3_synth_emission_over_pack.py --pack DIR --items ITEMS.jsonl \
      --out EMISSION.bin [--seed S] [--gold-bonus F] [--real-arm]
--real-arm: load the pinned Line-3 arm vocab/tokenizer (pins verified);
otherwise --vocab/--tokenizer must be supplied (synthetic fixtures).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C
import line3_synthetic_fixture as F


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--gold-bonus", type=float, default=0.0)
    ap.add_argument("--real-arm", action="store_true")
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--tokenizer", default=None)
    args = ap.parse_args(argv)

    fmt, fnl, adapter_mod, _ = C.load_formatter(WORKTREE, verify_pins=args.real_arm)
    if args.real_arm:
        C.require_sha(C.LINE3_ARM_DIR / "vocab.json", C.LINE3_VOCAB_SHA256, "vocab")
        C.require_sha(C.LINE3_TOKENIZER_PATH, C.LINE3_TOKENIZER_SHA256, "tokenizer")
        vocab_path = C.LINE3_ARM_DIR / "vocab.json"
        tok_path = C.LINE3_TOKENIZER_PATH
    else:
        if not (args.vocab and args.tokenizer):
            raise C.Line3EvalError("synthetic mode requires --vocab/--tokenizer")
        vocab_path = Path(args.vocab)
        tok_path = Path(args.tokenizer)
    vocab = fmt.load_vocab_json(vocab_path)
    roles = fmt.build_option_roles(vocab, fmt.K_MAX)
    tok = fnl.load_tokenizer_module(tok_path, vocab)
    items = C.load_jsonl(Path(args.items))
    info = F.write_synthetic_emission(
        Path(args.pack), items, Path(args.out), seed=args.seed,
        gold_bonus=args.gold_bonus, tok=tok, roles=roles)
    info["lp_provenance"] = "synthetic"
    info["note"] = ("synthetic emission over an existing pack; scale/mechanics "
                    "proof only — not an eval result, not canonical evidence")
    print(json.dumps(info, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except C.Line3EvalError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
