#!/usr/bin/env python3
"""
evals/od-adapter/synthetic_realnl_train_fixture.py — deterministic SYNTHETIC-only
fixture for the real-NL training launch path (Gem4, external-vocab target
V=16,384, T=1024, K<=8, batch 1, seed 42, no P1 truncation).

Builds OD-schema synthetic items (no real OD/external rows, no real token
strings), expands a TRAIN-ONLY vocab with format.py's preserve-append contract
(specials 0..4 fixed, ranked append by (-count, blake2b-128), missing role
tokens appended last), and writes the exact binary dataset + meta.json +
vocab.json that src/train.cpp loads:

  {split}_tokens.bin  uint16 LE [N * 1024]  PAD-right, [DECIDE] at len-1
  {split}_len.bin     int32  LE [N]
  {split}_k.bin       int32  LE [N]         K in [1, 8]
  {split}_target.bin  float32 LE [N * 8]    exact synthetic soft targets,
                                            zero beyond K, first K sum to 1
  {split}_outcome.bin int32  LE [N]         in [0, K)
  meta.json           root vocab_size/max_seq_len/k_max/special IDs +
                      generator-compatible option_roles (+ num_train/num_val)
  vocab.json         exactly V=16,384 contiguous IDs, train-counts-only
  format_report.json  aggregate-only per-split format stats (no raw text/IDs)

Fixture properties (all proven by test_realnl_train_launch.py):
  - every row fits T=1024 with NO P1/state truncation (overlong rows are a
    format-time error, never silently truncated);
  - train vocab covers 100% of train tokens (zero [UNK] in train valid
    regions) while val-only synthetic tokens map to [UNK]=1, proving the
    vocab is train-only;
  - vocab size is exactly the target (role tokens ride inside the ranked
    expansion, so the final append adds nothing);
  - some train rows exceed 512 tokens so the --strict-seq-len overlong
    pre-flight is exercisable at smaller T.

All outputs go to a caller-specified directory (temp dir or the ignored
data/). Nothing here commits raw artifacts; the generated vocab/counts are
synthetic and stay in ignored storage per the seat's hard constraints.

Usage:
  python3 evals/od-adapter/synthetic_realnl_train_fixture.py --out /tmp/fixture
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import format as fmt  # noqa: E402

MAX_SEQ_LEN = 1024
K_MAX = fmt.K_MAX          # 8
VOCAB_TARGET = 16384       # external-vocab target (never OD-derived V34282)
FIXTURE_SEED = 42
NUM_TRAIN = 20
NUM_VAL = 8

# Content-token budget: V target minus the 5 fixed specials. The 12 role
# tokens ("option", ":", "-", ".", "1".."8") ride inside this budget so the
# post-expansion role append is a no-op and the final vocab is exactly V.
CONTENT_BUDGET = VOCAB_TARGET - len(fmt.SPECIAL_TOKENS)   # 16379

_INSTRUCTIONS = "select the best option now"
_STATE_WORDS = ("quality", "cost", "safety", "speed", "size", "power")
_DESC_WORDS = ("alpha", "beta", "gamma", "delta")


def _choice_item(item_id: str, state: str, k: int, word_offset: int) -> dict:
    """One synthetic choice item; option IDs "1".."K" supply the digit role
    tokens and the ": " prefix supplies the colon role token."""
    criteria = {}
    for j in range(k):
        w1 = _DESC_WORDS[(word_offset + j) % len(_DESC_WORDS)]
        w2 = _DESC_WORDS[(word_offset + j + 1) % len(_DESC_WORDS)]
        criteria[str(j + 1)] = f"{w1} - {w2} ."
    return {
        "id": item_id,
        "state": state,
        "question": {
            "type": "choice",
            "instructions": _INSTRUCTIONS,
            "criteria": criteria,
        },
        "labels": list(criteria),
        "expected": "1",
        "tier": "synthetic",
    }


def _item_texts(item: dict):
    yield fmt.state_text(item["state"])
    yield str(item["question"]["instructions"])
    for opt in fmt.options(item["question"]):
        yield opt["description"]


def _counts(items: list[dict]) -> Counter:
    counts = Counter()
    for item in items:
        for text in _item_texts(item):
            counts.update(fmt.tokenize(text))
    return counts


def _nonstate_len(item: dict, vocab: dict) -> int:
    """A1 length excluding state tokens: CLS + SEP + instr + SEP + options + DECIDE."""
    instr = len(fmt._text_token_ids(str(item["question"]["instructions"]), vocab))
    opts = sum(len(fmt._text_token_ids(o["description"], vocab)) + 1
               for o in fmt.options(item["question"]))
    return 1 + 1 + instr + 1 + opts + 1


def _exact_targets(idx: int, k: int) -> list[float]:
    """Deterministic synthetic soft target row (sums to 1 over first K)."""
    weights = [((idx * 7 + j * 13) % 10) + 1 for j in range(k)]
    total = float(sum(weights))
    return [w / total for w in weights]


def build_fixture(out_dir: str | Path, vocab_target: int = VOCAB_TARGET,
                  num_train: int = NUM_TRAIN, num_val: int = NUM_VAL) -> dict:
    """Build the full synthetic train+val fixture into out_dir.

    Returns an aggregate-only summary plus the in-memory intended target rows
    (synthetic values, used by tests for the byte-exact target check; never
    written to disk as a separate artifact).
    """
    if not (len(fmt.SPECIAL_TOKENS) <= vocab_target <= fmt.UINT16_VOCAB_MAX):
        raise ValueError(f"vocab_target {vocab_target} out of range")
    content_budget = vocab_target - len(fmt.SPECIAL_TOKENS)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- base train items (role tokens present, states short for now) ---
    train_items = []
    for i in range(num_train):
        k = 2 + (i % (K_MAX - 1))          # K cycles 2..8
        state = f"{_STATE_WORDS[i % len(_STATE_WORDS)]} tag{i}"
        train_items.append(_choice_item(f"syn-train-{i}", state, k, i))

    base_counts = _counts(train_items)
    base_unique = len([t for t in base_counts if t not in fmt.SPECIAL_TOKENS])
    fillers_needed = content_budget - base_unique
    if fillers_needed < 0:
        raise ValueError("base items already exceed the content budget")

    # --- distribute unique filler tokens "zx<k>" across train states ---
    # Greedy fill from item 0 so early rows are long (>512) and every row
    # still fits T=1024 with zero truncation.
    probe_vocab = {t: i for i, t in enumerate(fmt.SPECIAL_TOKENS)}
    capacities = []
    for item in train_items:
        nonstate = _nonstate_len(item, probe_vocab)
        state_len = len(fmt.tokenize(fmt.state_text(item["state"])))
        capacities.append(MAX_SEQ_LEN - nonstate - state_len)
    if sum(capacities) < fillers_needed:
        raise ValueError(
            f"cannot fit {fillers_needed} unique fillers in {num_train} rows "
            f"at T={MAX_SEQ_LEN} (capacity {sum(capacities)})")

    filler_idx = 0
    for i, item in enumerate(train_items):
        take = min(capacities[i], fillers_needed - filler_idx)
        if take <= 0:
            break
        fillers = " ".join(f"zx{filler_idx + j}" for j in range(take))
        item["state"] = f"{item['state']} {fillers}"
        filler_idx += take
    if filler_idx != fillers_needed:
        raise ValueError("filler distribution did not reach the content budget")

    # --- val items: reuse some train tokens + val-only "zy<k>" tokens ---
    val_items = []
    for i in range(num_val):
        k = 2 + ((i + 3) % (K_MAX - 1))
        reused = " ".join(f"zx{j}" for j in range(i * 5, i * 5 + 5))
        val_only = " ".join(f"zy{i * 7 + j}" for j in range(7))
        state = f"{_STATE_WORDS[(i + 2) % len(_STATE_WORDS)]} {reused} {val_only}"
        val_items.append(_choice_item(f"syn-val-{i}", state, k, i + 1))

    # --- train-only expanded vocab via the format.py preserve-append contract ---
    train_counts = _counts(train_items)
    content_unique = len([t for t in train_counts if t not in fmt.SPECIAL_TOKENS])
    if content_unique != content_budget:
        raise ValueError(
            f"train unique content tokens {content_unique} != budget {content_budget}")
    base_vocab = {t: i for i, t in enumerate(fmt.SPECIAL_TOKENS)}
    vocab = fmt.expand_vocab(base_vocab, dict(train_counts), vocab_target)
    vocab = fmt.complete_option_roles_vocab(vocab)
    if len(vocab) != vocab_target:
        raise ValueError(f"expanded vocab {len(vocab)} != target {vocab_target}")
    roles = fmt.build_option_roles(vocab)

    # --- write splits (fail-closed: overlong rows raise before any write) ---
    split_stats = {}
    reports = {}
    intended_targets = {}
    for split, items in (("train", train_items), ("val", val_items)):
        targets = [_exact_targets(i, len(fmt.options(it["question"])))
                   for i, it in enumerate(items)]
        outcomes = [(i * 3) % len(fmt.options(it["question"]))
                    for i, it in enumerate(items)]
        intended_targets[split] = targets
        meta = fmt.build_split(
            items, vocab, MAX_SEQ_LEN, split, out,
            targets=targets, outcomes=outcomes,
            validate_k_bounds=True, p1_truncation=False,
            validate_verbatim=True, emit_format_report=True)
        reports[split] = meta.pop("format_report")
        split_stats[split] = meta

    # --- metadata + vocab (role-complete producer contract) ---
    meta = fmt.build_metadata(
        {
            "max_seq_len": MAX_SEQ_LEN,
            "num_train": num_train,
            "num_val": num_val,
            "fixture": "synthetic-realnl-t1024-v16384",
            "fixture_seed": FIXTURE_SEED,
            "vocab_provenance": "train-split-counts-only preserve-append",
            "split_stats": split_stats,
        },
        vocab, k_max=K_MAX, roles=roles)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "vocab.json").write_bytes(fmt._vocab_json_bytes(vocab))
    (out / "format_report.json").write_text(json.dumps({
        "schema": "synthetic-realnl-fixture-report-v1",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "vocab_target": vocab_target,
        "output_vocab_size": len(vocab),
        "splits": reports,
    }, indent=2, sort_keys=True) + "\n")

    val_only_tokens = sorted({t for t in _counts(val_items)
                              if t not in vocab and t not in fmt.SPECIAL_TOKENS})
    return {
        "out_dir": str(out),
        "vocab_size": len(vocab),
        "max_seq_len": MAX_SEQ_LEN,
        "k_max": K_MAX,
        "num_train": num_train,
        "num_val": num_val,
        "train_unique_content_tokens": content_unique,
        "val_only_unique_tokens": len(val_only_tokens),
        "split_stats": split_stats,
        "intended_targets": intended_targets,
        "train_items": train_items,
        "val_items": val_items,
        "vocab": vocab,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True,
                        help="output directory (temp dir or ignored data/)")
    parser.add_argument("--vocab-target", type=int, default=VOCAB_TARGET)
    args = parser.parse_args()
    summary = build_fixture(args.out, vocab_target=args.vocab_target)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("intended_targets", "train_items",
                                   "val_items", "vocab")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
