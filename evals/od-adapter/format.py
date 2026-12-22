#!/usr/bin/env python3
"""
evals/od-adapter/format.py — OD item → A1 layout → binary token format.

Front-half of the OD eval pipeline: converts OpenDecisions-style items into
the binary token format the Jev-style trainer/infer consumes. Complements
adapter.py (back half: position probs → score.py).

Layout A1 (pre-registered in evals/od-measure/measure.py, reviewer-2 GO'd):
  [CLS] state_text [SEP] instructions [SEP] (option_line [SEP])*K [DECIDE]
  => K+4 non-PAD special IDs per row.

  state_text  = canonical JSON (sort_keys, compact separators) for dict states,
                str(state) for string states.
  instructions = str(question["instructions"]).
  option_line = "<id>: <description>" from predict_letters.py options()
                (verbatim, pinned file sha256 in od-measure provenance).

Tokenizer: verbatim prepare.py regex — TOKEN_RE = [a-z0-9]+|[^\\sa-z0-9],
lowercase, punctuation split into single chars.

Special IDs: [PAD]=0 [UNK]=1 [CLS]=2 [SEP]=3 [DECIDE]=4.
OOV tokens map to [UNK]=1 (vocab expansion license-gated; measured full OD
coverage needs V>=34,273 — see od-measure/results.json).

Binary output format (matches prepare.py / docs/implementation-spec.md §1):
  {split}_tokens.bin   uint16 LE, flat [N * max_seq_len], PAD-right
  {split}_len.bin      int32 LE [N] — valid length; [DECIDE] at len-1
  {split}_k.bin        int32 LE [N] — number of options K
  meta.json            vocab_size, max_seq_len, k_max, special IDs
  vocab.json           token -> id

Usage:
  python3 evals/od-adapter/format.py --items items.jsonl --out data/ \
      --vocab vocab.json --max-seq-len 1024

Oracle tests use SYNTHETIC items only (lead directive: actual OD dataset use
and vocab expansion stay license-gated to user). The code is generic — it
processes any item matching the OD schema.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

# Special token IDs (prepare.py convention)
PAD_ID = 0
UNK_ID = 1
CLS_ID = 2
SEP_ID = 3
DECIDE_ID = 4
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"]

# Verbatim prepare.py tokenizer
TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def tokenize(text: str) -> list[str]:
    """Word-level tokenizer: lowercase, punctuation split into single chars."""
    return TOKEN_RE.findall(text.lower())


def options(question: dict) -> list[dict]:
    """Option ids and descriptions of one question, in prompt order.

    Verbatim from pinned predict_letters.py (sha256 in od-measure provenance).
    """
    qtype, criteria = question["type"], question["criteria"]
    if qtype == "noul":
        opts = [(key, criteria.get(key, f"The proposition is {key}."))
                for key in ("true", "false")]
    elif qtype == "choice" and isinstance(criteria, dict):
        opts = [(key, text or key) for key, text in criteria.items()]
    elif qtype == "choice":                           # bare list of option ids
        opts = [(str(key), str(key)) for key in criteria]
    else:                                             # score: list of level descriptions
        opts = [(str(i), text) for i, text in enumerate(criteria)]
    return [{"id": key, "description": f"{key}: {text}"} for key, text in opts]


def state_text(state) -> str:
    """Canonical JSON for dict states, str() for string states."""
    if isinstance(state, dict):
        return json.dumps(state, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False)
    return str(state)


def format_a1_tokens(item: dict, vocab: dict[str, int],
                     max_seq_len: int) -> tuple[list[int], int]:
    """Format one item into A1 layout token IDs.

    Returns (token_ids, valid_len) where token_ids is padded to max_seq_len
    with PAD_ID and valid_len is the true length ([DECIDE] at valid_len-1).

    Raises ValueError if the sequence exceeds max_seq_len.
    """
    st = state_text(item["state"])
    instr = str(item["question"]["instructions"])
    opts = options(item["question"])

    # Build token ID sequence: [CLS] st [SEP] instr [SEP] (opt [SEP])*K [DECIDE]
    ids: list[int] = [CLS_ID]
    ids.extend(vocab.get(t, UNK_ID) for t in tokenize(st))
    ids.append(SEP_ID)
    ids.extend(vocab.get(t, UNK_ID) for t in tokenize(instr))
    ids.append(SEP_ID)
    for opt in opts:
        ids.extend(vocab.get(t, UNK_ID) for t in tokenize(opt["description"]))
        ids.append(SEP_ID)
    ids.append(DECIDE_ID)

    valid_len = len(ids)
    if valid_len > max_seq_len:
        raise ValueError(
            f"item {item.get('id', '?')}: seq len {valid_len} > max_seq_len {max_seq_len}"
        )

    # PAD-right to max_seq_len
    ids.extend([PAD_ID] * (max_seq_len - valid_len))
    return ids, valid_len


def build_split(items: list[dict], vocab: dict[str, int], max_seq_len: int,
                split: str, out_dir: str | Path,
                targets: list[list[float]] | None = None,
                outcomes: list[int] | None = None) -> dict:
    """Build binary format files for one split. Returns meta dict.

    Args:
        items: OD-schema items.
        vocab: token -> id mapping.
        max_seq_len: maximum sequence length (PAD-right).
        split: split name (e.g., "val").
        out_dir: output directory.
        targets: optional per-item target distributions (list of K_MAX floats).
                 If None, uniform targets are generated (1/K for valid positions).
        outcomes: optional per-item outcome indices. If None, zeros are used.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n = len(items)
    k_max = 8  # model readout head width
    tokens = []
    lens = []
    ks = []
    all_targets = []
    all_outcomes = []

    for idx, item in enumerate(items):
        ids, valid_len = format_a1_tokens(item, vocab, max_seq_len)
        tokens.extend(ids)
        lens.append(valid_len)
        k = len(options(item["question"]))
        ks.append(k)

        # Target distribution (K_MAX floats, zero-padded beyond K)
        if targets is not None:
            t = list(targets[idx]) + [0.0] * (k_max - len(targets[idx]))
        else:
            # Uniform target over valid K positions
            t = [1.0 / k] * k + [0.0] * (k_max - k)
        all_targets.extend(t[:k_max])

        # Outcome (int32 index)
        if outcomes is not None:
            all_outcomes.append(outcomes[idx])
        else:
            all_outcomes.append(0)

    # Write binary files
    with open(out / f"{split}_tokens.bin", "wb") as f:
        f.write(struct.pack(f"<{len(tokens)}H", *tokens))
    with open(out / f"{split}_len.bin", "wb") as f:
        f.write(struct.pack(f"<{n}i", *lens))
    with open(out / f"{split}_k.bin", "wb") as f:
        f.write(struct.pack(f"<{n}i", *ks))
    with open(out / f"{split}_target.bin", "wb") as f:
        f.write(struct.pack(f"<{len(all_targets)}f", *all_targets))
    with open(out / f"{split}_outcome.bin", "wb") as f:
        f.write(struct.pack(f"<{n}i", *all_outcomes))

    return {
        "split": split,
        "num_examples": n,
        "max_seq_len": max_seq_len,
        "max_observed_len": max(lens) if lens else 0,
        "min_observed_len": min(lens) if lens else 0,
        "k_values": sorted(set(ks)),
    }


def build_vocab(items: list[dict], extra_specials: list[str] | None = None) -> dict[str, int]:
    """Build a vocab from items' text content. Special tokens get IDs 0-4."""
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    next_id = len(SPECIAL_TOKENS)

    seen = set(SPECIAL_TOKENS)
    for item in items:
        texts = [state_text(item["state"]),
                 str(item["question"]["instructions"])]
        for opt in options(item["question"]):
            texts.append(opt["description"])
        for text in texts:
            for tok in tokenize(text):
                if tok not in seen:
                    seen.add(tok)
                    vocab[tok] = next_id
                    next_id += 1

    if extra_specials:
        for tok in extra_specials:
            if tok not in vocab:
                vocab[tok] = next_id
                next_id += 1

    return vocab


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, help="items JSONL path")
    parser.add_argument("--out", required=True, help="output data directory")
    parser.add_argument("--vocab", help="existing vocab.json (else built from items)")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--split", default="val")
    args = parser.parse_args()

    items = []
    with open(args.items) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    if args.vocab:
        with open(args.vocab) as f:
            vocab = json.load(f)
    else:
        vocab = build_vocab(items)
        with open(Path(args.out) / "vocab.json", "w") as f:
            json.dump(vocab, f)

    meta = build_split(items, vocab, args.max_seq_len, args.split, args.out)
    meta["vocab_size"] = len(vocab)
    meta["k_max"] = 8
    meta["pad_id"] = PAD_ID
    meta["decide_id"] = DECIDE_ID
    with open(Path(args.out) / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"built {meta['num_examples']} examples, vocab={len(vocab)}, "
          f"len=[{meta['min_observed_len']},{meta['max_observed_len']}]",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
