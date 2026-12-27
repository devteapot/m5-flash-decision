#!/usr/bin/env python3
"""format_nl1.py — NL1 new-line item formatter (Stage-0 package D, CPU-only).

Tokenizer-pluggable variant of evals/od-adapter/format.py for the NL1 model
line (PLAN.md §2/§5 package D). Emits the SAME A1 binary layout, vocab.json
and meta.json contracts as the incumbent producer, but tokenizes text through
a pluggable tokenizer protocol instead of the hardcoded word-level regex, so
the pod-nl-tokenizer char-BPE apply module can drop in when published.

What is preserved (required by the plan and proven in test_format_nl1.py):
  - A1 layout: [CLS] state [SEP] instructions [SEP] (option_line [SEP])*K
    [DECIDE], PAD-right; identical binary record layout
    ({split}_tokens.bin uint16 LE [N*T], _len.bin/_k.bin int32 LE,
    _target.bin float32 LE [N*k_max] zero-padded beyond K, _outcome.bin
    int32 LE; eval-only omits target/outcome).
  - A1 position-indexed option spans (span j between SEPs after the second
    SEP -> option j), recomputed under the active tokenizer and validated
    verbatim against the emitted IDs.
  - Label-index adapter compatibility: K per row in {split}_k.bin and
    position probs over positions 0..K-1 are untouched, so parse_infer.py
    and adapter.py consume NL1 rows unmodified.
  - Strict sequence-length failure WITHOUT truncation: any row whose A1
    length exceeds max_seq_len raises ValueError before any output file is
    written. There is deliberately NO truncation flag (PLAN §4: strict-seq
    overflow is technical FAIL/STOP, never a reason to drop or truncate).
  - K bounds 1..k_max enforced on every row (role-complete producer).
  - specials IDs 0-4 with exact spellings; vocab.json flat {spelling: id},
    contiguous from 0, <= 65536; meta.json root fields + option_roles
    derived from the vocab via the phase-1 generator contract
    (fmt.build_option_roles / fmt.validate_metadata), byte-compatible with
    the native loader (src/common.h load_meta, src/option_roles.h
    derive_roles/load_roles).

Span-guard design (proved in test_format_nl1.py):
  - The pre-SEP option-like-prose guard runs on the PINNED PRETOKENIZATION
    (base tokens), which is byte-identical to the incumbent producer's guard
    input, so producer-level guard decisions are exactly equivalent to the
    incumbent word-level line.
  - The tokenizer protocol's FORCE_ATOMIC rule (bare role spellings emitted
    only on exact base-token match; mid-word pieces sentinel-namespaced;
    byte fallback ASCII-spelled) guarantees the native piece-level guard
    (src/option_roles.h validate_sequence_spans, run unconditionally in
    src/model.cu validate_inputs) accepts every row this producer emits:
    a piece-level candidate implies a base-level candidate, so base-level
    acceptance implies piece-level acceptance.

Tokenizer protocol (the published native-seat interface requirement; the
final pod-nl-tokenizer module must implement it):
  module.build_tokenizer(vocab: dict | None = None) -> object with:
    .vocab                      dict[str, int] spelling -> id (specials 0-4)
    .base_tokenize(text)        list[str]  pinned regex pretokenization
    .encode_text(text)          list[int]
  Optional (test tooling): .encode_base_token(tok), .spellings_of_base_token(tok),
    .spellings_of(text). Piece spellings are recoverable from the vocab
    inverse map, so they are not required for formatting.

Compatible reference implementation: pod-nl-tokenizer's tools/nl_tokenizer.py
(commit 42b37a7) via evals/od-adapter/nl1_tokenizer_adapter.py — verified
natively consumable (production parse_vocab/derive_roles reproduce its
published vocab/role SHAs exactly; see test_nl1_tokenizer_integration.py).

Usage (synthetic fixtures only; no OD rows):
  python3 evals/od-adapter/format_nl1.py --items items.jsonl --out data/ \
      --tokenizer-module evals/od-adapter/nl1_mock_tokenizer.py \
      --max-seq-len 1024 --split val [--k-max 8] [--eval-only]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path

import format as fmt

K_MAX = fmt.K_MAX
PAD_ID, UNK_ID, CLS_ID, SEP_ID, DECIDE_ID = (
    fmt.PAD_ID, fmt.UNK_ID, fmt.CLS_ID, fmt.SEP_ID, fmt.DECIDE_ID)

_PROTOCOL_REQUIRED = ("vocab", "base_tokenize", "encode_text")
_PROTOCOL_OPTIONAL = ("encode_base_token", "spellings_of_base_token",
                      "spellings_of")


def validate_tokenizer_protocol(tok) -> None:
    """Fail closed unless the object implements the tokenizer protocol.

    Required: .vocab (dict), .base_tokenize(text), .encode_text(text).
    Optional (used by test tooling when present): .encode_base_token,
    .spellings_of_base_token, .spellings_of. Piece spellings are never
    required for formatting: span lengths come from encode lengths and
    spellings can always be recovered from the vocab inverse map (IDs are
    unique and contiguous by _validate_od_vocab).
    """
    for attr in _PROTOCOL_REQUIRED:
        if not hasattr(tok, attr):
            raise ValueError(f"tokenizer protocol missing attribute {attr!r}")
    if not isinstance(tok.vocab, dict):
        raise ValueError("tokenizer protocol: vocab must be a dict")
    fmt._validate_od_vocab(tok.vocab)
    for attr in _PROTOCOL_REQUIRED[1:] + _PROTOCOL_OPTIONAL:
        if hasattr(tok, attr) and not callable(getattr(tok, attr)):
            raise ValueError(f"tokenizer protocol: {attr!r} must be callable")


def load_tokenizer_module(path: str | Path, vocab: dict[str, int] | None = None):
    """Load a tokenizer module exposing build_tokenizer(vocab=None)."""
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("_nl1_tokenizer_module", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load tokenizer module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build_tokenizer"):
        raise ValueError(f"tokenizer module {path} missing build_tokenizer()")
    tok = module.build_tokenizer(vocab)
    validate_tokenizer_protocol(tok)
    return tok


class WordLevelTokenizer:
    """Incumbent word-level tokenizer behind the NL1 protocol.

    Used ONLY in tests to prove the NL1 formatter reproduces the legacy
    format.py bytes exactly when fed the incumbent tokenizer (equivalence
    control). OOV maps to [UNK]=1 with legacy semantics.
    """

    def __init__(self, vocab: dict[str, int]):
        fmt._validate_od_vocab(vocab)
        self.vocab = dict(vocab)

    def base_tokenize(self, text: str) -> list[str]:
        return fmt.tokenize(text)

    def spellings_of_base_token(self, tok: str) -> list[str]:
        return [tok]

    def encode_base_token(self, tok: str) -> list[int]:
        return [self.vocab.get(tok, UNK_ID)]

    def encode_text(self, text: str) -> list[int]:
        return [self.vocab.get(t, UNK_ID) for t in fmt.tokenize(text)]

    def spellings_of(self, text: str) -> list[str]:
        return fmt.tokenize(text)


# ---------------------------------------------------------------------------
# A1 row assembly (strict; no truncation) under the active tokenizer
# ---------------------------------------------------------------------------

def _text_ids(tok, text: str) -> list[int]:
    return tok.encode_text(text)


def format_a1_row(item: dict, tok, max_seq_len: int) -> tuple[list[int], int]:
    """Format one item into padded A1 token IDs and its valid length.

    STRICT: raises ValueError when the row exceeds max_seq_len. No
    truncation mode exists in the NL1 producer (PLAN §4 strict-seq ruling).
    """
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) \
            or not (1 <= max_seq_len <= fmt.MAX_SEQ_LEN_LIMIT):
        raise ValueError(f"invalid max_seq_len {max_seq_len!r}")
    state_ids = _text_ids(tok, fmt.state_text(item["state"]))
    instruction_ids = _text_ids(tok, str(item["question"]["instructions"]))
    option_ids = [_text_ids(tok, opt["description"])
                  for opt in fmt.options(item["question"])]
    original_len = (1 + len(state_ids) + 1 + len(instruction_ids) + 1
                    + sum(len(ids) + 1 for ids in option_ids) + 1)
    if original_len > max_seq_len:
        raise ValueError(
            f"item {item.get('id', '?')}: seq len {original_len} > "
            f"max_seq_len {max_seq_len} (strict: no truncation in NL1 producer)")
    ids: list[int] = [CLS_ID]
    ids.extend(state_ids)
    ids.append(SEP_ID)
    ids.extend(instruction_ids)
    ids.append(SEP_ID)
    for opt_ids in option_ids:
        ids.extend(opt_ids)
        ids.append(SEP_ID)
    ids.append(DECIDE_ID)
    valid_len = len(ids)
    ids.extend([PAD_ID] * (max_seq_len - valid_len))
    return ids, valid_len


def validate_verbatim_option_lines(item: dict, tok, ids: list[int],
                                   valid_len: int) -> bool:
    """Fail closed unless the emitted A1 suffix preserves every option line
    under the active tokenizer (mirror of format.py's check)."""
    if not (1 <= valid_len <= len(ids)) or ids[0] != CLS_ID:
        raise ValueError("verbatim A1 check: invalid CLS/valid length")
    if ids[valid_len - 1] != DECIDE_ID:
        raise ValueError("verbatim A1 check: [DECIDE] is not at valid_len-1")
    if any(token != PAD_ID for token in ids[valid_len:]):
        raise ValueError("verbatim A1 check: non-PAD token after valid_len")

    state_ids = _text_ids(tok, fmt.state_text(item["state"]))
    instruction_ids = _text_ids(tok, str(item["question"]["instructions"]))
    option_ids = [_text_ids(tok, opt["description"])
                  for opt in fmt.options(item["question"])]
    suffix = [SEP_ID, *instruction_ids, SEP_ID]
    for opt_ids in option_ids:
        suffix.extend([*opt_ids, SEP_ID])
    suffix.append(DECIDE_ID)
    suffix_start = valid_len - len(suffix)
    if suffix_start < 1 or ids[suffix_start:valid_len] != suffix:
        raise ValueError(
            "verbatim A1 check: instructions/options/specials differ from pinned text")
    state_keep = suffix_start - 1
    if state_keep > len(state_ids) or ids[1:suffix_start] != state_ids[:state_keep]:
        raise ValueError("verbatim A1 check: state is not an exact token prefix")
    if state_keep != len(state_ids):
        raise ValueError("verbatim A1 check: state changed (no truncation allowed)")
    return True


def a1_option_spans(item: dict, tok, ids: list[int], valid_len: int,
                    roles: dict, *, k_max: int = K_MAX) -> list[dict]:
    """Exact position-indexed option spans under the active tokenizer.

    Mirror of format.py a1_option_spans: span positions come from pinned
    options(), never a colon scan; every boundary is validated against the
    emitted IDs and the role tables.
    """
    fmt.validate_option_roles(roles, tok.vocab, k_max)
    validate_verbatim_option_lines(item, tok, ids, valid_len)
    instruction_ids = _text_ids(tok, str(item["question"]["instructions"]))
    try:
        first_sep = ids.index(SEP_ID, 1, valid_len)
    except ValueError as exc:
        raise ValueError("verbatim A1 spans: missing state [SEP]") from exc
    second_sep = first_sep + 1 + len(instruction_ids)
    if second_sep >= valid_len or ids[second_sep] != SEP_ID:
        raise ValueError("verbatim A1 spans: missing instruction [SEP]")

    spans = []
    cursor = second_sep + 1
    for index, opt in enumerate(fmt.options(item["question"])):
        prefix = f"{opt['id']}: "
        if not opt["description"].startswith(prefix):
            raise ValueError("verbatim A1 spans: option ID/description prefix mismatch")
        description_text = opt["description"][len(prefix):]
        # Piece counts come from encode lengths (spellings align 1:1 with
        # IDs by protocol; spellings themselves are recoverable from the
        # vocab inverse map and are not required by the protocol).
        line_len = len(_text_ids(tok, opt["description"]))
        id_len = len(_text_ids(tok, str(opt["id"])))
        description_len = len(_text_ids(tok, description_text))
        if id_len + 1 + description_len != line_len:
            raise ValueError(
                "verbatim A1 spans: option line does not decompose into "
                "id + colon + description under the active tokenizer")
        line_start = cursor
        id_end = line_start + id_len
        colon = id_end
        description_start = colon + 1
        line_end = line_start + line_len
        if line_end >= valid_len or ids[line_end] != roles["sep_id"]:
            raise ValueError("verbatim A1 spans: option line lacks its [SEP]")
        if colon >= line_end or ids[colon] not in roles["colon_ids"]:
            raise ValueError("verbatim A1 spans: option ID/colon boundary mismatch")
        if ids[line_start:line_end] != _text_ids(tok, opt["description"]):
            raise ValueError("verbatim A1 spans: option line token mismatch")
        if ids[description_start:line_end] != _text_ids(tok, description_text):
            raise ValueError("verbatim A1 spans: description token boundary mismatch")
        spans.append({
            "option_index": index,
            "line_span": [line_start, line_end],
            "id_span": [line_start, id_end],
            "description_span": [description_start, line_end],
            "id_sha256": fmt._sha256_text(str(opt["id"])),
            "description_sha256": fmt._sha256_text(description_text),
            "line_sha256": fmt._sha256_text(opt["description"]),
            "line_tokens_sha256": fmt._sha256_token_ids(ids[line_start:line_end]),
        })
        cursor = line_end + 1
    if cursor != valid_len - 1 or ids[cursor] != roles["decide_id"]:
        raise ValueError("verbatim A1 spans: final [DECIDE] boundary mismatch")
    return spans


def validate_state_guard(item: dict, tok, *, k_max: int = K_MAX) -> None:
    """Reject option-like pre-SEP state prose, on BASE tokens.

    Mirrors format.py validate_a1_state_for_option_roles exactly, but runs on
    the pinned pretokenization (tok.base_tokenize), which for a conforming
    NL1 tokenizer is byte-identical to the incumbent fmt.tokenize input — so
    producer-level guard decisions are exactly equivalent to the incumbent
    word-level line (tested in test_format_nl1.py).
    """
    number_tokens = fmt.option_number_tokens(k_max)
    tokens = tok.base_tokenize(fmt.state_text(item["state"]))
    for index, token in enumerate(tokens):
        if token != "option":
            continue
        next_token = tokens[index + 1] if index + 1 < len(tokens) else None
        after_next = tokens[index + 2] if index + 2 < len(tokens) else None
        candidate = (next_token == ":" or next_token in number_tokens
                     or after_next == ":")
        if candidate:
            raise ValueError(
                f"item {item.get('id', '?')}: NL1 producer rejects option-like "
                f"pre-SEP state prose at base token {index + 1}; use the "
                "[DECIDE] fallback layout or a separately designed pooled layout")


# ---------------------------------------------------------------------------
# Split builder (writes binaries only after every row passes all guards)
# ---------------------------------------------------------------------------

def build_split(items: list[dict], tok, max_seq_len: int, split: str,
                out_dir: str | Path, *, targets: list[list[float]] | None = None,
                outcomes: list[int] | None = None, k_max: int = K_MAX,
                eval_only: bool = False) -> dict:
    """Build binary format files for one split under the active tokenizer.

    Role-complete producer: validates the state guard, verbatim option lines,
    position-indexed spans, and K bounds for every row BEFORE writing any
    output file (fail-closed; no partial output on rejection).
    """
    k_max = fmt._checked_k_max(k_max)
    validate_tokenizer_protocol(tok)
    roles = fmt.build_option_roles(tok.vocab, k_max)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n = len(items)
    tokens: list[int] = []
    lens: list[int] = []
    ks: list[int] = []
    all_targets: list[float] = []
    all_outcomes: list[int] = []
    span_digest = hashlib.sha256()
    span_count = 0

    for idx, item in enumerate(items):
        validate_state_guard(item, tok, k_max=k_max)
        ids, valid_len = format_a1_row(item, tok, max_seq_len)
        spans = a1_option_spans(item, tok, ids, valid_len, roles, k_max=k_max)
        span_count += len(spans)
        for span in spans:
            span_digest.update(json.dumps(
                span, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        k = len(fmt.options(item["question"]))
        if not (1 <= k <= k_max):
            raise ValueError(f"item {item.get('id', idx)}: K={k} outside [1, {k_max}]")
        if len(spans) != k:
            raise ValueError(f"item {item.get('id', idx)}: span count != K")
        tokens.extend(ids)
        lens.append(valid_len)
        ks.append(k)
        if not eval_only:
            if targets is not None:
                t = list(targets[idx]) + [0.0] * (k_max - len(targets[idx]))
            else:
                t = [1.0 / k] * k + [0.0] * (k_max - k)
            all_targets.extend(t[:k_max])
            all_outcomes.append(0 if outcomes is None else outcomes[idx])

    with open(out / f"{split}_tokens.bin", "wb") as f:
        f.write(struct.pack(f"<{len(tokens)}H", *tokens))
    with open(out / f"{split}_len.bin", "wb") as f:
        f.write(struct.pack(f"<{n}i", *lens))
    with open(out / f"{split}_k.bin", "wb") as f:
        f.write(struct.pack(f"<{n}i", *ks))
    if not eval_only:
        with open(out / f"{split}_target.bin", "wb") as f:
            f.write(struct.pack(f"<{len(all_targets)}f", *all_targets))
        with open(out / f"{split}_outcome.bin", "wb") as f:
            f.write(struct.pack(f"<{n}i", *all_outcomes))

    meta = {
        "split": split,
        "num_examples": n,
        "max_seq_len": max_seq_len,
        "max_observed_len": max(lens) if lens else 0,
        "min_observed_len": min(lens) if lens else 0,
        "k_values": sorted(set(ks)),
    }
    meta = fmt.build_metadata(meta, tok.vocab, k_max=k_max, roles=roles)
    meta["nl1_span_count"] = span_count
    meta["nl1_spans_sha256"] = span_digest.hexdigest()
    fmt.validate_metadata(meta, tok.vocab, k_max)
    return meta


def write_vocab_json(tok, out_dir: str | Path) -> str:
    """Write vocab.json in canonical producer form (raw UTF-8) and return its
    SHA256 (the native loader hashes the exact file bytes)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vocab_bytes = json.dumps(tok.vocab, ensure_ascii=False).encode("utf-8")
    (out / "vocab.json").write_bytes(vocab_bytes)
    return hashlib.sha256(vocab_bytes).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, help="items JSONL path (synthetic only)")
    parser.add_argument("--out", required=True, help="output data directory")
    parser.add_argument("--tokenizer-module", required=True,
                        help="python module exposing build_tokenizer(vocab=None)")
    parser.add_argument("--vocab", help="existing vocab.json to load into the tokenizer")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--split", default="val")
    parser.add_argument("--k-max", type=int, default=K_MAX)
    parser.add_argument("--eval-only", action="store_true",
                        help="write only tokens/len/K; never target/outcome files")
    args = parser.parse_args()

    vocab = fmt.load_vocab_json(args.vocab) if args.vocab else None
    tok = load_tokenizer_module(args.tokenizer_module, vocab)

    items = []
    with open(args.items) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    meta = build_split(items, tok, args.max_seq_len, args.split, args.out,
                       k_max=args.k_max, eval_only=args.eval_only)
    vocab_sha = write_vocab_json(tok, args.out)
    with open(Path(args.out) / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"built {meta['num_examples']} examples, vocab={len(tok.vocab)}, "
          f"vocab_sha256={vocab_sha}, len=[{meta['min_observed_len']},"
          f"{meta['max_observed_len']}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
