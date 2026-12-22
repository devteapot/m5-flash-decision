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
OOV tokens map to [UNK]=1. Optional local-eval expansion consumes a separate
fail-closed token-count artifact, preserves supplied IDs, and appends ranked
contiguous uint16 tokens; measured fresh full OD coverage needs V>=34,273.

Binary output format (matches prepare.py / docs/implementation-spec.md §1):
  {split}_tokens.bin   uint16 LE, flat [N * max_seq_len], PAD-right
  {split}_len.bin      int32 LE [N] — valid length; [DECIDE] at len-1
  {split}_k.bin        int32 LE [N] — number of options K
  meta.json            legacy fields by default; --emit-option-roles adds root
                       special IDs and generator-compatible option_roles
  vocab.json           newly built vocab only by default; always emitted with
                       --emit-option-roles and in new expansion/P1 mode
  format_report.json   aggregate-only provenance in new expansion/P1 mode

Opt-in mode appends missing role tokens without remapping existing IDs. A1 tokens
are not rewritten: option lines remain after the first SEP and use exact pinned
<option id>: <description> spans. Role-complete producers validate those spans and
reject option-like pre-SEP state candidates before writing output. Accepted ordinary
rows use the [DECIDE] fallback. Default mode and unguarded direct calls retain the
legacy behavior. No universal A1 activation or legacy-A1 safety is claimed.

New opt-in flags:
  --expand-counts PATH --vocab-target V --emit-option-roles
      Rank appended tokens by (-count, blake2b-128), then append missing roles.
  --require-full-coverage
      Fail before output unless counts match actual item text and every actual
      token is covered. Structured source SHA/row provenance must match items.
  --p1-truncate
      Keep the state prefix/drop suffix only; preserve instructions, options,
      specials, and final [DECIDE]. Non-state-only overflow remains fatal.

Usage (command shapes are not an execution GO; branch tests are synthetic only).
All real-OD inputs/outputs belong in ignored local-eval storage:
  python3 evals/od-adapter/format.py --items items.jsonl --out data/ \
      --vocab vocab.json --max-seq-len 1024
  python3 evals/od-adapter/format.py --items "$IGNORED/items.jsonl" \
      --out "$IGNORED/expanded" --vocab "$IGNORED/base-vocab.json" \
      --expand-counts "$IGNORED/counts.json" --vocab-target 34282 \
      --require-full-coverage --emit-option-roles --p1-truncate \
      --max-seq-len 1024

Oracle tests use SYNTHETIC items/counts only and release no OD data. Count files
can contain token strings and must never be committed. The code is generic — it
processes any item matching the OD schema. Actual-shape Gate-C and any training
use remain separate gates.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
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
K_MAX = 8
# Model-side cap for the readout head width: src/model.h kOptionPoolMaxK = 16
# (CudaModel::init fail-closed guard, src/model.cu "k_max > 16 exceeds the
# option-pool shared-span capacity"). k_max above this cap cannot be trained
# or evaluated by the current model, so the format layer rejects it too.
K_MAX_MODEL_CAP = 16
UINT16_VOCAB_MAX = 65536
MAX_SEQ_LEN_LIMIT = 65535
P1_TRUNCATION_SIDE = "prefix"


def _checked_k_max(k_max: int) -> int:
    """Fail closed unless k_max is an int within the model readout capacity."""
    if (isinstance(k_max, bool) or not isinstance(k_max, int)
            or not (1 <= k_max <= K_MAX_MODEL_CAP)):
        raise ValueError(
            f"k_max {k_max!r} outside [1, {K_MAX_MODEL_CAP}] "
            "(model cap: src/model.h kOptionPoolMaxK)")
    return k_max


def option_role_tokens(k_max: int) -> tuple[str, ...]:
    """Vocab tokens a k_max-wide readout head requires (option numbers 1..k_max)."""
    k_max = _checked_k_max(k_max)
    return ("option", ":", "-", ".",
            *(str(k) for k in range(1, k_max + 1)))


def option_number_tokens(k_max: int) -> frozenset:
    """Option-number tokens for a k_max-wide readout head."""
    k_max = _checked_k_max(k_max)
    return frozenset(str(k) for k in range(1, k_max + 1))


OPTION_ROLE_TOKENS = option_role_tokens(K_MAX)
OPTION_NUMBER_TOKENS = option_number_tokens(K_MAX)
_ASCII_NUMERIC_RE = re.compile(r"[0-9]+")

# Reuse the generator-owned contract without adding its NumPy dependency to the
# legacy default CLI. The module is loaded only when opt-in roles are requested.
_PHASE1_GEN = None


def _phase1_gen():
    global _PHASE1_GEN
    if _PHASE1_GEN is None:
        path = Path(__file__).resolve().parents[2] / "tasks" / "phase1" / "gen.py"
        spec = importlib.util.spec_from_file_location("_od_adapter_phase1_gen", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load generator contract from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _PHASE1_GEN = module
    return _PHASE1_GEN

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


def _item_texts(item: dict):
    """Yield A1 text parts in their serialized order."""
    yield state_text(item["state"])
    yield str(item["question"]["instructions"])
    for opt in options(item["question"]):
        yield opt["description"]


def _counts_from_items(items: list[dict]) -> dict[str, int]:
    """Recompute actual A1 token counts for count-binding and coverage checks."""
    counts = Counter()
    for item in items:
        for text in _item_texts(item):
            counts.update(tokenize(text))
    return dict(counts)


def _text_token_ids(text: str, vocab: dict[str, int]) -> list[int]:
    return [vocab.get(token, UNK_ID) for token in tokenize(text)]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_token_ids(ids: list[int]) -> str:
    payload = struct.pack(f"<{len(ids)}H", *ids)
    return hashlib.sha256(payload).hexdigest()


def _format_a1_tokens(item: dict, vocab: dict[str, int], max_seq_len: int,
                      truncate_state: bool) -> tuple[list[int], int, dict]:
    state_ids = _text_token_ids(state_text(item["state"]), vocab)
    instruction_ids = _text_token_ids(
        str(item["question"]["instructions"]), vocab)
    option_ids = [
        _text_token_ids(opt["description"], vocab)
        for opt in options(item["question"])
    ]

    original_len = (1 + len(state_ids) + 1 + len(instruction_ids) + 1
                    + sum(len(ids) + 1 for ids in option_ids) + 1)
    nonstate_len = original_len - len(state_ids)
    if original_len > max_seq_len:
        if not truncate_state:
            raise ValueError(
                f"item {item.get('id', '?')}: seq len {original_len} > "
                f"max_seq_len {max_seq_len}"
            )
        if nonstate_len > max_seq_len:
            raise ValueError(
                f"item {item.get('id', '?')}: P1 infeasible: non-state seq len "
                f"{nonstate_len} > max_seq_len {max_seq_len}; instructions, "
                "options, and specials cannot be truncated"
            )

    state_keep = len(state_ids)
    if truncate_state and original_len > max_seq_len:
        state_keep = max_seq_len - nonstate_len
    state_dropped = len(state_ids) - state_keep

    # [CLS] state-prefix [SEP] instr [SEP] (opt [SEP])*K [DECIDE]
    ids: list[int] = [CLS_ID]
    ids.extend(state_ids[:state_keep])
    ids.append(SEP_ID)
    ids.extend(instruction_ids)
    ids.append(SEP_ID)
    for opt_ids in option_ids:
        ids.extend(opt_ids)
        ids.append(SEP_ID)
    ids.append(DECIDE_ID)
    valid_len = len(ids)
    stats = {
        "original_len": original_len,
        "valid_len": valid_len,
        "nonstate_len": nonstate_len,
        "state_tokens_original": len(state_ids),
        "state_tokens_kept": state_keep,
        "state_tokens_dropped": state_dropped,
        "truncated": state_dropped > 0,
        "truncation_policy": "p1" if truncate_state else None,
        "state_truncation_side": P1_TRUNCATION_SIDE if truncate_state else None,
    }
    ids.extend([PAD_ID] * (max_seq_len - valid_len))
    return ids, valid_len, stats


def format_a1_tokens(item: dict, vocab: dict[str, int], max_seq_len: int,
                     *, truncate_state: bool = False) -> tuple[list[int], int]:
    """Format one item into padded A1 token IDs and its valid length.

    Default behavior is unchanged: overlong rows raise ValueError. Opt-in P1
    (`truncate_state=True`) keeps the state prefix and drops only its suffix;
    instructions, every option line, all specials, and final [DECIDE] remain
    token-identical. A row whose non-state portion alone exceeds max_seq_len
    is infeasible and raises even in P1 mode.
    """
    ids, valid_len, _ = _format_a1_tokens(
        item, vocab, max_seq_len, truncate_state)
    return ids, valid_len


def format_a1_tokens_stats(item: dict, vocab: dict[str, int], max_seq_len: int,
                           *, truncate_state: bool = False
                           ) -> tuple[list[int], int, dict]:
    """Return formatted IDs, valid length, and aggregate truncation statistics."""
    return _format_a1_tokens(item, vocab, max_seq_len, truncate_state)


def validate_verbatim_option_lines(item: dict, vocab: dict[str, int],
                                   ids: list[int], valid_len: int, *,
                                   truncate_state: bool = False) -> bool:
    """Fail closed unless the emitted A1 suffix preserves every option line.

    The check independently recomputes instructions and exact pinned options()
    descriptions. State may only be a prefix (and only in explicit P1 mode);
    no instruction, option, separator, or [DECIDE] token may be rewritten.
    """
    if not (1 <= valid_len <= len(ids)) or ids[0] != CLS_ID:
        raise ValueError("verbatim A1 check: invalid CLS/valid length")
    if ids[valid_len - 1] != DECIDE_ID:
        raise ValueError("verbatim A1 check: [DECIDE] is not at valid_len-1")
    if any(token != PAD_ID for token in ids[valid_len:]):
        raise ValueError("verbatim A1 check: non-PAD token after valid_len")

    state_ids = _text_token_ids(state_text(item["state"]), vocab)
    instruction_ids = _text_token_ids(
        str(item["question"]["instructions"]), vocab)
    option_ids = [
        _text_token_ids(opt["description"], vocab)
        for opt in options(item["question"])
    ]
    suffix = [SEP_ID, *instruction_ids, SEP_ID]
    for opt_ids in option_ids:
        suffix.extend([*opt_ids, SEP_ID])
    suffix.append(DECIDE_ID)
    suffix_start = valid_len - len(suffix)
    if suffix_start < 1 or ids[suffix_start:valid_len] != suffix:
        raise ValueError(
            "verbatim A1 check: instructions/options/specials differ from pinned text"
        )

    state_keep = suffix_start - 1
    if state_keep > len(state_ids) or ids[1:suffix_start] != state_ids[:state_keep]:
        raise ValueError("verbatim A1 check: state is not an exact token prefix")
    if not truncate_state and state_keep != len(state_ids):
        raise ValueError("verbatim A1 check: state changed without P1 opt-in")
    if truncate_state and state_keep < len(state_ids) and valid_len != len(ids):
        raise ValueError("verbatim A1 check: P1 truncation did not fill max_seq_len")
    return True


def a1_option_spans(item: dict, ids: list[int], valid_len: int,
                    vocab: dict[str, int], roles: dict,
                    *, truncate_state: bool = False,
                    k_max: int = K_MAX) -> list[dict]:
    """Return exact option ID/description spans using the existing role contract.

    Span positions come from pinned options(), never a first-colon scan or a
    normalized/disjointness key. Hashes cover exact UTF-8 text and emitted
    uint16 IDs; callers must reduce them to aggregates before publication.
    """
    validate_option_roles(roles, vocab, k_max)
    validate_verbatim_option_lines(
        item, vocab, ids, valid_len, truncate_state=truncate_state)
    instruction_ids = _text_token_ids(
        str(item["question"]["instructions"]), vocab)
    try:
        first_sep = ids.index(SEP_ID, 1, valid_len)
    except ValueError as exc:
        raise ValueError("verbatim A1 spans: missing state [SEP]") from exc
    second_sep = first_sep + 1 + len(instruction_ids)
    if second_sep >= valid_len or ids[second_sep] != SEP_ID:
        raise ValueError("verbatim A1 spans: missing instruction [SEP]")

    spans = []
    cursor = second_sep + 1
    for index, opt in enumerate(options(item["question"])):
        prefix = f"{opt['id']}: "
        if not opt["description"].startswith(prefix):
            raise ValueError("verbatim A1 spans: option ID/description prefix mismatch")
        description_text = opt["description"][len(prefix):]
        line_tokens = tokenize(opt["description"])
        id_tokens = tokenize(str(opt["id"]))
        description_tokens = tokenize(description_text)
        line_start = cursor
        id_end = line_start + len(id_tokens)
        colon = id_end
        description_start = colon + 1
        line_end = line_start + len(line_tokens)
        if line_end >= valid_len or ids[line_end] != roles["sep_id"]:
            raise ValueError("verbatim A1 spans: option line lacks its [SEP]")
        if colon >= line_end or ids[colon] not in roles["colon_ids"]:
            raise ValueError("verbatim A1 spans: option ID/colon boundary mismatch")
        if ids[line_start:line_end] != _text_token_ids(opt["description"], vocab):
            raise ValueError("verbatim A1 spans: option line token mismatch")
        if ids[description_start:line_end] != _text_token_ids(description_text, vocab):
            raise ValueError("verbatim A1 spans: description token boundary mismatch")
        spans.append({
            "option_index": index,
            "line_span": [line_start, line_end],
            "id_span": [line_start, id_end],
            "description_span": [description_start, line_end],
            "id_sha256": _sha256_text(str(opt["id"])),
            "description_sha256": _sha256_text(description_text),
            "line_sha256": _sha256_text(opt["description"]),
            "line_tokens_sha256": _sha256_token_ids(
                ids[line_start:line_end]),
        })
        cursor = line_end + 1
    if cursor != valid_len - 1 or ids[cursor] != roles["decide_id"]:
        raise ValueError("verbatim A1 spans: final [DECIDE] boundary mismatch")
    return spans


def validate_a1_state_for_option_roles(item: dict, *,
                                        k_max: int = K_MAX) -> None:
    """Reject pre-SEP header candidates instead of risking silent pooled activation.

    Role-complete producers call this before writing output. Plain prose and all
    text after the first SEP retain the ordinary A1 [DECIDE] fallback path.
    """
    number_tokens = option_number_tokens(k_max)
    tokens = tokenize(state_text(item["state"]))
    for index, token in enumerate(tokens):
        if token != "option":
            continue
        next_token = tokens[index + 1] if index + 1 < len(tokens) else None
        after_next = tokens[index + 2] if index + 2 < len(tokens) else None
        candidate = (next_token == ":" or next_token in number_tokens
                     or after_next == ":")
        if candidate:
            raise ValueError(
                f"item {item.get('id', '?')}: --emit-option-roles rejects option-like "
                f"pre-SEP state prose at token {index + 1}; use the [DECIDE] fallback "
                "layout or a separately designed pooled layout"
            )


def build_split(items: list[dict], vocab: dict[str, int], max_seq_len: int,
                split: str, out_dir: str | Path,
                targets: list[list[float]] | None = None,
                outcomes: list[int] | None = None,
                validate_k_bounds: bool = False,
                p1_truncation: bool = False,
                validate_verbatim: bool | None = None,
                emit_format_report: bool = False,
                k_max: int = K_MAX, eval_only: bool = False) -> dict:
    """Build binary format files for one split. Returns meta dict.

    Legacy defaults preserve the historical bytes and fail-closed overflow.
    Role-complete producers (`validate_k_bounds=True`) also validate exact
    verbatim option spans unless explicitly overridden. P1 and aggregate
    reporting are separate opt-ins; no report contains raw text, row IDs, or
    token strings. k_max widens the readout row width (default 8 preserves
    legacy bytes; cap 16 per src/model.h kOptionPoolMaxK). eval_only writes
    only tokens/len/K and never computes or writes target/outcome files.
    """
    k_max = _checked_k_max(k_max)
    if validate_verbatim is None:
        validate_verbatim = validate_k_bounds
    roles = build_option_roles(vocab, k_max) if validate_verbatim else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n = len(items)
    tokens = []
    lens = []
    ks = []
    all_targets = []
    all_outcomes = []
    report = {
        "split": split,
        "rows": n,
        "truncation_policy": "p1" if p1_truncation else None,
        "state_truncation_side": P1_TRUNCATION_SIDE if p1_truncation else None,
        "rows_truncated": 0,
        "state_tokens_dropped": 0,
        "max_original_len": 0,
        "infeasible_rows": 0,
        "verbatim_rows_validated": 0,
        "verbatim_option_spans": 0,
    }
    span_digest = hashlib.sha256()

    for idx, item in enumerate(items):
        if validate_k_bounds:
            validate_a1_state_for_option_roles(item, k_max=k_max)
        if p1_truncation or validate_verbatim or emit_format_report:
            ids, valid_len, stats = format_a1_tokens_stats(
                item, vocab, max_seq_len, truncate_state=p1_truncation)
            report["rows_truncated"] += int(stats["truncated"])
            report["state_tokens_dropped"] += stats["state_tokens_dropped"]
            report["max_original_len"] = max(
                report["max_original_len"], stats["original_len"])
        else:
            ids, valid_len = format_a1_tokens(item, vocab, max_seq_len)
        if validate_verbatim:
            spans = a1_option_spans(
                item, ids, valid_len, vocab, roles,
                truncate_state=p1_truncation, k_max=k_max)
            report["verbatim_rows_validated"] += 1
            report["verbatim_option_spans"] += len(spans)
            for span in spans:
                span_digest.update(json.dumps(
                    span, sort_keys=True, separators=(",", ":")
                ).encode("utf-8"))
        tokens.extend(ids)
        lens.append(valid_len)
        k = len(options(item["question"]))
        if validate_k_bounds and not (1 <= k <= k_max):
            raise ValueError(
                f"item {item.get('id', idx)}: K={k} outside [1, {k_max}]"
            )
        ks.append(k)

        if not eval_only:
            # Target distribution (k_max floats, zero-padded beyond K)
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

    # Write binary files only after every row has passed all enabled guards.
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

    if eval_only:
        report["eval_only"] = True

    meta = {
        "split": split,
        "num_examples": n,
        "max_seq_len": max_seq_len,
        "max_observed_len": max(lens) if lens else 0,
        "min_observed_len": min(lens) if lens else 0,
        "k_values": sorted(set(ks)),
    }
    if emit_format_report:
        dropped_rows = report["rows_truncated"]
        report["mean_state_tokens_dropped"] = (
            report["state_tokens_dropped"] / dropped_rows if dropped_rows else 0.0
        )
        report["verbatim_spans_sha256"] = (
            span_digest.hexdigest() if validate_verbatim else None
        )
        meta["format_report"] = report
    return meta


def build_vocab(items: list[dict], extra_specials: list[str] | None = None,
                include_option_roles: bool = False,
                k_max: int = K_MAX) -> dict[str, int]:
    """Build a vocab from items' text content. Special tokens get IDs 0-4.

    The default preserves the legacy vocab. Opt-in role emission appends missing
    role tokens in fixed order after content and extra specials without remapping
    existing IDs. k_max widens the required option-number token set (default 8
    preserves legacy bytes; 16 unlocks K>8 rows pending model capacity).
    """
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

    for tok in (extra_specials or []):
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1

    if include_option_roles:
        for tok in option_role_tokens(k_max):
            if tok not in vocab:
                vocab[tok] = next_id
                next_id += 1

    return vocab


def _json_object_without_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    """Reject duplicate keys instead of letting json.load keep the last value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_vocab_json(path: str | Path) -> dict[str, int]:
    """Load a supplied vocab with the same duplicate-key fail-closed rule as C++."""
    with open(path) as f:
        vocab = json.load(f, object_pairs_hook=_json_object_without_duplicate_keys)
    _validate_od_vocab(vocab)
    return vocab


def _validate_od_vocab(vocab: dict[str, int]) -> None:
    """Require fixed A1 specials and a flat, contiguous uint16 token mapping."""
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("OD vocab must be a non-empty object")
    for token, expected in zip(SPECIAL_TOKENS, range(len(SPECIAL_TOKENS))):
        value = vocab.get(token)
        if (isinstance(value, bool) or not isinstance(value, int)
                or value != expected):
            raise ValueError(
                f"OD vocab requires {token}={expected}, got {value!r}"
            )
    ids = []
    for token, value in vocab.items():
        if not isinstance(token, str):
            raise ValueError(f"OD vocab token is not a string: {token!r}")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"OD vocab has invalid ID {value!r} for {token!r}")
        ids.append(value)
    if len(set(ids)) != len(ids):
        raise ValueError("OD vocab token IDs must be unique")
    if sorted(ids) != list(range(len(vocab))):
        raise ValueError("OD vocab token IDs must be contiguous from zero")
    if len(vocab) > UINT16_VOCAB_MAX:
        raise ValueError("OD vocab exceeds the uint16 token interface")


def complete_option_roles_vocab(vocab: dict[str, int],
                                k_max: int = K_MAX) -> dict[str, int]:
    """Reuse a compatible supplied vocab or append only missing role tokens."""
    _validate_od_vocab(vocab)
    completed = dict(vocab)
    for token in option_role_tokens(k_max):
        if token in completed:
            continue
        if len(completed) >= UINT16_VOCAB_MAX:
            raise ValueError("OD vocab has no uint16 ID available for role tokens")
        completed[token] = len(completed)
    _validate_od_vocab(completed)
    return completed


def _token_rank_hash(token: str) -> str:
    """Pre-registered BLAKE2b-128 tie-break from evals/od-measure."""
    return hashlib.blake2b(token.encode("utf-8"), digest_size=16).hexdigest()


def _validate_token_counts(counts: dict[str, int]) -> None:
    if not isinstance(counts, dict):
        raise ValueError("OD token counts must be an object")
    for token, count in counts.items():
        if not isinstance(token, str):
            raise ValueError(f"OD token count key is not a string: {token!r}")
        # Special spellings are accepted only so a producer can include them;
        # expansion skips them because every supplied vocab already contains them.
        if token not in SPECIAL_TOKENS and tokenize(token) != [token]:
            raise ValueError(
                f"OD token count key is not one tokenizer token: {token!r}"
            )
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(
                f"OD token count for {token!r} must be a positive integer"
            )


def load_token_counts_json(
        path: str | Path, *, require_structured: bool = False
) -> tuple[dict[str, int], dict]:
    """Load token counts with duplicate-key and provenance validation.

    Plain {token: count} objects are synthetic controls only. Structured
    manifests require both source_data_sha256 and source_rows; real-OD callers
    must set require_structured. Empty counts never silently degrade expansion.
    Count files can contain token strings and must remain in ignored storage.
    """
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle, object_pairs_hook=_json_object_without_duplicate_keys)
    provenance = {}
    structured = isinstance(payload, dict) and isinstance(payload.get("counts"), dict)
    if structured:
        allowed = {"schema", "source_data_sha256", "source_rows", "counts"}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"OD token-count manifest unknown fields: {unknown}")
        if payload.get("schema") != "od-token-counts-v1":
            raise ValueError("OD token-count manifest requires schema od-token-counts-v1")
        if "source_data_sha256" not in payload or "source_rows" not in payload:
            raise ValueError(
                "OD token-count manifest requires source_data_sha256 and source_rows"
            )
        counts = payload["counts"]
        source_sha = payload["source_data_sha256"]
        if (not isinstance(source_sha, str)
                or re.fullmatch(r"[0-9a-f]{64}", source_sha) is None):
            raise ValueError("OD token-count source_data_sha256 is malformed")
        source_rows = payload["source_rows"]
        if (isinstance(source_rows, bool) or not isinstance(source_rows, int)
                or source_rows < 0):
            raise ValueError("OD token-count source_rows must be a non-negative integer")
        provenance = {
            "structured": True,
            "source_data_sha256": source_sha,
            "source_rows": source_rows,
        }
    else:
        if require_structured:
            raise ValueError(
                "OD real-OD token counts require a structured manifest with "
                "source_data_sha256 and source_rows"
            )
        counts = payload
    _validate_token_counts(counts)
    if not counts:
        raise ValueError("OD token counts must not be empty")
    return dict(counts), provenance


def expand_vocab(supplied: dict[str, int], counts: dict[str, int],
                 target_size: int) -> dict[str, int]:
    """Append ranked tokens without remapping any supplied token ID.

    Ordering is item-order-independent: descending occurrence count, then
    ascending BLAKE2b-128 token hash (token spelling breaks a hash collision).
    Existing IDs and specials 0..4 are untouched. Candidate exhaustion may
    produce a vocab smaller than target_size; uint16 overflow never does.
    """
    _validate_od_vocab(supplied)
    _validate_token_counts(counts)
    if (isinstance(target_size, bool) or not isinstance(target_size, int)
            or not (len(supplied) <= target_size <= UINT16_VOCAB_MAX)):
        raise ValueError(
            f"OD vocab target must be in [{len(supplied)}, {UINT16_VOCAB_MAX}], "
            f"got {target_size!r}"
        )
    ranked = sorted(
        ((token, count) for token, count in counts.items() if token not in supplied),
        key=lambda item: (-item[1], _token_rank_hash(item[0]), item[0]),
    )
    expanded = dict(supplied)
    for token, _ in ranked[:target_size - len(expanded)]:
        expanded[token] = len(expanded)
    _validate_od_vocab(expanded)
    return expanded


def vocab_coverage_report(counts: dict[str, int], vocab: dict[str, int]) -> dict:
    """Return aggregate-only occurrence/unique coverage; emit no token strings."""
    _validate_token_counts(counts)
    _validate_od_vocab(vocab)
    total_occurrences = sum(counts.values())
    total_unique = len(counts)
    covered_occurrences = sum(
        count for token, count in counts.items() if token in vocab)
    covered_unique = sum(1 for token in counts if token in vocab)
    oov_occurrences = total_occurrences - covered_occurrences
    oov_unique = total_unique - covered_unique
    return {
        "token_occurrences": total_occurrences,
        "unique_tokens": total_unique,
        "covered_occurrences": covered_occurrences,
        "covered_unique_tokens": covered_unique,
        "oov_occurrences": oov_occurrences,
        "oov_unique_tokens": oov_unique,
        "occurrence_coverage": (
            covered_occurrences / total_occurrences if total_occurrences else 0.0
        ),
        "unique_coverage": covered_unique / total_unique if total_unique else 0.0,
        "occurrence_oov": oov_occurrences / total_occurrences if total_occurrences else 0.0,
        "unique_oov": oov_unique / total_unique if total_unique else 0.0,
    }


def _count_binding_report(supplied: dict[str, int],
                          actual: dict[str, int]) -> dict:
    """Compare count provenance with actual item text using counts only.

    Extra supplied tokens are allowed for superset vocab construction and are
    reported separately. Every actual token must be present with its exact
    count before full-coverage mode can succeed.
    """
    _validate_token_counts(supplied)
    _validate_token_counts(actual)
    content = {token: count for token, count in supplied.items()
               if token not in SPECIAL_TOKENS}
    missing = set(actual) - set(content)
    extra = set(content) - set(actual)
    mismatched = {token for token in set(actual) & set(content)
                  if actual[token] != content[token]}
    return {
        "actual_count_match": not missing and not mismatched,
        "exact_manifest_match": not missing and not mismatched and not extra,
        "missing_unique_tokens": len(missing),
        "missing_occurrences": sum(actual[token] for token in missing),
        "count_mismatched_unique_tokens": len(mismatched),
        "count_mismatch_occurrences": sum(
            abs(actual[token] - content[token]) for token in mismatched),
        "extra_unique_tokens": len(extra),
        "extra_occurrences": sum(content[token] for token in extra),
        "special_count_entries_ignored": len(supplied) - len(content),
    }


def _vocab_json_bytes(vocab: dict[str, int]) -> bytes:
    """Canonical bytes for new-mode vocab output and its provenance hash."""
    return json.dumps(vocab, ensure_ascii=False).encode("utf-8")


def _validate_ascii_numeric_ids(roles: dict, vocab: dict[str, int]) -> None:
    """Do not inherit Unicode-aware numeric recognition from a parent validator."""
    expected = sorted(
        token_id for token, token_id in vocab.items()
        if token in ("-", ".") or _ASCII_NUMERIC_RE.fullmatch(token)
    )
    if not isinstance(roles, dict) or roles.get("numeric_value_ids") != expected:
        raise ValueError(
            "OD numeric_value_ids must contain only '-', '.', and ASCII [0-9]+ tokens"
        )


def build_option_roles(vocab: dict[str, int], k_max: int = K_MAX) -> dict:
    """Build and validate the exact phase-1 generator role contract for OD."""
    _validate_od_vocab(vocab)
    try:
        roles = _phase1_gen().build_option_roles(vocab, k_max)
        _phase1_gen().validate_option_roles(roles, vocab, k_max)
        _validate_ascii_numeric_ids(roles, vocab)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"OD option_roles validation failed: {exc}") from exc
    return roles


def validate_option_roles(roles: dict, vocab: dict[str, int],
                          k_max: int = K_MAX) -> bool:
    """Fail closed on hand-edited OD roles using the generator validator."""
    _validate_od_vocab(vocab)
    try:
        _phase1_gen().validate_option_roles(roles, vocab, k_max)
        _validate_ascii_numeric_ids(roles, vocab)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"OD option_roles validation failed: {exc}") from exc
    return True


def validate_metadata(meta: dict, vocab: dict[str, int],
                      k_max: int = K_MAX) -> bool:
    """Validate root special IDs/counts and the complete OD role image."""
    if not isinstance(meta, dict):
        raise ValueError("OD meta.json root must be an object")
    _validate_od_vocab(vocab)
    expected = {
        "vocab_size": len(vocab),
        "k_max": k_max,
        "pad_id": PAD_ID,
        "unk_id": UNK_ID,
        "cls_id": CLS_ID,
        "sep_id": SEP_ID,
        "decide_id": DECIDE_ID,
    }
    for field, expected_value in expected.items():
        value = meta.get(field)
        if (isinstance(value, bool) or not isinstance(value, int)
                or value != expected_value):
            raise ValueError(
                f"OD meta field {field}={value!r}, expected {expected_value!r}"
            )
    max_seq_len = meta.get("max_seq_len")
    if (isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int)
            or not (1 <= max_seq_len <= MAX_SEQ_LEN_LIMIT)):
        raise ValueError(f"OD meta max_seq_len is invalid: {max_seq_len!r}")
    if "option_roles" not in meta:
        raise ValueError("OD meta missing required option_roles")
    validate_option_roles(meta["option_roles"], vocab, k_max)
    roles = meta["option_roles"]
    for role_field, root_field in (("vocab_size", "vocab_size"),
                                   ("sep_id", "sep_id"),
                                   ("decide_id", "decide_id")):
        if roles[role_field] != meta[root_field]:
            raise ValueError(
                f"OD meta {root_field} does not match option_roles.{role_field}"
            )
    return True


def build_metadata(split_meta: dict, vocab: dict[str, int],
                   k_max: int = K_MAX, roles: dict | None = None) -> dict:
    """Add complete root and generator-compatible role metadata to split stats."""
    if not isinstance(split_meta, dict):
        raise ValueError("OD split metadata must be an object")
    k_max = _checked_k_max(k_max)
    _validate_od_vocab(vocab)
    meta = dict(split_meta)
    meta.update({
        "vocab_size": len(vocab),
        "k_max": k_max,
        "pad_id": PAD_ID,
        "unk_id": UNK_ID,
        "cls_id": CLS_ID,
        "sep_id": SEP_ID,
        "decide_id": DECIDE_ID,
        "option_roles": roles if roles is not None else build_option_roles(vocab, k_max),
    })
    validate_metadata(meta, vocab, k_max)
    return meta


def _main_new_mode(args: argparse.Namespace, items: list[dict]) -> int:
    """Safe opt-in expansion/P1 path; legacy main remains byte-compatible."""
    require_structured = getattr(args, "require_structured_manifest", False)
    k_max = _checked_k_max(getattr(args, "k_max", K_MAX))
    if not (1 <= args.max_seq_len <= MAX_SEQ_LEN_LIMIT):
        raise ValueError(f"invalid --max-seq-len {args.max_seq_len}")
    items_sha256 = hashlib.sha256(Path(args.items).read_bytes()).hexdigest()
    if args.vocab:
        base_vocab_bytes = Path(args.vocab).read_bytes()
        base_vocab = load_vocab_json(args.vocab)
    elif args.expand_counts is not None:
        base_vocab = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
        base_vocab_bytes = _vocab_json_bytes(base_vocab)
    else:
        base_vocab = build_vocab(
            items, include_option_roles=args.emit_option_roles, k_max=k_max)
        base_vocab_bytes = _vocab_json_bytes(base_vocab)

    vocab = dict(base_vocab)
    counts = None
    actual_counts = None
    count_binding = None
    counts_provenance = {}
    source_sha = None
    source_rows = None
    source_provenance_verified = False
    counts_sha256 = None
    content_expanded_vocab_size = None
    if args.expand_counts is not None:
        counts, counts_provenance = load_token_counts_json(
            args.expand_counts, require_structured=require_structured)
        counts_sha256 = hashlib.sha256(
            Path(args.expand_counts).read_bytes()).hexdigest()
        source_sha = counts_provenance.get("source_data_sha256")
        if source_sha is not None and source_sha != items_sha256:
            raise ValueError(
                "OD token-count source_data_sha256 does not match items")
        source_rows = counts_provenance.get("source_rows")
        if source_rows is not None and source_rows != len(items):
            raise ValueError("OD token-count source_rows does not match items")
        actual_counts = _counts_from_items(items)
        count_binding = _count_binding_report(counts, actual_counts)
        if args.require_full_coverage and not count_binding["actual_count_match"]:
            raise ValueError(
                "OD token counts do not match actual item text: "
                f"{count_binding['missing_unique_tokens']} missing unique tokens "
                "and "
                f"{count_binding['count_mismatched_unique_tokens']} "
                "count-mismatched unique tokens"
            )
        vocab = expand_vocab(vocab, counts, args.vocab_target)
        content_expanded_vocab_size = len(vocab)

    roles = None
    if args.emit_option_roles:
        # Contract order: supplied vocab -> ranked expansion -> missing roles.
        vocab = complete_option_roles_vocab(vocab, k_max)
        roles = build_option_roles(vocab, k_max)
    coverage = None
    supplied_coverage = None
    if counts is not None:
        coverage = vocab_coverage_report(actual_counts, vocab)
        supplied_coverage = vocab_coverage_report(counts, vocab)
        if args.require_full_coverage and coverage["oov_unique_tokens"]:
            raise ValueError(
                "OD expanded vocab full-coverage requirement failed for actual "
                f"item text: {coverage['oov_unique_tokens']} unique tokens and "
                f"{coverage['oov_occurrences']} occurrences remain OOV"
            )
        source_provenance_verified = bool(
            counts_provenance.get("structured", False)
            and source_sha == items_sha256
            and source_rows == len(items)
            and count_binding["actual_count_match"]
            and coverage["oov_unique_tokens"] == 0
            and coverage["oov_occurrences"] == 0
        )
        if require_structured and not source_provenance_verified:
            raise ValueError(
                "OD real-OD structured manifest, counts, or actual coverage "
                "is not verified"
            )

    meta = build_split(
        items, vocab, args.max_seq_len, args.split, args.out,
        validate_k_bounds=args.emit_option_roles,
        p1_truncation=args.p1_truncate,
        validate_verbatim=args.emit_option_roles,
        emit_format_report=True,
        k_max=k_max,
        eval_only=args.eval_only,
    )
    split_report = meta.pop("format_report")
    if roles is not None:
        meta = build_metadata(meta, vocab, k_max=k_max, roles=roles)
    else:
        meta["vocab_size"] = len(vocab)
        meta["k_max"] = k_max
        meta["pad_id"] = PAD_ID
        meta["decide_id"] = DECIDE_ID

    out = Path(args.out)
    vocab_bytes = _vocab_json_bytes(vocab)
    (out / "vocab.json").write_bytes(vocab_bytes)
    output_vocab_sha256 = hashlib.sha256(vocab_bytes).hexdigest()
    report = {
        "schema": "od-format-report-v1",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "items_sha256": items_sha256,
        "source_data_sha256": source_sha if source_provenance_verified else None,
        "source_rows": source_rows if source_provenance_verified else None,
        "source_provenance_verified": source_provenance_verified,
        "base_vocab_sha256": hashlib.sha256(base_vocab_bytes).hexdigest(),
        "base_vocab_size": len(base_vocab),
        "output_vocab_sha256": output_vocab_sha256,
        "output_vocab_size": len(vocab),
        "append_count": len(vocab) - len(base_vocab),
        "counts_sha256": counts_sha256,
        "vocab_target": args.vocab_target,
        "content_expanded_vocab_size": content_expanded_vocab_size,
        "coverage": coverage,
        "supplied_count_coverage": supplied_coverage,
        "count_binding": count_binding,
        "split": split_report,
    }
    if args.expand_counts is not None:
        report["expanded_vocab_sha256"] = output_vocab_sha256
        report["expanded_vocab_size"] = len(vocab)
    with open(out / "format_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    with open(out / "meta.json", "w") as handle:
        json.dump(meta, handle, indent=2)
    print(f"built {meta['num_examples']} examples, vocab={len(vocab)}, "
          f"len=[{meta['min_observed_len']},{meta['max_observed_len']}]",
          file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, help="items JSONL path")
    parser.add_argument("--out", required=True, help="output data directory")
    parser.add_argument("--vocab", help="existing vocab.json (else built from items)")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--split", default="val")
    parser.add_argument("--emit-option-roles", action="store_true",
                        help="emit role-complete vocab and option_roles metadata")
    parser.add_argument("--expand-counts",
                        help="token-count JSON for ranked vocab expansion")
    parser.add_argument("--vocab-target", type=int,
                        help="target size before missing role-token append")
    parser.add_argument("--require-full-coverage", action="store_true",
                        help="fail if any actual item token remains OOV after expansion")
    parser.add_argument("--require-structured-manifest", "--real-od",
                        dest="require_structured_manifest", action="store_true",
                        help=("require structured source, actual-count, and "
                              "zero-OOV verification (real-OD gate)"))
    parser.add_argument("--p1-truncate", action="store_true",
                        help="keep state prefix; preserve instructions/options/specials")
    parser.add_argument("--eval-only", action="store_true",
                        help="write only tokens/len/K; never compute or write target/outcome files")
    parser.add_argument("--k-max", type=int, default=K_MAX,
                        help=("readout head width / target row width "
                              f"(default {K_MAX}; cap {K_MAX_MODEL_CAP} per "
                              "src/model.h kOptionPoolMaxK; 16 unlocks K>8 rows)"))
    args = parser.parse_args()
    if args.expand_counts is not None and not args.expand_counts.strip():
        parser.error("--expand-counts must not be empty")
    new_mode = args.expand_counts is not None or args.p1_truncate
    if args.expand_counts is not None and not args.emit_option_roles:
        parser.error("--expand-counts requires --emit-option-roles")
    if args.expand_counts is not None and args.vocab_target is None:
        parser.error("--expand-counts requires --vocab-target")
    if args.expand_counts is None and args.vocab_target is not None:
        parser.error("--vocab-target requires --expand-counts")
    if args.require_full_coverage and args.expand_counts is None:
        parser.error("--require-full-coverage requires --expand-counts")
    if args.require_structured_manifest and args.expand_counts is None:
        parser.error("--require-structured-manifest/--real-od requires --expand-counts")

    items = []
    with open(args.items) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    if new_mode:
        return _main_new_mode(args, items)

    k_max = _checked_k_max(args.k_max)
    if args.vocab:
        if args.emit_option_roles:
            vocab = load_vocab_json(args.vocab)
        else:
            # Legacy default: retain json.load and do not write vocab.json.
            with open(args.vocab) as f:
                vocab = json.load(f)
    else:
        vocab = build_vocab(items, include_option_roles=args.emit_option_roles,
                            k_max=k_max)
        if not args.emit_option_roles:
            # Legacy default: this write occurs before build_split creates out.
            with open(Path(args.out) / "vocab.json", "w") as f:
                json.dump(vocab, f)

    if args.emit_option_roles:
        if not (1 <= args.max_seq_len <= MAX_SEQ_LEN_LIMIT):
            raise ValueError(f"invalid --max-seq-len {args.max_seq_len}")
        vocab = complete_option_roles_vocab(vocab, k_max)
        roles = build_option_roles(vocab, k_max)
        for item in items:
            validate_a1_state_for_option_roles(item, k_max=k_max)
        meta = build_split(items, vocab, args.max_seq_len, args.split, args.out,
                           validate_k_bounds=True, k_max=k_max,
                           eval_only=args.eval_only)
        meta = build_metadata(meta, vocab, k_max=k_max, roles=roles)
        with open(Path(args.out) / "vocab.json", "w", encoding="utf-8") as f:
            # Raw UTF-8 keeps token spellings aligned with the minimal C++ JSON
            # parser, which replaces non-ASCII \u escapes with '?'.
            json.dump(vocab, f, ensure_ascii=False)
    else:
        # Keep the legacy metadata fields, insertion order, and K behavior.
        meta = build_split(items, vocab, args.max_seq_len, args.split, args.out,
                           k_max=k_max, eval_only=args.eval_only)
        meta["vocab_size"] = len(vocab)
        meta["k_max"] = k_max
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
