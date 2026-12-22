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
  meta.json            legacy fields by default; --emit-option-roles adds root
                       special IDs and generator-compatible option_roles
  vocab.json           newly built vocab only by default; always emitted with
                       --emit-option-roles, including --vocab input

Opt-in mode appends missing role tokens without remapping existing IDs. A1 tokens
are not rewritten: option lines remain after the first SEP and use <id>: <description>.
The opt-in CLI rejects option-like pre-SEP state candidates before writing output.
Accepted ordinary rows use the [DECIDE] fallback. Default mode and direct calls to
format_a1_tokens() do not add this guard. No universal A1 activation or legacy-A1
safety is claimed.

Usage:
  python3 evals/od-adapter/format.py --items items.jsonl --out data/ \
      --vocab vocab.json --max-seq-len 1024

Oracle tests use SYNTHETIC items only and release no OD data. Opt-in role-token
append is eval metadata only. The code is generic — it processes any item
matching the OD schema.
"""

from __future__ import annotations

import argparse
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
OPTION_ROLE_TOKENS = ("option", ":", "-", ".",
                      *(str(k) for k in range(1, K_MAX + 1)))
OPTION_NUMBER_TOKENS = frozenset(str(k) for k in range(1, K_MAX + 1))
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


def validate_a1_state_for_option_roles(item: dict) -> None:
    """Reject pre-SEP header candidates instead of risking silent pooled activation.

    Role-complete producers call this before writing output. Plain prose and all
    text after the first SEP retain the ordinary A1 [DECIDE] fallback path.
    """
    tokens = tokenize(state_text(item["state"]))
    for index, token in enumerate(tokens):
        if token != "option":
            continue
        next_token = tokens[index + 1] if index + 1 < len(tokens) else None
        after_next = tokens[index + 2] if index + 2 < len(tokens) else None
        candidate = (next_token == ":" or next_token in OPTION_NUMBER_TOKENS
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
                validate_k_bounds: bool = False) -> dict:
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
        validate_k_bounds: when True, also reject option-like pre-SEP state prose
                 before formatting. Role-complete producers must keep this enabled;
                 legacy default output leaves it False for byte compatibility.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n = len(items)
    k_max = K_MAX  # model readout head width
    tokens = []
    lens = []
    ks = []
    all_targets = []
    all_outcomes = []

    for idx, item in enumerate(items):
        if validate_k_bounds:
            validate_a1_state_for_option_roles(item)
        ids, valid_len = format_a1_tokens(item, vocab, max_seq_len)
        tokens.extend(ids)
        lens.append(valid_len)
        k = len(options(item["question"]))
        if validate_k_bounds and not (1 <= k <= k_max):
            raise ValueError(
                f"item {item.get('id', idx)}: K={k} outside [1, {k_max}]"
            )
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


def build_vocab(items: list[dict], extra_specials: list[str] | None = None,
                include_option_roles: bool = False) -> dict[str, int]:
    """Build a vocab from items' text content. Special tokens get IDs 0-4.

    The default preserves the legacy vocab. Opt-in role emission appends missing
    role tokens in fixed order after content and extra specials without remapping
    existing IDs.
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
        for tok in OPTION_ROLE_TOKENS:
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
    if len(vocab) > 65536:
        raise ValueError("OD vocab exceeds the uint16 token interface")


def complete_option_roles_vocab(vocab: dict[str, int]) -> dict[str, int]:
    """Reuse a compatible supplied vocab or append only missing role tokens."""
    _validate_od_vocab(vocab)
    completed = dict(vocab)
    for token in OPTION_ROLE_TOKENS:
        if token in completed:
            continue
        if len(completed) >= 65536:
            raise ValueError("OD vocab has no uint16 ID available for role tokens")
        completed[token] = len(completed)
    _validate_od_vocab(completed)
    return completed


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
            or not (1 <= max_seq_len <= 65535)):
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, help="items JSONL path")
    parser.add_argument("--out", required=True, help="output data directory")
    parser.add_argument("--vocab", help="existing vocab.json (else built from items)")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--split", default="val")
    parser.add_argument("--emit-option-roles", action="store_true",
                        help="emit role-complete vocab and option_roles metadata")
    args = parser.parse_args()

    items = []
    with open(args.items) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    if args.vocab:
        if args.emit_option_roles:
            vocab = load_vocab_json(args.vocab)
        else:
            # Legacy default: retain json.load and do not write vocab.json.
            with open(args.vocab) as f:
                vocab = json.load(f)
    else:
        vocab = build_vocab(items, include_option_roles=args.emit_option_roles)
        if not args.emit_option_roles:
            # Legacy default: this write occurs before build_split creates out.
            with open(Path(args.out) / "vocab.json", "w") as f:
                json.dump(vocab, f)

    if args.emit_option_roles:
        if not (1 <= args.max_seq_len <= 65535):
            raise ValueError(f"invalid --max-seq-len {args.max_seq_len}")
        vocab = complete_option_roles_vocab(vocab)
        roles = build_option_roles(vocab)
        for item in items:
            validate_a1_state_for_option_roles(item)
        meta = build_split(items, vocab, args.max_seq_len, args.split, args.out,
                           validate_k_bounds=True)
        meta = build_metadata(meta, vocab, roles=roles)
        with open(Path(args.out) / "vocab.json", "w", encoding="utf-8") as f:
            # Raw UTF-8 keeps token spellings aligned with the minimal C++ JSON
            # parser, which replaces non-ASCII \u escapes with '?'.
            json.dump(vocab, f, ensure_ascii=False)
    else:
        # Keep the legacy metadata fields, insertion order, and K behavior.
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
