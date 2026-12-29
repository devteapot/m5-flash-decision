#!/usr/bin/env python3
"""line3_eval_pack.py — Line-3 (V16645) LM eval-pack builder (CPU-only,
eval-only; pod-eval-line3 seat). NO submit/GPU/Modal authority.

Adapts the proven Line-2 official eval pack builder (tools/line2_eval_pack.py
at eval HEAD b7456f4, ruling a730b5af…) to the Line-3 arm per
LINE3-EVAL-HARNESS-PREP.md (sha 5c00124a…): same A1 row format, same
fail-closed row math VERBATIM, same exact four-file pack contract
(meta.json, byte-verbatim vocab.json, {split}_tokens.bin uint16-LE
[N*T] PAD-right, {split}_len.bin int32-LE [N]), row map outside the pack
dir, aggregate-only reports mode 0600 O_EXCL, pack dir 0700.

Line-3 identity (pins RECEIVED, verified fail-closed in real mode):
  vocab 2bdb3d88… (V=16645), role image 87aad0be…, tokenizer module
  27f45e0d… (same module as Line-2), arm meta = Line-3 training pack
  train-shard-000/meta.json (max_seq_len=1024, lm_mode_required=1),
  formatter files byte-identical to the Line-2 official eval HEAD,
  score.py 478d14ae… (hashed only; never invoked here).
  Architecture context: d512/H16/L4/ff2048, params 31,540,736, eval
  FP32 batch 1 lm_mode 1 (runner 2106308f is dimension-agnostic; dims
  arrive via argv at device-run time).

DELIBERATELY NOT hardcoded (fail-closed argv inputs instead — no invented
pins): the Line-3 eval T (OD census on the Line-3 vocab pending,
LINE3-EVAL-HARNESS-PREP §2), the eval item list (census output; real mode
requires --items), full-population aggregate expectations (census pending;
real mode reports DERIVED aggregates), the Line-3 checkpoint (baseline job
927bd63f running; optional --checkpoint is header-parsed and recorded
as-computed), and any lead ruling/GO. Strict no-truncation is enforced
structurally: any row with valid_len > argv T aborts before any write;
argv T, pack meta T, token-array T, and max valid len must agree.

Extrapolation disclosure label is DERIVED from argv T vs trained max T
(LINE3_T<T>_EXTRAPOLATION_DISCLOSED when T > trained max T, else
LINE3_T<T>_NO_EXTRAPOLATION) — never a copied Line-2 label.

Usage (real inputs; authorized CPU prep only, NO submit):
  python3 tools/line3_eval_pack.py --eval-T <T> --items <census-items.jsonl> \
      [--source <opendecisions.jsonl>] [--checkpoint <ckpt.bin>] \
      --out-dir <pack> --report <json> [--probe-pack --row-map <json>]

Synthetic/host-test mode (no pin verification, no real OD):
  python3 tools/line3_eval_pack.py --synthetic --eval-T <T> --items <jsonl> \
      --vocab <vocab.json> --arm-meta <meta.json> --word-level \
      --out-dir <pack> --report <json> [--probe-pack --row-map <json> \
      --probe-first-pinned <k> --probe-trained-max-t <t>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C

SCHEMA_REPORT = "pod-eval-line3-eval-pack-v1"
SCHEMA_ROW_MAP = "pod-eval-line3-probe-row-map-v1"
PROBE_FIRST_PINNED_ROWS = 32   # Line-2 pattern; free in --synthetic mode


class PackBuildError(C.Line3EvalError):
    """Fail-closed build abort (aggregate-only messages)."""

    def __init__(self, category: str, row_index: int | None = None,
                 detail: str | None = None):
        self.category = category
        self.row_index = row_index
        message = f"PACK_BUILD_ABORT category={category}"
        if row_index is not None:
            message += f" row_index={row_index}"
        if detail is not None:
            message += f" detail={detail}"
        super().__init__(message)


# ---------------------------------------------------------------------------
# Span / position helpers (VERBATIM semantics from the Line-2 builder)
# ---------------------------------------------------------------------------

def span_scorability(item: dict, ids: list[int], valid_len: int,
                     spans: list[list[int]], pad_id: int) -> tuple[bool, str | None]:
    if len(spans) != len(item["labels"]):
        return False, "count_ne_labels"
    for ds, de in spans:
        if de - ds < 1:
            return False, "empty_span"
        if ds - 1 < 0 or de - 2 > valid_len - 2:
            return False, "out_of_range"
        for t in range(ds - 1, de - 1):
            if ids[t + 1] == pad_id:
                return False, "pad_gold"
    return True, None


def scoring_positions(span: list[int], valid_len: int) -> list[int]:
    ds, de = span
    if not (0 <= ds < de <= valid_len) or de - ds < 1:
        raise ValueError("invalid scoring span")
    positions = list(range(ds - 1, de - 1))
    if not positions or positions[0] < 0 or positions[-1] > valid_len - 2:
        raise ValueError("scoring positions outside predictable range")
    return positions


def length_stats(values: list[int]) -> dict:
    if not values:
        return {"n": 0}
    ordered = sorted(values)

    def pct(q: float) -> int:
        return ordered[min(len(ordered) - 1, int(q * len(ordered)))]

    return {
        "n": len(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "p50": pct(0.50),
        "p99": pct(0.99),
    }


# ---------------------------------------------------------------------------
# Row construction (fail-closed; fmt/fnl/tok injected for testability)
# ---------------------------------------------------------------------------

def encode_regions(item: dict, fmt, tok) -> dict:
    """Manual exact-length region build with expected-ID cross-check.

    Disjoint regions: state / instructions / option_id / option_colon /
    option_description. Returns the expected full A1 ID sequence and its
    manual length; no truncation anywhere.
    """
    state_ids = list(tok.encode_text(fmt.state_text(item["state"])))
    instruction_ids = list(tok.encode_text(str(item["question"]["instructions"])))
    regions = {
        "state": state_ids,
        "instructions": instruction_ids,
        "option_id": [],
        "option_colon": [],
        "option_description": [],
    }
    option_lines = []
    for opt in fmt.options(item["question"]):
        prefix = f"{opt['id']}: "
        if not opt["description"].startswith(prefix):
            raise ValueError("option prefix mismatch")
        description_text = opt["description"][len(prefix):]
        line_ids = list(tok.encode_text(opt["description"]))
        id_ids = list(tok.encode_text(str(opt["id"])))
        description_ids = list(tok.encode_text(description_text))
        if len(line_ids) != len(id_ids) + 1 + len(description_ids):
            raise ValueError("option region decomposition mismatch")
        colon_id = line_ids[len(id_ids)]
        if line_ids != id_ids + [colon_id] + description_ids:
            raise ValueError("option region byte mismatch")
        regions["option_id"].extend(id_ids)
        regions["option_colon"].append(colon_id)
        regions["option_description"].extend(description_ids)
        option_lines.append(line_ids)
    expected = [fmt.CLS_ID, *state_ids, fmt.SEP_ID, *instruction_ids, fmt.SEP_ID]
    for line_ids in option_lines:
        expected.extend(line_ids)
        expected.append(fmt.SEP_ID)
    expected.append(fmt.DECIDE_ID)
    return {"regions": regions, "expected_ids": expected,
            "manual_len": len(expected)}


def unk_by_region(regions: dict[str, list[int]], unk_id: int) -> dict:
    return {
        name: {"tokens": len(ids), "unk": sum(t == unk_id for t in ids)}
        for name, ids in sorted(regions.items())
    }


def build_full_row_record(item: dict, index: int, fmt, fnl, tok, roles: dict,
                          unk_id: int, pad_id: int) -> dict:
    """Phase-1 exact manual-length row build. Fail-closed on ANY defect."""
    try:
        encoded = encode_regions(item, fmt, tok)
    except (ValueError, KeyError, TypeError):
        raise PackBuildError("encode_or_region_error", row_index=index)
    manual_len = encoded["manual_len"]
    if manual_len > fmt.MAX_SEQ_LEN_LIMIT:
        raise PackBuildError("over_formatter_limit", row_index=index)
    try:
        fnl.validate_state_guard(item, tok)
    except ValueError:
        raise PackBuildError("base_guard_reject", row_index=index)
    try:
        reference_ok = bool(fnl.reference_row_mask(item, tok, roles))
    except ValueError:
        raise PackBuildError("reference_guard_error", row_index=index)
    if not reference_ok:
        raise PackBuildError("reference_guard_reject", row_index=index)
    try:
        ids, valid_len = fnl.format_a1_row(item, tok, manual_len)
    except ValueError:
        raise PackBuildError("full_row_build_error", row_index=index)
    if valid_len != manual_len or ids[:valid_len] != encoded["expected_ids"]:
        raise PackBuildError("builder_manual_mismatch", row_index=index)
    valid_ids = list(ids[:valid_len])
    try:
        fnl.validate_piece_spans(valid_ids, valid_len, roles)
    except ValueError:
        raise PackBuildError("piece_guard_reject", row_index=index)
    try:
        intersection_ok = bool(
            fnl.intersection_row_mask(item, tok, valid_ids, valid_len, roles))
    except ValueError:
        raise PackBuildError("intersection_guard_error", row_index=index)
    if not intersection_ok:
        raise PackBuildError("intersection_guard_reject", row_index=index)
    try:
        spans = fnl.a1_option_spans(item, tok, valid_ids, valid_len, roles)
    except ValueError:
        raise PackBuildError("span_extract_error", row_index=index)
    description_spans = [list(s["description_span"]) for s in spans]
    full_line_spans = [list(s["line_span"]) for s in spans]
    ok, category = span_scorability(
        item, valid_ids, valid_len, description_spans, pad_id)
    if not ok:
        raise PackBuildError(f"span_not_scorable_{category}", row_index=index)
    try:
        for span in description_spans:
            scoring_positions(span, valid_len)
        for span in full_line_spans:
            scoring_positions(span, valid_len)
    except ValueError:
        raise PackBuildError("scoring_position_error", row_index=index)
    k = len(fmt.options(item["question"]))
    if not (1 <= k <= fmt.K_MAX):
        raise PackBuildError("k_bounds", row_index=index)
    if len(spans) != k:
        raise PackBuildError("span_count_mismatch", row_index=index)
    unk_valid = sum(t == unk_id for t in valid_ids)
    description_unk = sum(
        valid_ids[ds:de].count(unk_id) for ds, de in description_spans)
    region_unk = sum(
        v["unk"] for v in unk_by_region(encoded["regions"], unk_id).values())
    if region_unk != unk_valid:
        raise PackBuildError("region_unk_accounting_mismatch", row_index=index)
    # Ruling pattern: ZERO valid-region and description-gold UNK. UNK token
    # ID is 1; the UNK COUNT must be 0 — distinct values, never conflated.
    if description_unk:
        raise PackBuildError("unk_description_gold", row_index=index)
    if unk_valid:
        raise PackBuildError("unk_valid_region", row_index=index)
    return {
        "index": index,
        "valid_len": valid_len,
        "ids": valid_ids,
        "description_spans": description_spans,
        "full_line_spans": full_line_spans,
        "description_positions": sum(de - ds for ds, de in description_spans),
        "full_line_positions": sum(de - ds for ds, de in full_line_spans),
        "unk_valid": unk_valid,
        "description_unk": description_unk,
        "qtype": item["question"]["type"],
    }


def emit_row_at_t(record: dict, item: dict, eval_t: int, fmt, fnl, tok,
                  pad_id: int) -> list[int]:
    """Phase-2 rebuild at eval_t with mapping checks; returns a padded row of
    exactly eval_t tokens. Strict: any over-T row aborts; no truncation."""
    index = record["index"]
    valid_len = record["valid_len"]
    if valid_len > eval_t:
        raise PackBuildError("over_T_strict", row_index=index)
    try:
        ids, rebuilt_len = fnl.format_a1_row(item, tok, eval_t)
    except ValueError:
        raise PackBuildError("emit_build_error", row_index=index)
    if rebuilt_len != valid_len or list(ids[:valid_len]) != record["ids"]:
        raise PackBuildError("mapping_mismatch", row_index=index)
    if any(t != pad_id for t in ids[valid_len:]):
        raise PackBuildError("mapping_pad_right_mismatch", row_index=index)
    if len(ids) != eval_t:
        raise PackBuildError("row_width_mismatch", row_index=index)
    return list(ids)


# ---------------------------------------------------------------------------
# Aggregates, probe selection (VERBATIM semantics from the Line-2 builder)
# ---------------------------------------------------------------------------

def population_aggregates(records: list[dict], *, trained_max_t: int,
                          first_pinned: int) -> dict:
    lens = [r["valid_len"] for r in records]
    idxs = [r.get("index", i) for i, r in enumerate(records)]
    max_len = max(lens) if lens else 0
    longest = [idxs[i] for i, l in enumerate(lens) if l == max_len]
    over = [idxs[i] for i, l in enumerate(lens) if l > trained_max_t]
    first = idxs[:first_pinned]
    return {
        "rows": len(records),
        "valid_tokens": sum(lens),
        "predicted_positions": sum(l - 1 for l in lens),
        "description_positions": sum(r["description_positions"] for r in records),
        "full_line_positions": sum(r["full_line_positions"] for r in records),
        "max_valid_len": max_len,
        "max_valid_len_original_row_index": longest[0] if len(longest) == 1 else None,
        "max_valid_len_unique": len(longest) == 1,
        "unk_valid_region_tokens": sum(r["unk_valid"] for r in records),
        "unk_description_gold_tokens": sum(r["description_unk"] for r in records),
        "over_trained_T_rows": len(over),
        "beyond_trained_T_valid_token_positions": sum(
            l - trained_max_t for l in lens if l > trained_max_t),
        "beyond_valid_position_index_min": trained_max_t if over else None,
        "beyond_valid_position_index_max": (max_len - 1) if over else None,
        "first_pinned_max_valid_len": max(
            (lens[i] for i in first), default=None),
        "first_pinned_over_trained_T_count": sum(
            1 for i in first if lens[i] > trained_max_t),
    }


def select_probe_indices(valid_lens: list[int], *, trained_max_t: int,
                         first_pinned: int) -> dict:
    """Matched pad-invariance probe selection (Line-2 ruling pattern): union
    of all over-trained-T rows, the first `first_pinned` rows, and the unique
    longest row only if absent. Fail-closed on overlap, non-unique longest,
    and duplicate indices."""
    n = len(valid_lens)
    if first_pinned < 1 or first_pinned > n:
        raise PackBuildError("probe_first_pinned_out_of_range",
                             detail=f"first_pinned={first_pinned} rows={n}")
    over = [i for i, l in enumerate(valid_lens) if l > trained_max_t]
    first = list(range(first_pinned))
    overlap = sorted(set(over) & set(first))
    if overlap:
        raise PackBuildError("probe_first_pinned_over_T_overlap",
                             detail=f"count={len(overlap)}")
    max_len = max(valid_lens)
    longest = [i for i, l in enumerate(valid_lens) if l == max_len]
    if len(longest) != 1:
        raise PackBuildError("probe_longest_not_unique",
                             detail=f"count={len(longest)}")
    longest_index = longest[0]
    union_set = set(over) | set(first) | {longest_index}
    indices = sorted(union_set)
    if len(indices) != len(union_set):
        raise PackBuildError("probe_duplicate_indices")
    longest_added = longest_index not in (set(over) | set(first))
    return {
        "indices": indices,
        "over_trained_T": over,
        "first_pinned": first,
        "longest_index": longest_index,
        "longest_added": longest_added,
        "trained_max_t": trained_max_t,
        "first_pinned_count": first_pinned,
        "first_pinned_max_valid_len": max(valid_lens[i] for i in first),
        "first_pinned_over_trained_T_count": sum(
            1 for i in first if valid_lens[i] > trained_max_t),
    }


# ---------------------------------------------------------------------------
# Pack meta / pack dir write + verify (exact four-file contract)
# ---------------------------------------------------------------------------

def build_pack_meta(arm_meta: dict, *, vocab_sha256: str,
                    role_image_sha256: str, eval_t: int, num_examples: int,
                    split: str) -> dict:
    """Exact LM-pack meta contract. option_roles copied VERBATIM from the
    arm meta (deep copy via JSON round-trip). NO a1_pool_required."""
    if "option_roles" not in arm_meta:
        raise PackBuildError("arm_meta_missing_option_roles")
    roles_verbatim = json.loads(json.dumps(arm_meta["option_roles"]))
    meta = {
        "vocab_size": arm_meta.get("vocab_size"),
        "max_seq_len": eval_t,
        "k_max": arm_meta.get("k_max"),
        "pad_token": arm_meta.get("pad_token", arm_meta.get("pad_id", 0)),
        "sep_token": arm_meta.get("sep_token", arm_meta.get("sep_id", 3)),
        "decide_token": arm_meta.get("decide_token", arm_meta.get("decide_id", 4)),
        "unk_token": arm_meta.get("unk_token", arm_meta.get("unk_id", 1)),
        "lm_mode_required": 1,
        "option_roles": roles_verbatim,
        "vocab_sha256": vocab_sha256,
        "role_image_sha256": role_image_sha256,
        "num_examples": num_examples,
        "split": split,
    }
    if "a1_pool_required" in meta:
        raise PackBuildError("a1_pool_required_forbidden")
    return meta


def write_pack_dir(out_dir: Path, *, split: str, meta: dict,
                   vocab_bytes: bytes, padded_rows: list[list[int]],
                   valid_lens: list[int], eval_t: int) -> dict:
    """Write EXACTLY four files, mode 0600 O_EXCL, dir mode 0700."""
    out = Path(out_dir)
    if out.exists() and not out.is_dir():
        raise PackBuildError("out_dir_not_a_directory", detail=f"path={out}")
    out.mkdir(parents=True, exist_ok=True)
    existing = sorted(os.listdir(out))
    if existing:
        raise PackBuildError("out_dir_not_empty", detail=f"entries={len(existing)}")
    os.chmod(out, 0o700)
    n = len(padded_rows)
    if len(valid_lens) != n:
        raise PackBuildError("row_len_count_mismatch")
    tokens_buf = bytearray()
    for i, row in enumerate(padded_rows):
        if len(row) != eval_t:
            raise PackBuildError("row_width_mismatch", row_index=i)
        if any(t < 0 or t > 0xFFFF for t in row):
            raise PackBuildError("token_id_out_of_uint16", row_index=i)
        tokens_buf += struct.pack(f"<{eval_t}H", *row)
    len_buf = struct.pack(f"<{n}i", *valid_lens)
    meta_bytes = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
    C.write_file_600_oxcl(out / "meta.json", meta_bytes)
    C.write_file_600_oxcl(out / "vocab.json", vocab_bytes)
    C.write_file_600_oxcl(out / f"{split}_tokens.bin", bytes(tokens_buf))
    C.write_file_600_oxcl(out / f"{split}_len.bin", len_buf)
    return {f: C.sha256_file(out / f) for f in sorted(os.listdir(out))}


def verify_pack_dir(out_dir: Path, *, split: str, eval_t: int,
                    num_examples: int, vocab_bytes: bytes, pad_id: int,
                    meta: dict) -> dict:
    """Post-write fail-closed integrity gate: exact file set, meta T == argv
    T, token-array T (from byte size) == argv T, max valid length <= argv T,
    byte-verbatim vocab, PAD-right on every row."""
    out = Path(out_dir)
    expected_files = sorted(
        ["meta.json", "vocab.json", f"{split}_tokens.bin", f"{split}_len.bin"])
    found = sorted(os.listdir(out))
    if found != expected_files:
        raise PackBuildError("pack_file_set_mismatch",
                             detail=f"found={len(found)} want=4")
    meta_on_disk = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    if meta_on_disk != meta:
        raise PackBuildError("meta_roundtrip_mismatch")
    if meta_on_disk.get("max_seq_len") != eval_t:
        raise PackBuildError("meta_T_mismatch")
    if meta_on_disk.get("lm_mode_required") != 1:
        raise PackBuildError("meta_lm_mode_required_mismatch")
    if "a1_pool_required" in meta_on_disk:
        raise PackBuildError("a1_pool_required_forbidden")
    if (out / "vocab.json").read_bytes() != vocab_bytes:
        raise PackBuildError("vocab_not_byte_verbatim")
    tokens_bytes = (out / f"{split}_tokens.bin").read_bytes()
    if len(tokens_bytes) != num_examples * eval_t * 2:
        raise PackBuildError("token_array_T_mismatch",
                             detail=f"bytes={len(tokens_bytes)}")
    len_bytes = (out / f"{split}_len.bin").read_bytes()
    if len(len_bytes) != num_examples * 4:
        raise PackBuildError("len_array_size_mismatch",
                             detail=f"bytes={len(len_bytes)}")
    lens = list(struct.unpack(f"<{num_examples}i", len_bytes))
    for i, l in enumerate(lens):
        if not (1 <= l <= eval_t):
            raise PackBuildError("len_out_of_range", row_index=i)
    tokens = struct.unpack(f"<{num_examples * eval_t}H", tokens_bytes)
    for i, l in enumerate(lens):
        row = tokens[i * eval_t:(i + 1) * eval_t]
        if any(t != pad_id for t in row[l:]):
            raise PackBuildError("pad_right_violation", row_index=i)
    return {
        "files": found,
        "lens": lens,
        "token_array_bytes": len(tokens_bytes),
        "max_valid_len_on_disk": max(lens) if lens else 0,
    }


def build_row_map(selection: dict, records: list[dict], *, eval_t: int,
                  trained_max_t: int, label: str) -> dict:
    """probe row -> original pack-row index, valid_len, over-trained-T flag.
    NO raw OD IDs. Position counts derived from this map's own rows."""
    rows = []
    for probe_row, orig in enumerate(selection["indices"]):
        rec = records[orig]
        rows.append({
            "probe_row": probe_row,
            "original_row_index": orig,
            "valid_len": rec["valid_len"],
            "over_trained_T": rec["valid_len"] > trained_max_t,
        })
    predicted = sum(r["valid_len"] - 1 for r in rows)
    return {
        "schema": SCHEMA_ROW_MAP,
        "aggregate_only": True,
        "raw_od_ids_prose_prompts_option_text_or_token_strings_in_row_map": False,
        "label": label,
        "eval_T": eval_t,
        "trained_max_T": trained_max_t,
        "row_count": len(rows),
        "over_trained_T_row_count": sum(1 for r in rows if r["over_trained_T"]),
        "first_pinned_row_count": selection["first_pinned_count"],
        "longest_original_row_index": selection["longest_index"],
        "longest_row_added_by_selection": selection["longest_added"],
        "valid_tokens": sum(r["valid_len"] for r in rows),
        "predicted_positions": predicted,
        "description_positions": sum(
            records[r["original_row_index"]]["description_positions"] for r in rows),
        "full_line_positions": sum(
            records[r["original_row_index"]]["full_line_positions"] for r in rows),
        "beyond_trained_T_valid_token_positions": sum(
            max(0, r["valid_len"] - trained_max_t) for r in rows),
        "emission_bytes_formula": C.EMISSION_BYTES_FORMULA,
        "expected_emission_bytes_derived": (
            C.EMISSION_HEADER_BYTES + C.EMISSION_RECORD_BYTES * predicted),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Eval-T validation / formatter loading / pin verification
# ---------------------------------------------------------------------------

def validate_eval_t(eval_t: int) -> int:
    """Fail-closed argv-T gate. No Line-3 ruled T exists yet (census
    pending), so NO value is hardcoded: any formatter-representable T is
    accepted here and strictness is enforced structurally downstream
    (over-T rows abort; meta/token-array/max-valid-len T must agree)."""
    if isinstance(eval_t, bool) or not isinstance(eval_t, int):
        raise PackBuildError("eval_T_not_int")
    if not (1 <= eval_t <= 65535):
        raise PackBuildError("eval_T_out_of_range", detail=f"eval_T={eval_t}")
    return eval_t


def git_head_or_none(worktree: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(worktree), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def verify_real_pins(args) -> dict:
    """Verify every RECEIVED Line-3 input pin fail-closed. The eval T, item
    list, population expectations, and checkpoint are NOT pinned yet — they
    arrive via argv and are recorded as-computed (never invented here)."""
    fmt, fnl, adapter_mod, adapter_dir = C.load_formatter(
        WORKTREE, verify_pins=True)
    require = C.require_sha
    require(Path(args.vocab), C.LINE3_VOCAB_SHA256, "Line-3 vocab")
    require(Path(args.arm_meta), C.LINE3_ARM_META_SHA256, "Line-3 arm meta")
    require(Path(args.tokenizer), C.LINE3_TOKENIZER_SHA256, "tokenizer module")
    require(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py (unmodified)")
    identity = {
        "vocab_sha256": C.LINE3_VOCAB_SHA256,
        "arm_meta_sha256": C.LINE3_ARM_META_SHA256,
        "role_image_sha256": C.LINE3_ROLE_IMAGE_SHA256,
        "tokenizer_sha256": C.LINE3_TOKENIZER_SHA256,
        "formatter_sha256": dict(sorted(C.FORMATTER_PIN_SHAS.items())),
        "score_py_sha256": C.SCORE_PY_SHA256,
    }
    if args.source:
        require(Path(args.source), C.OD_SOURCE_SHA256, "OD source (eval-only)")
        identity["source_sha256"] = C.OD_SOURCE_SHA256
    if args.checkpoint:
        header = C.read_checkpoint_header(Path(args.checkpoint))
        identity["checkpoint_header_as_computed"] = header
        identity["checkpoint_file_sha256_as_computed"] = C.sha256_file(
            Path(args.checkpoint))
        identity["checkpoint_note"] = (
            "as-computed; no Line-3 checkpoint pin exists yet (baseline job "
            "927bd63f running); lead pins at eval GO")
    return identity


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-T", dest="eval_t", type=int, required=True,
                    help="strict eval T (Line-3 census candidate 1752; lead "
                         "confirms at GO; structural strictness enforced: "
                         "over-T rows abort)")
    ap.add_argument("--formatter-worktree", default=None,
                    help="worktree containing evals/od-adapter (default: this "
                         "script's worktree)")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--arm-meta", default=None)
    ap.add_argument("--items", default=None,
                    help="eval item list JSONL (REQUIRED in real mode: the "
                         "census output; no pinned subset exists yet)")
    ap.add_argument("--items-sha256", default=None,
                    help="REQUIRED in real mode: SHA-256 pin of --items "
                         "(lead-pinned canonical set; fail-closed)")
    ap.add_argument("--source", default=None,
                    help="OD source JSONL for eval-only id cross-check "
                         "(SHA-pinned when supplied)")
    ap.add_argument("--checkpoint", default=None,
                    help="Line-3 checkpoint (header-parsed, recorded "
                         "as-computed; no pin exists yet)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--split", default=C.DEFAULT_SPLIT)
    ap.add_argument("--probe-pack", action="store_true",
                    help="build the matched pad-invariance probe pack")
    ap.add_argument("--row-map", default=None,
                    help="probe row-map output path (required with --probe-pack; "
                         "written outside the pack dir, mode 0600 O_EXCL)")
    ap.add_argument("--probe-first-pinned", type=int,
                    default=PROBE_FIRST_PINNED_ROWS,
                    help="pinned at 32 in real mode; free in --synthetic mode")
    ap.add_argument("--probe-trained-max-t", type=int, default=None,
                    help="trained max T (real mode: pinned at 1024; synthetic "
                         "mode: default = the arm meta's max_seq_len)")
    ap.add_argument("--synthetic", action="store_true",
                    help="host-test mode: no pin verification, no real OD")
    ap.add_argument("--word-level", action="store_true",
                    help="synthetic mode: use the word-level reference tokenizer")
    return ap


def run(args) -> int:
    synthetic = bool(args.synthetic)
    probe_pack = bool(args.probe_pack)
    eval_t = validate_eval_t(args.eval_t)
    if probe_pack and not args.row_map:
        raise PackBuildError("row_map_required_for_probe")
    if not probe_pack and args.row_map:
        raise PackBuildError("row_map_only_with_probe_pack")
    if not synthetic and args.probe_first_pinned != PROBE_FIRST_PINNED_ROWS:
        raise PackBuildError("probe_selection_params_pinned_in_real_mode")
    if not synthetic and args.probe_trained_max_t is not None \
            and args.probe_trained_max_t != C.LINE3_TRAINED_MAX_T:
        raise PackBuildError("probe_selection_params_pinned_in_real_mode")
    first_pinned = args.probe_first_pinned

    formatter_worktree = Path(
        args.formatter_worktree) if args.formatter_worktree else WORKTREE

    # --- resolve input paths ---
    if synthetic:
        if not (args.items and args.vocab and args.arm_meta):
            raise PackBuildError("synthetic_requires_items_vocab_arm_meta")
        if not (args.word_level or args.tokenizer):
            raise PackBuildError("synthetic_requires_word_level_or_tokenizer")
        items_path = Path(args.items)
        vocab_path = Path(args.vocab)
        arm_meta_path = Path(args.arm_meta)
        tokenizer_path = Path(args.tokenizer) if args.tokenizer else None
        identity = {"synthetic": True}
    else:
        if not args.items:
            raise PackBuildError("real_mode_requires_items",
                                 detail="census output; no pinned subset exists yet")
        if not args.items_sha256:
            raise PackBuildError("real_mode_requires_items_sha256")
        items_path = Path(args.items)
        vocab_path = Path(args.vocab) if args.vocab else (
            C.LINE3_ARM_DIR / "vocab.json")
        arm_meta_path = Path(args.arm_meta) if args.arm_meta else (
            C.LINE3_ARM_DIR / "meta.json")
        tokenizer_path = Path(args.tokenizer) if args.tokenizer else C.LINE3_TOKENIZER_PATH
        args.tokenizer = str(tokenizer_path)
        args.vocab = str(vocab_path)
        args.arm_meta = str(arm_meta_path)
        identity = verify_real_pins(args)

    # --- preflight output absence (O_EXCL re-enforced at write time) ---
    out_dir = Path(args.out_dir)
    report_path = Path(args.report)
    row_map_path = Path(args.row_map) if args.row_map else None
    if os.path.lexists(report_path):
        raise PackBuildError("report_exists_O_EXCL", detail=f"path={report_path}")
    if row_map_path is not None and os.path.lexists(row_map_path):
        raise PackBuildError("row_map_exists_O_EXCL", detail=f"path={row_map_path}")
    if out_dir.exists() and not out_dir.is_dir():
        raise PackBuildError("out_dir_not_a_directory", detail=f"path={out_dir}")
    if out_dir.is_dir() and os.listdir(out_dir):
        raise PackBuildError("out_dir_not_empty",
                             detail=f"entries={len(os.listdir(out_dir))}")

    # --- formatter + vocab + arm meta + tokenizer ---
    fmt, fnl, adapter_mod, adapter_dir = C.load_formatter(
        formatter_worktree, verify_pins=not synthetic)
    vocab_bytes = vocab_path.read_bytes()
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
    vocab = fmt.load_vocab_json(vocab_path)
    arm_meta = json.loads(arm_meta_path.read_text(encoding="utf-8"))
    # Trained max T resolution: real mode pins 1024 (the Line-3 training
    # pack meta); synthetic mode defaults to the arm meta's own max_seq_len.
    if synthetic:
        trained_max_t = (args.probe_trained_max_t if args.probe_trained_max_t
                         is not None else arm_meta.get("max_seq_len"))
    else:
        trained_max_t = C.LINE3_TRAINED_MAX_T
    if not isinstance(trained_max_t, int) or isinstance(trained_max_t, bool) \
            or trained_max_t < 1:
        raise PackBuildError("trained_max_T_invalid",
                             detail=f"trained_max_t={trained_max_t!r}")
    label = C.disclosure_label(eval_t, trained_max_t)
    unk_id = arm_meta.get("unk_token", arm_meta.get("unk_id", -1))
    pad_id = arm_meta.get("pad_token", arm_meta.get("pad_id", 0))
    sep_id = arm_meta.get("sep_token", arm_meta.get("sep_id", 3))
    decide_id = arm_meta.get("decide_token", arm_meta.get("decide_id", 4))
    k_max = arm_meta.get("k_max", fmt.K_MAX)
    vocab_size = arm_meta.get("vocab_size", len(vocab))
    # Arm identity checks (all modes): trained max T, special IDs, k_max,
    # vocab size, and role-image consistency vs the loaded vocab.
    if arm_meta.get("max_seq_len") != trained_max_t:
        raise PackBuildError("arm_meta_trained_max_T_mismatch",
                             detail=f"arm={arm_meta.get('max_seq_len')} "
                                    f"effective={trained_max_t}")
    if unk_id != fmt.UNK_ID or unk_id != C.UNK_ID:
        raise PackBuildError("arm_unk_id_mismatch")
    if pad_id != fmt.PAD_ID or pad_id != C.PAD_ID:
        raise PackBuildError("arm_pad_id_mismatch")
    if sep_id != fmt.SEP_ID or decide_id != fmt.DECIDE_ID:
        raise PackBuildError("arm_sep_decide_id_mismatch")
    if k_max != fmt.K_MAX or k_max != C.K_MAX:
        raise PackBuildError("arm_k_max_mismatch")
    if vocab_size != len(vocab) or (not synthetic and vocab_size != C.LINE3_VOCAB_SIZE):
        raise PackBuildError("arm_vocab_size_mismatch")
    roles = fmt.build_option_roles(vocab, k_max)
    arm_role_sha = arm_meta.get("option_roles", {}).get("role_image_sha256")
    if roles["role_image_sha256"] != arm_role_sha:
        raise PackBuildError("role_image_mismatch_vs_arm_meta")
    if not synthetic and arm_role_sha != C.LINE3_ROLE_IMAGE_SHA256:
        raise PackBuildError("role_image_mismatch_vs_pin")
    if not synthetic and vocab_sha != C.LINE3_VOCAB_SHA256:
        raise PackBuildError("vocab_sha_mismatch_vs_pin")

    if synthetic and args.word_level:
        tok = fnl.WordLevelTokenizer(vocab)
        tokenizer_desc = "synthetic-word-level"
    else:
        tok = fnl.load_tokenizer_module(tokenizer_path, vocab)
        tokenizer_desc = (f"module sha {C.sha256_file(tokenizer_path)}"
                          if synthetic else f"module sha {C.LINE3_TOKENIZER_SHA256}")

    # --- items ---
    if not synthetic:
        C.require_sha(items_path, args.items_sha256, "eval items file")
    items = C.load_jsonl(items_path)
    if not items:
        raise PackBuildError("items_empty")
    if not synthetic and args.source:
        # Eval-only cross-check: every item id must exist in the SHA-pinned
        # OD source, order preserved. Aggregate-only outputs throughout.
        source_ids = [it["id"] for it in C.load_jsonl(Path(args.source))]
        item_ids = [it["id"] for it in items]
        if any(i not in set(source_ids) for i in item_ids):
            raise PackBuildError("items_not_in_source")
        if item_ids != [i for i in source_ids if i in set(item_ids)]:
            raise PackBuildError("items_order_differs_from_source")

    # --- phase 1: exact manual-length build of EVERY row, fail-closed ---
    records = [build_full_row_record(it, i, fmt, fnl, tok, roles, unk_id, pad_id)
               for i, it in enumerate(items)]
    population = population_aggregates(
        records, trained_max_t=trained_max_t, first_pinned=first_pinned)

    # --- phase 2: probe selection or full emission set ---
    selection = None
    if probe_pack:
        selection = select_probe_indices(
            [r["valid_len"] for r in records],
            trained_max_t=trained_max_t, first_pinned=first_pinned)
        emitted = [records[i] for i in selection["indices"]]
    else:
        emitted = records

    # --- phase 3: rebuild every emitted row at eval_t (mapping checks) ---
    padded_rows = [emit_row_at_t(rec, items[rec["index"]], eval_t, fmt, fnl,
                                 tok, pad_id)
                   for rec in emitted]
    valid_lens = [rec["valid_len"] for rec in emitted]
    emitted_agg = population_aggregates(
        emitted, trained_max_t=trained_max_t, first_pinned=first_pinned)

    # --- pack meta + write + verify ---
    meta = build_pack_meta(arm_meta, vocab_sha256=vocab_sha,
                           role_image_sha256=arm_role_sha, eval_t=eval_t,
                           num_examples=len(emitted), split=args.split)
    file_shas = write_pack_dir(out_dir, split=args.split, meta=meta,
                               vocab_bytes=vocab_bytes,
                               padded_rows=padded_rows, valid_lens=valid_lens,
                               eval_t=eval_t)
    verified = verify_pack_dir(out_dir, split=args.split, eval_t=eval_t,
                               num_examples=len(emitted),
                               vocab_bytes=vocab_bytes, pad_id=pad_id,
                               meta=meta)
    if verified["max_valid_len_on_disk"] > eval_t:
        raise PackBuildError("max_valid_len_exceeds_argv_T")
    token_array_bytes = verified["token_array_bytes"]
    derived_emission_bytes = (C.EMISSION_HEADER_BYTES
                              + C.EMISSION_RECORD_BYTES
                              * emitted_agg["predicted_positions"])

    # --- probe row map (outside the pack dir) ---
    row_map_sha = None
    row_map_obj = None
    if probe_pack:
        row_map_obj = build_row_map(selection, records, eval_t=eval_t,
                                    trained_max_t=trained_max_t, label=label)
        row_map_sha = C.write_json_600_oxcl(row_map_path, row_map_obj)

    # --- aggregate-only report ---
    identity = dict(identity)
    identity.update({
        "vocab_sha256": vocab_sha,
        "items_sha256": (None if synthetic else args.items_sha256),
        "role_image_sha256": arm_role_sha,
        "arm_meta_sha256": (identity.get("arm_meta_sha256")
                            or C.sha256_file(arm_meta_path)),
        "tokenizer": tokenizer_desc,
        "formatter_worktree": str(formatter_worktree),
        "formatter_head": git_head_or_none(formatter_worktree),
        "formatter_adapter_dir": str(adapter_dir),
        "vocab_size": vocab_size,
        "k_max": k_max,
        "pad_token": pad_id,
        "unk_token": unk_id,
        "sep_token": sep_id,
        "decide_token": decide_id,
        "trained_max_seq_len": trained_max_t,
    })
    report = {
        "schema": SCHEMA_REPORT,
        "verdict": ("PASS__PROBE_PACK_BUILT" if probe_pack
                    else "PASS__PACK_BUILT"),
        "aggregate_only": True,
        "raw_ids_prose_prompts_option_text_or_token_strings_in_report": False,
        "label": label,
        "line": "line3",
        "synthetic": synthetic,
        "eval_T": eval_t,
        "eval_T_note": ("Line-3 census candidate eval T=1752 (lead confirms "
                        "the exact eval T at the eval GO); structural "
                        "strictness enforced (over-T aborts, "
                        "meta/token-array/max-valid-len T agree)"),
        "trained_max_T": trained_max_t,
        "split": args.split,
        "probe_pack": probe_pack,
        "rows": len(emitted),
        "population_rows": len(records),
        "valid_tokens": emitted_agg["valid_tokens"],
        "predicted_positions": emitted_agg["predicted_positions"],
        "description_positions": emitted_agg["description_positions"],
        "full_line_positions": emitted_agg["full_line_positions"],
        "unk_token_id": unk_id,
        "unk_valid_region_tokens": emitted_agg["unk_valid_region_tokens"],
        "unk_description_gold_tokens": emitted_agg["unk_description_gold_tokens"],
        "guard_failure_rows": 0,
        "span_failure_rows": 0,
        "mapping_failure_rows": 0,
        "over_T_rows": 0,
        "max_valid_len": emitted_agg["max_valid_len"],
        "max_valid_len_original_row_index": emitted_agg[
            "max_valid_len_original_row_index"],
        "length_stats": length_stats(valid_lens),
        "token_array_bytes": token_array_bytes,
        "emission_bytes_formula": C.EMISSION_BYTES_FORMULA,
        "expected_emission_bytes_derived": derived_emission_bytes,
        "population_aggregates_derived": population,
        "extrapolation": {
            "over_trained_T_rows": population["over_trained_T_rows"],
            "beyond_trained_T_valid_token_positions":
                population["beyond_trained_T_valid_token_positions"],
            "beyond_valid_position_index_min":
                population["beyond_valid_position_index_min"],
            "beyond_valid_position_index_max":
                population["beyond_valid_position_index_max"],
            "note": ("Rows beyond trained T exercise RoPE angles/relative "
                     "distances and SSM recurrence depths outside the training "
                     "range; they are out-of-training-distribution "
                     "extrapolation and must be disclosed. No promotion claim "
                     "may rely on this run alone."),
        },
        "eval_run_context": dict(C.LINE3_RUN_CONTEXT),
        "identity": identity,
        "pack_dir": str(out_dir),
        "pack_files": verified["files"],
        "file_sha256": file_shas,
        "row_map_path": str(row_map_path) if row_map_path else None,
        "row_map_sha256": row_map_sha,
        "probe": (None if not probe_pack else {
            "selection": ("union of all over-trained-T rows + first "
                          f"{first_pinned} rows + unique longest row "
                          "if absent; no duplicates"),
            "trained_max_T": trained_max_t,
            "first_pinned_rows": first_pinned,
            "over_trained_T_rows": len(selection["over_trained_T"]),
            "first_pinned_over_trained_T_count":
                selection["first_pinned_over_trained_T_count"],
            "first_pinned_max_valid_len":
                selection["first_pinned_max_valid_len"],
            "union_rows": len(selection["indices"]),
            "longest_original_row_index": selection["longest_index"],
            "longest_row_added": selection["longest_added"],
            "duplicate_indices": 0,
            "predicted_positions": row_map_obj["predicted_positions"],
            "valid_tokens": row_map_obj["valid_tokens"],
            "expected_emission_bytes_derived":
                row_map_obj["expected_emission_bytes_derived"],
        }),
        "authority": {
            "pack_built": True,
            "cpu_prep_only": True,
            "submit_authorized": False,
            "job_submitted": False,
            "gpu_used": False,
            "modal_used": False,
            "modal_spend": 0.0,
            "od_eval_only": True,
            "raw_od_written": False,
            "official_scoring_run": False,
            "promotion": False,
        },
    }
    report_sha = C.write_json_600_oxcl(report_path, report)
    print(json.dumps({
        "verdict": report["verdict"],
        "label": label,
        "out_dir": str(out_dir),
        "rows": len(emitted),
        "eval_T": eval_t,
        "probe_pack": probe_pack,
        "predicted_positions": emitted_agg["predicted_positions"],
        "token_array_bytes": token_array_bytes,
        "file_sha256": file_shas,
        "row_map_sha256": row_map_sha,
        "report_sha256": report_sha,
    }, sort_keys=True))
    return 0


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        return run(args)
    except PackBuildError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
