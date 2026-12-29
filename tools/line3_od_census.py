#!/usr/bin/env python3
"""line3_od_census.py — fresh aggregate-only Line-3 (V16645) OD eval census
(pod-eval-line3; CPU-only; eval-only OD use authorized by lead brief
EVAL-RUNNER-BRIEF.md sha ed3710e1…). NO submit/GPU/Modal authority.

Tokenizes the pinned OD source with the final Line-3 V16645 vocab + tokenizer
module + canonical A1 serialization (evals/od-adapter/format_nl1.py, the same
formatter the Line-2 official eval used) and files AGGREGATE-ONLY results:

  - identity proof: canonical scored set = 2,311 items
    (/home/carlid/dev/m5-od-realnl-eval-private/real_items.jsonl, SHA-256
    f2882f26… per lead brief), verified fail-closed against the SHA-pinned
    2,352-row OD source (78614972…): id set subset, source order preserved,
    id-list SHA recorded; non-canonical source rows reported as counts only
  - per-row fail-closed guards (same gates as the eval pack builder:
    state guard, reference mask, intersection mask, piece spans, option
    spans, span scorability) — any guard rejection aborts the census
  - length statistics (min/max/mean/p50/p99), max valid len + original row
    index, over-trained-T (1024) counts, valid-position totals
    (sum(len-1) = predicted positions), description/full-line position
    totals, UNK counts (valid region + description gold; must be 0)
  - capacity math and the census-derived safe eval-T candidate ruling:
    strict longest-row over the canonical set, fail-closed against the
    INT_MAX attention-index ceiling at H=16/B=1 (T <= 11585), with the
    extrapolation disclosure flag (eval T > trained max T 1024)

NEVER writes raw OD text, rows, IDs, prompts, option text, or token strings
into any report — aggregate counts, indices, and SHA-256 digests only.
score.py is SHA-verified (478d14ae…) before and after the run and is never
invoked here. All outputs mode 0600 O_EXCL; evidence dir 0700.

Usage:
  python3 tools/line3_od_census.py --out-dir EVIDENCE_DIR \
      [--items PATH] [--source PATH] [--report NAME]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C

CENSUS_SCHEMA = "pod-eval-line3-od-census-v1"
CANONICAL_ITEMS_PATH = Path(
    "/home/carlid/dev/m5-od-realnl-eval-private/real_items.jsonl")
CANONICAL_ITEMS_SHA256 = "f2882f267eb2149c0cf40cec00bc1fb002fd2b9118953c9e5490514b678ab690"
CANONICAL_ITEMS_ID_LIST_SHA256 = "8476c2a6664ace7fc9b1ca364cd364bfee1e3a6d72e43810a40ee74a494de89e"
CANONICAL_ITEMS_COUNT = 2311
SOURCE_ROW_COUNT = 2352

# Attention-index capacity ceiling (LINE3-EVAL-HARNESS-PREP §2 fail-closed
# constraint): eval T x B x H^2 must be < INT_MAX (2,147,483,647).
# At eval B=1, H=16 (Line-3): T^2 * 16 < 2^31-1  ->  T <= 11585.
INT_MAX = 2**31 - 1
EVAL_BATCH = 1
LINE3_N_HEADS = 16


def max_safe_eval_t(n_heads: int, batch: int) -> int:
    """Largest T with T*T*n_heads*batch < INT_MAX (fail-closed ceiling)."""
    t = 0
    while (t + 1) * (t + 1) * n_heads * batch < INT_MAX:
        t += 1
    return t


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
        "p90": pct(0.90),
        "p99": pct(0.99),
    }


def a1_valid_len(item: dict, fmt, tok) -> int:
    """True A1 valid length without materializing the padded row (same
    formula as format_nl1.format_a1_row's original_len)."""
    state_ids = tok.encode_text(fmt.state_text(item["state"]))
    instruction_ids = tok.encode_text(str(item["question"]["instructions"]))
    option_ids = [tok.encode_text(opt["description"])
                  for opt in fmt.options(item["question"])]
    return (1 + len(state_ids) + 1 + len(instruction_ids) + 1
            + sum(len(ids) + 1 for ids in option_ids) + 1)


def census_rows(items: list[dict], fmt, fnl, tok, roles: dict, unk_id: int,
                pad_id: int, label: str, *, fail_closed: bool) -> dict:
    """Per-row census. fail_closed=True (canonical scored set): the pack
    builder's full guard gates run and ANY rejection aborts the census.
    fail_closed=False (full source picture): lengths are always recorded and
    guard rejections are counted AGGREGATE-ONLY by category (the non-canonical
    source rows are expected to reject — that is why they are not in the
    scored set); no raw content is ever retained."""
    import line3_eval_pack as lp
    lens: list[int] = []
    unk_valid_total = 0
    unk_desc_total = 0
    desc_positions = 0
    full_line_positions = 0
    guard_reject_counts: dict[str, int] = {}
    over_formatter_limit = 0
    for i, it in enumerate(items):
        valid_len = a1_valid_len(it, fmt, tok)
        if valid_len > fmt.MAX_SEQ_LEN_LIMIT:
            over_formatter_limit += 1
            lens.append(valid_len)
            continue
        try:
            rec = lp.build_full_row_record(it, i, fmt, fnl, tok, roles,
                                           unk_id, pad_id)
        except lp.PackBuildError as exc:
            if fail_closed:
                raise
            guard_reject_counts[exc.category] = (
                guard_reject_counts.get(exc.category, 0) + 1)
            lens.append(valid_len)
            continue
        if rec["valid_len"] != valid_len:
            raise C.Line3EvalError(
                f"census_length_mismatch row_index={i}")
        lens.append(rec["valid_len"])
        unk_valid_total += rec["unk_valid"]
        unk_desc_total += rec["description_unk"]
        desc_positions += rec["description_positions"]
        full_line_positions += rec["full_line_positions"]
    max_len = max(lens) if lens else 0
    longest = [i for i, l in enumerate(lens) if l == max_len]
    over_trained = [i for i, l in enumerate(lens) if l > C.LINE3_TRAINED_MAX_T]
    return {
        "label": label,
        "fail_closed_guards": fail_closed,
        "rows": len(items),
        "length_stats": length_stats(lens),
        "max_valid_len": max_len,
        "max_valid_len_original_row_index": (longest[0] if len(longest) == 1
                                             else None),
        "max_valid_len_unique": len(longest) == 1,
        "valid_tokens": sum(lens),
        "predicted_positions": sum(l - 1 for l in lens),
        "description_positions": desc_positions,
        "full_line_positions": full_line_positions,
        "unk_valid_region_tokens": unk_valid_total,
        "unk_description_gold_tokens": unk_desc_total,
        "over_trained_T_rows": len(over_trained),
        "beyond_trained_T_valid_token_positions": sum(
            l - C.LINE3_TRAINED_MAX_T for l in lens
            if l > C.LINE3_TRAINED_MAX_T),
        "guard_reject_rows_total": sum(guard_reject_counts.values()),
        "guard_reject_counts_by_category": dict(sorted(guard_reject_counts.items())),
        "over_formatter_limit_rows": over_formatter_limit,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--items", default=str(CANONICAL_ITEMS_PATH))
    ap.add_argument("--source", default=str(C.OD_SOURCE_PATH))
    ap.add_argument("--report", default="census_report.json")
    return ap


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    report_path = out_dir / args.report
    if report_path.exists():
        raise C.Line3EvalError(f"report_exists_O_EXCL: {report_path}")

    # --- fail-closed input pin verification (score.py rehashed before) ---
    C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py (pre-run)")
    C.require_sha(Path(args.source), C.OD_SOURCE_SHA256, "OD source")
    C.require_sha(Path(args.items), CANONICAL_ITEMS_SHA256,
                  "canonical items file")
    C.require_sha(C.LINE3_ARM_DIR / "vocab.json", C.LINE3_VOCAB_SHA256,
                  "Line-3 vocab")
    C.require_sha(C.LINE3_ARM_DIR / "meta.json", C.LINE3_ARM_META_SHA256,
                  "Line-3 arm meta")
    C.require_sha(C.LINE3_TOKENIZER_PATH, C.LINE3_TOKENIZER_SHA256,
                  "tokenizer module")

    fmt, fnl, adapter_mod, adapter_dir = C.load_formatter(WORKTREE,
                                                          verify_pins=True)
    vocab = fmt.load_vocab_json(C.LINE3_ARM_DIR / "vocab.json")
    arm_meta = json.loads((C.LINE3_ARM_DIR / "meta.json").read_text())
    roles = fmt.build_option_roles(vocab, fmt.K_MAX)
    if roles["role_image_sha256"] != C.LINE3_ROLE_IMAGE_SHA256:
        raise C.Line3EvalError("role_image_mismatch_vs_pin")
    if roles["role_image_sha256"] != arm_meta["option_roles"]["role_image_sha256"]:
        raise C.Line3EvalError("role_image_mismatch_vs_arm_meta")
    unk_id = arm_meta.get("unk_token", arm_meta.get("unk_id", -1))
    pad_id = arm_meta.get("pad_token", arm_meta.get("pad_id", 0))
    if unk_id != C.UNK_ID or pad_id != C.PAD_ID:
        raise C.Line3EvalError("special_id_mismatch")
    tok = fnl.load_tokenizer_module(C.LINE3_TOKENIZER_PATH, vocab)

    # --- identity proof: canonical items vs SHA-pinned source ---
    source_rows = C.load_jsonl(Path(args.source))
    if len(source_rows) != SOURCE_ROW_COUNT:
        raise C.Line3EvalError(
            f"source_row_count_mismatch: {len(source_rows)}")
    items = C.load_jsonl(Path(args.items))
    if len(items) != CANONICAL_ITEMS_COUNT:
        raise C.Line3EvalError(f"canonical_count_mismatch: {len(items)}")
    item_ids = [it["id"] for it in items]
    if len(set(item_ids)) != len(item_ids):
        raise C.Line3EvalError("canonical_duplicate_ids")
    id_list_sha = C.sha256_texts(item_ids)
    if id_list_sha != CANONICAL_ITEMS_ID_LIST_SHA256:
        raise C.Line3EvalError("canonical_id_list_sha_mismatch")
    source_ids = [r["id"] for r in source_rows]
    source_id_set = set(source_ids)
    if any(i not in source_id_set for i in item_ids):
        raise C.Line3EvalError("canonical_ids_not_in_source")
    if item_ids != [i for i in source_ids if i in set(item_ids)]:
        raise C.Line3EvalError("canonical_order_differs_from_source")
    non_canonical_count = len(source_rows) - len(items)

    # --- census: canonical scored set (2,311), fail-closed guards ---
    canonical = census_rows(items, fmt, fnl, tok, roles, unk_id, pad_id,
                            "canonical_2311", fail_closed=True)

    # --- census: full source (2,352), lengths + aggregate guard-reject
    # counts only (non-canonical rows are expected to reject guards) ---
    full = census_rows(source_rows, fmt, fnl, tok, roles, unk_id, pad_id,
                       "full_source_2352", fail_closed=False)

    # --- capacity math + census-derived eval-T candidate ruling ---
    ceiling = max_safe_eval_t(LINE3_N_HEADS, EVAL_BATCH)
    strict_longest = canonical["max_valid_len"]
    ruling_t = strict_longest
    unk_ok = (canonical["unk_valid_region_tokens"] == 0
              and canonical["unk_description_gold_tokens"] == 0)
    ruling_ok = (ruling_t <= ceiling
                 and canonical["over_formatter_limit_rows"] == 0
                 and unk_ok)
    extrapolation = ruling_t > C.LINE3_TRAINED_MAX_T
    capacity = {
        "int_max": INT_MAX,
        "eval_batch": EVAL_BATCH,
        "n_heads": LINE3_N_HEADS,
        "constraint": "T*T*n_heads*batch < INT_MAX (attention index ceiling)",
        "max_safe_eval_T_at_B1_H16": ceiling,
        "ceiling_check": f"{ceiling}^2*{LINE3_N_HEADS}*{EVAL_BATCH} = "
                         f"{ceiling * ceiling * LINE3_N_HEADS * EVAL_BATCH} < {INT_MAX}",
        "next_T_exceeds": f"{ceiling + 1}^2*{LINE3_N_HEADS}*{EVAL_BATCH} = "
                          f"{(ceiling + 1) * (ceiling + 1) * LINE3_N_HEADS * EVAL_BATCH} >= {INT_MAX}",
    }
    ruling = {
        "rule": "strict longest-row over the canonical 2,311-item scored set "
                "(no truncation), fail-closed against the INT_MAX ceiling",
        "census_max_valid_len": strict_longest,
        "census_max_valid_len_original_row_index":
            canonical["max_valid_len_original_row_index"],
        "candidate_eval_T": ruling_t,
        "within_capacity_ceiling": ruling_t <= ceiling,
        "unk_count_zero_required_and_met": unk_ok,
        "ruling_valid": ruling_ok,
        "trained_max_T": C.LINE3_TRAINED_MAX_T,
        "extrapolation_disclosure_required": extrapolation,
        "disclosure_label": C.disclosure_label(ruling_t, C.LINE3_TRAINED_MAX_T),
        "canonical_over_trained_T_rows": canonical["over_trained_T_rows"],
        "note": ("candidate ruling only; lead confirms the exact eval T at "
                 "the eval GO. Rows beyond trained T=1024 exercise "
                 "out-of-training-distribution RoPE/SSM ranges and must be "
                 "disclosed; no promotion claim may rely on this run alone."),
    }

    # --- score.py rehash after the run (unmodified invariant) ---
    C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py (post-run)")

    report = {
        "schema": CENSUS_SCHEMA,
        "verdict": "PASS__CENSUS_COMPLETE" if ruling_ok else "ISSUES__RULING_INVALID",
        "aggregate_only": True,
        "raw_od_text_rows_ids_prompts_option_text_or_token_strings_in_report": False,
        "line": "line3",
        "vocab_size": len(vocab),
        "vocab_sha256": C.LINE3_VOCAB_SHA256,
        "role_image_sha256": C.LINE3_ROLE_IMAGE_SHA256,
        "tokenizer_sha256": C.LINE3_TOKENIZER_SHA256,
        "arm_meta_sha256": C.LINE3_ARM_META_SHA256,
        "formatter_sha256": dict(sorted(C.FORMATTER_PIN_SHAS.items())),
        "score_py_sha256": C.SCORE_PY_SHA256,
        "score_py_rehashed_before_and_after": True,
        "source_sha256": C.OD_SOURCE_SHA256,
        "source_row_count": len(source_rows),
        "canonical_items_path": str(args.items),
        "canonical_items_sha256": CANONICAL_ITEMS_SHA256,
        "canonical_items_count": len(items),
        "canonical_id_list_sha256": id_list_sha,
        "identity_proof": {
            "canonical_ids_subset_of_source": True,
            "canonical_order_matches_source": True,
            "canonical_unique_ids": True,
            "non_canonical_source_rows_count_only": non_canonical_count,
        },
        "canonical_census": canonical,
        "full_source_census": full,
        "capacity": capacity,
        "eval_T_ruling_candidate": ruling,
        "authority": {
            "cpu_only": True,
            "gpu_used": False,
            "modal_used": False,
            "modal_spend": 0.0,
            "submit_authorized": False,
            "od_eval_only": True,
            "raw_od_written": False,
            "official_scoring_run": False,
            "promotion": False,
            "brief_sha256": "ed3710e11c60ec11c229f30b71698bffb1b102f9f7f5eb6a675881f678c7d9e7",
        },
    }
    report_sha = C.write_json_600_oxcl(report_path, report)
    print(json.dumps({
        "verdict": report["verdict"],
        "canonical_rows": canonical["rows"],
        "canonical_max_valid_len": canonical["max_valid_len"],
        "canonical_max_row_index": canonical["max_valid_len_original_row_index"],
        "canonical_predicted_positions": canonical["predicted_positions"],
        "canonical_unk_valid": canonical["unk_valid_region_tokens"],
        "canonical_over_trained_T_rows": canonical["over_trained_T_rows"],
        "full_source_rows": full["rows"],
        "full_source_max_valid_len": full["max_valid_len"],
        "full_source_over_trained_T_rows": full["over_trained_T_rows"],
        "max_safe_eval_T": ceiling,
        "candidate_eval_T": ruling_t,
        "ruling_valid": ruling_ok,
        "extrapolation_disclosure_required": extrapolation,
        "disclosure_label": ruling["disclosure_label"],
        "report_sha256": report_sha,
    }, sort_keys=True))
    return 0 if ruling_ok else 3


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except C.Line3EvalError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
