#!/usr/bin/env python3
"""line3_lm_gold_aggregate.py — Line-3 (V16645) LM-gold aggregator (CPU-only
host aggregation; pod-eval-line3 seat). NO submit/GPU/Modal authority.

Adapts the proven Line-2 official evaluator aggregator
(tools/line2_lm_gold_aggregate.py at eval HEAD b7456f4) to the Line-3 arm
per LINE3-EVAL-HARNESS-PREP.md. The MATHEMATICAL PATH IS VERBATIM
(required for cross-line consistency): emission parser (M5LPEMIT1 + u64 LE
count + 12-byte LE records [int32 row, int32 t, float32 gold lp], strictly
ascending (row,t); size must equal 17 + 12*count), fp32->float64 exact
widening, scoring_positions, float64 FIXED-ORDER MEAN/SUM (ascending t
within option), description/full-line spans, float64 subtract-max softmax
(temperature 1), adapter position_probs_to_label_probs VERBATIM (imported
from the worktree; noul [true,false] -> labels ["no","yes"] swap
fail-closed), and the prediction JSONL schema/ordering ({"id","probs"}
sort_keys, emitted rows only).

Line-3 arm pins (RECEIVED; verified fail-closed unless explicit synthetic
overrides are supplied): vocab 2bdb3d88… (V=16645), role image 87aad0be…,
UNK token ID 1 (valid-region UNK COUNT enforced 0 in every mode), PAD 0,
tokenizer module 27f45e0d…, arm meta = Line-3 training pack
train-shard-000/meta.json (6fa38c6d…), formatter files byte-identical to
the Line-2 official eval HEAD, score.py 478d14ae… (hashed; NEVER invoked
here). Architecture context d512/H16/L4/ff2048 params 31,540,736 recorded
from LINE3-BASELINE-CARD; device-run dims arrive via runner argv.

DELIBERATELY NOT hardcoded (argv inputs, fail-closed): eval T (census
pending — --eval-T required, cross-checked vs pack meta/token-array/
max-valid-len), pack file SHAs (--line3-pack-*-sha256 required in EVERY
mode; no built-in pack pins exist), eval item list (--items required; the
census output in real runs), full-run row/position/emission-byte
expectations (--expect-* enforced when supplied), checkpoint/ruling/GO
(no Line-3 pins exist yet; optional paths recorded as-computed).

Fail-closed (hard error, nonzero exit) on: missing/mismatched pins, bad
emission magic or truncation, size != 17+12*count, count mismatch,
non-finite lp, negative/duplicate/misordered (row,t) records, row-index
gaps, per-row position sets != {0..len-2}, pack row-count mismatch,
T disagreement (argv vs pack meta vs token-array vs max valid len),
row<->item mapping mismatch (rebuilt valid_len or token bytes vs pack),
valid-region UNK, K/label count mismatch, empty/out-of-range spans,
duplicate item IDs, non-finite scores, softmax normalization failure,
enforced --expect-* mismatch, pack-dir purity (EXACTLY the four LM pack
files; row map outside the pack dir; no decision-file suffixes).

Outputs (all mode 0600, O_EXCL; out-dir 0700): three predictions JSONL
files (official MEAN/description; SENSITIVITY SUM/description; SENSITIVITY
MEAN/full-line — explicitly labeled non-official) + an aggregate-only
report JSON. score.py is hashed (pin verification) but NEVER invoked here;
tools/line3_score_driver.py is the only score.py invoker.

Usage:
  python3 tools/line3_lm_gold_aggregate.py --worktree WT \
      --emission PATH --pack DIR --items ITEMS.jsonl --eval-T N \
      --out-dir DIR --report PATH \
      --line3-pack-meta-sha256 H --line3-pack-tokens-sha256 H \
      --line3-pack-len-sha256 H --line3-pack-vocab-sha256 H \
      [--vocab PATH --arm-meta PATH --tokenizer PATH] \
      [--split odreal] [--lp-provenance device|synthetic] \
      [--expect-rows N] [--expect-positions N] [--expect-emission-bytes N] \
      [--source PATH] [--checkpoint PATH]

--vocab/--arm-meta/--tokenizer: explicit overrides (synthetic host-test
mode); the report records as-computed SHAs and labels the run
non_official_synthetic. --lp-provenance synthetic (e.g. emissions from
tools/line3_synthetic_fixture.py) ALWAYS labels the run
non_official_synthetic — synthetic emissions can never satisfy canonical
evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C

AGGREGATOR_NAME = "line3_lm_gold_aggregate"
AGGREGATOR_VERSION = "1.0.0"
REPORT_SCHEMA = "pod-eval-line3-lm-gold-aggregate-v1"


def fail(msg: str) -> None:
    raise SystemExit(f"line3_lm_gold_aggregate FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# Emission parser + scoring math (VERBATIM from the Line-2 aggregator)
# ---------------------------------------------------------------------------

def parse_emission(path: Path) -> list[tuple[int, int, float]]:
    """Parse + fully validate the driver emission file. Fail-closed."""
    if not path.is_file():
        fail(f"missing emission file: {path}")
    data = path.read_bytes()
    if len(data) < C.EMISSION_HEADER_BYTES:
        fail("emission file shorter than header")
    if data[:9] != C.EMISSION_MAGIC:
        fail("emission magic mismatch")
    (count,) = struct.unpack_from("<Q", data, 9)
    expected = C.EMISSION_HEADER_BYTES + count * C.EMISSION_RECORD_BYTES
    if len(data) != expected:
        fail(f"emission size {len(data)} != header+count*record {expected} "
             f"(truncated or count mismatch)")
    records = []
    prev = None
    for i in range(count):
        off = C.EMISSION_HEADER_BYTES + i * C.EMISSION_RECORD_BYTES
        row, t = struct.unpack_from("<ii", data, off)
        (lp,) = struct.unpack_from("<f", data, off + 8)
        if not math.isfinite(lp):
            fail(f"non-finite lp at record {i} (row={row} t={t})")
        if row < 0 or t < 0:
            fail(f"negative row/t at record {i}")
        if prev is not None and (row, t) <= prev:
            fail(f"duplicate/misordered record at index {i}: {(row, t)} <= {prev}")
        prev = (row, t)
        records.append((row, t, lp))
    return records


def scoring_positions(span, valid_len: int) -> list[int]:
    """Positions t whose next-token distribution scores span tokens [ds, de)."""
    ds, de = span
    if not (0 <= ds < de <= valid_len):
        fail(f"span {span} outside row valid_len {valid_len}")
    if de - ds < 1:
        fail("empty description span")
    positions = list(range(ds - 1, de - 1))
    if not positions or positions[0] < 0 or positions[-1] > valid_len - 2:
        fail(f"scoring positions outside predictable range for span {span}")
    return positions


def option_scores(spans, valid_len: int, lp_by_t: list[float], reducer: str) -> list[float]:
    """float64 fixed-order per-option scores (ascending t, ascending j)."""
    scores = []
    for span in spans:
        pos = scoring_positions(span, valid_len)
        total = 0.0
        for t in pos:  # fixed ascending-t order, float64
            v = lp_by_t[t]
            if not math.isfinite(v):
                fail(f"non-finite log-prob at t={t}")
            total += v
        n = len(pos)
        scores.append(total / n if reducer == "mean" else total)
    return scores


def softmax(scores: list[float]) -> list[float]:
    """float64 subtract-max softmax, ascending j, temperature 1."""
    if not scores:
        fail("empty score list")
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    if total <= 0 or not math.isfinite(total):
        fail("softmax normalization failed")
    return [e / total for e in exps]


def write_predictions_oexcl(path: Path, lines: list[str]) -> str:
    if path.exists():
        fail(f"output exists (O_EXCL): {path}")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    os.chmod(path, 0o600)
    return C.sha256_file(path)


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--emission", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--items", required=True,
                    help="eval item list JSONL (census output in real runs; "
                         "synthetic items in host tests)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--vocab", default=None,
                    help="explicit arm vocab.json (synthetic tests); default = "
                         "SHA-pinned Line-3 arm pack vocab")
    ap.add_argument("--arm-meta", default=None,
                    help="explicit arm meta.json (synthetic tests); default = "
                         "SHA-pinned Line-3 arm pack meta")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer module path; default = the pinned Line-3 "
                         "tokenizer (SHA-enforced unless overridden)")
    ap.add_argument("--lp-provenance", default="device",
                    choices=["device", "synthetic"])
    ap.add_argument("--split", default=C.DEFAULT_SPLIT)
    ap.add_argument("--eval-T", type=int, required=True,
                    help="required; cross-checked vs pack meta/token-array/"
                         "max-valid-len (Line-3 census candidate 1752; lead "
                         "confirms at GO)")
    ap.add_argument("--expect-rows", type=int, default=None)
    ap.add_argument("--expect-positions", type=int, default=None)
    ap.add_argument("--expect-emission-bytes", type=int, default=None)
    ap.add_argument("--line3-pack-meta-sha256", required=True)
    ap.add_argument("--line3-pack-tokens-sha256", required=True)
    ap.add_argument("--line3-pack-len-sha256", required=True)
    ap.add_argument("--line3-pack-vocab-sha256", required=True)
    ap.add_argument("--source", default=None,
                    help="OD source JSONL for eval-only id cross-check "
                         "(SHA-pinned when supplied)")
    ap.add_argument("--checkpoint", default=None,
                    help="Line-3 checkpoint (header-parsed, recorded "
                         "as-computed; no pin exists yet)")
    args = ap.parse_args()

    wt = Path(args.worktree)
    fmt, fnl, adapter_mod, od_adapter = C.load_formatter(wt, verify_pins=False)

    pack = Path(args.pack)
    split = args.split
    # Synthetic overrides: explicit arm files or synthetic lp provenance.
    # ANY override labels the run non_official_synthetic; synthetic
    # emissions can never satisfy canonical evidence.
    synthetic_overrides = []
    if args.vocab or args.arm_meta:
        synthetic_overrides.append("vocab/arm-meta")
    if args.tokenizer:
        synthetic_overrides.append("tokenizer")
    if args.lp_provenance == "synthetic":
        synthetic_overrides.append("lp-provenance")
    evidence_class = "non_official_synthetic" if synthetic_overrides else "canonical_inputs"
    pins_enforced = not (args.vocab or args.arm_meta)

    # --- argv shape validation (fail closed, before any file access) ---
    if not (1 <= args.eval_T <= fmt.MAX_SEQ_LEN_LIMIT):
        fail(f"--eval-T {args.eval_T} outside [1, {fmt.MAX_SEQ_LEN_LIMIT}]")
    line3_pack_argv = {
        "meta.json": args.line3_pack_meta_sha256,
        f"{split}_tokens.bin": args.line3_pack_tokens_sha256,
        f"{split}_len.bin": args.line3_pack_len_sha256,
        "vocab.json": args.line3_pack_vocab_sha256,
    }

    # --- pinned inputs (fail closed on missing/mismatch) ---
    C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256,
                  "score.py (must stay unmodified; hashed only, never invoked)")
    formatter_shas = {}
    for name, expected in sorted(C.FORMATTER_PIN_SHAS.items()):
        fpath = od_adapter / name
        if not fpath.is_file():
            fail(f"missing formatter file: {fpath}")
        formatter_shas[name] = C.sha256_file(fpath)
        if pins_enforced and formatter_shas[name] != expected:
            fail(f"formatter {name} SHA mismatch: {formatter_shas[name]} != {expected}")

    items_path = Path(args.items)
    if not items_path.is_file():
        fail(f"missing --items file: {items_path}")
    items = C.load_jsonl(items_path)
    if not items:
        fail("empty --items file")
    id_list_sha = C.sha256_texts([it["id"] for it in items])
    items_source_sha = C.sha256_file(items_path)
    ids_seen = set()
    for it in items:
        if it["id"] in ids_seen:
            fail(f"duplicate item id {it['id']!r}")
        ids_seen.add(it["id"])
    n_items = len(items)
    if args.source:
        C.require_sha(Path(args.source), C.OD_SOURCE_SHA256,
                      "OD source (eval-only)")
        source_ids = [it["id"] for it in C.load_jsonl(Path(args.source))]
        item_ids = [it["id"] for it in items]
        if any(i not in set(source_ids) for i in item_ids):
            fail("items not in SHA-pinned OD source")
        if item_ids != [i for i in source_ids if i in set(item_ids)]:
            fail("items order differs from source order")

    checkpoint_header = None
    if args.checkpoint:
        checkpoint_header = C.read_checkpoint_header(Path(args.checkpoint))

    # --- arm context (SHA-pinned Line-3 arm, or explicit synthetic overrides) ---
    if args.vocab or args.arm_meta:
        if not (args.vocab and args.arm_meta):
            fail("--vocab and --arm-meta must be given together")
        vocab_path = Path(args.vocab)
        meta_path = Path(args.arm_meta)
        if not vocab_path.is_file() or not meta_path.is_file():
            fail("missing --vocab/--arm-meta file")
        vocab_sha_actual = C.sha256_file(vocab_path)
        arm_meta_sha_actual = C.sha256_file(meta_path)
        role_sha_actual = None
        arm_pin_note = "explicit override (synthetic test mode)"
    else:
        vocab_path = C.LINE3_ARM_DIR / "vocab.json"
        meta_path = C.LINE3_ARM_DIR / "meta.json"
        C.require_sha(vocab_path, C.LINE3_VOCAB_SHA256, "line3 arm vocab")
        C.require_sha(meta_path, C.LINE3_ARM_META_SHA256, "line3 arm meta")
        vocab_sha_actual = C.LINE3_VOCAB_SHA256
        arm_meta_sha_actual = C.LINE3_ARM_META_SHA256
        role_sha_actual = C.LINE3_ROLE_IMAGE_SHA256
        arm_pin_note = "SHA-pinned line3 arm pack (read-only)"
    vocab = fmt.load_vocab_json(vocab_path)
    arm_meta = json.loads(meta_path.read_text())
    roles = fmt.build_option_roles(vocab, fmt.K_MAX)
    if role_sha_actual is not None and roles["role_image_sha256"] != role_sha_actual:
        fail("line3: role image mismatch vs pin")
    if roles["role_image_sha256"] != arm_meta["option_roles"]["role_image_sha256"]:
        fail("line3: role image mismatch vs arm meta")
    unk = arm_meta.get("unk_token", arm_meta.get("unk_id", C.UNK_ID))
    if role_sha_actual is not None and unk != C.UNK_ID:
        fail(f"line3: unk_token mismatch vs pin: {unk}")
    pad = arm_meta.get("pad_token", arm_meta.get("pad_id", 0))
    if role_sha_actual is not None and pad != C.PAD_ID:
        fail(f"line3: pad_token mismatch vs pin: {pad}")

    tok_path = Path(args.tokenizer) if args.tokenizer else C.LINE3_TOKENIZER_PATH
    if pins_enforced and not args.tokenizer:
        C.require_sha(tok_path, C.LINE3_TOKENIZER_SHA256, "line3 tokenizer")
    elif not tok_path.is_file():
        fail(f"missing tokenizer: {tok_path}")
    tokenizer_sha_actual = C.sha256_file(tok_path)
    tok = fnl.load_tokenizer_module(tok_path, vocab)
    build_row = lambda it, T: fnl.format_a1_row(it, tok, T)
    spans_of = lambda it, ids, vl: fnl.a1_option_spans(it, tok, ids, vl, roles)

    # --- pack files (read-only; argv-pinned in EVERY mode) + purity gate ---
    len_path = pack / f"{split}_len.bin"
    tokens_path = pack / f"{split}_tokens.bin"
    if not len_path.is_file() or not tokens_path.is_file():
        fail(f"pack missing {split}_len.bin/_tokens.bin in {pack}")
    pack_shas = {}
    pack_dir_entries = sorted(p.name for p in pack.iterdir()) if pack.is_dir() else []
    for fname, expect in line3_pack_argv.items():
        p = pack / fname
        if not p.is_file():
            fail(f"line3 pack missing pinned file {fname} in {pack}")
        got = C.sha256_file(p)
        pack_shas[fname] = got
        if got != expect:
            fail(f"line3 pack file {fname} SHA mismatch: {got} != argv pin {expect}")
    # Data purity (Line-2 fixture pattern 14063416…): the staged pack dir
    # holds EXACTLY the four LM pack files; the probe row map stays outside
    # the pack dir; no decision-file suffix may ship with the pack.
    expected_pack_files = {"meta.json", "vocab.json",
                           f"{split}_tokens.bin", f"{split}_len.bin"}
    extra_entries = sorted(set(pack_dir_entries) - expected_pack_files)
    if extra_entries:
        fail(f"line3 pack dir must contain exactly the four LM pack files "
             f"(row map outside the pack dir; no decision-file suffixes); "
             f"unexpected entries: {extra_entries}")
    raw_len = len_path.read_bytes()
    if len(raw_len) % 4 != 0:
        fail("len.bin size not divisible by 4")
    lens = list(struct.unpack(f"<{len(raw_len) // 4}i", raw_len))
    if len(lens) != n_items:
        fail(f"pack rows {len(lens)} != items {n_items}")
    tokens_raw = tokens_path.read_bytes()
    T = len(tokens_raw) // (2 * len(lens))
    if len(tokens_raw) != 2 * T * len(lens):
        fail("tokens.bin size inconsistent with len.bin row count")
    token_array_bytes = len(tokens_raw)

    # --- eval-T resolution + cross-checks (fail closed on disagreement) ---
    pack_meta_path = pack / "meta.json"
    pack_meta = json.loads(pack_meta_path.read_text()) if pack_meta_path.is_file() else None
    pack_meta_max_seq_len = pack_meta.get("max_seq_len") if pack_meta else None
    max_valid_len = max(lens) if lens else 0
    if any(l < 1 for l in lens):
        fail("pack len.bin contains a row with valid_len < 1")
    eval_T = args.eval_T
    if pack_meta_max_seq_len is not None and pack_meta_max_seq_len != eval_T:
        fail(f"pack meta max_seq_len {pack_meta_max_seq_len} != --eval-T {eval_T}")
    if T != eval_T:
        fail(f"token-array T {T} != --eval-T {eval_T}")
    if max_valid_len > eval_T:
        fail(f"max valid len {max_valid_len} > --eval-T {eval_T} "
             f"(over-T row; strict no-truncation)")
    expect_rows = args.expect_rows
    expect_positions = args.expect_positions
    expect_emission_bytes = args.expect_emission_bytes
    if expect_rows is not None and expect_rows != len(lens):
        fail(f"--expect-rows {expect_rows} != pack rows {len(lens)}")
    expected_total = sum(l - 1 for l in lens)
    if expect_positions is not None and expect_positions != expected_total:
        fail(f"--expect-positions {expect_positions} != pack sum(len-1) {expected_total}")

    # --- emission parse + per-row completeness (fail-closed) ---
    emission_path = Path(args.emission)
    records = parse_emission(emission_path)
    emission_bytes = emission_path.stat().st_size
    if emission_bytes != C.EMISSION_HEADER_BYTES + C.EMISSION_RECORD_BYTES * len(records):
        fail(f"emission bytes {emission_bytes} != 17 + 12*count")
    if expect_emission_bytes is not None and emission_bytes != expect_emission_bytes:
        fail(f"emission bytes {emission_bytes} != enforced expected {expect_emission_bytes}")
    if len(records) != expected_total:
        fail(f"emission count {len(records)} != sum(len-1) {expected_total}")
    lp_by_row: list[list[float]] = [[float("nan")] * max(l - 1, 0) for l in lens]
    seen_rows = set()
    for row, t, lp in records:
        if row >= n_items:
            fail(f"emission row {row} out of range [0, {n_items})")
        if t > lens[row] - 2:
            fail(f"emission t={t} beyond predictable range for row {row} "
                 f"(len={lens[row]})")
        if not math.isnan(lp_by_row[row][t]):
            fail(f"duplicate position (row={row}, t={t})")
        lp_by_row[row][t] = float(lp)  # fp32 -> float64 exact widening
        seen_rows.add(row)
    if seen_rows != set(range(n_items)):
        fail("emission row-index gap (not exactly 0..N-1)")
    for row in range(n_items):
        if any(math.isnan(v) for v in lp_by_row[row]):
            fail(f"row {row}: missing predicted positions "
                 f"(emission does not cover 0..len-2)")

    # --- row<->item mapping cross-check + spans + aggregation ---
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    predictions = {"mean_description": [], "sum_description": [],
                   "mean_fullline": []}
    valid_region_unk_count = 0
    for i, it in enumerate(items):
        row_tokens = list(struct.unpack_from(f"<{T}H", tokens_raw, i * T * 2))
        valid_len = lens[i]
        try:
            ids_rebuilt, vl_rebuilt = build_row(it, eval_T)
        except ValueError as exc:
            fail(f"row {i}: row rebuild rejected at T={eval_T}: {exc}")
        if vl_rebuilt != valid_len:
            fail(f"row {i}: rebuilt valid_len {vl_rebuilt} != pack {valid_len} "
                 f"(row<->item mapping mismatch)")
        if list(ids_rebuilt[:valid_len]) != row_tokens[:valid_len]:
            fail(f"row {i}: rebuilt tokens != pack tokens (mapping mismatch)")
        # UNK token ID = 1; the valid-region UNK COUNT is enforced 0 in
        # every mode (Line-2 census pattern; distinct values, never conflated).
        row_unk = sum(1 for token in row_tokens[:valid_len] if token == unk)
        valid_region_unk_count += row_unk
        if row_unk:
            fail(f"row {i}: valid-region UNK count {row_unk} != 0 "
                 f"(UNK token id {unk})")
        spans_desc = [s["description_span"] for s in spans_of(it, row_tokens, valid_len)]
        spans_full = [s["line_span"] for s in spans_of(it, row_tokens, valid_len)]
        k = len(it["labels"])
        if len(spans_desc) != k or len(spans_full) != k:
            fail(f"item {it['id']}: span count != label count (K mismatch)")
        lp_by_t = lp_by_row[i]
        for key, spans, reducer in (
                ("mean_description", spans_desc, "mean"),
                ("sum_description", spans_desc, "sum"),
                ("mean_fullline", spans_full, "mean")):
            scores = option_scores(spans, valid_len, lp_by_t, reducer)
            pos_probs = softmax(scores)
            # Verbatim adapter mapping (imported from the worktree)
            label_probs = adapter_mod.position_probs_to_label_probs(it, pos_probs)
            if not label_probs or any(not math.isfinite(v) or v < 0
                                      for v in label_probs.values()):
                fail(f"item {it['id']}: invalid label probs")
            predictions[key].append(json.dumps(
                {"id": it["id"], "probs": label_probs}, sort_keys=True))

    # --- writers (O_EXCL, 0600) + aggregate-only report ---
    files = {
        "predictions_official_mean_description.jsonl": "mean_description",
        "predictions_SENSITIVITY_sum_description_nonofficial.jsonl": "sum_description",
        "predictions_SENSITIVITY_mean_fullline_nonofficial.jsonl": "mean_fullline",
    }
    out_shas = {}
    for fname, key in files.items():
        out_shas[fname] = write_predictions_oexcl(out_dir / fname, predictions[key])

    try:
        worktree_head = subprocess.check_output(
            ["git", "-C", str(wt), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        worktree_head = None
    label = C.disclosure_label(eval_T, C.LINE3_TRAINED_MAX_T)
    report = {
        "schema": REPORT_SCHEMA,
        "aggregator": {"name": AGGREGATOR_NAME, "version": AGGREGATOR_VERSION},
        "aggregate_only": True,
        "raw_rows_ids_prose_or_token_strings_in_report": False,
        "line": "line3",
        "lp_provenance": args.lp_provenance,
        "evidence_class": evidence_class,
        "synthetic_overrides": synthetic_overrides,
        "non_official_note": ("explicit synthetic overrides or synthetic lp "
                              "provenance label the run non-official and it "
                              "cannot satisfy canonical evidence")
                              if synthetic_overrides else None,
        "official_eval_authorized": False,
        "official_status_note": ("no Line-3 lead GO exists yet; official "
                                 "metrics require the lead-GO'd device run "
                                 "(checkpoint + census eval T + pad probe)"),
        "rows": n_items,
        "emission_positions": len(records),
        "expected_positions_sum_len_minus_1": expected_total,
        "item_id_list_sha256": id_list_sha,
        "items_source_sha256": items_source_sha,
        "emission_sha256": C.sha256_file(emission_path),
        "emission_bytes": emission_bytes,
        "emission_header_bytes": C.EMISSION_HEADER_BYTES,
        "emission_record_bytes": C.EMISSION_RECORD_BYTES,
        "pack_dir": str(pack),
        "pack_dir_entries": pack_dir_entries,
        "pack_file_sha256": pack_shas,
        "pack_meta_max_seq_len": pack_meta_max_seq_len,
        "arm_vocab_sha256": vocab_sha_actual,
        "arm_meta_sha256": arm_meta_sha_actual,
        "arm_role_image_sha256": roles["role_image_sha256"],
        "arm_pin_mode": arm_pin_note,
        "arm_unk_token": unk,
        "arm_pad_token": pad,
        "valid_region_unk_count": valid_region_unk_count,
        "tokenizer_path": str(tok_path),
        "tokenizer_sha256": tokenizer_sha_actual,
        "formatter_sha256": formatter_shas,
        "score_py_sha256": C.SCORE_PY_SHA256,
        "eval_T": eval_T,
        "eval_T_source": "argv --eval-T cross-checked vs pack meta/token-array/max-valid-len",
        "token_array_T": T,
        "token_array_bytes": token_array_bytes,
        "max_valid_len": max_valid_len,
        "enforced_expectations": {
            "rows": expect_rows,
            "positions": expect_positions,
            "emission_bytes": expect_emission_bytes,
            "source": ("argv --expect-*" if (args.expect_rows is not None or
                                             args.expect_positions is not None or
                                             args.expect_emission_bytes is not None)
                       else "pack-derived sum(len-1) only"),
        },
        "extrapolation_label": label,
        "checkpoint_header_as_computed": checkpoint_header,
        "run_context_recorded_not_verified": dict(C.LINE3_RUN_CONTEXT),
        "reducers": {
            "official": "MEAN over description_span",
            "sensitivities": ["SUM over description_span (non-official)",
                              "MEAN over full line incl id: prefix (non-official)"],
        },
        "aggregation": "float64 fixed-order ascending t within option, "
                       "ascending j; softmax float64 subtract-max ascending j; "
                       "adapter position_probs_to_label_probs VERBATIM",
        "output_files_sha256": out_shas,
        "worktree_head": worktree_head,
    }
    rp = Path(args.report)
    if rp.exists():
        fail(f"report exists (O_EXCL): {rp}")
    fd = os.open(rp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.chmod(rp, 0o600)
    print(json.dumps({"status": "AGGREGATE_OK", "line": "line3",
                      "rows": n_items, "positions": len(records),
                      "eval_T": eval_T, "evidence_class": evidence_class,
                      "extrapolation_label": label,
                      "lp_provenance": args.lp_provenance,
                      "outputs": out_shas, "report": str(rp)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
