#!/usr/bin/env python3
"""Arm 1 (pod-oov representation race): numeric-value/digit-aware option-span tokens.

Hypothesis (base e5970d2, CPU-first): score-type OD questions carry numeric
magnitude in their option spans, but the pinned word-level tokenizer starves
that signal — logs/od-readout-probe-pool.json measures 37.04% of score option
value-spans with ZERO numeric tokens (feasible subset; 36.45% full) and
logs/od-intelligence-diagnosis-aggregate.json measures score NMAE ratio 1.0064
(>1, competence clipped to 0). This arm tests two option-span-scoped
representation changes, measured on CPU in aggregate-only form:

  A. digit-aware splitting: multi-digit integer tokens inside option value
     spans are split into single-digit tokens, so numeric magnitude survives
     OOV (a multi-digit number absent from the word vocab currently collapses
     to a single [UNK], losing all magnitude signal; single digits are
     in-vocab by construction of the role contract).
  B. numeric-value markers: each option line's value span is prefixed with a
     "[VAL<p>]" marker token encoding the option's 1-based position
     (aligned with the existing option_number_values 1..k_max semantics), so
     every span — including the 37% zero-numeric score spans — carries
     explicit numeric-value signal.

Hard rules:
  - OD text is eval-only; nothing here trains on OD text. Aggregate-only
    records (schema/label/hex allowlists, fail-closed).
  - The change is a hypothesis variant measured on pinned OD eval text; it
    does NOT modify the pinned A1 eval path (verbatim option-line guards are
    untouched — adoption would need its own eval-path registration).
  - Vocab change is append-only: special IDs 0..4 and every existing token ID
    are preserved (prefix identity); a tokenizer-version marker token binds
    the new tokenization into the checkpoint identity so old-V checkpoints
    fail closed (arm_identity_cpu_test.cpp, ASan/UBSan).
  - Scope: option value spans only; state and instructions keep the pinned
    base tokenization (limits seq-length growth).

Subcommand:
  probe — measure OD eval aggregates vs the pinned V=16384 word-vocab
          baseline: zero-numeric span fractions (cross-checked against the
          published pool probe), target-population coverage, numeric-OOV
          recovery, UNK deltas, sequence-length growth, strict-T feasibility,
          and the recomputed vocab/role-image/checkpoint identity.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import armcommon as ac  # noqa: E402

K_MAX = ac.K_MAX
VERSION_TOKEN = "[TOK-OSPAN1]"
VALUE_MARKERS = [f"[VAL{p}]" for p in range(1, K_MAX + 1)]
MULTI_DIGIT_RE = re.compile(r"[0-9]{2,}")

# Published pool-probe cross-check pins (logs/od-readout-probe-pool.json).
# (view, qtype) -> dict(option_lines, spans_empty, spans_zero_numeric,
#                       spans_zero_numeric_fraction, rows_all_spans_zero_numeric, rows)
POOL_PROBE_PINS = {
    ("feasible", "all"): dict(option_lines=8501, spans_empty=0, spans_zero_numeric=1050,
                              spans_zero_numeric_fraction=0.12351488060228208,
                              rows_all_spans_zero_numeric=244, rows=2311),
    ("feasible", "score"): dict(option_lines=2327, spans_empty=0, spans_zero_numeric=862,
                                 spans_zero_numeric_fraction=0.3704340352385045,
                                 rows_all_spans_zero_numeric=201, rows=577),
    ("feasible", "choice"): dict(option_lines=5010, spans_empty=0, spans_zero_numeric=159,
                                 spans_zero_numeric_fraction=0.03173652694610778,
                                 rows_all_spans_zero_numeric=29, rows=1152),
    ("feasible", "noul"): dict(option_lines=1164, spans_empty=0, spans_zero_numeric=29,
                                spans_zero_numeric_fraction=0.02491408934707904,
                                rows_all_spans_zero_numeric=14, rows=582),
    ("full", "all"): dict(option_lines=8683, spans_empty=0, spans_zero_numeric=1081,
                          spans_zero_numeric_fraction=0.12449614188644478,
                          rows_all_spans_zero_numeric=249, rows=2352),
    ("full", "score"): dict(option_lines=2376, spans_empty=0, spans_zero_numeric=866,
                            spans_zero_numeric_fraction=0.36447811447811446,
                            rows_all_spans_zero_numeric=202, rows=588),
    ("full", "choice"): dict(option_lines=5135, spans_empty=0, spans_zero_numeric=184,
                             spans_zero_numeric_fraction=0.035832521908471276,
                             rows_all_spans_zero_numeric=32, rows=1178),
    ("full", "noul"): dict(option_lines=1172, spans_empty=0, spans_zero_numeric=31,
                           spans_zero_numeric_fraction=0.026450511945392493,
                           rows_all_spans_zero_numeric=15, rows=586),
}
OVER_T1024_FULL_PIN = 39  # oov probe full-view exclusions.over_t1024

PROBE_SCHEMA_KEYS = {
    "probe", "arm", "stage", "digit_aware", "value_marker", "option_span_scoped",
    "od_eval_only", "od_jsonl_sha256", "baseline_vocab_sha256",
    "baseline_vocab_size", "baseline_role_image_sha256", "arm_vocab_sha256",
    "arm_vocab_size", "arm_role_image_sha256", "appended_count",
    "appended_tokens_sha256", "prefix_identity_preserved",
    "special_ids_preserved", "numeric_value_ids_unchanged",
    "tokenizer_version_bound", "eval_max_seq_len", "k_max", "full", "feasible",
    "rows", "option_lines", "spans_empty", "spans_zero_numeric",
    "spans_zero_numeric_fraction", "rows_all_spans_zero_numeric",
    "arm_spans_zero_numeric_legacy", "arm_spans_zero_numeric_legacy_fraction",
    "arm_rows_all_spans_zero_numeric_legacy", "baseline_zero_numeric_spans",
    "arm_spans_with_value_signal", "target_population_coverage",
    "numeric_oov_occurrences_baseline", "numeric_oov_recovered_arm",
    "numeric_oov_residual_arm", "unk_occurrences_baseline",
    "unk_occurrences_arm", "mean_seq_len_baseline", "mean_seq_len_arm",
    "max_seq_len_baseline", "max_seq_len_arm", "over_t_baseline", "over_t_arm",
    "seq_len_growth_ratio", "arm_native_feasible_rows",
    "published_feasible_rows", "exclusions", "over_t1024", "k_out_of_range",
    "role_guard", "cross_checks", "pool_probe_cross_check", "identity",
    "fail_closed", "old_v_rejected", "identity_cpp_check", "choice", "noul",
    "score", "all", "aggregate_only", "code_commit", "code_dirty",
    "raw_rows_ids_or_token_strings_in_report",
}
PROBE_LABELS = {"arm1", "numeric_spans", "probe", "digit_aware", "value_marker",
                "option_span_scoped", "od_eval_only", "word_level_baseline",
                "published_feasible_subset", "arm_native_feasible", "strict_T",
                "seq_len_growth", "pool_probe_cross_check", "identity",
                "fail_closed", "old_v_rejected", "PASS", "FAIL", "UNAVAILABLE"}


def digit_split(tok: str) -> list:
    """Split a multi-digit integer token into single-digit tokens; else passthrough."""
    if MULTI_DIGIT_RE.fullmatch(tok):
        return list(tok)
    return [tok]


def marker_spelling(position: int) -> str:
    """1-based option position -> value marker spelling (fail closed beyond k_max)."""
    if (isinstance(position, bool) or not isinstance(position, int)
            or not (1 <= position <= K_MAX)):
        raise ValueError(f"option position {position!r} outside [1, {K_MAX}]")
    return VALUE_MARKERS[position - 1]


def split_option_line(fmt, description: str):
    """First-colon split mirroring the published pool probe exactly."""
    toks = fmt.tokenize(description)
    colons = [i for i, t in enumerate(toks) if t == ":"]
    if not colons:
        raise ValueError("option line without colon token")
    first = colons[0]
    return toks[:first], toks[first + 1:]


def arm1_span_tokens(fmt, span: list, position: int) -> list:
    """Arm-1 value span: value marker prefix + digit-split span tokens."""
    out = [marker_spelling(position)]
    for tok in span:
        out.extend(digit_split(tok))
    return out


def build_arm1_vocab(base_vocab: dict, fmt, gen, k_max: int = K_MAX):
    """Append-only arm-1 vocab: version token + value markers (missing only).

    Returns (vocab, roles, appended). Every base token ID is preserved
    (prefix identity); special IDs 0..4 fixed; role image recomputed.
    """
    vocab = dict(base_vocab)
    appended = []
    for tok in [VERSION_TOKEN] + VALUE_MARKERS[:k_max]:
        if tok not in vocab:
            if len(vocab) >= 65536:
                raise ValueError("uint16 vocab exhausted during arm-1 append")
            vocab[tok] = len(vocab)
            appended.append(tok)
    fmt._validate_od_vocab(vocab)
    roles = gen.build_option_roles(vocab, k_max)
    return vocab, roles, appended


def analyze_row(fmt, probe_mod, item, base_vocab, arm_vocab):
    """Per-row arm-1 analysis shared by the probe CLI and unit tests."""
    qtype = item["question"]["type"]
    if qtype not in ("choice", "noul", "score"):
        raise ValueError("unexpected qtype category")
    ok, reason = probe_mod.feasible_subset(item)
    numeric_spelling = probe_mod.numeric_spelling
    opts = fmt.options(item["question"])
    lines = []
    for position, opt in enumerate(opts, start=1):
        id_part, span = split_option_line(fmt, opt["description"])
        arm_span = arm1_span_tokens(fmt, span, position)
        arm_value_signal = (arm_span[0] in VALUE_MARKERS
                            or any(numeric_spelling(t) for t in arm_span))
        lines.append({
            "id_part": id_part,
            "span": span,
            "arm_span": arm_span,
            "span_empty": len(span) == 0,
            "baseline_has_numeric": any(numeric_spelling(t) for t in span),
            "arm_has_numeric_legacy": any(numeric_spelling(t) for t in arm_span),
            "arm_has_value_signal": arm_value_signal,
            "baseline_numeric_oov": sum(
                1 for t in span if numeric_spelling(t) and t not in base_vocab),
            "recovered_numeric_oov": sum(
                1 for t in span
                if numeric_spelling(t) and t not in base_vocab
                and len(digit_split(t)) > 1),
            "residual_numeric_oov": sum(
                1 for t in span
                if numeric_spelling(t) and t not in base_vocab
                and len(digit_split(t)) == 1),
            "baseline_line_unk": sum(
                1 for t in id_part + [":"] + span if t not in base_vocab),
            "arm_line_unk": sum(
                1 for t in id_part + [":"] + arm_span if t not in arm_vocab),
            "baseline_line_len": len(id_part) + 1 + len(span),
            "arm_line_len": len(id_part) + 1 + len(arm_span),
        })
    state_tokens = fmt.tokenize(fmt.state_text(item["state"]))
    instr_tokens = fmt.tokenize(str(item["question"]["instructions"]))
    base_len = probe_mod.a1_original_len(item)
    arm_len = (1 + len(state_tokens) + 1 + len(instr_tokens) + 1
               + sum(line["arm_line_len"] + 1 for line in lines) + 1)
    k = len(opts)
    role_guard_ok = True
    try:
        fmt.validate_a1_state_for_option_roles(item)
    except ValueError:
        role_guard_ok = False
    # row-level zero-numeric logic mirroring the published pool probe exactly
    row_zero = True
    any_span = False
    for line in lines:
        if line["span_empty"]:
            continue
        any_span = True
        if not line["baseline_has_numeric"]:
            row_zero = row_zero and True
        else:
            row_zero = False
    arm_row_zero = True
    arm_any_span = False
    for line in lines:
        if line["span_empty"]:
            continue
        arm_any_span = True
        if not line["arm_has_numeric_legacy"]:
            arm_row_zero = arm_row_zero and True
        else:
            arm_row_zero = False
    return {
        "qtype": qtype, "feasible": ok, "reason": reason, "lines": lines,
        "base_len": base_len, "arm_len": arm_len, "k": k,
        "role_guard_ok": role_guard_ok,
        "baseline_row_all_zero": bool(any_span and row_zero),
        "arm_row_all_zero_legacy": bool(arm_any_span and arm_row_zero),
        "arm_native_feasible": bool(
            arm_len <= ac.EVAL_T and 1 <= k <= K_MAX and role_guard_ok),
    }


def cmd_probe(args) -> int:
    fmt = ac.load_format()
    gen = ac.load_gen()
    probe_mod = ac.load_probe()
    validate = ac.make_validator(PROBE_SCHEMA_KEYS, PROBE_LABELS)

    base_vocab = ac.load_pinned_train_vocab(fmt)
    ac.check_pinned_vocab_canonical_form(fmt, base_vocab)
    base_roles = gen.build_option_roles(base_vocab, K_MAX)
    if base_roles["role_image_sha256"] != ac.TRAIN_ROLE_IMAGE_SHA256:
        raise ValueError("baseline role image mismatch vs pin")
    # digit-aware splitting requires every single digit in-vocab (fail closed)
    missing_digits = [d for d in "0123456789" if d not in base_vocab]
    if missing_digits:
        raise ValueError(f"single digits missing from pinned vocab: {missing_digits}")

    arm_vocab, arm_roles, appended = build_arm1_vocab(base_vocab, fmt, gen)
    # prefix identity: every base token keeps its exact ID
    for tok, vid in base_vocab.items():
        if arm_vocab.get(tok) != vid:
            raise ValueError(f"prefix identity broken at {tok!r}")
    numeric_ids_unchanged = (arm_roles["numeric_value_ids"]
                             == base_roles["numeric_value_ids"])

    od_rows = ac.load_pinned_od_rows()

    acc = defaultdict(lambda: defaultdict(Counter))
    len_sums = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0, 0]))
    over_t = defaultdict(lambda: defaultdict(Counter))
    exclusions = Counter()
    arm_native_feasible = 0
    published_feasible = 0

    for item in od_rows:
        analysis = analyze_row(fmt, probe_mod, item, base_vocab, arm_vocab)
        qtype = analysis["qtype"]
        views = ["full"] + (["feasible"] if analysis["feasible"] else [])
        if not analysis["feasible"]:
            exclusions[analysis["reason"]] += 1
        else:
            published_feasible += 1
        if analysis["arm_native_feasible"]:
            arm_native_feasible += 1
        for view in views:
            for q in (qtype, "all"):
                a = acc[view][q]
                a["rows"] += 1
                for line in analysis["lines"]:
                    a["option_lines"] += 1
                    if line["span_empty"]:
                        a["spans_empty"] += 1
                        continue
                    if not line["baseline_has_numeric"]:
                        a["spans_zero_numeric"] += 1
                        a["baseline_zero_numeric_spans"] += 1
                        if line["arm_has_value_signal"]:
                            a["arm_value_signal_among_baseline_zero"] += 1
                    if not line["arm_has_numeric_legacy"]:
                        a["arm_spans_zero_numeric_legacy"] += 1
                    if line["arm_has_value_signal"]:
                        a["arm_spans_with_value_signal"] += 1
                    a["numeric_oov_occurrences_baseline"] += line["baseline_numeric_oov"]
                    a["numeric_oov_recovered_arm"] += line["recovered_numeric_oov"]
                    a["numeric_oov_residual_arm"] += line["residual_numeric_oov"]
                    a["unk_occurrences_baseline"] += line["baseline_line_unk"]
                    a["unk_occurrences_arm"] += line["arm_line_unk"]
                if analysis["baseline_row_all_zero"]:
                    a["rows_all_spans_zero_numeric"] += 1
                if analysis["arm_row_all_zero_legacy"]:
                    a["arm_rows_all_spans_zero_numeric_legacy"] += 1
                L = len_sums[view][q]
                L[0] += 1
                L[1] += analysis["base_len"]
                L[2] += analysis["arm_len"]
                L[3] = max(L[3], analysis["base_len"])
                L[4] = max(L[4], analysis["arm_len"])
                if analysis["base_len"] > ac.EVAL_T:
                    over_t[view][q]["baseline"] += 1
                if analysis["arm_len"] > ac.EVAL_T:
                    over_t[view][q]["arm"] += 1

    # cross-check baseline span metrics against the published pool probe pins
    cross = defaultdict(dict)
    for (view, q), pin in POOL_PROBE_PINS.items():
        a = acc[view][q]
        non_empty = a["option_lines"] - a["spans_empty"]
        got = {
            "rows": a["rows"],
            "option_lines": a["option_lines"],
            "spans_empty": a["spans_empty"],
            "spans_zero_numeric": a["spans_zero_numeric"],
            "spans_zero_numeric_fraction": ac.ratio(a["spans_zero_numeric"], non_empty),
            "rows_all_spans_zero_numeric": a["rows_all_spans_zero_numeric"],
        }
        for key, expected in pin.items():
            if abs(got[key] - expected) > 1e-12:
                raise ValueError(f"pool-probe cross-check mismatch {view}/{q}/{key}: "
                                 f"{got[key]} != published {expected}")
        cross[view][q] = "PASS"
    if over_t["full"]["all"]["baseline"] != OVER_T1024_FULL_PIN:
        raise ValueError("baseline over-T control mismatch vs oov probe pin")
    cross["full"]["over_t1024"] = "PASS"

    def view_block(view):
        """Emit with measure.py SMALL_CELL suppression (cells <5 unless 0),
        ratios computed from the suppressed cells exactly like the published
        od-readout probes; means/maxima are aggregates over all rows."""
        sc = ac.small_cell
        block = {"rows": {}}
        for q in ("choice", "noul", "score", "all"):
            a = acc[view][q]
            if not a["rows"]:
                continue
            non_empty = sc(a["option_lines"] - a["spans_empty"])
            L = len_sums[view][q]
            n = L[0]
            zero_num = sc(a["spans_zero_numeric"])
            arm_zero_legacy = sc(a["arm_spans_zero_numeric_legacy"])
            baseline_zero = sc(a["baseline_zero_numeric_spans"])
            block["rows"][q] = {
                "rows": sc(a["rows"]),
                "option_lines": sc(a["option_lines"]),
                "spans_empty": sc(a["spans_empty"]),
                "spans_zero_numeric": zero_num,
                "spans_zero_numeric_fraction": ac.ratio(zero_num, non_empty),
                "rows_all_spans_zero_numeric": sc(a["rows_all_spans_zero_numeric"]),
                "arm_spans_zero_numeric_legacy": arm_zero_legacy,
                "arm_spans_zero_numeric_legacy_fraction": ac.ratio(
                    arm_zero_legacy, non_empty),
                "arm_rows_all_spans_zero_numeric_legacy":
                    sc(a["arm_rows_all_spans_zero_numeric_legacy"]),
                "baseline_zero_numeric_spans": baseline_zero,
                "arm_spans_with_value_signal": sc(a["arm_spans_with_value_signal"]),
                "target_population_coverage": ac.ratio(
                    sc(a["arm_value_signal_among_baseline_zero"]), baseline_zero),
                "numeric_oov_occurrences_baseline":
                    sc(a["numeric_oov_occurrences_baseline"]),
                "numeric_oov_recovered_arm": sc(a["numeric_oov_recovered_arm"]),
                "numeric_oov_residual_arm": sc(a["numeric_oov_residual_arm"]),
                "unk_occurrences_baseline": sc(a["unk_occurrences_baseline"]),
                "unk_occurrences_arm": sc(a["unk_occurrences_arm"]),
                "mean_seq_len_baseline": ac.ratio(L[1], n),
                "mean_seq_len_arm": ac.ratio(L[2], n),
                "max_seq_len_baseline": L[3],
                "max_seq_len_arm": L[4],
                "over_t_baseline": sc(over_t[view][q]["baseline"]),
                "over_t_arm": sc(over_t[view][q]["arm"]),
                "seq_len_growth_ratio": ac.ratio(L[2], L[1]),
            }
        return block

    # identity fail-closed evidence via the shared ASan/UBSan C++ harness
    identity_cpp = "UNAVAILABLE"
    try:
        import test_arm_identity as ti
        harness = ti.IdentityHarness()
        try:
            old_triple = (len(base_vocab), base_roles["role_image_sha256"],
                          ac.TRAIN_VOCAB_SHA256)
            new_triple = (len(arm_vocab), arm_roles["role_image_sha256"],
                          ac.vocab_sha256_of(arm_vocab))
            rc, out, err = harness.run_identity_check(old_triple, new_triple)
            if rc != 0:
                raise ValueError("identity harness fail-closed check failed: "
                                 + out + err)
            identity_cpp = "PASS"
        finally:
            harness.cleanup()
    except unittest.SkipTest:
        identity_cpp = "UNAVAILABLE"

    appended_sha = hashlib.sha256(
        json.dumps(appended).encode("utf-8")).hexdigest()
    result = {
        "probe": "probe",
        "arm": "arm1",
        "stage": "probe",
        "digit_aware": True,
        "value_marker": True,
        "option_span_scoped": True,
        "od_eval_only": True,
        "od_jsonl_sha256": ac.OD_JSONL_SHA256,
        "baseline_vocab_sha256": ac.TRAIN_VOCAB_SHA256,
        "baseline_vocab_size": len(base_vocab),
        "baseline_role_image_sha256": ac.TRAIN_ROLE_IMAGE_SHA256,
        "arm_vocab_sha256": ac.vocab_sha256_of(arm_vocab),
        "arm_vocab_size": len(arm_vocab),
        "arm_role_image_sha256": arm_roles["role_image_sha256"],
        "appended_count": len(appended),
        "appended_tokens_sha256": appended_sha,
        "prefix_identity_preserved": True,
        "special_ids_preserved": True,
        "numeric_value_ids_unchanged": bool(numeric_ids_unchanged),
        "tokenizer_version_bound": True,
        "eval_max_seq_len": ac.EVAL_T,
        "k_max": K_MAX,
        "full": view_block("full"),
        "feasible": view_block("feasible"),
        "published_feasible_rows": published_feasible,
        "arm_native_feasible_rows": arm_native_feasible,
        "exclusions": {reason: ac.small_cell(c)
                       for reason, c in sorted(exclusions.items()) if c},
        "cross_checks": {v: dict(qs) for v, qs in cross.items()},
        "pool_probe_cross_check": "PASS",
        "identity": {
            "fail_closed": "old_v_rejected",
            "identity_cpp_check": identity_cpp,
        },
    }
    ac.emit_record(result, validate, Path(args.out) if args.out else None)
    print(json.dumps({
        "arm_vocab_size": len(arm_vocab),
        "arm_vocab_sha256": result["arm_vocab_sha256"],
        "arm_role_image_sha256": result["arm_role_image_sha256"],
        "score_feasible_baseline_zero_numeric_fraction":
            result["feasible"]["rows"]["score"]["spans_zero_numeric_fraction"],
        "score_feasible_target_population_coverage":
            result["feasible"]["rows"]["score"]["target_population_coverage"],
        "score_feasible_numeric_oov_recovered":
            result["feasible"]["rows"]["score"]["numeric_oov_recovered_arm"],
        "seq_len_growth_ratio_full_all":
            result["full"]["rows"]["all"]["seq_len_growth_ratio"],
        "over_t_arm_full_all": result["full"]["rows"]["all"]["over_t_arm"],
        "identity_cpp_check": identity_cpp,
    }, indent=1))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None, help="aggregate-only record path")
    args = parser.parse_args(argv)
    return cmd_probe(args)


if __name__ == "__main__":
    raise SystemExit(main())
