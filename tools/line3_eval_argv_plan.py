#!/usr/bin/env python3
"""line3_eval_argv_plan.py — file the standalone DO-NOT-SUBMIT Line-3 eval
argv plan evidence artifact (lead review b757592c85fa deviations 1-4).

CPU-only. Verifies every input pin fail-closed, then writes ONE 0600 O_EXCL
JSON artifact covering:

  1. Exact probe row-ID list + count: cross-checks the filed probe row map
     against an independent recomputation of select_probe_indices over the
     pinned full-pack odreal_len.bin (count is DERIVED, never hardcoded).
  2. Discrete full-2311 + probe argv plan with all pins, direct-binary and
     colab-wrapper forms, aggregation + scoring argv, expected markers.
  3. Additive corrections for stale nested "TBD" notes in SHA-cited evidence
     reports (originals untouched; authoritative values filed here).
  4. Exact test invocation + count disclosure (counts are
     invocation-dependent; the flat PREP-SUMMARY lm_line3_v16645=50 was the
     --emit-sample invocation, not the default run).

Also files the structural finding that the draft "T_low=1024 with over-T
rows in the pack" probe plan is infeasible under the no-truncation
invariant (empirical over_T_strict abort proof is an input pin).

No GPU/Modal/submit/checkpoint use. No raw OD text or item IDs in output
(row IDs are canonical original_row_index values only).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C
from line3_eval_pack import (PackBuildError, PROBE_FIRST_PINNED_ROWS,
                             git_head_or_none, select_probe_indices)

EVIDENCE_DIR = Path(
    "/home/carlid/dev/m5-rig/private/pod-eval-line3-evidence")
LINE2_CARD = Path(
    "/home/carlid/dev/m5-rig/private/pod-scaling-ladder-evidence"
    "/LINE2-BASELINE-CARD.md")
REVIEW_V2 = ("b757592c85fa (private/lead-line3-eval-review-v2/REVIEW-RESULT.md)")

# Input pin defaults (fail-closed; overridable via --expect-* for tests).
PIN = {
    "full_len_bin": "f0cc18ffe4e4f451b45ba623e0aaa87ac93b831e85d857fe3ff2413709876ddd",
    "probe_row_map": "b668b662958c78973fe217d23cadfede5157b1281fdf04ef9526bdef71870e7c",
    "probe_pack_report": "3f2464a3511e41c62ca5936ed471336d50a814bc3dd554b2983eb87e727e19dd",
    "full_pack_report": "31cb18b40261a236cf9bf23d6e29067edd38ebd7ffdc9061e9c5c4c9e6cc4818",
    "census_report": "d3a836a6276f001ebe130be3d1708d66f28e986aa55c8326044a43828736b1d6",
    "realpack_agg_report": "55c3c91036dc522995612bcc5d02220d26e3df8f34cbd4d365f0daaabd817bee",
    "smoke_pack_report": "ebcd13d0973073ad2e2767e0872bd503bf3b179563dda3b41ba2768976dcc1b2",
    "smoke_agg_report": "c78913efae3858cc5503649ec9f01399ac3617e36f8ff712db9e3d18d2589978",
    "abort_proof": "04ee2f895fc2f51a2f73e4a07d71e56ca1725a6e029278a0b53e66aa1e7756ed",
    "abort_log": "7aecccbf8bd0813c28d0f752b56f7a9ac8ce401f43ef07248eb88c4373a6831f",
    "prep_summary": "53c1b10df7c6f8d8021b149704473759dd7820733a24c9506123815748de9dcd",
    "line2_card": "69b42d3d7e2ff7c3ddbd069260733dd85b20bc4812c7b1781eea695cdda5906d",
}

ARCH = "--d-model 512 --n-heads 16 --n-layers 4 --d-ff 2048"
CKPT = "<LEAD-GO:checkpoint-bin>"
SEED = "<LEAD-GO:seed>"
CAP = "<LEAD-GO:max-seconds>"
POOL_CAP = "<LEAD-GO:pool-cap-s>"
EVAL_DIR = "<EVAL-EVIDENCE-DIR>"


def _load_len_bin(path: Path) -> list[int]:
    b = path.read_bytes()
    if len(b) % 4:
        raise C.Line3EvalError("len_bin_size_not_multiple_of_4")
    return list(struct.unpack(f"<{len(b) // 4}i", b))


def _cross_check_probe(lens: list[int], row_map: dict) -> dict:
    """Independently recompute the probe selection from the pinned full-pack
    length array and fail-closed cross-check every filed row-map figure."""
    try:
        sel = select_probe_indices(
            lens, trained_max_t=C.LINE3_TRAINED_MAX_T,
            first_pinned=PROBE_FIRST_PINNED_ROWS)
    except PackBuildError as e:
        raise C.Line3EvalError(f"probe_selection_recompute_failed:{e}")
    rows = row_map.get("rows") or []
    if [r.get("original_row_index") for r in rows] != sel["indices"]:
        raise C.Line3EvalError("row_map_index_list_mismatch")
    for r in rows:
        i = r["original_row_index"]
        if r.get("valid_len") != lens[i]:
            raise C.Line3EvalError("row_map_valid_len_mismatch")
        if bool(r.get("over_trained_T")) != (lens[i] > C.LINE3_TRAINED_MAX_T):
            raise C.Line3EvalError("row_map_over_T_flag_mismatch")
    pred = sum(lens[i] - 1 for i in sel["indices"])
    nbytes = C.EMISSION_HEADER_BYTES + C.EMISSION_RECORD_BYTES * pred
    beyond = sum(max(0, lens[i] - C.LINE3_TRAINED_MAX_T) for i in sel["indices"])
    checks = {
        "row_count": (row_map.get("row_count"), len(sel["indices"])),
        "over_trained_T_row_count": (row_map.get("over_trained_T_row_count"),
                                     len(sel["over_trained_T"])),
        "first_pinned_row_count": (row_map.get("first_pinned_row_count"),
                                   sel["first_pinned_count"]),
        "longest_original_row_index": (row_map.get("longest_original_row_index"),
                                       sel["longest_index"]),
        "longest_row_added_by_selection": (row_map.get("longest_row_added_by_selection"),
                                           sel["longest_added"]),
        "predicted_positions": (row_map.get("predicted_positions"), pred),
        "expected_emission_bytes_derived": (row_map.get("expected_emission_bytes_derived"),
                                            nbytes),
        "beyond_trained_T_valid_token_positions": (
            row_map.get("beyond_trained_T_valid_token_positions"), beyond),
        "valid_tokens": (row_map.get("valid_tokens"),
                         sum(lens[i] for i in sel["indices"])),
    }
    for k, (got, want) in checks.items():
        if got != want:
            raise C.Line3EvalError(f"row_map_field_mismatch:{k}:got={got}:want={want}")
    return {"selection": sel, "predicted_positions": pred,
            "expected_emission_bytes": nbytes, "beyond_trained_T_positions": beyond,
            "valid_tokens": sum(lens[i] for i in sel["indices"])}


def _walk_stale(o, path, entries, top_t) -> None:
    if isinstance(o, dict):
        for k, v in o.items():
            _walk_stale(v, f"{path}.{k}" if path else str(k), entries, top_t)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            _walk_stale(v, f"{path}[{i}]", entries, top_t)
    elif isinstance(o, str):
        if o.startswith("TBD (OD census"):
            entries.append({
                "json_path": path, "stale_text": o,
                "status": "corrected_additively",
                "authoritative_text": (
                    f"this artifact's top-level eval_T={top_t} is authoritative; "
                    "Line-3 census candidate eval T=1752 (strict longest-row "
                    "canonical row 825; lead confirms the exact eval T at the "
                    "eval GO)")})
        elif o.startswith("TBD (lead pins at eval GO"):
            entries.append({
                "json_path": path, "stale_text": o,
                "status": "retained_still_valid",
                "authoritative_text": (
                    "seed is genuinely unpinned until the lead's exact eval GO "
                    "(Line-2 used 42); not stale")})


def _stale_corrections(labeled_files: list[tuple[str, Path, str]]) -> list[dict]:
    out = []
    for label, path, sha in labeled_files:
        C.require_sha(path, sha, label)
        doc = json.loads(path.read_text(encoding="utf-8"))
        top_t = doc.get("eval_T")
        entries = []
        note = doc.get("eval_T_note")
        if isinstance(note, str) and note.startswith("census-TBD"):
            entries.append({
                "json_path": "eval_T_note", "stale_text": note,
                "status": "corrected_additively",
                "authoritative_text": (
                    f"this artifact's top-level eval_T={top_t} is authoritative; "
                    "Line-3 census candidate eval T=1752 (lead confirms the exact "
                    "eval T at the eval GO); structural strictness enforced "
                    "(over-T aborts, meta/token-array/max-valid-len T agree)")})
        _walk_stale(doc, "", entries, top_t)
        if entries:
            out.append({"file": str(path), "file_sha256": sha,
                        "top_level_eval_T": top_t, "observations": entries})
    return out


def _direct_argv(rows: int, out_name: str) -> str:
    return (f"./build/lm_gold_eval --data <STAGED_DATA_DIR_exactly_4_pack_files> "
            f"--split odreal --checkpoint {CKPT} --out {out_name} {ARCH} "
            f"--compute-dtype fp32 --seed {SEED} --batch-size 1 --max-rows 0 "
            f"--max-seconds {CAP} --expect-vocab-sha {C.LINE3_VOCAB_SHA256} "
            f"--expect-role-sha {C.LINE3_ROLE_IMAGE_SHA256} --expect-unk 1 "
            f"--expect-rows {rows}")


def _colab_argv(rows: int, local_out: str) -> str:
    return (f"python3 colab_run.py --gpu T4 --time-budget {POOL_CAP} --lm-gold-eval "
            f"--split odreal --checkpoint <LEAD-GO:local-checkpoint-path> {ARCH} "
            f"--seed {SEED} --compute-dtype fp32 --batch-size 1 --max-rows 0 "
            f"--max-seconds {CAP} --emit-out emission.bin --emit-out-local "
            f"{local_out} --expect-vocab-sha {C.LINE3_VOCAB_SHA256} "
            f"--expect-role-sha {C.LINE3_ROLE_IMAGE_SHA256} --expect-unk 1 "
            f"--expect-rows {rows}")


def _agg_argv(pack_shas: dict, eval_t, rows, positions, nbytes,
              out_dir: str, report: str) -> str:
    return (f"python3 tools/line3_lm_gold_aggregate.py --worktree <WORKTREE> "
            f"--emission <EMISSION_BIN> --pack <PACK_DIR> "
            f"--items <ITEMS_JSONL> --source {C.OD_SOURCE_PATH} "
            f"--checkpoint {CKPT} --eval-T {eval_t} --out-dir {out_dir} "
            f"--report {report} --lp-provenance device --expect-rows {rows} "
            f"--expect-positions {positions} --expect-emission-bytes {nbytes} "
            f"--line3-pack-meta-sha256 {pack_shas['meta.json']} "
            f"--line3-pack-tokens-sha256 {pack_shas['odreal_tokens.bin']} "
            f"--line3-pack-len-sha256 {pack_shas['odreal_len.bin']} "
            f"--line3-pack-vocab-sha256 {pack_shas['vocab.json']}")


def build_plan(evdir: Path, line2_card: Path, expect: dict) -> dict:
    prep = evdir / "line3-eval-prep"
    paths = {
        "full_len_bin": prep / "pack-T1752" / "odreal_len.bin",
        "probe_row_map": prep / "probe_row_map_T1752.json",
        "probe_pack_report": prep / "probe_pack_report_T1752.json",
        "full_pack_report": prep / "pack_report_T1752.json",
        "census_report": prep / "census_report.json",
        "realpack_agg_report": prep / "realpack_agg_report.json",
        "smoke_pack_report": evdir / "e2e-smoke" / "pack_report.json",
        "smoke_agg_report": evdir / "e2e-smoke" / "agg_report.json",
        "abort_proof": prep / "probe-T1024-infeasibility-proof.json",
        "abort_log": prep / "probe-T1024-abort-stderr.log",
        "prep_summary": prep / "PREP-SUMMARY.json",
        "line2_card": line2_card,
    }
    for name, p in paths.items():
        C.require_sha(p, expect[name], name)
    lens = _load_len_bin(paths["full_len_bin"])
    row_map = json.loads(paths["probe_row_map"].read_text(encoding="utf-8"))
    probe_rep = json.loads(paths["probe_pack_report"].read_text(encoding="utf-8"))
    full_rep = json.loads(paths["full_pack_report"].read_text(encoding="utf-8"))
    census = json.loads(paths["census_report"].read_text(encoding="utf-8"))
    abort = json.loads(paths["abort_proof"].read_text(encoding="utf-8"))
    prep_sum = json.loads(paths["prep_summary"].read_text(encoding="utf-8"))

    x = _cross_check_probe(lens, row_map)
    sel = x["selection"]
    if probe_rep.get("verdict") != "PASS__PROBE_PACK_BUILT":
        raise C.Line3EvalError("probe_pack_report_verdict")
    if probe_rep.get("eval_T") != row_map.get("eval_T"):
        raise C.Line3EvalError("probe_eval_T_mismatch")
    cand = census["eval_T_ruling_candidate"]
    eval_t = cand["candidate_eval_T"]
    if row_map.get("eval_T") != eval_t or full_rep.get("eval_T") != eval_t:
        raise C.Line3EvalError("eval_T_disagreement_across_reports")
    cc = census["canonical_census"]
    if len(lens) != cc["rows"] or full_rep.get("rows") != cc["rows"]:
        raise C.Line3EvalError("row_count_disagreement")
    if len(sel["over_trained_T"]) != cc["over_trained_T_rows"]:
        raise C.Line3EvalError("over_T_count_disagreement_vs_census")
    if x["beyond_trained_T_positions"] != cc["beyond_trained_T_valid_token_positions"]:
        raise C.Line3EvalError("beyond_T_positions_disagreement_vs_census")
    full_pred = full_rep["predicted_positions"]
    full_bytes = full_rep["expected_emission_bytes_derived"]
    if full_bytes != C.EMISSION_HEADER_BYTES + C.EMISSION_RECORD_BYTES * full_pred:
        raise C.Line3EvalError("full_emission_bytes_formula")
    label = cand["disclosure_label"]
    ceiling = census["capacity"]["max_safe_eval_T_at_B1_H16"]
    n_heads = C.LINE3_RUN_CONTEXT["n_heads"]
    int_max = census["capacity"]["int_max"]

    probe_shas = probe_rep["file_sha256"]
    full_shas = full_rep["file_sha256"]
    items_path = census["canonical_items_path"]
    items_sha = census["canonical_items_sha256"]

    def cap_ok(t: int) -> str:
        v = t * t * n_heads * 1
        return f"{t}^2*{n_heads}*1={v} {'<' if v < int_max else '>='} {int_max}"

    stale_files = [
        ("full_pack_report", paths["full_pack_report"], expect["full_pack_report"]),
        ("realpack_agg_report", paths["realpack_agg_report"], expect["realpack_agg_report"]),
        ("probe_pack_report", paths["probe_pack_report"], expect["probe_pack_report"]),
        ("smoke_pack_report", paths["smoke_pack_report"], expect["smoke_pack_report"]),
        ("smoke_agg_report", paths["smoke_agg_report"], expect["smoke_agg_report"]),
    ]
    corrections = _stale_corrections(stale_files)

    probe_build_tmpl = (
        f"python3 tools/line3_eval_pack.py --eval-T <T> --items {items_path} "
        f"--items-sha256 {items_sha} --source {C.OD_SOURCE_PATH} --probe-pack "
        f"--row-map <ROW_MAP_JSON_outside_pack_dir> --out-dir <PROBE_PACK_DIR> "
        f"--report <PROBE_PACK_REPORT_JSON>")

    plan = {
        "schema": "pod-eval-line3-eval-argv-plan-v1",
        "status": ("DO NOT SUBMIT - plan only. No checkpoint/GPU/Modal/submit has "
                   "occurred. Device runs (pad probe, official eval) require a "
                   "separate exact-argv lead GO after job 927bd63f terminal push "
                   "and checkpoint identity verification."),
        "generated_by": {
            "tool": "tools/line3_eval_argv_plan.py",
            "worktree_head": git_head_or_none(WORKTREE),
            "review": REVIEW_V2,
        },
        "authority": {
            "cpu_only": True, "gpu_used": False, "modal_used": False,
            "modal_spend": 0.0, "submit_authorized": False,
            "official_eval_authorized": False, "promotion": False,
            "od_eval_only": True, "raw_od_written": False,
            "score_py_sha256": C.SCORE_PY_SHA256,
            "score_py_note": "unmodified; rehashed before/after every run",
        },
        "input_pins": {name: {"path": str(p), "sha256": expect[name]}
                       for name, p in paths.items()},
        "probe_row_ids": {
            "deviation": "review b757592c85fa deviation 1 (exact row-ID list + count)",
            "rule": ("union of all over-trained-T rows + first "
                     f"{PROBE_FIRST_PINNED_ROWS} pinned rows + unique longest row "
                     "only if absent (select_probe_indices, Line-2 ruling pattern); "
                     "fail-closed on overlap / non-unique longest / duplicates"),
            "trained_max_T": C.LINE3_TRAINED_MAX_T,
            "first_pinned": PROBE_FIRST_PINNED_ROWS,
            "counts": {
                "over_trained_T_rows": len(sel["over_trained_T"]),
                "first_pinned_rows": sel["first_pinned_count"],
                "longest_original_row_index": sel["longest_index"],
                "longest_added_by_selection": sel["longest_added"],
                "union_count": len(sel["indices"]),
                "union_count_note": "DERIVED by recomputation, not hardcoded",
            },
            "cross_check": {
                "recomputed_from": (f"{paths['full_len_bin']} sha {expect['full_len_bin']} "
                                    "via select_probe_indices"),
                "matches_filed_row_map": True,
                "row_map_sha256": expect["probe_row_map"],
                "row_map_path": str(paths["probe_row_map"]),
            },
            "row_id_semantics": (
                "row IDs are canonical original_row_index values (the identifier "
                "class used by pack/emission/row-map/comparator). Raw OD item IDs "
                "are deliberately excluded per the row-map contract; canonical "
                f"id-list sha {census['canonical_id_list_sha256']} pins "
                "index-to-item identity."),
            "derived_totals": {
                "valid_tokens": x["valid_tokens"],
                "predicted_positions": x["predicted_positions"],
                "expected_emission_bytes": x["expected_emission_bytes"],
                "beyond_trained_T_positions": x["beyond_trained_T_positions"],
            },
            "probe_pack_T1752": {
                "report_sha256": expect["probe_pack_report"],
                "file_sha256": probe_shas,
                "verdict": probe_rep["verdict"],
            },
        },
        "structural_finding_probe_T_low_1024": {
            "infeasible": True,
            "finding": ("a probe pack at eval-T=1024 containing the accepted "
                        "superset (over-T rows up to valid_len 1752) cannot be "
                        "built: strict no-truncation (emit_row_at_t raises "
                        "over_T_strict; verify_pack_dir raises "
                        "max_valid_len_exceeds_argv_T) and the runner has no "
                        "--seq-len flag (truncation impossible by construction, "
                        "pre-registration R3, src/lm_gold_eval.cpp header)"),
            "empirical": {
                "argv": abort["empirical"]["argv"],
                "exit_code": abort["empirical"]["exit_code"],
                "stderr_marker": abort["empirical"]["stderr_marker"],
                "files_written": abort["empirical"]["files_written"],
                "abort_proof_sha256": expect["abort_proof"],
                "abort_log_sha256": expect["abort_log"],
            },
            "first_over_T_row_index": (min(sel["over_trained_T"])
                                       if sel["over_trained_T"] else None),
            "contrast_line2_as_executed": {
                "pattern": ("T1683 (eval T, exact fit) vs T4096 - both widths >= "
                            "max valid len of the 107 probe rows"),
                "rows": 107,
                "result": "BIT_IDENTICAL 93,368/93,368; both emissions sha 64757e0a...",
                "source": f"LINE2-BASELINE-CARD.md sha {expect['line2_card']}",
            },
            "implication": ("the literal draft 'T_low=1024 with over-T rows in the "
                            "pack' plan is infeasible under the no-truncation "
                            "invariant; lead ruling required on probe T values"),
        },
        "feasible_probe_options": {
            "option_A_primary_line2_pattern": {
                "T_a": eval_t,
                "T_a_pack": "built (see probe_row_ids.probe_pack_T1752)",
                "T_b": "<LEAD-GO:probe-T-high>",
                "T_b_proposals": [
                    {"value": 2048, "note": "conservative device memory",
                     "capacity_check": cap_ok(2048)},
                    {"value": 4096, "note": "Line-2-matched (T1683->T4096)",
                     "capacity_check": cap_ok(4096)},
                ],
                "capacity_ceiling": (f"T^2*n_heads*batch < 2^31-1 -> T <= {ceiling} "
                                     f"at H={n_heads}/B=1 (census capacity); device "
                                     "memory NOT host-verified (no GPU on this host)"),
                "rows": "same derived superset (row map reused; T_b pack build argv below)",
                "comparator": ("emission byte-identity (expected bytes "
                               f"{x['expected_emission_bytes']} at both T) plus "
                               "record-wise bit-identity after original-row-index "
                               f"remapping; pass = {x['predicted_positions']}/"
                               f"{x['predicted_positions']} shared valid-position "
                               "records bit-identical, 0 mismatches"),
                "packaging": ("row map outside data/; staged data/ = exactly the "
                              "4 LM pack files"),
            },
            "option_B_lead_draft_intent_needs_ruling": {
                "description": ("T_low=1024 vs T_high=1752 restricted to rows with "
                                "valid_len <= 1024 (fitting rows only; first-32 "
                                "subset max valid_len 256)"),
                "why_not_primary": ("deviates from the accepted superset mechanics "
                                    "(a T_low=1024 pack cannot contain over-T rows); "
                                    "requires a subset items file or a selection-rule "
                                    "change - lead ruling required"),
                "status": "not filed as primary",
            },
        },
        "argv_plan": {
            "deviation": "review b757592c85fa deviation 2 (discrete full-2311 + probe argv plan, all pins, DO-NOT-SUBMIT)",
            "placeholders_legend": {
                "<LEAD-GO:...>": "pinned by the lead in the exact eval GO",
                "<EVAL-EVIDENCE-DIR>": ("final run evidence dir named at GO "
                                        "(proposed: private/pod-eval-line3-evidence/line3-eval-run/)"),
                "<STAGED_DATA_DIR_exactly_4_pack_files>": ("remote data/ containing "
                                                            "exactly meta.json, vocab.json, "
                                                            "odreal_tokens.bin, odreal_len.bin"),
            },
            "probe_pack_build_Ta_executed_argv": probe_build_tmpl.replace(
                "<T>", str(eval_t)).replace(
                "<ROW_MAP_JSON_outside_pack_dir>", str(paths["probe_row_map"])).replace(
                "<PROBE_PACK_DIR>", str(prep / "probe-pack-T1752")).replace(
                "<PROBE_PACK_REPORT_JSON>", str(paths["probe_pack_report"])),
            "probe_pack_build_Tb_template_argv": probe_build_tmpl.replace(
                "<T>", "<LEAD-GO:probe-T-high>"),
            "probe_run_direct_binary_argv_Ta": _direct_argv(
                len(sel["indices"]), "emission.bin"),
            "probe_run_direct_binary_argv_Tb": _direct_argv(
                len(sel["indices"]), "emission.bin"),
            "probe_run_colab_wrapper_argv_Ta": _colab_argv(
                len(sel["indices"]), f"{EVAL_DIR}/probe-T{eval_t}-emission.bin"),
            "probe_run_colab_wrapper_argv_Tb": _colab_argv(
                len(sel["indices"]), f"{EVAL_DIR}/probe-T<LEAD-GO:probe-T-high>-emission.bin"),
            "official_run_direct_binary_argv": _direct_argv(
                full_rep["rows"], "emission.bin"),
            "official_run_colab_wrapper_argv": _colab_argv(
                full_rep["rows"], f"{EVAL_DIR}/official-T{eval_t}-emission.bin"),
            "expected_markers_official": {
                "lm_meta": (f"vocab_size={census['vocab_size']} max_seq_len={eval_t} "
                            "k_max=8 pad=0 unk=1 sep=3 decide=4 lm_mode_required=1"),
                "model": (f"d_model=512 n_heads=16 n_layers=4 d_ff=2048 "
                          f"params={C.LINE3_RUN_CONTEXT['num_params']} device=<gpu> lm_mode=1"),
                "checkpoint_identity": ("<LEAD-GO: decoded header identity; must equal "
                                        "sha256('m5-checkpoint-identity-v1\\n'+role_sha+"
                                        "'\\n'+vocab_sha) with num_params "
                                        f"{C.LINE3_RUN_CONTEXT['num_params']}"),
                "EMIT_OK": (f"rows={full_rep['rows']} positions={full_pred} "
                            f"bytes={full_bytes} sha256=<as-computed>"),
            },
            "aggregation_argv_official": _agg_argv(
                full_shas, eval_t, full_rep["rows"], full_pred, full_bytes,
                f"{EVAL_DIR}/official-agg", f"{EVAL_DIR}/official_agg_report.json"),
            "aggregation_argv_probe_Ta": _agg_argv(
                probe_shas, eval_t, len(sel["indices"]), x["predicted_positions"],
                x["expected_emission_bytes"],
                f"{EVAL_DIR}/probe-agg-T{eval_t}", f"{EVAL_DIR}/probe_agg_report_T{eval_t}.json"),
            "aggregation_argv_probe_Tb_template": _agg_argv(
                {k: f"<LEAD-GO:T_b-pack-{k}-sha>" for k in probe_shas},
                "<LEAD-GO:probe-T-high>", len(sel["indices"]), x["predicted_positions"],
                x["expected_emission_bytes"],
                f"{EVAL_DIR}/probe-agg-T<LEAD-GO:probe-T-high>",
                f"{EVAL_DIR}/probe_agg_report_T<LEAD-GO:probe-T-high>.json"),
            "aggregation_items_note": (
                "probe aggregation --items = the superset items in probe-row order "
                "(derived from the row map; SHA recorded at GO); official --items = "
                f"{items_path} sha {items_sha}"),
            "scoring_argv_official": (
                f"python3 tools/line3_score_driver.py --predictions "
                f"{EVAL_DIR}/official-agg/predictions_official_mean_description.jsonl "
                f"--data {items_path} --report {EVAL_DIR}/official_score_report.json "
                f"--evidence-class canonical_inputs --label {label}"),
        },
        "test_invocation_disclosure": {
            "deviation": "review b757592c85fa deviation 4 (exact invocation + count)",
            "build_invocation": ("g++ -std=c++17 -O1 -Wall -Wextra -Werror "
                                 "-I<worktree> [-DLINE3_PROBE_WITH_R6] "
                                 "tools/<suite>.cpp -o <bin>  (codified: "
                                 "tools/test_lm_line3_host_proofs.py::gpp_build)"),
            "cpp_host_suites": {
                "lm_emit_cpu_test": {"run": "<bin>", "marker": "LM_EMIT_CPU_TEST_OK checks=128"},
                "lm_gold_eval_cpu_test": {"run": "<bin>", "marker": "LM_GOLD_EVAL_CPU_TEST_OK checks=33"},
                "lm_layout_cpu_test": {"run": "<bin>", "marker": "LM_LAYOUT_CPU_TEST_OK",
                                        "checks": 21589898,
                                        "note": "count as recorded in PREP-SUMMARY test_counts for this invocation"},
                "lm_bridge_cpu_test": {"run": "<bin>", "marker": "LM_BRIDGE_CPU_TEST_OK checks=36"},
                "lm_line3_v16645_cpu_test": {
                    "build_macro": "-DLINE3_PROBE_WITH_R6",
                    "invocations": [
                        {"run": "<bin>",
                         "marker": "LM_LINE3_V16645_CPU_TEST_OK checks=36",
                         "extra": "7 DIGEST lines (layout/init/ckpt/identity)"},
                        {"run": "<bin> --emit-sample PATH",
                         "marker": ("EMIT_SAMPLE_OK positions=11 bytes=149 "
                                    "sha256=17bb23544607af2ff8f75864251a3bb678a124f0919abfad9d5b9d6306110857"),
                         "final_marker": "LM_LINE3_V16645_CPU_TEST_OK checks=50"},
                        {"run": "<bin> --write-checkpoint PATH",
                         "marker": "LM_LINE3_V16645_CPU_TEST_OK checks=38",
                         "extra": "writes 126,163,036 B checkpoint (92+31,540,736*4)"},
                    ],
                    "note": ("PREP-SUMMARY's flat lm_line3_v16645=50 corresponds to "
                             "the --emit-sample invocation, NOT the default run (36); "
                             "counts are invocation-dependent. Measured 2026-12-29 on "
                             "this host; DIGEST lines match PREP-SUMMARY "
                             "default_off_identity_digests_vs_clean_e014d34."),
                },
            },
            "python_suites": {
                "invocation": "python3 tools/test_<suite>.py (unittest)",
                "total": prep_sum["test_counts"]["python_total"],
                "per_suite": prep_sum["test_counts"]["python_suites"],
                "source": f"PREP-SUMMARY.json sha {expect['prep_summary']}",
            },
        },
        "stale_note_corrections": {
            "deviation": "review b757592c85fa deviation 3 (additive correction of stale nested TBD notes)",
            "policy": ("original SHA-cited reports are UNTOUCHED (SHAs preserved); "
                       "authoritative corrections are filed here additively; report "
                       "templates (line3_eval_common.py LINE3_RUN_CONTEXT, "
                       "line3_eval_pack.py eval_T_note/help, "
                       "line3_lm_gold_aggregate.py help) emit corrected notes from "
                       "the fixing commit onward; docs/LINE3-EVAL-RUNNER.md §7 files "
                       "the additive doc appendix"),
            "corrections": corrections,
        },
        "remaining_gates": {
            "source": REVIEW_V2,
            "checkpoint_collection": ("only after 927bd63f terminal push: exit 0, "
                                      "3000 steps, expected markers, no OOM/errors, "
                                      "stopped session, local/remote checkpoint SHA "
                                      "equality with mode 0600, decoded "
                                      "parameter/vocab/role identity"),
            "then": ("file exact probe IDs/argv artifacts (THIS artifact + row map) "
                     "and obtain a separate exact lead GO before any pad probe or "
                     "official eval"),
            "official_scoring": "unmodified score.py only",
            "promotion": "separate; no promotion claim may rely on this run alone "
                         f"(label {label})",
        },
    }
    return plan


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence-dir", default=str(EVIDENCE_DIR))
    ap.add_argument("--line2-card", default=str(LINE2_CARD))
    ap.add_argument("--out", required=True)
    for name in PIN:
        ap.add_argument(f"--expect-{name.replace('_', '-')}", default=PIN[name])
    args = ap.parse_args(argv)
    expect = {name: getattr(args, f"expect_{name}") for name in PIN}
    plan = build_plan(Path(args.evidence_dir), Path(args.line2_card), expect)
    out = Path(args.out)
    sha = C.write_json_600_oxcl(out, plan)
    summary = {
        "out": str(out), "sha256": sha,
        "union_count": plan["probe_row_ids"]["counts"]["union_count"],
        "predicted_positions": plan["probe_row_ids"]["derived_totals"]["predicted_positions"],
        "expected_emission_bytes": plan["probe_row_ids"]["derived_totals"]["expected_emission_bytes"],
        "stale_note_files_corrected": len(plan["stale_note_corrections"]["corrections"]),
        "status": plan["status"][:60],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
