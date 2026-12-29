#!/usr/bin/env python3
"""test_line3_eval_argv_plan.py — synthetic-fixture tests for
tools/line3_eval_argv_plan.py (review b757592c85fa deviations 1-4 filing tool).

Hermetic tempdirs only; no real OD, no evidence-dir writes, no GPU.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C
from line3_eval_pack import PROBE_FIRST_PINNED_ROWS, select_probe_indices

TOOL = TOOLS_DIR / "line3_eval_argv_plan.py"
TRAINED_T = C.LINE3_TRAINED_MAX_T
EVAL_T = 1752
STALE_EVAL_T = "TBD (OD census on the Line-3 vocab; LINE3-EVAL-HARNESS-PREP §2)"
STALE_SEED = "TBD (lead pins at eval GO; Line-2 used 42)"
STALE_NOTE = ("census-TBD for Line-3; no ruled T hardcoded; structural "
              "strictness enforced (over-T aborts, meta/token-array/max-valid-len T agree)")

PIN_NAMES = ["full_len_bin", "probe_row_map", "probe_pack_report",
             "full_pack_report", "census_report", "realpack_agg_report",
             "smoke_pack_report", "smoke_agg_report", "abort_proof",
             "abort_log", "prep_summary", "line2_card"]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def default_lens() -> list[int]:
    lens = [100] * 32 + [2000, 1500, 1100, 1050, 1025, 300, 200, 150]
    assert len(lens) == 40
    return lens


def build_fixture(evdir: Path, lens: list[int], card: Path,
                  manual_row_map: bool = False) -> dict:
    """Write the synthetic evidence layout; return pin-name to sha map."""
    prep = evdir / "line3-eval-prep"
    n = len(lens)
    over = [i for i, l in enumerate(lens) if l > TRAINED_T]
    longest = max(range(n), key=lambda i: lens[i])
    unique_longest = sum(1 for l in lens if l == lens[longest]) == 1
    if manual_row_map:
        # test-side union bypassing the fail-closed overlap check
        idxs = sorted(set(over) | set(range(PROBE_FIRST_PINNED_ROWS)) | {longest})
        sel = {"indices": idxs, "over_trained_T": over,
               "first_pinned_count": PROBE_FIRST_PINNED_ROWS,
               "longest_index": longest,
               "longest_added": longest not in set(over) | set(range(PROBE_FIRST_PINNED_ROWS))}
    else:
        sel = select_probe_indices(lens, trained_max_t=TRAINED_T,
                                   first_pinned=PROBE_FIRST_PINNED_ROWS)
    idxs = sel["indices"]
    pred = sum(lens[i] - 1 for i in idxs)
    rows = [{"probe_row": p, "original_row_index": i, "valid_len": lens[i],
             "over_trained_T": lens[i] > TRAINED_T} for p, i in enumerate(idxs)]
    row_map = {
        "schema": "pod-eval-line3-probe-row-map-v1",
        "eval_T": EVAL_T, "trained_max_T": TRAINED_T,
        "row_count": len(rows),
        "over_trained_T_row_count": len(sel["over_trained_T"]),
        "first_pinned_row_count": sel["first_pinned_count"],
        "longest_original_row_index": sel["longest_index"],
        "longest_row_added_by_selection": sel["longest_added"],
        "valid_tokens": sum(lens[i] for i in idxs),
        "predicted_positions": pred,
        "expected_emission_bytes_derived": 17 + 12 * pred,
        "beyond_trained_T_valid_token_positions": sum(
            max(0, lens[i] - TRAINED_T) for i in idxs),
        "rows": rows,
    }
    full_pred = sum(l - 1 for l in lens)
    fake = lambda ch: ch * 64
    pack_shas = {"meta.json": fake("m"), "odreal_tokens.bin": fake("t"),
                 "odreal_len.bin": fake("l"), "vocab.json": fake("v")}
    full_shas = {"meta.json": fake("M"), "odreal_tokens.bin": fake("T"),
                 "odreal_len.bin": fake("L"), "vocab.json": fake("V")}
    stale_ctx = {"eval_T": STALE_EVAL_T, "seed": STALE_SEED}

    len_bin = prep / "pack-T1752" / "odreal_len.bin"
    len_bin.parent.mkdir(parents=True, exist_ok=True)
    len_bin.write_bytes(struct.pack(f"<{n}i", *lens))
    write_json(prep / "probe_row_map_T1752.json", row_map)
    write_json(prep / "probe_pack_report_T1752.json", {
        "verdict": "PASS__PROBE_PACK_BUILT", "eval_T": EVAL_T, "probe_pack": True,
        "file_sha256": pack_shas, "eval_T_note": STALE_NOTE,
        "eval_run_context": dict(stale_ctx)})
    write_json(prep / "pack_report_T1752.json", {
        "eval_T": EVAL_T, "rows": n, "predicted_positions": full_pred,
        "expected_emission_bytes_derived": 17 + 12 * full_pred,
        "file_sha256": full_shas, "label": "LINE3_T1752_EXTRAPOLATION_DISCLOSED",
        "eval_T_note": STALE_NOTE, "eval_run_context": dict(stale_ctx)})
    write_json(prep / "census_report.json", {
        "eval_T_ruling_candidate": {"candidate_eval_T": EVAL_T,
                                     "disclosure_label": "LINE3_T1752_EXTRAPOLATION_DISCLOSED"},
        "canonical_census": {"rows": n, "over_trained_T_rows": len(over),
                             "beyond_trained_T_valid_token_positions": sum(
                                 max(0, l - TRAINED_T) for l in lens)},
        "capacity": {"max_safe_eval_T_at_B1_H16": 11585, "int_max": 2147483647},
        "canonical_items_path": str(evdir / "items.jsonl"),
        "canonical_items_sha256": fake("i"),
        "canonical_id_list_sha256": fake("d"),
        "vocab_size": 16645,
        "vocab_sha256": C.LINE3_VOCAB_SHA256,
        "role_image_sha256": C.LINE3_ROLE_IMAGE_SHA256})
    write_json(prep / "realpack_agg_report.json", {
        "eval_T": EVAL_T, "run_context_recorded_not_verified": dict(stale_ctx)})
    write_json(evdir / "e2e-smoke" / "pack_report.json", {
        "eval_T": 256, "eval_T_note": STALE_NOTE, "eval_run_context": dict(stale_ctx)})
    write_json(evdir / "e2e-smoke" / "agg_report.json", {
        "eval_T": 256, "run_context_recorded_not_verified": dict(stale_ctx)})
    write_json(prep / "probe-T1024-infeasibility-proof.json", {
        "empirical": {"argv": "synthetic argv", "exit_code": 2,
                      "stderr_marker": "PACK_BUILD_ABORT category=over_T_strict row_index=32",
                      "files_written": "none"}})
    abort_log = prep / "probe-T1024-abort-stderr.log"
    abort_log.write_text("PACK_BUILD_ABORT category=over_T_strict row_index=32\n",
                         encoding="utf-8")
    write_json(prep / "PREP-SUMMARY.json", {
        "test_counts": {"python_total": 131,
                        "python_suites": {"test_synth": 7},
                        "cpp_host_suites": {}}})
    card.write_text("Line-2 baseline card placeholder\n", encoding="utf-8")

    files = {
        "full_len_bin": len_bin,
        "probe_row_map": prep / "probe_row_map_T1752.json",
        "probe_pack_report": prep / "probe_pack_report_T1752.json",
        "full_pack_report": prep / "pack_report_T1752.json",
        "census_report": prep / "census_report.json",
        "realpack_agg_report": prep / "realpack_agg_report.json",
        "smoke_pack_report": evdir / "e2e-smoke" / "pack_report.json",
        "smoke_agg_report": evdir / "e2e-smoke" / "agg_report.json",
        "abort_proof": prep / "probe-T1024-infeasibility-proof.json",
        "abort_log": abort_log,
        "prep_summary": prep / "PREP-SUMMARY.json",
        "line2_card": card,
    }
    return {name: sha256_file(p) for name, p in files.items()}


def run_tool(evdir: Path, card: Path, out: Path, shas: dict,
             extra: list[str] | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(TOOL), "--evidence-dir", str(evdir),
           "--line2-card", str(card), "--out", str(out)]
    for name in PIN_NAMES:
        cmd += [f"--expect-{name.replace('_', '-')}", shas[name]]
    if extra:
        cmd += extra
    return subprocess.run(cmd, capture_output=True, text=True)


class ArgvPlanTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="l3argvplan-"))
        self.evdir = self.tmp / "ev"
        self.card = self.tmp / "line2card.md"
        self.out = self.tmp / "eval_argv_plan.json"

    def fixture(self, lens=None, manual_row_map=False) -> dict:
        return build_fixture(self.evdir, lens or default_lens(), self.card,
                             manual_row_map=manual_row_map)

    def test_01_happy_path_derived_count_and_sections(self) -> None:
        shas = self.fixture()
        r = run_tool(self.evdir, self.card, self.out, shas)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertTrue(self.out.exists())
        self.assertEqual(stat.S_IMODE(self.out.stat().st_mode), 0o600)
        plan = json.loads(self.out.read_text())
        self.assertTrue(plan["status"].startswith("DO NOT SUBMIT"))
        counts = plan["probe_row_ids"]["counts"]
        self.assertEqual(counts["over_trained_T_rows"], 5)
        self.assertEqual(counts["first_pinned_rows"], 32)
        self.assertEqual(counts["longest_original_row_index"], 32)
        self.assertFalse(counts["longest_added_by_selection"])
        self.assertEqual(counts["union_count"], 37)  # derived: 32 + 5, longest deduped
        self.assertIn("DERIVED", counts["union_count_note"])
        self.assertTrue(plan["probe_row_ids"]["cross_check"]["matches_filed_row_map"])
        dt = plan["probe_row_ids"]["derived_totals"]
        self.assertEqual(dt["predicted_positions"], 32 * 99 + 1999 + 1499 + 1099 + 1049 + 1024)
        self.assertEqual(dt["expected_emission_bytes"], 17 + 12 * dt["predicted_positions"])
        self.assertEqual(dt["beyond_trained_T_positions"], 976 + 476 + 76 + 26 + 1)
        # row IDs are canonical indices only; no raw item IDs
        self.assertNotIn("jb16-", self.out.read_text())
        # argv plan sections
        ap = plan["argv_plan"]
        self.assertIn("--expect-rows 40", ap["official_run_colab_wrapper_argv"])
        self.assertIn("--expect-rows 37", ap["probe_run_colab_wrapper_argv_Ta"])
        self.assertIn("--lm-gold-eval", ap["official_run_colab_wrapper_argv"])
        self.assertIn("--d-model 512", ap["official_run_direct_binary_argv"])
        for k in ("meta.json", "odreal_tokens.bin", "odreal_len.bin", "vocab.json"):
            self.assertIn("M" * 64 if k == "meta.json" else
                          {"odreal_tokens.bin": "T" * 64, "odreal_len.bin": "L" * 64,
                           "vocab.json": "V" * 64}[k],
                          ap["aggregation_argv_official"])
        self.assertIn("--evidence-class canonical_inputs", ap["scoring_argv_official"])
        self.assertIn("LINE3_T1752_EXTRAPOLATION_DISCLOSED", ap["scoring_argv_official"])
        self.assertIn("rows=40", ap["expected_markers_official"]["EMIT_OK"])
        # structural finding
        sf = plan["structural_finding_probe_T_low_1024"]
        self.assertTrue(sf["infeasible"])
        self.assertEqual(sf["empirical"]["exit_code"], 2)
        self.assertEqual(sf["first_over_T_row_index"], 32)
        self.assertIn("T1683", sf["contrast_line2_as_executed"]["pattern"])
        # feasible options
        optA = plan["feasible_probe_options"]["option_A_primary_line2_pattern"]
        self.assertEqual(optA["T_a"], EVAL_T)
        self.assertEqual(optA["T_b"], "<LEAD-GO:probe-T-high>")
        self.assertEqual(len(optA["T_b_proposals"]), 2)
        # invocation disclosure (deviation 4)
        inv = plan["test_invocation_disclosure"]["cpp_host_suites"]["lm_line3_v16645_cpu_test"]
        markers = [i["marker"] for i in inv["invocations"]]
        self.assertIn("LM_LINE3_V16645_CPU_TEST_OK checks=36", markers[0])
        self.assertEqual(inv["invocations"][1]["final_marker"],
                         "LM_LINE3_V16645_CPU_TEST_OK checks=50")
        self.assertIn("checks=38", markers[2])
        self.assertEqual(plan["test_invocation_disclosure"]["python_suites"]["total"], 131)
        # stale-note corrections (deviation 3)
        corr = plan["stale_note_corrections"]["corrections"]
        self.assertEqual(len(corr), 5)
        statuses = set()
        for c in corr:
            for o in c["observations"]:
                statuses.add(o["status"])
        self.assertIn("corrected_additively", statuses)
        self.assertIn("retained_still_valid", statuses)
        # remaining gates
        self.assertIn("927bd63f", plan["remaining_gates"]["checkpoint_collection"])
        summary = json.loads(r.stdout)
        self.assertEqual(summary["union_count"], 37)
        self.assertEqual(summary["sha256"], sha256_file(self.out))

    def test_02_pin_mismatch_fails_closed(self) -> None:
        shas = self.fixture()
        shas["full_len_bin"] = "0" * 64
        r = run_tool(self.evdir, self.card, self.out, shas)
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(self.out.exists())

    def test_03_row_map_tamper_fails_closed(self) -> None:
        shas = self.fixture()
        rm_path = self.evdir / "line3-eval-prep" / "probe_row_map_T1752.json"
        rm = json.loads(rm_path.read_text())
        rm["rows"][0]["original_row_index"], rm["rows"][1]["original_row_index"] = \
            rm["rows"][1]["original_row_index"], rm["rows"][0]["original_row_index"]
        write_json(rm_path, rm)
        shas["probe_row_map"] = sha256_file(rm_path)
        r = run_tool(self.evdir, self.card, self.out, shas)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("row_map_index_list_mismatch", r.stderr)
        self.assertFalse(self.out.exists())

    def test_04_out_oexcl(self) -> None:
        shas = self.fixture()
        self.out.write_text("pre-existing\n")
        r = run_tool(self.evdir, self.card, self.out, shas)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.out.read_text(), "pre-existing\n")

    def test_05_count_derived_not_hardcoded(self) -> None:
        lens = default_lens()
        lens[37] = 1030  # sixth over-T row
        shas = self.fixture(lens)
        r = run_tool(self.evdir, self.card, self.out, shas)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        plan = json.loads(self.out.read_text())
        self.assertEqual(plan["probe_row_ids"]["counts"]["union_count"], 38)
        self.assertEqual(plan["probe_row_ids"]["counts"]["over_trained_T_rows"], 6)

    def test_06_longest_added_when_absent(self) -> None:
        lens = [100] * 40
        lens[35] = 900  # unique max, <= trained T, outside first 32
        shas = self.fixture(lens)
        r = run_tool(self.evdir, self.card, self.out, shas)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        plan = json.loads(self.out.read_text())
        counts = plan["probe_row_ids"]["counts"]
        self.assertEqual(counts["over_trained_T_rows"], 0)
        self.assertTrue(counts["longest_added_by_selection"])
        self.assertEqual(counts["union_count"], 33)  # 32 first + longest row 35
        self.assertIsNone(plan["structural_finding_probe_T_low_1024"]["first_over_T_row_index"])

    def test_07_first_pinned_overlap_fails_closed(self) -> None:
        lens = default_lens()
        lens[5] = 2000  # over-T row inside the first-32 pinned range
        shas = self.fixture(lens, manual_row_map=True)
        r = run_tool(self.evdir, self.card, self.out, shas)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("probe_selection_recompute_failed", r.stderr)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
