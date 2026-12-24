#!/usr/bin/env python3
"""Merge genuine baseline/recovery predictions and score all 2,352 OD rows.

Every input phase must already come from eval-only model inference. Controls
must have exactly identical position probabilities across sequence lengths;
the baseline subset must remain metric-identical after merging. No predictions
are fabricated, imputed, or copied from another checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import eval_data  # noqa: E402


def load_phase(phase: Path, items_path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    items = common.load_jsonl(items_path)
    predictions = common.load_jsonl(phase / "predictions.jsonl")
    positions = common.load_jsonl(phase / "position_probs.jsonl")
    ids = [item["id"] for item in items]
    if [row.get("id") for row in predictions] != ids or [row.get("id") for row in positions] != ids:
        raise ValueError(f"phase item/prediction order mismatch: {phase}")
    return items, predictions, positions


def merge_phase_data(source_rows: list[dict], baseline_items_path: Path,
                     overt_items_path: Path, rga_items_path: Path, rgb_items_path: Path,
                     plan: dict, baseline_phase: Path, overt_phase: Path,
                     rga_phase: Path, rgb_phase: Path, expected: dict | None = None) -> dict:
    baseline_items, baseline_pred, baseline_pos = load_phase(baseline_phase, baseline_items_path)
    overt_items, overt_pred, overt_pos = load_phase(overt_phase, overt_items_path)
    rga_items, rga_pred, rga_pos = load_phase(rga_phase, rga_items_path)
    rgb_items, rgb_pred, rgb_pos = load_phase(rgb_phase, rgb_items_path)
    if len(rga_items) != 1 or len(rgb_items) != 1:
        raise ValueError("role-guard phases must each contain exactly one row")
    roles = plan["overt"]["index_role"]
    if len(roles) != len(overt_items):
        raise ValueError("over-T plan/item cardinality mismatch")

    merged = {row["id"]: row["probs"] for row in baseline_pred}
    merged_positions = {row["id"]: row["position_probs"] for row in baseline_pos}
    if len(merged) != len(baseline_items) or len(merged_positions) != len(baseline_items):
        raise ValueError("baseline prediction cardinality mismatch")
    recovered: list[str] = []
    controls = 0
    over_t = 0
    control_max_diff = 0.0
    for item, pred, pos, role in zip(overt_items, overt_pred, overt_pos, roles):
        row_id = item["id"]
        if role.startswith("control"):
            controls += 1
            if row_id not in merged_positions:
                raise ValueError("control row is absent from baseline")
            reference = merged_positions[row_id]
            candidate = pos["position_probs"]
            if len(reference) != len(candidate):
                raise ValueError("control probability width mismatch")
            diff = max((abs(a - b) for a, b in zip(reference, candidate)), default=0.0)
            control_max_diff = max(control_max_diff, diff)
            if diff != 0.0:
                raise ValueError(f"control probabilities differ across T by {diff}")
        elif role == "over_t":
            over_t += 1
            if row_id in merged:
                raise ValueError("over-T row unexpectedly duplicates baseline")
            merged[row_id] = pred["probs"]
            merged_positions[row_id] = pos["position_probs"]
            recovered.append(row_id)
        else:
            raise ValueError(f"unknown over-T role: {role}")
    for items, preds, positions in ((rga_items, rga_pred, rga_pos), (rgb_items, rgb_pred, rgb_pos)):
        row_id = items[0]["id"]
        if row_id in merged:
            raise ValueError("role-guard row unexpectedly duplicates an earlier phase")
        merged[row_id] = preds[0]["probs"]
        merged_positions[row_id] = positions[0]["position_probs"]
        recovered.append(row_id)
    if len(recovered) != len(set(recovered)):
        raise ValueError("duplicate recovered rows")
    source_ids = {row["id"] for row in source_rows}
    if set(merged) != source_ids or set(merged_positions) != source_ids:
        raise ValueError("merged predictions do not cover exactly the source rows")
    if expected:
        actual = {
            "baseline": len(baseline_items), "overt": len(overt_items),
            "controls": controls, "over_t": over_t,
            "recovered": len(recovered), "total": len(merged),
        }
        for key, value in expected.items():
            if actual.get(key) != value:
                raise ValueError(f"recovery cardinality {key}={actual.get(key)} != {value}")
    return {
        "merged": merged, "merged_positions": merged_positions,
        "baseline_items": baseline_items, "recovered": recovered,
        "controls": controls, "over_t": over_t,
        "control_max_diff": control_max_diff,
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        for row in rows:
            handle.write((json.dumps(row, ensure_ascii=False) + "\n").encode())


def merge(args) -> dict:
    if eval_data.sha(args.source) != eval_data.OFFICIAL_SOURCE_SHA256:
        raise ValueError("official OD source identity mismatch")
    if eval_data.sha(args.score) != eval_data.OFFICIAL_SCORER_SHA256:
        raise ValueError("unmodified score.py identity mismatch")
    source_rows = common.load_jsonl(args.source)
    plan = json.loads(args.recovery_plan.read_text())
    result = merge_phase_data(
        source_rows, args.baseline_items, args.overt_items, args.rga_items, args.rgb_items,
        plan, args.baseline_phase, args.overt_phase, args.rga_phase, args.rgb_phase,
        expected={"baseline": 2311, "overt": 42, "controls": 3, "over_t": 39,
                  "recovered": 41, "total": 2352},
    )
    args.out_dir.mkdir(parents=True, mode=0o700, exist_ok=False)
    merged_path = args.out_dir / "predictions-full-2352.jsonl"
    write_jsonl(merged_path, [{"id": row["id"], "probs": result["merged"][row["id"]]}
                              for row in source_rows])
    baseline_ids = {row["id"] for row in result["baseline_items"]}
    merged_common_path = args.out_dir / "predictions-merged-common-2311.jsonl"
    write_jsonl(merged_common_path, [
        {"id": row["id"], "probs": result["merged"][row["id"]]}
        for row in source_rows if row["id"] in baseline_ids
    ])
    full_score = eval_data.run_json([sys.executable, str(args.score), str(merged_path),
                                     "--data", str(args.source), "--json"])
    baseline_score = eval_data.run_json([
        sys.executable, str(args.score), str(args.baseline_phase / "predictions.jsonl"),
        "--data", str(args.baseline_items), "--json"])
    merged_common_score = eval_data.run_json([
        sys.executable, str(args.score), str(merged_common_path),
        "--data", str(args.baseline_items), "--json"])
    if full_score.get("items") != 2352 or full_score.get("predicted") != 2352:
        raise ValueError("full-2352 score coverage incomplete")
    if baseline_score != merged_common_score:
        raise ValueError("baseline common-2311 metrics changed during recovery merge")
    if eval_data.sha(args.source) != eval_data.OFFICIAL_SOURCE_SHA256 or \
            eval_data.sha(args.score) != eval_data.OFFICIAL_SCORER_SHA256:
        raise ValueError("OD source or score.py changed during merge")
    report = {
        "schema": "scale03-full2352-merge-v1", "status": "PASS", "aggregate_only": True,
        "raw_rows_ids_or_predictions_in_report": False, "arm": args.arm,
        "coverage": {"items": 2352, "predicted": 2352, "recovered_rows": 41},
        "full_2352_aggregate": full_score, "common_2311_aggregate": merged_common_score,
        "controls": result["controls"], "over_t_rows": result["over_t"],
        "control_probability_max_abs_diff": result["control_max_diff"],
        "phase_paths": {
            "baseline": str(args.baseline_phase), "overt": str(args.overt_phase),
            "rga": str(args.rga_phase), "rgb": str(args.rgb_phase),
        },
        "raw_artifacts_private": str(args.out_dir),
        "scorer_sha256": eval_data.OFFICIAL_SCORER_SHA256,
        "source_sha256": eval_data.OFFICIAL_SOURCE_SHA256,
    }
    eval_data.atomic_json(args.aggregate_out, report)
    eval_data.secure_tree(args.out_dir)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--baseline-phase", type=Path, required=True)
    parser.add_argument("--overt-phase", type=Path, required=True)
    parser.add_argument("--rga-phase", type=Path, required=True)
    parser.add_argument("--rgb-phase", type=Path, required=True)
    parser.add_argument("--baseline-items", type=Path, required=True)
    parser.add_argument("--overt-items", type=Path, required=True)
    parser.add_argument("--rga-items", type=Path, required=True)
    parser.add_argument("--rgb-items", type=Path, required=True)
    parser.add_argument("--recovery-plan", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--aggregate-out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=eval_data.DEFAULT_SOURCE)
    parser.add_argument("--score", type=Path, default=eval_data.DEFAULT_SCORE)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        report = merge(args)
    except Exception as exc:
        print(f"MERGE_FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "status": report["status"], "coverage": report["coverage"],
        "capability": report["full_2352_aggregate"].get("capability"),
        "intelligence": report["full_2352_aggregate"].get("intelligence"),
        "calibration": report["full_2352_aggregate"].get("calibration"),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
