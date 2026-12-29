#!/usr/bin/env python3
"""line3_score_driver.py — the ONLY invoker of the unmodified official
OpenDecisions scorer score.py (SHA-256 478d14ae…) on the Line-3 eval path
(pod-eval-line3 seat; CPU-only; NO submit/GPU/Modal authority).

Contract:
  - score.py is SHA-verified fail-closed BEFORE every invocation; any
    modification aborts (hard invariant: score.py stays unmodified,
    eval-only).
  - Invoked as `python3 score.py PREDICTIONS --data ITEMS --json` via
    subprocess; the scorer's own JSON stdout is parsed and re-emitted in an
    aggregate-only report (mode 0600 O_EXCL).
  - --data is the eval item list (synthetic items in host tests; the
    census-selected OD item list in real runs — OD is eval-only, never
    trained on, never placed in prompts).
  - Evidence class: "non_official_synthetic" when --evidence-class
    synthetic is passed (host tests / synthetic emissions); real runs pass
    "canonical_inputs" ONLY after a lead GO exists — this driver never
    grants official status by itself (official_eval_authorized is always
    false here; lead owns promotion).

Usage:
  python3 tools/line3_score_driver.py --predictions PRED.jsonl \
      --data ITEMS.jsonl --report REPORT.json \
      [--evidence-class synthetic|canonical_inputs] [--label TEXT]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C

REPORT_SCHEMA = "pod-eval-line3-score-driver-v1"


def fail(msg: str) -> None:
    raise SystemExit(f"line3_score_driver FAIL-CLOSED: {msg}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--data", required=True,
                    help="eval item list JSONL (score.py --data)")
    ap.add_argument("--report", required=True)
    ap.add_argument("--evidence-class", default="synthetic",
                    choices=["synthetic", "canonical_inputs"])
    ap.add_argument("--label", default=None,
                    help="disclosure label recorded in the report")
    args = ap.parse_args()

    # Hard invariant: score.py unmodified, verified fail-closed BEFORE use.
    C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256,
                  "score.py (must stay unmodified)")
    predictions_path = Path(args.predictions)
    data_path = Path(args.data)
    if not predictions_path.is_file():
        fail(f"missing predictions file: {predictions_path}")
    if not data_path.is_file():
        fail(f"missing data file: {data_path}")
    report_path = Path(args.report)
    if report_path.exists():
        fail(f"report exists (O_EXCL): {report_path}")

    proc = subprocess.run(
        [sys.executable, str(C.SCORE_PY_PATH), str(predictions_path),
         "--data", str(data_path), "--json"],
        capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        fail(f"score.py exited rc={proc.returncode}: "
             f"{proc.stderr.strip()[:400]}")
    try:
        metrics = json.loads(proc.stdout)
    except json.JSONDecodeError:
        fail(f"score.py stdout is not JSON: {proc.stdout[:400]!r}")

    for key in ("capability", "intelligence", "calibration", "items",
                "predicted"):
        if key not in metrics:
            fail(f"score.py result missing key {key!r}")

    report = {
        "schema": REPORT_SCHEMA,
        "verdict": "PASS__SCORED",
        "aggregate_only": True,
        "score_py_path": str(C.SCORE_PY_PATH),
        "score_py_sha256": C.SCORE_PY_SHA256,
        "score_py_unmodified_verified": True,
        "predictions_path": str(predictions_path),
        "predictions_sha256": C.sha256_file(predictions_path),
        "data_path": str(data_path),
        "data_sha256": C.sha256_file(data_path),
        "evidence_class": args.evidence_class,
        "official_eval_authorized": False,
        "label": args.label,
        "metrics": metrics,
        "authority": {
            "cpu_only": True,
            "gpu_used": False,
            "modal_used": False,
            "submit_authorized": False,
            "od_eval_only": True,
            "promotion": False,
        },
    }
    report_sha = C.write_json_600_oxcl(report_path, report)
    print(json.dumps({
        "verdict": report["verdict"],
        "evidence_class": args.evidence_class,
        "capability": metrics["capability"],
        "intelligence": metrics["intelligence"],
        "calibration": metrics["calibration"],
        "items": metrics["items"],
        "predicted": metrics["predicted"],
        "report_sha256": report_sha,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
