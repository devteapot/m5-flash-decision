#!/usr/bin/env python3
"""OD portfolio selector: rank verified candidate aggregates against a reference.

CPU-only, aggregate-JSON-only tool. Never reads raw OD content, never invokes
score.py, never emits raw item IDs / prompts / tokens / predictions.

Policy (fixed 2026-12-26T11:20Z):
  - Unmodified official score.py over the full pinned 2,311 items is the North Star.
  - VERIFIED Pareto archive; no single headline metric automatically vetoes exploration.
  - Absolute guardrails: capability >= 40, calibration >= 80.
  - exploration_delta = dI + 0.25*dC + 0.10*dCal (vs current reference).
  - Positive-score, Pareto-optimal candidates become exploration challengers.
  - reference_changed is always false; this tool never promotes anything.

Usage:
  python3 tools/od_portfolio.py \
      --reference <reference-aggregate.json> \
      --candidates <cand1.json> [<cand2.json> ...] \
      --output <output.json>

Exit codes:
  0  Success (output written)
  1  Malformed JSON, nonfinite metrics, conflicting duplicate identities,
     or missing reference metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Policy constants (fixed prospective policy, 2026-12-26T11:20Z)
# ---------------------------------------------------------------------------

POLICY_VERSION = "od-portfolio-v1"

CAPABILITY_GUARDRAIL = 40.0
CALIBRATION_GUARDRAIL = 80.0

EXPLORATION_WEIGHT_INTELLIGENCE = 1.0
EXPLORATION_WEIGHT_CAPABILITY = 0.25
EXPLORATION_WEIGHT_CALIBRATION = 0.10

EXPECTED_ITEMS_SHA256 = "f2882f267eb2149c0cf40cec00bc1fb002fd2b9118953c9e5490514b678ab690"
EXPECTED_SCORER_SHA256 = "478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377"
EXPECTED_ITEMS_COUNT = 2311
EXPECTED_PREDICTIONS_COUNT = 2311

MIN_CELL_N = 5  # suppress cell metrics with n < 5

HEADLINE_METRICS = ("intelligence", "capability", "calibration")


# ---------------------------------------------------------------------------
# Error types
# ---------------------------------------------------------------------------

class PortfolioError(Exception):
    """Base class for fail-closed errors."""


class MalformedJSONError(PortfolioError):
    pass


class NonfiniteMetricError(PortfolioError):
    pass


class ConflictingIdentityError(PortfolioError):
    pass


class MissingReferenceError(PortfolioError):
    pass


# ---------------------------------------------------------------------------
# Normalized aggregate representation
# ---------------------------------------------------------------------------

@dataclass
class AggregateIdentity:
    items_sha256: Optional[str] = None
    scorer_sha256: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    job_id: Optional[str] = None
    items_count: Optional[int] = None
    predictions_count: Optional[int] = None


@dataclass
class NormalizedAggregate:
    source_path: str
    schema: Optional[str]
    identity: AggregateIdentity
    metrics: dict[str, float]  # intelligence, capability, calibration
    raw: dict[str, Any] = field(repr=False)


# ---------------------------------------------------------------------------
# Schema normalizers
# ---------------------------------------------------------------------------

def _try_get(d: dict, *keys: str) -> Optional[Any]:
    """Safely get a nested value from a dict."""
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _normalize_c_soup(d: dict, source: str) -> NormalizedAggregate:
    """Schema: pod-c-soup-aggregate-v1"""
    identity = AggregateIdentity(
        items_sha256=_try_get(d, "inputs", "items_sha256"),
        scorer_sha256=_try_get(d, "inputs", "scorer_sha256"),
        checkpoint_sha256=None,  # not present in this schema
        job_id=d.get("job_id"),
        items_count=_try_get(d, "validation", "items_rows"),
        predictions_count=_try_get(d, "validation", "predictions_rows"),
    )
    metrics_raw = _try_get(d, "official_secondary_soup")
    if not isinstance(metrics_raw, dict):
        raise MissingReferenceError(f"{source}: missing official_secondary_soup metrics")
    metrics = {
        "intelligence": metrics_raw.get("intelligence"),
        "capability": metrics_raw.get("capability"),
        "calibration": metrics_raw.get("calibration"),
    }
    return NormalizedAggregate(
        source_path=source,
        schema=d.get("schema"),
        identity=identity,
        metrics=metrics,
        raw=d,
    )


def _normalize_c_repl(d: dict, source: str) -> NormalizedAggregate:
    """Schema: pod-c-repl-official-aggregate-v1"""
    identity = AggregateIdentity(
        items_sha256=d.get("items_sha256"),
        scorer_sha256=d.get("scorer_sha256"),
        checkpoint_sha256=d.get("checkpoint_sha256"),
        job_id=d.get("job_id"),
        items_count=d.get("items"),
        predictions_count=d.get("predicted"),
    )
    metrics_raw = _try_get(d, "official")
    if not isinstance(metrics_raw, dict):
        raise MissingReferenceError(f"{source}: missing official metrics")
    metrics = {
        "intelligence": metrics_raw.get("intelligence"),
        "capability": metrics_raw.get("capability"),
        "calibration": metrics_raw.get("calibration"),
    }
    return NormalizedAggregate(
        source_path=source,
        schema=d.get("schema"),
        identity=identity,
        metrics=metrics,
        raw=d,
    )


def _normalize_independent_lead_rescore(d: dict, source: str) -> NormalizedAggregate:
    """Schema: independent-lead-rescore-v1 (OOV stage2).

    Uses the common_2311 slice from the first cell as the official headline.
    Identity pins are distributed across shared_input_sha256 and cell input_sha256.
    """
    shared = d.get("shared_input_sha256", {})
    cells = d.get("cells", {})
    if not cells:
        raise MissingReferenceError(f"{source}: missing cells")
    # Use the first cell's common_2311 slice
    cell_id = sorted(cells.keys())[0]
    cell = cells[cell_id]
    agg = _try_get(cell, "aggregate_metrics", "common_2311")
    if not isinstance(agg, dict):
        raise MissingReferenceError(f"{source}: missing cells.{cell_id}.aggregate_metrics.common_2311")
    cell_input = cell.get("input_sha256", {})
    identity = AggregateIdentity(
        items_sha256=shared.get("common_subset_real_items"),
        scorer_sha256=shared.get("pinned_scorer_score_py"),
        checkpoint_sha256=cell_input.get("checkpoint"),
        job_id=None,  # not present in this schema
        items_count=agg.get("items"),
        predictions_count=agg.get("predicted"),
    )
    metrics = {
        "intelligence": agg.get("intelligence"),
        "capability": agg.get("capability"),
        "calibration": agg.get("calibration"),
    }
    return NormalizedAggregate(
        source_path=source,
        schema=d.get("schema"),
        identity=identity,
        metrics=metrics,
        raw=d,
    )


def _normalize_lead_rescore_periodic(d: dict, source: str) -> NormalizedAggregate:
    """Schema: lead-rescore-periodic (report-45056s3000.json).

    Uses common_2311_aggregate as the official headline.
    Most identity pins are missing in this historical schema.
    """
    agg = d.get("common_2311_aggregate")
    if not isinstance(agg, dict):
        raise MissingReferenceError(f"{source}: missing common_2311_aggregate")
    identity = AggregateIdentity(
        items_sha256=None,  # missing
        scorer_sha256=None,  # missing
        checkpoint_sha256=None,  # missing
        job_id=None,  # missing
        items_count=agg.get("items"),
        predictions_count=agg.get("predicted"),
    )
    metrics = {
        "intelligence": agg.get("intelligence"),
        "capability": agg.get("capability"),
        "calibration": agg.get("calibration"),
    }
    return NormalizedAggregate(
        source_path=source,
        schema=d.get("schema"),
        identity=identity,
        metrics=metrics,
        raw=d,
    )


def _normalize_generic_official(d: dict, source: str) -> NormalizedAggregate:
    """Fallback: try to find official metrics and identity pins generically."""
    # Try common patterns for metrics
    metrics = None
    for path in [
        ("official",),
        ("official_secondary_soup",),
        ("common_2311_aggregate",),
        ("aggregate_metrics", "common_2311"),
    ]:
        m = _try_get(d, *path)
        if isinstance(m, dict) and all(k in m for k in HEADLINE_METRICS):
            metrics = {k: m[k] for k in HEADLINE_METRICS}
            break
    if metrics is None:
        # Last resort: top-level
        if all(k in d for k in HEADLINE_METRICS):
            metrics = {k: d[k] for k in HEADLINE_METRICS}
        else:
            raise MissingReferenceError(f"{source}: cannot find headline metrics")

    # Try common patterns for identity
    identity = AggregateIdentity(
        items_sha256=(
            d.get("items_sha256")
            or _try_get(d, "inputs", "items_sha256")
            or _try_get(d, "shared_input_sha256", "common_subset_real_items")
        ),
        scorer_sha256=(
            d.get("scorer_sha256")
            or _try_get(d, "inputs", "scorer_sha256")
            or _try_get(d, "shared_input_sha256", "pinned_scorer_score_py")
        ),
        checkpoint_sha256=d.get("checkpoint_sha256"),
        job_id=d.get("job_id"),
        items_count=(
            d.get("items")
            or _try_get(d, "validation", "items_rows")
            or _try_get(d, "official", "items")
        ),
        predictions_count=(
            d.get("predicted")
            or _try_get(d, "validation", "predictions_rows")
            or _try_get(d, "official", "predicted")
        ),
    )
    return NormalizedAggregate(
        source_path=source,
        schema=d.get("schema"),
        identity=identity,
        metrics=metrics,
        raw=d,
    )


# Schema dispatch table
_SCHEMA_NORMALIZERS = {
    "pod-c-soup-aggregate-v1": _normalize_c_soup,
    "pod-c-repl-official-aggregate-v1": _normalize_c_repl,
    "independent-lead-rescore-v1": _normalize_independent_lead_rescore,
}


def normalize_aggregate(d: dict, source: str) -> NormalizedAggregate:
    """Normalize an aggregate JSON dict into a standard form."""
    schema = d.get("schema")
    if schema in _SCHEMA_NORMALIZERS:
        return _SCHEMA_NORMALIZERS[schema](d, source)
    # Check for lead-rescore-periodic by structure
    if "common_2311_aggregate" in d and "accuracy_by_qtype" in d:
        return _normalize_lead_rescore_periodic(d, source)
    # Generic fallback
    return _normalize_generic_official(d, source)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _check_finite(metrics: dict[str, float], source: str) -> None:
    """Fail if any headline metric is nonfinite."""
    for k, v in metrics.items():
        if v is None:
            raise MissingReferenceError(f"{source}: metric '{k}' is missing")
        if not isinstance(v, (int, float)):
            raise MalformedJSONError(f"{source}: metric '{k}' is not a number: {v!r}")
        if not math.isfinite(v):
            raise NonfiniteMetricError(f"{source}: metric '{k}' is nonfinite: {v!r}")


def load_aggregate(path: str) -> NormalizedAggregate:
    """Load and normalize an aggregate JSON file. Fail-closed on errors."""
    p = Path(path)
    if not p.exists():
        raise MalformedJSONError(f"File not found: {path}")
    try:
        with open(p) as f:
            d = json.load(f)
    except json.JSONDecodeError as e:
        raise MalformedJSONError(f"{path}: invalid JSON: {e}") from e
    if not isinstance(d, dict):
        raise MalformedJSONError(f"{path}: top-level JSON is not an object")
    agg = normalize_aggregate(d, path)
    _check_finite(agg.metrics, path)
    return agg


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_identity(agg: NormalizedAggregate, *, is_reference: bool = False) -> tuple[str, list[str]]:
    """Check identity pins. Returns (status, reasons).

    For the reference, only items/scorer/count pins are required (the c-soup
    schema has no checkpoint_sha256 field). For candidates, all pins including
    checkpoint_sha256 and job_id are required.
    """
    reasons: list[str] = []
    id_ = agg.identity

    if id_.items_sha256 is None:
        reasons.append("missing:items_sha256")
    elif id_.items_sha256 != EXPECTED_ITEMS_SHA256:
        reasons.append(f"mismatch:items_sha256(expected={EXPECTED_ITEMS_SHA256[:12]}...,got={id_.items_sha256[:12]}...)")

    if id_.scorer_sha256 is None:
        reasons.append("missing:scorer_sha256")
    elif id_.scorer_sha256 != EXPECTED_SCORER_SHA256:
        reasons.append(f"mismatch:scorer_sha256(expected={EXPECTED_SCORER_SHA256[:12]}...,got={id_.scorer_sha256[:12]}...)")

    if id_.items_count is None:
        reasons.append("missing:items_count")
    elif id_.items_count != EXPECTED_ITEMS_COUNT:
        reasons.append(f"mismatch:items_count(expected={EXPECTED_ITEMS_COUNT},got={id_.items_count})")

    if id_.predictions_count is None:
        reasons.append("missing:predictions_count")
    elif id_.predictions_count != EXPECTED_PREDICTIONS_COUNT:
        reasons.append(f"mismatch:predictions_count(expected={EXPECTED_PREDICTIONS_COUNT},got={id_.predictions_count})")

    if not is_reference:
        if id_.checkpoint_sha256 is None:
            reasons.append("missing:checkpoint_sha256")
        if id_.job_id is None:
            reasons.append("missing:job_id")

    status = "VERIFIED" if not reasons else "UNVERIFIED"
    return status, reasons


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def compute_deltas(candidate: dict[str, float], reference: dict[str, float]) -> dict[str, float]:
    """Compute official deltas using math.fsum for determinism."""
    return {
        "intelligence": math.fsum([candidate["intelligence"], -reference["intelligence"]]),
        "capability": math.fsum([candidate["capability"], -reference["capability"]]),
        "calibration": math.fsum([candidate["calibration"], -reference["calibration"]]),
    }


def compute_exploration_delta(deltas: dict[str, float]) -> float:
    """exploration_delta = dI + 0.25*dC + 0.10*dCal, computed with math.fsum."""
    return math.fsum([
        EXPLORATION_WEIGHT_INTELLIGENCE * deltas["intelligence"],
        EXPLORATION_WEIGHT_CAPABILITY * deltas["capability"],
        EXPLORATION_WEIGHT_CALIBRATION * deltas["calibration"],
    ])


def check_guardrails(metrics: dict[str, float]) -> dict[str, bool]:
    """Apply absolute guardrails."""
    cap_pass = metrics["capability"] >= CAPABILITY_GUARDRAIL
    cal_pass = metrics["calibration"] >= CALIBRATION_GUARDRAIL
    return {
        "capability_pass": cap_pass,
        "calibration_pass": cal_pass,
        "all_pass": cap_pass and cal_pass,
    }


def pareto_dominates(a: dict[str, float], b: dict[str, float]) -> bool:
    """Return True if a Pareto-dominates b on all three headline metrics.

    a dominates b iff a >= b on all metrics and a > b on at least one.
    """
    all_ge = all(a[m] >= b[m] for m in HEADLINE_METRICS)
    any_gt = any(a[m] > b[m] for m in HEADLINE_METRICS)
    return all_ge and any_gt


# ---------------------------------------------------------------------------
# Main selection logic
# ---------------------------------------------------------------------------

def select_portfolio(
    reference: NormalizedAggregate,
    candidates: list[NormalizedAggregate],
) -> dict[str, Any]:
    """Run the full portfolio selection and return the output dict."""
    # Verify reference (reference pins: items/scorer/count only; no checkpoint required)
    ref_status, ref_reasons = verify_identity(reference, is_reference=True)
    if ref_status != "VERIFIED":
        raise MissingReferenceError(
            f"Reference is not VERIFIED: {ref_reasons}"
        )

    # Check for conflicting duplicate identities among candidates
    seen_jobs: dict[str, str] = {}  # job_id -> source_path
    for c in candidates:
        jid = c.identity.job_id
        if jid is not None:
            if jid in seen_jobs and seen_jobs[jid] != c.source_path:
                raise ConflictingIdentityError(
                    f"Conflicting duplicate job_id '{jid}': {seen_jobs[jid]} vs {c.source_path}"
                )
            seen_jobs[jid] = c.source_path

    ref_metrics = reference.metrics

    # Process each candidate
    candidate_results: list[dict[str, Any]] = []
    for c in candidates:
        status, reasons = verify_identity(c)
        result: dict[str, Any] = {
            "source": c.source_path,
            "schema": c.schema,
            "job_id": c.identity.job_id,
            "verification_status": status,
            "verification_reasons": reasons,
            "identity": {
                "items_sha256": c.identity.items_sha256,
                "scorer_sha256": c.identity.scorer_sha256,
                "checkpoint_sha256": c.identity.checkpoint_sha256,
                "job_id": c.identity.job_id,
                "items_count": c.identity.items_count,
                "predictions_count": c.identity.predictions_count,
            },
            "metrics": c.metrics,
        }

        if status == "VERIFIED":
            deltas = compute_deltas(c.metrics, ref_metrics)
            expl_delta = compute_exploration_delta(deltas)
            guardrails = check_guardrails(c.metrics)
            result["deltas"] = deltas
            result["exploration_delta"] = expl_delta
            result["guardrails"] = guardrails
        else:
            result["deltas"] = None
            result["exploration_delta"] = None
            result["guardrails"] = None

        candidate_results.append(result)

    # Pareto analysis among VERIFIED candidates only
    verified = [r for r in candidate_results if r["verification_status"] == "VERIFIED"]
    for r in verified:
        r["pareto"] = {
            "dominated_by": [],
            "dominates": [],
            "is_pareto_optimal": True,
        }

    for i, a in enumerate(verified):
        for j, b in enumerate(verified):
            if i == j:
                continue
            if pareto_dominates(b["metrics"], a["metrics"]):
                a["pareto"]["dominated_by"].append(b["job_id"] or b["source"])
                a["pareto"]["is_pareto_optimal"] = False
            if pareto_dominates(a["metrics"], b["metrics"]):
                a["pareto"]["dominates"].append(b["job_id"] or b["source"])

    # Also check if any verified candidate dominates or is dominated by the reference
    for r in verified:
        if pareto_dominates(ref_metrics, r["metrics"]):
            r["pareto"]["dominated_by"].append("reference")
            r["pareto"]["is_pareto_optimal"] = False
        if pareto_dominates(r["metrics"], ref_metrics):
            r["pareto"]["dominates"].append("reference")

    # Determine challengers: VERIFIED + guardrails pass + positive exploration delta + Pareto-optimal
    for r in candidate_results:
        if r["verification_status"] != "VERIFIED":
            r["is_challenger"] = False
            continue
        g = r["guardrails"]
        r["is_challenger"] = (
            g["all_pass"]
            and r["exploration_delta"] > 0
            and r["pareto"]["is_pareto_optimal"]
        )

    # Sort challengers: exploration_delta desc, then I/C/Cal desc, then job_id asc
    challengers = [r for r in candidate_results if r.get("is_challenger")]
    challengers.sort(key=lambda r: (
        -r["exploration_delta"],
        -r["metrics"]["intelligence"],
        -r["metrics"]["capability"],
        -r["metrics"]["calibration"],
        r["job_id"] or "",
    ))

    # Verified parent archive: all VERIFIED + Pareto-optimal candidates
    parent_archive = [
        {
            "source": r["source"],
            "job_id": r["job_id"],
            "metrics": r["metrics"],
            "exploration_delta": r["exploration_delta"],
        }
        for r in verified
        if r["pareto"]["is_pareto_optimal"]
    ]

    return {
        "policy_version": POLICY_VERSION,
        "policy_constants": {
            "capability_guardrail": CAPABILITY_GUARDRAIL,
            "calibration_guardrail": CALIBRATION_GUARDRAIL,
            "exploration_weights": {
                "intelligence": EXPLORATION_WEIGHT_INTELLIGENCE,
                "capability": EXPLORATION_WEIGHT_CAPABILITY,
                "calibration": EXPLORATION_WEIGHT_CALIBRATION,
            },
            "expected_items_sha256": EXPECTED_ITEMS_SHA256,
            "expected_scorer_sha256": EXPECTED_SCORER_SHA256,
            "expected_items_count": EXPECTED_ITEMS_COUNT,
            "expected_predictions_count": EXPECTED_PREDICTIONS_COUNT,
            "min_cell_n": MIN_CELL_N,
        },
        "reference_changed": False,
        "reference": {
            "source": reference.source_path,
            "schema": reference.schema,
            "job_id": reference.identity.job_id,
            "verification_status": ref_status,
            "metrics": ref_metrics,
            "identity": {
                "items_sha256": reference.identity.items_sha256,
                "scorer_sha256": reference.identity.scorer_sha256,
                "checkpoint_sha256": reference.identity.checkpoint_sha256,
                "job_id": reference.identity.job_id,
                "items_count": reference.identity.items_count,
                "predictions_count": reference.identity.predictions_count,
            },
        },
        "candidates": candidate_results,
        "exploration_challengers": [
            {
                "source": r["source"],
                "job_id": r["job_id"],
                "exploration_delta": r["exploration_delta"],
                "metrics": r["metrics"],
                "deltas": r["deltas"],
            }
            for r in challengers
        ],
        "verified_parent_archive": parent_archive,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="OD portfolio selector: rank verified candidate aggregates against a reference.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--reference", required=True, help="Reference aggregate JSON path")
    parser.add_argument("--candidates", required=True, nargs="+", help="Candidate aggregate JSON paths")
    parser.add_argument("--output", required=True, help="Output JSON path")
    args = parser.parse_args(argv)

    try:
        reference = load_aggregate(args.reference)
        candidates = [load_aggregate(p) for p in args.candidates]
        result = select_portfolio(reference, candidates)
    except PortfolioError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, sort_keys=False)
        f.write("\n")

    # Print summary to stdout
    n_verified = sum(1 for c in result["candidates"] if c["verification_status"] == "VERIFIED")
    n_challengers = len(result["exploration_challengers"])
    print(f"Reference: {result['reference']['job_id']} ({result['reference']['source']})")
    print(f"Candidates: {len(result['candidates'])} total, {n_verified} VERIFIED")
    print(f"Exploration challengers: {n_challengers}")
    print(f"Verified parent archive: {len(result['verified_parent_archive'])}")
    print(f"Output: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
