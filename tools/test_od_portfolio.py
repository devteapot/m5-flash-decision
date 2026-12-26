#!/usr/bin/env python3
"""Synthetic-fixture tests for tools/od_portfolio.py.

All fixtures are synthetic aggregate JSON — no real OD data is used.
Run: python3 tools/test_od_portfolio.py
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Add tools/ to path so we can import od_portfolio
sys.path.insert(0, str(Path(__file__).parent))

import od_portfolio as op


# ---------------------------------------------------------------------------
# Synthetic fixture builders
# ---------------------------------------------------------------------------

REF_ITEMS_SHA = op.EXPECTED_ITEMS_SHA256
REF_SCORER_SHA = op.EXPECTED_SCORER_SHA256

# Reference metrics (50/50 C-SOUP)
REF_I = 2.152484943671245
REF_C = 45.57948714920499
REF_CAL = 89.00648935473873


def make_reference(**overrides) -> dict:
    """Build a synthetic reference aggregate (c-soup schema)."""
    d = {
        "schema": "pod-c-soup-aggregate-v1",
        "seat": "pod-c-soup",
        "job_id": "ref0000",
        "inputs": {
            "items_sha256": REF_ITEMS_SHA,
            "scorer_sha256": REF_SCORER_SHA,
        },
        "validation": {
            "items_rows": 2311,
            "predictions_rows": 2311,
        },
        "official_secondary_soup": {
            "intelligence": REF_I,
            "capability": REF_C,
            "calibration": REF_CAL,
        },
    }
    _deep_merge(d, overrides)
    return d


def make_candidate(
    job_id: str,
    intelligence: float,
    capability: float,
    calibration: float,
    *,
    items_sha256: str | None = REF_ITEMS_SHA,
    scorer_sha256: str | None = REF_SCORER_SHA,
    checkpoint_sha256: str | None = "a" * 64,
    items_count: int | None = 2311,
    predictions_count: int | None = 2311,
    schema: str = "pod-c-repl-official-aggregate-v1",
    extra: dict | None = None,
) -> dict:
    """Build a synthetic candidate aggregate (c-repl schema by default)."""
    d = {
        "schema": schema,
        "job_id": job_id,
        "items_sha256": items_sha256,
        "scorer_sha256": scorer_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "items": items_count,
        "predicted": predictions_count,
        "official": {
            "intelligence": intelligence,
            "capability": capability,
            "calibration": calibration,
            "items": items_count or 2311,
            "predicted": predictions_count or 2311,
        },
    }
    if extra:
        _deep_merge(d, extra)
    return d


def _deep_merge(base: dict, overrides: dict) -> None:
    """Recursively merge overrides into base (in-place)."""
    for k, v in overrides.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


def write_tmp(d: dict, directory: str, name: str) -> str:
    """Write a dict as JSON to a temp file and return the path."""
    p = os.path.join(directory, name)
    with open(p, "w") as f:
        json.dump(d, f)
    return p


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------

PASS = 0
FAIL = 0
FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS: {name}")
    else:
        FAIL += 1
        FAILURES.append(name)
        print(f"  FAIL: {name} {detail}")


def run_test(fn) -> None:
    print(f"\n=== {fn.__name__} ===")
    try:
        fn()
    except Exception as e:
        global FAIL
        FAIL += 1
        FAILURES.append(f"{fn.__name__}: EXCEPTION {e}")
        print(f"  EXCEPTION: {e}")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_sharper_candidate_passes_guardrails():
    """e4000-like tradeoff (I+1.17, C-1.48, Cal-4.13) passes guardrails, positive exploration delta."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        # e4000 actual: I=3.326, C=44.100, Cal=84.875
        # deltas vs ref: dI=+1.173, dC=-1.479, dCal=-4.132
        cand = write_tmp(make_candidate(
            "e4000sim",
            intelligence=REF_I + 1.17,
            capability=REF_C - 1.48,
            calibration=REF_CAL - 4.13,
        ), td, "cand.json")
        out = os.path.join(td, "out.json")

        rc = op.main(["--reference", ref, "--candidates", cand, "--output", out])
        check("exit code 0", rc == 0)

        with open(out) as f:
            result = json.load(f)

        c = result["candidates"][0]
        check("candidate VERIFIED", c["verification_status"] == "VERIFIED")
        check("guardrails all_pass", c["guardrails"]["all_pass"] is True)
        check("capability >= 40", c["metrics"]["capability"] >= 40.0)
        check("calibration >= 80", c["metrics"]["calibration"] >= 80.0)

        # exploration_delta = 1.17 + 0.25*(-1.48) + 0.10*(-4.13) = 1.17 - 0.37 - 0.413 = 0.387 > 0
        expected_expl = 1.17 + 0.25 * (-1.48) + 0.10 * (-4.13)
        check(
            "exploration_delta positive",
            c["exploration_delta"] > 0,
            f"got {c['exploration_delta']}, expected ~{expected_expl}",
        )
        check(
            "exploration_delta approx correct",
            abs(c["exploration_delta"] - expected_expl) < 0.01,
            f"got {c['exploration_delta']}, expected {expected_expl}",
        )
        check("is_challenger", c["is_challenger"] is True)
        check("reference_changed is false", result["reference_changed"] is False)


def test_high_calibration_low_intelligence_not_challenger():
    """High-cal/low-I candidate does not become challenger merely because calibration is high."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        # High calibration, but much lower intelligence and capability
        cand = write_tmp(make_candidate(
            "highcal",
            intelligence=REF_I - 2.0,   # much lower I
            capability=REF_C - 1.0,      # lower C
            calibration=REF_CAL + 5.0,   # higher Cal
        ), td, "cand.json")
        out = os.path.join(td, "out.json")

        rc = op.main(["--reference", ref, "--candidates", cand, "--output", out])
        check("exit code 0", rc == 0)

        with open(out) as f:
            result = json.load(f)

        c = result["candidates"][0]
        # exploration_delta = -2.0 + 0.25*(-1.0) + 0.10*(5.0) = -2.0 - 0.25 + 0.5 = -1.75 < 0
        check("exploration_delta negative", c["exploration_delta"] < 0)
        check("not a challenger", c["is_challenger"] is False)
        check("not in challengers list", len(result["exploration_challengers"]) == 0)


def test_guardrail_calibration_below_80_excludes():
    """Calibration < 80 excludes even with positive composite."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        # Very high I and C, but Cal < 80
        cand = write_tmp(make_candidate(
            "lowcal",
            intelligence=REF_I + 5.0,
            capability=REF_C + 5.0,
            calibration=79.0,  # below 80
        ), td, "cand.json")
        out = os.path.join(td, "out.json")

        rc = op.main(["--reference", ref, "--candidates", cand, "--output", out])
        check("exit code 0", rc == 0)

        with open(out) as f:
            result = json.load(f)

        c = result["candidates"][0]
        # exploration_delta would be very positive
        check("exploration_delta positive", c["exploration_delta"] > 0)
        check("calibration_pass is False", c["guardrails"]["calibration_pass"] is False)
        check("guardrails all_pass is False", c["guardrails"]["all_pass"] is False)
        check("not a challenger (guardrail)", c["is_challenger"] is False)


def test_guardrail_capability_below_40_excludes():
    """Capability < 40 excludes even with positive composite."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        cand = write_tmp(make_candidate(
            "lowcap",
            intelligence=REF_I + 5.0,
            capability=39.0,  # below 40
            calibration=REF_CAL + 5.0,
        ), td, "cand.json")
        out = os.path.join(td, "out.json")

        rc = op.main(["--reference", ref, "--candidates", cand, "--output", out])
        check("exit code 0", rc == 0)

        with open(out) as f:
            result = json.load(f)

        c = result["candidates"][0]
        check("capability_pass is False", c["guardrails"]["capability_pass"] is False)
        check("not a challenger (guardrail)", c["is_challenger"] is False)


def test_missing_identity_pins_unverified():
    """Missing items/scorer/count/checkpoint/job identity -> UNVERIFIED + excluded."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")

        # Missing items_sha256
        c1 = write_tmp(make_candidate("c1", REF_I, REF_C, REF_CAL, items_sha256=None), td, "c1.json")
        # Missing scorer_sha256
        c2 = write_tmp(make_candidate("c2", REF_I, REF_C, REF_CAL, scorer_sha256=None), td, "c2.json")
        # Missing checkpoint_sha256
        c3 = write_tmp(make_candidate("c3", REF_I, REF_C, REF_CAL, checkpoint_sha256=None), td, "c3.json")
        # Wrong items count
        c4 = write_tmp(make_candidate("c4", REF_I, REF_C, REF_CAL, items_count=2000), td, "c4.json")
        # Wrong predictions count
        c5 = write_tmp(make_candidate("c5", REF_I, REF_C, REF_CAL, predictions_count=2000), td, "c5.json")
        # Mismatched items_sha256
        c6 = write_tmp(make_candidate("c6", REF_I, REF_C, REF_CAL, items_sha256="b" * 64), td, "c6.json")
        # Mismatched scorer_sha256
        c7 = write_tmp(make_candidate("c7", REF_I, REF_C, REF_CAL, scorer_sha256="c" * 64), td, "c7.json")

        out = os.path.join(td, "out.json")
        rc = op.main([
            "--reference", ref,
            "--candidates", c1, c2, c3, c4, c5, c6, c7,
            "--output", out,
        ])
        check("exit code 0", rc == 0)

        with open(out) as f:
            result = json.load(f)

        for i, c in enumerate(result["candidates"]):
            check(f"candidate {i} UNVERIFIED", c["verification_status"] == "UNVERIFIED")
            check(f"candidate {i} has reasons", len(c["verification_reasons"]) > 0)
            check(f"candidate {i} not challenger", c["is_challenger"] is False)
            check(f"candidate {i} excluded from ranking", c["exploration_delta"] is None)

        check("no challengers", len(result["exploration_challengers"]) == 0)
        check("empty parent archive", len(result["verified_parent_archive"]) == 0)


def test_missing_job_id_unverified():
    """Missing job_id -> UNVERIFIED."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        # Build candidate with no job_id
        d = make_candidate("temp", REF_I, REF_C, REF_CAL)
        del d["job_id"]
        cand = write_tmp(d, td, "cand.json")
        out = os.path.join(td, "out.json")

        rc = op.main(["--reference", ref, "--candidates", cand, "--output", out])
        check("exit code 0", rc == 0)

        with open(out) as f:
            result = json.load(f)

        c = result["candidates"][0]
        check("UNVERIFIED", c["verification_status"] == "UNVERIFIED")
        check("reason mentions job_id", any("job_id" in r for r in c["verification_reasons"]))


def test_negative_slice_diagnostics_no_veto():
    """Negative slice/frozen diagnostics cannot veto official ranking."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        # Candidate with good official metrics but terrible slice diagnostics
        cand = write_tmp(make_candidate(
            "slice-neg",
            intelligence=REF_I + 2.0,
            capability=REF_C + 1.0,
            calibration=REF_CAL + 1.0,
            extra={
                "soup_frozen_estimands": {"primary": -999.0, "S1": -999.0},
                "frozen_deltas_soup_minus_c4000": {"intelligence": -999.0},
                "some_slice_metric": {"n": 3, "value": -999.0},  # n < 5, should be suppressed
            },
        ), td, "cand.json")
        out = os.path.join(td, "out.json")

        rc = op.main(["--reference", ref, "--candidates", cand, "--output", out])
        check("exit code 0", rc == 0)

        with open(out) as f:
            result = json.load(f)

        c = result["candidates"][0]
        check("VERIFIED despite negative slices", c["verification_status"] == "VERIFIED")
        check("positive exploration_delta", c["exploration_delta"] > 0)
        check("is_challenger", c["is_challenger"] is True)


def test_pareto_dominance():
    """Pareto dominance correctly identified."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        # Candidate A: dominates B on all three metrics
        cand_a = write_tmp(make_candidate(
            "dom-a",
            intelligence=REF_I + 2.0,
            capability=REF_C + 2.0,
            calibration=REF_CAL + 2.0,
        ), td, "a.json")
        # Candidate B: worse on all three
        cand_b = write_tmp(make_candidate(
            "dom-b",
            intelligence=REF_I + 1.0,
            capability=REF_C + 1.0,
            calibration=REF_CAL + 1.0,
        ), td, "b.json")
        # Candidate C: tradeoff (higher I, lower C) — Pareto-optimal vs A
        cand_c = write_tmp(make_candidate(
            "dom-c",
            intelligence=REF_I + 3.0,
            capability=REF_C - 0.5,
            calibration=REF_CAL + 3.0,
        ), td, "c.json")

        out = os.path.join(td, "out.json")
        rc = op.main([
            "--reference", ref,
            "--candidates", cand_a, cand_b, cand_c,
            "--output", out,
        ])
        check("exit code 0", rc == 0)

        with open(out) as f:
            result = json.load(f)

        candidates = {c["job_id"]: c for c in result["candidates"]}

        # A dominates B
        check("A dominates B", "dom-b" in candidates["dom-a"]["pareto"]["dominates"])
        check("B dominated by A", "dom-a" in candidates["dom-b"]["pareto"]["dominated_by"])
        check("B not Pareto-optimal", candidates["dom-b"]["pareto"]["is_pareto_optimal"] is False)

        # A vs C: A has lower I but higher C; C has higher I but lower C — neither dominates
        check("A not dominated by C", "dom-c" not in candidates["dom-a"]["pareto"]["dominated_by"])
        check("C not dominated by A", "dom-a" not in candidates["dom-c"]["pareto"]["dominated_by"])
        check("A Pareto-optimal", candidates["dom-a"]["pareto"]["is_pareto_optimal"] is True)
        check("C Pareto-optimal", candidates["dom-c"]["pareto"]["is_pareto_optimal"] is True)


def test_deterministic_tie_breaking():
    """Challengers sorted deterministically: exploration_delta desc, then I/C/Cal desc, then job_id."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        # Two candidates with identical metrics — tie should break by job_id.
        # Both are Pareto-optimal (identical metrics = no strict dominance).
        cand_z = write_tmp(make_candidate(
            "zzz", REF_I + 1.0, REF_C + 1.0, REF_CAL + 1.0,
        ), td, "z.json")
        cand_a = write_tmp(make_candidate(
            "aaa", REF_I + 1.0, REF_C + 1.0, REF_CAL + 1.0,
        ), td, "a.json")
        # One with higher exploration delta but tradeoff (higher I, lower C)
        # so it does NOT dominate aaa/zzz.
        cand_hi = write_tmp(make_candidate(
            "hi", REF_I + 2.0, REF_C + 0.5, REF_CAL + 1.0,
        ), td, "hi.json")

        out = os.path.join(td, "out.json")
        rc = op.main([
            "--reference", ref,
            "--candidates", cand_z, cand_a, cand_hi,
            "--output", out,
        ])
        check("exit code 0", rc == 0)

        with open(out) as f:
            result = json.load(f)

        challengers = result["exploration_challengers"]
        check("3 challengers", len(challengers) == 3, f"got {len(challengers)}")
        # hi has highest exploration delta (2 + 0.125 + 0.1 = 2.225)
        # aaa and zzz tie at 1.35; tie-break by job_id asc: aaa < zzz
        job_ids = [c["job_id"] for c in challengers]
        check("sorted: hi first", job_ids[0] == "hi", f"got {job_ids}")
        check("sorted: aaa before zzz", job_ids.index("aaa") < job_ids.index("zzz"), f"got {job_ids}")


def test_malformed_json_fails():
    """Malformed JSON input fails nonzero."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        bad = os.path.join(td, "bad.json")
        with open(bad, "w") as f:
            f.write("{not valid json!!!")
        out = os.path.join(td, "out.json")

        rc = op.main(["--reference", ref, "--candidates", bad, "--output", out])
        check("exit code nonzero", rc != 0)
        check("no output written", not os.path.exists(out))


def test_nonfinite_metric_fails():
    """Nonfinite metric (NaN/Inf) fails nonzero."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        d = make_candidate("nan-cand", REF_I, REF_C, REF_CAL)
        d["official"]["intelligence"] = float("nan")
        cand = write_tmp(d, td, "cand.json")
        out = os.path.join(td, "out.json")

        rc = op.main(["--reference", ref, "--candidates", cand, "--output", out])
        check("exit code nonzero", rc != 0)


def test_inf_metric_fails():
    """Infinite metric fails nonzero."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        d = make_candidate("inf-cand", REF_I, REF_C, REF_CAL)
        d["official"]["capability"] = float("inf")
        cand = write_tmp(d, td, "cand.json")
        out = os.path.join(td, "out.json")

        rc = op.main(["--reference", ref, "--candidates", cand, "--output", out])
        check("exit code nonzero", rc != 0)


def test_conflicting_duplicate_identities_fails():
    """Two candidates with same job_id but different sources fail nonzero."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        c1 = write_tmp(make_candidate("dup-job", REF_I + 1, REF_C, REF_CAL), td, "c1.json")
        c2 = write_tmp(make_candidate("dup-job", REF_I + 2, REF_C, REF_CAL), td, "c2.json")
        out = os.path.join(td, "out.json")

        rc = op.main(["--reference", ref, "--candidates", c1, c2, "--output", out])
        check("exit code nonzero", rc != 0)


def test_reference_changed_always_false():
    """reference_changed is always false in output."""
    with tempfile.TemporaryDirectory() as td:
        ref = write_tmp(make_reference(), td, "ref.json")
        # Candidate that dominates reference on all metrics
        cand = write_tmp(make_candidate(
            "dominator",
            intelligence=REF_I + 10.0,
            capability=REF_C + 10.0,
            calibration=REF_CAL + 10.0,
        ), td, "cand.json")
        out = os.path.join(td, "out.json")

        rc = op.main(["--reference", ref, "--candidates", cand, "--output", out])
        check("exit code 0", rc == 0)

        with open(out) as f:
            result = json.load(f)

        check("reference_changed is false", result["reference_changed"] is False)


def test_math_fsum_determinism():
    """Exploration delta computed with math.fsum is deterministic."""
    deltas = {"intelligence": 0.1, "capability": 0.2, "calibration": 0.3}
    d1 = op.compute_exploration_delta(deltas)
    d2 = op.compute_exploration_delta(deltas)
    check("fsum deterministic", d1 == d2)
    expected = math.fsum([1.0 * 0.1, 0.25 * 0.2, 0.10 * 0.3])
    check("fsum matches manual", d1 == expected)


def test_pareto_dominates_function():
    """Unit test for pareto_dominates."""
    a = {"intelligence": 3.0, "capability": 50.0, "calibration": 90.0}
    b = {"intelligence": 2.0, "capability": 45.0, "calibration": 85.0}
    c = {"intelligence": 4.0, "capability": 40.0, "calibration": 95.0}

    check("a dominates b", op.pareto_dominates(a, b) is True)
    check("b does not dominate a", op.pareto_dominates(b, a) is False)
    check("a vs c: neither dominates (a)", op.pareto_dominates(a, c) is False)
    check("a vs c: neither dominates (c)", op.pareto_dominates(c, a) is False)
    # Equal on all — no dominance
    check("equal: no dominance", op.pareto_dominates(a, a) is False)


def test_verify_identity_all_pins_present():
    """Unit test: all pins present and correct -> VERIFIED."""
    agg = op.NormalizedAggregate(
        source_path="test",
        schema="test",
        identity=op.AggregateIdentity(
            items_sha256=REF_ITEMS_SHA,
            scorer_sha256=REF_SCORER_SHA,
            checkpoint_sha256="a" * 64,
            job_id="test-job",
            items_count=2311,
            predictions_count=2311,
        ),
        metrics={"intelligence": 1.0, "capability": 50.0, "calibration": 90.0},
        raw={},
    )
    status, reasons = op.verify_identity(agg)
    check("VERIFIED", status == "VERIFIED")
    check("no reasons", len(reasons) == 0)


def test_verify_identity_each_missing_pin():
    """Unit test: each missing pin individually causes UNVERIFIED."""
    base_id = op.AggregateIdentity(
        items_sha256=REF_ITEMS_SHA,
        scorer_sha256=REF_SCORER_SHA,
        checkpoint_sha256="a" * 64,
        job_id="test-job",
        items_count=2311,
        predictions_count=2311,
    )
    base_metrics = {"intelligence": 1.0, "capability": 50.0, "calibration": 90.0}

    for field_name in ["items_sha256", "scorer_sha256", "checkpoint_sha256", "job_id", "items_count", "predictions_count"]:
        kwargs = {
            "items_sha256": REF_ITEMS_SHA,
            "scorer_sha256": REF_SCORER_SHA,
            "checkpoint_sha256": "a" * 64,
            "job_id": "test-job",
            "items_count": 2311,
            "predictions_count": 2311,
        }
        kwargs[field_name] = None
        agg = op.NormalizedAggregate(
            source_path="test",
            schema="test",
            identity=op.AggregateIdentity(**kwargs),
            metrics=base_metrics,
            raw={},
        )
        status, reasons = op.verify_identity(agg)
        check(f"missing {field_name} -> UNVERIFIED", status == "UNVERIFIED")
        check(f"missing {field_name} -> has reason", any(field_name in r for r in reasons))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("od_portfolio synthetic fixture tests")
    print("=" * 50)

    for fn in [
        test_sharper_candidate_passes_guardrails,
        test_high_calibration_low_intelligence_not_challenger,
        test_guardrail_calibration_below_80_excludes,
        test_guardrail_capability_below_40_excludes,
        test_missing_identity_pins_unverified,
        test_missing_job_id_unverified,
        test_negative_slice_diagnostics_no_veto,
        test_pareto_dominance,
        test_deterministic_tie_breaking,
        test_malformed_json_fails,
        test_nonfinite_metric_fails,
        test_inf_metric_fails,
        test_conflicting_duplicate_identities_fails,
        test_reference_changed_always_false,
        test_math_fsum_determinism,
        test_pareto_dominates_function,
        test_verify_identity_all_pins_present,
        test_verify_identity_each_missing_pin,
    ]:
        run_test(fn)

    print("\n" + "=" * 50)
    print(f"RESULTS: {PASS} passed, {FAIL} failed")
    if FAILURES:
        print("Failures:")
        for f in FAILURES:
            print(f"  - {f}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
