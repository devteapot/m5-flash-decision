#!/usr/bin/env python3
"""Frozen certificate C01 runner for analytic_expected_hit_ece_v1 (protocol rev 3).

Runs the pre-registered repeated-outcome-draw certificate EXACTLY as frozen in
docs/research/analytic-ece-protocol.md revision 3 (SHA-256 pinned in
analytic_ece.PROTOCOL_SHA256), including the revision-3 acceptance rules:

- Pinned binary64 association (section 1A.1): all sums use sequential binary64
  addition from +0.0 (analytic_ece.sequential_sum); builtin sum()/fsum/
  compensated summation are not used. Hexadecimal bit patterns are recorded
  for independent cross-implementation comparison.
- B = 10,000 replicates per stream; stream seeds 20261221 and 20261222.
- RNG: CPython random.Random(seed).random(); one RNG per stream, never reseeded.
- Replicates outermost, rows in original index order innermost; exactly one
  uniform u per row per replicate, shared between the two arms; strict
  cumulative draws with the frozen last-positive-class fallback.
- Acceptance (section 1A.2): analytic reference/arm/delta vs frozen fl(0.25),
  fl(0.45), fl(0.20) with inclusive absolute tolerance 1e-14; delta is one
  binary64 subtraction of the fully rounded totals. Monte-Carlo criteria at
  tau_hit = 0.002 and tau_pair = 0.004 (unchanged); complementarity
  hit_A + hit_R = 1 on every draw.
- All frozen acceptance fixtures F01-F12B are evaluated and their values /
  errors and hexadecimal bit patterns are recorded (sections 2, 2A, 1A.2).

Writes docs/research/analytic-ece-certificate.json and
docs/research/analytic-ece-manifest.json (both deterministic: no timestamps,
relative paths, sorted keys) so an independent blinded reviewer can reproduce
the exact output hashes from a bare export. Exit code 0 iff every frozen
criterion passes; any failure blocks adoption (no post-hoc tuning).

The independent blinded real-data validation certificate required by protocol
section 1B is marked PENDING. Synthetic success does NOT authorize adoption,
train.cpp integration, a fresh panel, or any model-arm evaluation. No model
arm, checkpoint, C10 material, or external dataset is evaluated. No GPU work.
Seed-level paired-t remains the only first-adoption interval method; no
M1/bootstrap is implemented or adopted here.
"""

import json
import math
import os
import platform
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analytic_ece as ae

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CERTIFICATE_PATH = os.path.join(ROOT, "docs", "research", "analytic-ece-certificate.json")
MANIFEST_PATH = os.path.join(ROOT, "docs", "research", "analytic-ece-manifest.json")

# The independent blinded real-data validation certificate required by
# protocol section 1B / section 4 item 5. Synthetic fixtures alone are
# insufficient for real-data acceptance; this remains PENDING.
REAL_DATA_VALIDATION_STATUS = "PENDING"

# ---- Frozen certificate parameters (protocol section 3; do not tune) ----
B_PER_STREAM = 10000
SEEDS = (20261221, 20261222)
TAU_HIT = 0.002
TAU_PAIR = 0.004
ANALYTIC_TOL = ae.REFERENCE_TOL  # inclusive absolute reference tolerance 1e-14 (section 1A.2)

# Frozen tables from protocol section 3.1 (do not tune).
FROZEN_Q_B = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
FROZEN_REF_GAP = [0.4, 0.3, 0.2, 0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]      # |q_b - 0.5|
FROZEN_ARM_GAP = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]      # |(1-q_b) - 0.9|
FROZEN_PAIR = [0.8, 0.6, 0.4, 0.2, 0.0, -0.2, -0.4, -0.6, -0.8, -1.0]    # 1 - 2 q_b
FROZEN_ANALYTIC = {"reference": 0.25, "arm": 0.45, "delta": 0.20}         # fl() references
FROZEN_C_REF = 0.5   # reference confidence (P^R = [0.5, 0.5])
FROZEN_C_ARM = 0.9   # arm confidence (P^A = [0.1, 0.9])
# Frozen maximal standard errors (protocol section 3.3).
FROZEN_SE = {
    "hit_per_stream": 0.0003535533906,
    "pair_per_stream": 0.0007071067812,
    "hit_cross_stream": 0.0005,
    "pair_cross_stream": 0.001,
}


def run_stream(fix, B, seed, rng=None):
    """One frozen stream: replicate-outermost, row-index-innermost, one shared
    uniform per row per replicate shared by both arms, strict cumulative draws
    with sequential binary64 accumulation.

    Returns raw accumulators; means are computed by the caller. `rng` may be
    injected for mechanics tests; the frozen path (rng=None) uses
    random.Random(seed) exactly.
    """
    rows = fix["rows"]
    n = fix["N"]
    bs = fix["block_size"]
    k_max = fix["k_max"]
    t_used = []
    a_ref = []
    a_arm = []
    for idx, (K, pr, pa, t) in enumerate(rows):
        ar, _cr, _qr = ae.row_quantities(K, pr, t, k_max, idx, exact_target_sum=True)
        aa, _ca, _qa = ae.row_quantities(K, pa, t, k_max, idx, exact_target_sum=True)
        t_used.append(t[:K])
        a_ref.append(ar)
        a_arm.append(aa)
    # Pre-draw assertion (protocol 3.2): every target row sums to exactly 1.0
    # under the pinned sequential binary64 association. No normalization.
    for i, tu in enumerate(t_used):
        s = ae.sequential_sum(tu)
        if s != 1.0:
            raise ae.CertificationError(
                f"C01 row {i}: represented target sum {s!r} != 1.0 exactly; certificate invalid")
    if rng is None:
        rng = random.Random(seed)
    rand = rng.random
    draw = ae.draw_outcome_index
    row_iter = list(zip(t_used, a_ref, a_arm, (i // bs for i in range(n))))
    H_ref = [0] * ae.N_BINS
    H_arm = [0] * ae.N_BINS
    P = [0] * ae.N_BINS
    violations = 0
    for _ in range(B):
        for tu, ar, aa, b in row_iter:
            u = rand()
            y = draw(tu, u)
            h_r = 1 if y == ar else 0
            h_a = 1 if y == aa else 0
            if h_a + h_r != 1:
                violations += 1
            H_ref[b] += h_r
            H_arm[b] += h_a
            P[b] += h_a - h_r
    return {
        "replicates": B,
        "seed": seed,
        "n": n,
        "block_size": bs,
        "H_ref": H_ref,
        "H_arm": H_arm,
        "P": P,
        "complementarity_violations": violations,
    }


def _stream_means(out):
    denom = out["block_size"] * out["replicates"]
    return {
        "hit_ref": [h / denom for h in out["H_ref"]],
        "hit_arm": [h / denom for h in out["H_arm"]],
        "pair": [p / denom for p in out["P"]],
    }


def run_acceptance_fixtures():
    """Evaluate every frozen acceptance fixture (sections 2, 2A) and record
    values/errors plus hexadecimal binary64 bit patterns (section 1A.1/1A.2)."""
    reports = []
    all_pass = True
    for fx in ae.acceptance_fixtures():
        report = {"id": fx["id"], "accept": fx["accept"], "k_max": fx["k_max"]}
        if fx.get("stored_as"):
            report["stored_as"] = fx["stored_as"]
        try:
            value = ae.analytic_expected_hit_ece_v1(fx["rows"], fx["k_max"])
        except ae.CertificationError as e:
            report["outcome"] = "error"
            report["error"] = str(e)
            report["bits"] = None
            ok = fx["accept"] == "error"
        else:
            report["outcome"] = "value"
            report["value"] = value
            report["bits"] = ae.bits_f64(value)
            if fx["accept"] == "exact_positive_zero":
                ok = ae.bits_f64(value) == "0000000000000000"  # exact +0.0; -0.0 fails
            elif fx["accept"] == "reference":
                ok = abs(value - fx["expected"]) <= ae.REFERENCE_TOL  # inclusive 1e-14
                report["expected"] = fx["expected"]
                report["abs_deviation"] = abs(value - fx["expected"])
            else:
                ok = False
        report["pass"] = bool(ok)
        all_pass = all_pass and ok
        reports.append(report)
    return reports, all_pass


def main():
    fix = ae.build_c01_fixture()
    if fix["q_b"] != FROZEN_Q_B:
        raise ae.CertificationError("C01 fixture q_b does not match the frozen table")
    # Cross-check the frozen gap tables against the fixture (protocol 3.1 table).
    for b in range(ae.N_BINS):
        q = FROZEN_Q_B[b]
        if abs(abs(q - FROZEN_C_REF) - FROZEN_REF_GAP[b]) > 1e-15:
            raise ae.CertificationError(f"frozen reference gap table mismatch at bin {b}")
        if abs(abs((1.0 - q) - FROZEN_C_ARM) - FROZEN_ARM_GAP[b]) > 1e-15:
            raise ae.CertificationError(f"frozen arm gap table mismatch at bin {b}")
        if abs((1.0 - 2.0 * q) - FROZEN_PAIR[b]) > 1e-15:
            raise ae.CertificationError(f"frozen paired-difference table mismatch at bin {b}")

    # Frozen acceptance fixtures F01-F12B with bit patterns (sections 2, 2A, 1A.2).
    fixture_reports, fixtures_pass = run_acceptance_fixtures()

    ref_rows = [(K, pr, t) for (K, pr, pa, t) in fix["rows"]]
    arm_rows = [(K, pa, t) for (K, pr, pa, t) in fix["rows"]]
    m_ref = ae.analytic_expected_hit_ece_v1(ref_rows, fix["k_max"], exact_target_sum=True)
    m_arm = ae.analytic_expected_hit_ece_v1(arm_rows, fix["k_max"], exact_target_sum=True)
    delta = m_arm - m_ref  # one binary64 subtraction of fully rounded totals (1A.1 step 6)

    streams = [run_stream(fix, B_PER_STREAM, seed) for seed in SEEDS]
    means = [_stream_means(s) for s in streams]
    denom_note = fix["block_size"] * B_PER_STREAM

    # Frozen expectations per bin.
    exp_hit_ref = FROZEN_Q_B                      # q^R_b = q_b
    exp_hit_arm = [1.0 - q for q in FROZEN_Q_B]   # q^A_b = 1 - q_b
    exp_pair = FROZEN_PAIR                        # 1 - 2 q_b
    exp_signed_ref = [q - FROZEN_C_REF for q in FROZEN_Q_B]
    exp_signed_arm = [(1.0 - q) - FROZEN_C_ARM for q in FROZEN_Q_B]

    stream_reports = []
    for out, m in zip(streams, means):
        dev_hit_ref = [abs(m["hit_ref"][b] - exp_hit_ref[b]) for b in range(ae.N_BINS)]
        dev_hit_arm = [abs(m["hit_arm"][b] - exp_hit_arm[b]) for b in range(ae.N_BINS)]
        dev_pair = [abs(m["pair"][b] - exp_pair[b]) for b in range(ae.N_BINS)]
        signed_ref = [m["hit_ref"][b] - FROZEN_C_REF for b in range(ae.N_BINS)]
        signed_arm = [m["hit_arm"][b] - FROZEN_C_ARM for b in range(ae.N_BINS)]
        dev_signed_ref = [abs(signed_ref[b] - exp_signed_ref[b]) for b in range(ae.N_BINS)]
        dev_signed_arm = [abs(signed_arm[b] - exp_signed_arm[b]) for b in range(ae.N_BINS)]
        stream_reports.append({
            "seed": out["seed"],
            "replicates": out["replicates"],
            "max_dev_hit_ref": max(dev_hit_ref),
            "max_dev_hit_arm": max(dev_hit_arm),
            "max_dev_pair": max(dev_pair),
            "max_dev_signed_ref": max(dev_signed_ref),
            "max_dev_signed_arm": max(dev_signed_arm),
            "complementarity_violations": out["complementarity_violations"],
            "mean_hit_ref": m["hit_ref"],
            "mean_hit_arm": m["hit_arm"],
            "mean_pair": m["pair"],
        })

    cross = {
        "max_diff_hit_ref": max(abs(means[0]["hit_ref"][b] - means[1]["hit_ref"][b]) for b in range(ae.N_BINS)),
        "max_diff_hit_arm": max(abs(means[0]["hit_arm"][b] - means[1]["hit_arm"][b]) for b in range(ae.N_BINS)),
        "max_diff_pair": max(abs(means[0]["pair"][b] - means[1]["pair"][b]) for b in range(ae.N_BINS)),
    }
    cross["max_diff_signed_ref"] = cross["max_diff_hit_ref"]  # signed gap = hit rate - exact constant
    cross["max_diff_signed_arm"] = cross["max_diff_hit_arm"]

    analytic_dev = {
        "reference": abs(m_ref - FROZEN_ANALYTIC["reference"]),
        "arm": abs(m_arm - FROZEN_ANALYTIC["arm"]),
        "delta": abs(delta - FROZEN_ANALYTIC["delta"]),
    }

    se_hit = math.sqrt(0.25 / (fix["block_size"] * B_PER_STREAM))
    se_pair = math.sqrt(1.0 / (fix["block_size"] * B_PER_STREAM))
    se = {
        "hit_per_stream": se_hit,
        "pair_per_stream": se_pair,
        "hit_cross_stream": se_hit * math.sqrt(2.0),
        "pair_cross_stream": se_pair * math.sqrt(2.0),
    }
    for k, frozen in FROZEN_SE.items():
        if abs(se[k] - frozen) > 1e-12:
            raise ae.CertificationError(f"computed max SE {k}={se[k]!r} != frozen {frozen!r}")

    criteria = {
        "c1_hit_per_stream": all(
            max(r["max_dev_hit_ref"], r["max_dev_hit_arm"]) <= TAU_HIT for r in stream_reports),
        "c1_hit_cross_stream": max(cross["max_diff_hit_ref"], cross["max_diff_hit_arm"]) <= TAU_HIT,
        "c2_pair_per_stream": all(r["max_dev_pair"] <= TAU_PAIR for r in stream_reports),
        "c2_pair_cross_stream": cross["max_diff_pair"] <= TAU_PAIR,
        "c3_analytic_values": all(v <= ANALYTIC_TOL for v in analytic_dev.values()),
        "c4_signed_gaps_per_stream": all(
            max(r["max_dev_signed_ref"], r["max_dev_signed_arm"]) <= TAU_HIT for r in stream_reports),
        "c4_signed_gaps_cross_stream": max(cross["max_diff_signed_ref"], cross["max_diff_signed_arm"]) <= TAU_HIT,
        "complementarity": all(r["complementarity_violations"] == 0 for r in stream_reports),
        "exact_target_sums": True,  # asserted pre-draw inside run_stream (raises otherwise)
        "acceptance_fixtures": fixtures_pass,
    }
    all_pass = all(criteria.values())

    impl_files = [
        "evals/analytic_ece.py",
        "evals/test_analytic_ece.py",
        "evals/certify_analytic_ece.py",
    ]
    certificate = {
        "metric": ae.METRIC_NAME,
        "protocol": {
            "path": ae.PROTOCOL_PATH,
            "sha256": ae.PROTOCOL_SHA256,
            "revision": ae.PROTOCOL_REVISION,
        },
        "implementation_sha256": {p: ae.sha256_file(os.path.join(ROOT, p)) for p in impl_files},
        "cpython_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "association": {
            "rule": "sequential binary64 addition from +0.0, rounding after every operation (protocol 1A.1)",
            "builtin_sum_or_fsum_used": False,
            "helper": "analytic_ece.sequential_sum",
        },
        "real_data_validation_certificate": {
            "status": REAL_DATA_VALIDATION_STATUS,
            "required_by": "protocol section 1B and section 4 item 5",
            "note": ("independent blinded real-data validation on authorized non-C10, "
                     "non-preferred-arm validation probabilities; synthetic success does not "
                     "authorize adoption, train.cpp integration, a fresh panel, or model-arm evaluation"),
        },
        "fixtures": fixture_reports,
        "c01": {
            "N": fix["N"],
            "blocks": fix["blocks"],
            "block_size": fix["block_size"],
            "K": 2,
            "k_max": fix["k_max"],
            "B_per_stream": B_PER_STREAM,
            "seeds": list(SEEDS),
            "rng": "CPython random.Random(seed).random()",
            "draw_order": "replicate-outermost, row-index-innermost; one shared uniform per row per replicate; strict cumulative u < cumulative; last-positive-class fallback",
            "exact_target_sum_verified_pre_draw": True,
            "analytic": {
                "reference": m_ref,
                "arm": m_arm,
                "delta": delta,
                "bits": {
                    "reference": ae.bits_f64(m_ref),
                    "arm": ae.bits_f64(m_arm),
                    "delta": ae.bits_f64(delta),
                },
                "frozen": FROZEN_ANALYTIC,
                "reference_tolerance_inclusive": ANALYTIC_TOL,
                "max_abs_deviation": max(analytic_dev.values()),
                "deviations": analytic_dev,
                "draw_independent": True,
            },
            "frozen_expectations": {
                "q_b": FROZEN_Q_B,
                "hit_ref": exp_hit_ref,
                "hit_arm": exp_hit_arm,
                "pair": exp_pair,
                "signed_ref": exp_signed_ref,
                "signed_arm": exp_signed_arm,
            },
            "streams": stream_reports,
            "cross_stream": cross,
            "tolerances": {"tau_hit": TAU_HIT, "tau_pair": TAU_PAIR,
                           "reference_tol_inclusive": ANALYTIC_TOL},
            "max_standard_errors": {"computed": se, "frozen": FROZEN_SE, "denominator": denom_note},
            "diagnostics": {
                "mean_legacy_absolute_sampled_ece": "not computed and not gated (protocol 3.3 criterion 4 explicitly does not require it; absolute sampled bin noise has a different expectation)"
            },
        },
        "criteria": criteria,
        "all_pass": all_pass,
        "notes": [
            "Revision 3 acceptance (1A.2): F01/F02/F11A/F11B require exact +0.0 (bits 0000000000000000); F03-F08/F10/C01 use inclusive absolute reference tolerance 1e-14; invalid fixtures must error. No expected value or tolerance was tuned after output.",
            "All sums use the pinned sequential binary64 association from +0.0 (analytic_ece.sequential_sum); builtin sum()/math.fsum/compensated summation are not used (protocol 1A.1).",
            "Criterion 4 signed bin gaps are the criterion-1 hit rates shifted by the exact constant confidence, so tau_hit applies; cross-stream signed differences equal the hit-rate differences.",
            "Mean legacy absolute sampled ECE is neither computed nor gated (protocol 3.3 criterion 4).",
            "First-adoption interval method remains seed-level paired Student-t only; no M1/bootstrap is implemented or adopted (protocol 1.4, 4).",
            "The independent blinded real-data validation certificate (protocol 1B, 4.5) is PENDING; synthetic success does not authorize adoption, train.cpp integration, a fresh panel, or any model-arm evaluation.",
            "No model arm, checkpoint, C10 material, or external dataset was evaluated; all inputs are frozen synthetic fixtures.",
        ],
    }

    os.makedirs(os.path.dirname(CERTIFICATE_PATH), exist_ok=True)
    with open(CERTIFICATE_PATH, "w", encoding="utf-8") as f:
        json.dump(certificate, f, indent=2, sort_keys=True)
        f.write("\n")

    manifest_files = impl_files + [
        "docs/research/analytic-ece-certificate.json",
        ae.PROTOCOL_PATH,
    ]
    manifest = {
        "metric": ae.METRIC_NAME,
        "protocol": {"path": ae.PROTOCOL_PATH, "sha256": ae.PROTOCOL_SHA256, "revision": ae.PROTOCOL_REVISION},
        "files_sha256": {p: ae.sha256_file(os.path.join(ROOT, p)) for p in manifest_files},
        "frozen_parameters": {
            "B_per_stream": B_PER_STREAM,
            "seeds": list(SEEDS),
            "tau_hit": TAU_HIT,
            "tau_pair": TAU_PAIR,
            "sum_tol": ae.SUM_TOL,
            "reference_tol_inclusive": ae.REFERENCE_TOL,
            "bins": ae.N_BINS,
            "analytic_values": FROZEN_ANALYTIC,
        },
        "real_data_validation_certificate": REAL_DATA_VALIDATION_STATUS,
        "certificate_sha256": ae.sha256_file(CERTIFICATE_PATH),
        "all_pass": all_pass,
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    print(f"metric={ae.METRIC_NAME} protocol_rev={ae.PROTOCOL_REVISION} cpython={platform.python_version()}")
    print(f"fixtures: {sum(1 for r in fixture_reports if r['pass'])}/{len(fixture_reports)} pass")
    print(f"analytic: reference={m_ref!r} ({ae.bits_f64(m_ref)}) arm={m_arm!r} ({ae.bits_f64(m_arm)}) "
          f"delta={delta!r} ({ae.bits_f64(delta)}) max dev {max(analytic_dev.values()):.3e} <= {ANALYTIC_TOL}")
    for r in stream_reports:
        print(f"stream seed={r['seed']}: max_dev_hit_ref={r['max_dev_hit_ref']:.3e} "
              f"max_dev_hit_arm={r['max_dev_hit_arm']:.3e} max_dev_pair={r['max_dev_pair']:.3e} "
              f"max_dev_signed=({r['max_dev_signed_ref']:.3e},{r['max_dev_signed_arm']:.3e}) "
              f"violations={r['complementarity_violations']}")
    print(f"cross-stream: hit_ref={cross['max_diff_hit_ref']:.3e} hit_arm={cross['max_diff_hit_arm']:.3e} "
          f"pair={cross['max_diff_pair']:.3e}")
    print("criteria: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in criteria.items()))
    print(f"real_data_validation_certificate={REAL_DATA_VALIDATION_STATUS}")
    print(f"all_pass={all_pass}")
    print(f"certificate: {CERTIFICATE_PATH} sha256={ae.sha256_file(CERTIFICATE_PATH)}")
    print(f"manifest:    {MANIFEST_PATH} sha256={ae.sha256_file(MANIFEST_PATH)}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
