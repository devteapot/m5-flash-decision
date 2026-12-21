#!/usr/bin/env python3
"""Self-contained tests for analytic_expected_hit_ece_v1 (protocol revision 3).

Covers the frozen acceptance fixtures F01-F12B with their frozen expected
values and acceptance rules (protocol revision 3 sections 1A.2, 2, 2A), the
pinned binary64 association (section 1A.1), float32 widening and
loader-independence validation (section 1B), the frozen draw mechanics
(section 3.2), the C01 fixture analytic values (section 3.1), and hash/input
negative tests. Zero skips; pure stdlib; no network, no GPU, no ignored data,
no pool state, no preferred-arm inputs. The only external file read is the
frozen public protocol (docs/research/analytic-ece-protocol.md), whose
SHA-256 is pinned.

Acceptance rules (protocol 1A.2): F01/F02/F11A/F11B require exact positive
zero (hex bit pattern 0x0000000000000000; negative zero fails); F03-F08, F10
and C01 use the inclusive absolute reference tolerance 1e-14; invalid
fixtures must raise CertificationError. Expected values are frozen and are
not tuned after seeing output.

Run:  python3 evals/test_analytic_ece.py   (repo root or any cwd; paths are
resolved relative to this file). Also runs from a bare export containing only
the tracked public files.
"""

import math
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analytic_ece as ae
import certify_analytic_ece as cert

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTOCOL = os.path.join(ROOT, "docs", "research", "analytic-ece-protocol.md")
PROTOCOL_SHA256_LITERAL = "c67af85957d90d5c480213b182bdb03bb3e0c6b40a519a928fd30882c1bb3aa5"
ZERO_BITS = "0000000000000000"  # exact +0.0 (protocol 1A.2); -0.0 is 8000000000000000


def metric(rows, k_max, **kw):
    return ae.analytic_expected_hit_ece_v1(rows, k_max, **kw)


class TestProtocolHash(unittest.TestCase):
    def test_protocol_sha256_frozen_rev3(self):
        self.assertTrue(os.path.isfile(PROTOCOL), f"missing frozen protocol: {PROTOCOL}")
        self.assertEqual(ae.PROTOCOL_SHA256, PROTOCOL_SHA256_LITERAL)
        self.assertEqual(ae.PROTOCOL_REVISION, 3)
        self.assertEqual(ae.sha256_file(PROTOCOL), PROTOCOL_SHA256_LITERAL)

    def test_protocol_hash_negative_tamper_detected(self):
        with tempfile.TemporaryDirectory() as d:
            tampered = os.path.join(d, "protocol.md")
            with open(PROTOCOL, "rb") as f:
                data = f.read()
            with open(tampered, "wb") as f:
                f.write(data + b"\n")  # one-byte tamper
            self.assertNotEqual(ae.sha256_file(tampered), PROTOCOL_SHA256_LITERAL)
            with open(tampered, "wb") as f:
                f.write(data)
            self.assertEqual(ae.sha256_file(tampered), PROTOCOL_SHA256_LITERAL)


class TestPinnedAssociation(unittest.TestCase):
    """Section 1A.1: sequential binary64 addition from +0.0; no compensated
    summation, no fsum, no reassociation."""

    def test_sequential_sum_differs_from_compensated_builtin(self):
        # On CPython 3.12+ builtin sum() uses compensated (Neumaier) summation,
        # which the protocol prohibits; the pinned order is sequential.
        xs = [0.1] * 10
        self.assertEqual(ae.sequential_sum(xs), 0.9999999999999999)
        self.assertNotEqual(ae.sequential_sum(xs), sum(xs))  # builtin is compensated here
        self.assertEqual(ae.sequential_sum([]), 0.0)
        self.assertEqual(ae.bits_f64(ae.sequential_sum([])), ZERO_BITS)

    def test_sequential_sum_order_matters_and_is_pinned(self):
        a = ae.sequential_sum([1e16, 1.0, -1e16])
        b = ae.sequential_sum([1e16, -1e16, 1.0])
        self.assertEqual(a, 0.0)   # (1e16+1.0) rounds to 1e16, then -1e16 -> 0.0
        self.assertEqual(b, 1.0)   # different association -> different result
        self.assertNotEqual(a, b)

    def test_bits_f64_helper(self):
        self.assertEqual(ae.bits_f64(0.0), ZERO_BITS)
        self.assertEqual(ae.bits_f64(-0.0), "8000000000000000")  # negative zero is distinct
        self.assertEqual(ae.bits_f64(1.0), "3ff0000000000000")
        self.assertEqual(ae.bits_f64(0.25), "3fd0000000000000")


class TestAcceptanceFixtures(unittest.TestCase):
    """Every frozen fixture F01-F12B with its frozen acceptance rule (1A.2)."""

    def test_all_fixtures_present(self):
        ids = [f["id"] for f in ae.acceptance_fixtures()]
        for required in ("F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08",
                         "F10", "F11A", "F11B", "F11C", "F12A", "F12B"):
            self.assertIn(required, ids)
        self.assertTrue(any(i.startswith("F09") for i in ids))

    def test_acceptance_rules(self):
        for fx in ae.acceptance_fixtures():
            with self.subTest(fixture=fx["id"]):
                if fx["accept"] == "error":
                    with self.assertRaises(ae.CertificationError):
                        metric(fx["rows"], fx["k_max"])
                elif fx["accept"] == "exact_positive_zero":
                    v = metric(fx["rows"], fx["k_max"])
                    # exact +0.0: hex 0x0000000000000000; nonzero or -0.0 fails
                    self.assertEqual(ae.bits_f64(v), ZERO_BITS)
                    self.assertEqual(v, 0.0)
                    self.assertEqual(math.copysign(1.0, v), 1.0)
                elif fx["accept"] == "reference":
                    v = metric(fx["rows"], fx["k_max"])
                    # inclusive absolute reference tolerance 1e-14 (section 1A.2)
                    self.assertLessEqual(abs(v - fx["expected"]), ae.REFERENCE_TOL)
                else:
                    self.fail(f"unknown accept kind {fx['accept']!r}")

    def test_reference_tol_is_frozen_1e_14(self):
        self.assertEqual(ae.REFERENCE_TOL, 1e-14)


class TestBinEdges(unittest.TestCase):
    def test_f04_edges_n5(self):
        self.assertEqual(ae.bin_edges(5),
                         [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2),
                          (2, 3), (3, 3), (3, 4), (4, 4), (4, 5)])

    def test_f05_edges_n23(self):
        self.assertEqual(ae.bin_edges(23),
                         [(0, 2), (2, 4), (4, 6), (6, 9), (9, 11),
                          (11, 13), (13, 16), (16, 18), (18, 20), (20, 23)])

    def test_edges_invalid_n(self):
        for bad in (0, -1, 2.5, True):
            with self.assertRaises(ae.CertificationError):
                ae.bin_edges(bad)


class TestF02StableOrderingCancellation(unittest.TestCase):
    def _rows(self):
        return [f for f in ae.acceptance_fixtures() if f["id"] == "F02"][0]["rows"]

    def test_exact_positive_zero_bits(self):
        v = metric(self._rows(), 2)
        self.assertEqual(ae.bits_f64(v), ZERO_BITS)

    def test_discriminates_against_target_grouped_ordering(self):
        # Deliberately wrong variant: within tied confidences, group by target
        # (sort key (c, q)) instead of preserving original order. Protocol F02
        # says this can incorrectly produce 0.3. Uses pinned sequential sums.
        rows = self._rows()
        confs, qs = [], []
        for (K, p, t) in rows:
            _a, c, q = ae.row_quantities(K, p, t, 2)
            confs.append(c)
            qs.append(q)
        order = sorted(range(len(rows)), key=lambda i: (confs[i], qs[i]))
        total = 0.0
        n = len(rows)
        for lo, hi in ae.bin_edges(n):
            if hi <= lo:
                continue
            nb = hi - lo
            sc = 0.0
            sq = 0.0
            for i in order[lo:hi]:
                sc = sc + confs[i]
                sq = sq + qs[i]
            total = total + (nb / n) * abs(sq / nb - sc / nb)
        self.assertLessEqual(abs(total - 0.3), ae.REFERENCE_TOL)
        self.assertNotEqual(ae.bits_f64(total), ZERO_BITS)


class TestF03FirstIndexArgmax(unittest.TestCase):
    def test_tie_index_selection(self):
        a, c, q = ae.row_quantities(3, [0.4, 0.4, 0.2], [0.2, 0.5, 0.3], 3)
        self.assertEqual((a, c, q), (0, 0.4, 0.2))  # first tied class, not the last
        a2, _, _ = ae.row_quantities(3, [0.2, 0.4, 0.4], [0.2, 0.5, 0.3], 3)
        self.assertEqual(a2, 1)
        a3, _, _ = ae.row_quantities(3, [0.4, 0.2, 0.4], [0.2, 0.5, 0.3], 3)
        self.assertEqual(a3, 0)


class TestF05Reference(unittest.TestCase):
    def test_reference_is_fl_of_5_8_over_23(self):
        fx = [f for f in ae.acceptance_fixtures() if f["id"] == "F05"][0]
        self.assertEqual(fx["expected"], 5.8 / 23)  # fl(fl(5.8)/fl(23))
        v = metric(fx["rows"], fx["k_max"])
        self.assertLessEqual(abs(v - fx["expected"]), ae.REFERENCE_TOL)
        self.assertLessEqual(abs(v - 0.2521739130434783), ae.REFERENCE_TOL)


class TestF09InvalidInputs(unittest.TestCase):
    def test_additional_structural_errors(self):
        cases = {
            "non-finite P (inf)": ([(2, [float("inf"), 0.5], [0.5, 0.5])], 2),
            "non-finite T": ([(2, [0.5, 0.5], [0.5, float("inf")])], 2),
            "negative T entry": ([(2, [0.5, 0.5], [-1e-12, 1.000000000001])], 2),
            "K=0": ([(0, [], [])], 2),
            "K>k_max": ([(3, [0.2, 0.5, 0.3], [0.2, 0.5, 0.3])], 2),
            "K>len(p)": ([(3, [0.5, 0.5], [0.5, 0.5])], 4),
            "width>k_max": ([(2, [0.5, 0.5, 0.0], [0.5, 0.5, 0.0])], 2),
            "non-numeric entry": ([(2, ["x", 0.5], [0.5, 0.5])], 2),
            "bool K": ([(True, [0.5, 0.5], [0.5, 0.5])], 2),
        }
        for name, (rows, k_max) in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ae.CertificationError):
                    metric(rows, k_max)


class TestF10NoNormalization(unittest.TestCase):
    def test_accepted_value_and_quantities(self):
        fx = [f for f in ae.acceptance_fixtures() if f["id"] == "F10"][0]
        v = metric(fx["rows"], fx["k_max"])
        self.assertLessEqual(abs(v - 0.2499995), ae.REFERENCE_TOL)
        a, c, q = ae.row_quantities(2, [0.5, 0.5000005], [0.25, 0.75], 2)
        self.assertEqual((a, c, q), (1, 0.5000005, 0.75))

    def test_no_normalization_changes_accepted_value(self):
        p = [0.5, 0.5000005]
        s = ae.sequential_sum(p)
        p_norm = [x / s for x in p]
        v_raw = metric([(2, p, [0.25, 0.75]) for _ in range(10)], 2)
        v_norm = metric([(2, p_norm, [0.25, 0.75]) for _ in range(10)], 2)
        self.assertLessEqual(abs(v_raw - 0.2499995), ae.REFERENCE_TOL)
        self.assertGreater(abs(v_raw - v_norm), 1e-9)  # normalization would change it

    def test_inclusive_tolerance_boundary(self):
        ok = [(2, [0.5, 0.500001], [0.5, 0.5])]
        s = ae.sequential_sum([0.5, 0.500001])
        if abs(s - 1.0) <= ae.SUM_TOL:
            metric(ok, 2)  # inclusive boundary: must not raise
        else:
            with self.assertRaises(ae.CertificationError):
                metric(ok, 2)
        bad = [(2, [0.5, 0.5000011], [0.5, 0.5])]
        self.assertGreater(abs(ae.sequential_sum([0.5, 0.5000011]) - 1.0), ae.SUM_TOL)
        with self.assertRaises(ae.CertificationError):
            metric(bad, 2)


class TestExactTargetSumRequirement(unittest.TestCase):
    def test_metric_only_tolerance_vs_certificate_exact(self):
        row_bad_t = (2, [0.5, 0.5], [0.25, 0.7500005])  # sum(t) within 1e-6, not exact
        metric([row_bad_t], 2)  # metric-only tolerance: OK
        with self.assertRaises(ae.CertificationError):
            metric([row_bad_t], 2, exact_target_sum=True)

    def test_c01_rows_satisfy_exact_sum_sequential(self):
        fix = ae.build_c01_fixture()
        for (K, pr, pa, t) in fix["rows"]:
            self.assertEqual(ae.sequential_sum(t[:K]), 1.0)  # pinned association, exact
        metric([(K, pr, t) for (K, pr, pa, t) in fix["rows"]], fix["k_max"],
               exact_target_sum=True)

    def test_f11_fixtures_not_certificate_eligible(self):
        # F11A/F11B target sums are not exactly 1.0 -> not eligible for
        # repeated-outcome certificates (protocol 2A), though metric-only OK.
        for fid in ("F11A", "F11B"):
            fx = [f for f in ae.acceptance_fixtures() if f["id"] == fid][0]
            metric(fx["rows"], fx["k_max"])  # metric-only: accepted, exact +0.0
            with self.assertRaises(ae.CertificationError):
                metric(fx["rows"], fx["k_max"], exact_target_sum=True)


class TestFloat32WideningAndStressFixtures(unittest.TestCase):
    """Protocol section 1B/2A: exact float32->binary64 widening, K=8/K=16
    sum-stress fixtures, and loader-independence (F12A/F12B)."""

    def _fx(self, fid):
        return [f for f in ae.acceptance_fixtures() if f["id"] == fid][0]

    def test_f32_store_exactness_and_widening_identity(self):
        self.assertEqual(ae.f32_store(1.0 / 8.0), 1.0 / 8.0)          # exactly representable
        self.assertEqual(ae.f32_store(1.0 / 8.0 + 2.0 ** -21), 1.0 / 8.0 + 2.0 ** -21)
        self.assertEqual(ae.f32_store(1.0 / 16.0 + 2.0 ** -20), 1.0 / 16.0 + 2.0 ** -20)
        self.assertEqual(ae.f32_store(1.0 / 16.0 + 2.0 ** -19), 1.0 / 16.0 + 2.0 ** -19)
        for x in (0.1, 0.5005, -0.0000005, 1.0000005, 1.0 / 3.0):
            stored = ae.f32_store(x)
            self.assertEqual(ae.widen_f32([stored]), [stored])  # widening is exact identity
            self.assertEqual(ae.f32_store(stored), stored)       # idempotent storage

    def test_f11a_k8_sum_stress(self):
        fx = self._fx("F11A")
        p = fx["rows"][0][1]
        self.assertEqual(len(p), 8)
        s = ae.sequential_sum(p)
        self.assertEqual(s, fx["expected_sequential_sum"])       # exactly 1 + 2^-21
        self.assertEqual(s, 1.000000476837158203125)
        self.assertLessEqual(abs(s - 1.0), ae.SUM_TOL)           # inside 1e-6
        v = metric(fx["rows"], fx["k_max"])
        self.assertEqual(ae.bits_f64(v), ZERO_BITS)              # exact +0.0 oracle

    def test_f11b_k16_sum_stress(self):
        fx = self._fx("F11B")
        p = fx["rows"][0][1]
        self.assertEqual(len(p), 16)
        s = ae.sequential_sum(p)
        self.assertEqual(s, fx["expected_sequential_sum"])       # exactly 1 + 2^-20
        self.assertEqual(s, 1.00000095367431640625)
        self.assertLessEqual(abs(s - 1.0), ae.SUM_TOL)           # 2^-20 <= 1e-6 inclusive
        v = metric(fx["rows"], fx["k_max"])
        self.assertEqual(ae.bits_f64(v), ZERO_BITS)

    def test_f11c_k16_outside_tolerance_errors(self):
        fx = self._fx("F11C")
        p = fx["rows"][0][1]
        s = ae.sequential_sum(p)
        self.assertEqual(s, fx["expected_sequential_sum"])       # exactly 1 + 2^-19
        self.assertEqual(s, 1.0000019073486328125)
        self.assertGreater(abs(s - 1.0), ae.SUM_TOL)             # fail-closed
        with self.assertRaises(ae.CertificationError):
            metric(fx["rows"], fx["k_max"])

    def test_f12a_loader_looser_sum_rejected_by_metric(self):
        fx = self._fx("F12A")
        K, p, t = fx["rows"][0]
        s_t = ae.sequential_sum(t[:K])
        self.assertLessEqual(abs(s_t - fx["expected_sum_approx"]), 1e-15)
        self.assertLessEqual(abs(s_t - 1.0), 1e-3)   # inside the loader's looser tolerance
        self.assertGreater(abs(s_t - 1.0), ae.SUM_TOL)  # outside the metric's 1e-6 rule
        with self.assertRaises(ae.CertificationError):
            metric(fx["rows"], fx["k_max"])  # metric-internal validation, loader-independent

    def test_f12b_loader_looser_negative_rejected_by_metric(self):
        fx = self._fx("F12B")
        K, p, t = fx["rows"][0]
        neg = t[0]
        self.assertLess(neg, 0.0)
        self.assertLessEqual(abs(neg - fx["expected_negative_approx"]), 1e-21)
        s_t = ae.sequential_sum(t[:K])
        self.assertLessEqual(abs(s_t - fx["expected_sum_approx"]), 1e-15)
        self.assertLessEqual(abs(s_t - 1.0), ae.SUM_TOL)  # sum rule alone would pass...
        with self.assertRaises(ae.CertificationError):
            metric(fx["rows"], fx["k_max"])  # ...but the strict nonnegative rule fails


class TestPaddingIgnored(unittest.TestCase):
    def test_padding_beyond_K_not_validated(self):
        row = (2, [0.5, 0.5, float("nan"), -5.0], [0.5, 0.5, float("inf"), 99.0])
        v = metric([row] * 10, 4)
        self.assertEqual(ae.bits_f64(v), ZERO_BITS)  # P==T on used entries -> oracle zero

    def test_used_entries_still_validated(self):
        row = (2, [0.5, float("nan"), 0.0, 0.0], [0.5, 0.5, 0.0, 0.0])
        with self.assertRaises(ae.CertificationError):
            metric([row], 4)


class TestDrawMechanics(unittest.TestCase):
    def test_strict_cumulative_boundaries(self):
        self.assertEqual(ae.draw_outcome_index([0.5, 0.5], 0.5), 1)
        self.assertEqual(ae.draw_outcome_index([0.5, 0.5], 0.49999999999999994), 0)
        self.assertEqual(ae.draw_outcome_index([0.2, 0.8], 0.2), 1)
        self.assertEqual(ae.draw_outcome_index([0.2, 0.8], 0.19999999999999998), 0)
        self.assertEqual(ae.draw_outcome_index([0.5, 0.5], 0.0), 0)

    def test_zero_probability_class_never_drawn(self):
        for u in (0.0, 0.25, 0.5, 0.75, 0.9999999999999999):
            self.assertEqual(ae.draw_outcome_index([0.0, 1.0], u), 1)
            self.assertEqual(ae.draw_outcome_index([1.0, 0.0], u), 0)
            self.assertNotEqual(ae.draw_outcome_index([0.5, 0.0, 0.5], u), 1)

    def test_fallback_last_positive_class_on_exhaustion(self):
        self.assertEqual(ae.draw_outcome_index([0.5, 0.4], 0.95), 1)
        self.assertEqual(ae.draw_outcome_index([0.5, 0.0, 0.4], 0.95), 2)
        self.assertEqual(ae.draw_outcome_index([0.0, 0.5, 0.4], 0.95), 2)

    def test_all_zero_target_cannot_draw(self):
        with self.assertRaises(ae.CertificationError):
            ae.draw_outcome_index([0.0, 0.0], 0.5)


class TestC01FixtureAnalyticValues(unittest.TestCase):
    def test_frozen_analytic_values_rev3_tolerance(self):
        fix = ae.build_c01_fixture()
        self.assertEqual(fix["N"], 2000)
        self.assertEqual(fix["q_b"], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ref_rows = [(K, pr, t) for (K, pr, pa, t) in fix["rows"]]
        arm_rows = [(K, pa, t) for (K, pr, pa, t) in fix["rows"]]
        m_ref = metric(ref_rows, fix["k_max"], exact_target_sum=True)
        m_arm = metric(arm_rows, fix["k_max"], exact_target_sum=True)
        delta = m_arm - m_ref  # one binary64 subtraction of fully rounded totals
        self.assertLessEqual(abs(m_ref - 0.25), ae.REFERENCE_TOL)   # fl(0.25)
        self.assertLessEqual(abs(m_arm - 0.45), ae.REFERENCE_TOL)   # fl(0.45)
        self.assertLessEqual(abs(delta - 0.20), ae.REFERENCE_TOL)   # fl(0.20)

    def test_frozen_row_quantities(self):
        fix = ae.build_c01_fixture()
        for b in range(10):
            K, pr, pa, t = fix["rows"][b * 200]
            a_r, c_r, q_r = ae.row_quantities(K, pr, t, fix["k_max"], exact_target_sum=True)
            a_a, c_a, q_a = ae.row_quantities(K, pa, t, fix["k_max"], exact_target_sum=True)
            q = fix["q_b"][b]
            self.assertEqual((a_r, c_r, q_r), (0, 0.5, q))          # 0-based a^R=0 (1-based 1)
            self.assertEqual((a_a, c_a, q_a), (1, 0.9, 1.0 - q))    # 0-based a^A=1 (1-based 2)


class TestStreamRunnerMechanics(unittest.TestCase):
    """Draw order, sharing, determinism, and complementarity on a small scale.

    Uses cert.run_stream with a scripted RNG and small B; the frozen C01
    certificate itself is produced by certify_analytic_ece.py with B=10000.
    """

    def _small_fixture(self):
        fix = ae.build_c01_fixture()
        fix = dict(fix)
        fix["rows"] = fix["rows"][:400]  # first two blocks; block structure preserved
        fix["N"] = 400
        return fix

    def test_one_shared_uniform_per_row_replicate_outermost(self):
        fix = self._small_fixture()

        class ScriptedRng:
            def __init__(self):
                self.calls = 0

            def random(self):
                self.calls += 1
                return 0.25

        rng = ScriptedRng()
        B = 3
        out = cert.run_stream(fix, B, seed=999, rng=rng)
        self.assertEqual(rng.calls, B * fix["N"])  # exactly one uniform per row per replicate
        self.assertEqual(out["replicates"], B)

    def test_determinism_same_seed(self):
        fix = self._small_fixture()
        out1 = cert.run_stream(fix, 5, seed=20261221)
        out2 = cert.run_stream(fix, 5, seed=20261221)
        self.assertEqual(out1["H_ref"], out2["H_ref"])
        self.assertEqual(out1["H_arm"], out2["H_arm"])
        self.assertEqual(out1["P"], out2["P"])
        out3 = cert.run_stream(fix, 5, seed=20261222)
        self.assertNotEqual(out1["H_ref"], out3["H_ref"])

    def test_complementarity_every_draw(self):
        fix = self._small_fixture()
        out = cert.run_stream(fix, 50, seed=20261221)
        self.assertEqual(out["complementarity_violations"], 0)
        denom = fix["block_size"] * 50
        for b in range(10):
            self.assertLessEqual(abs(out["P"][b] / denom), 1.0)

    def test_real_rng_matches_cpython_sequence(self):
        fix = self._small_fixture()
        expected = random.Random(20261221)
        first = [expected.random() for _ in range(5)]
        seen = []

        class TapRng:
            def __init__(self):
                self._r = random.Random(20261221)

            def random(self):
                v = self._r.random()
                seen.append(v)
                return v

        cert.run_stream(fix, 1, seed=20261221, rng=TapRng())
        self.assertEqual(seen[:5], first)


class TestCertificateMarksRealDataPending(unittest.TestCase):
    """The independent blinded real-model validation certificate is PENDING;
    synthetic success does not authorize adoption or model-arm evaluation."""

    def test_certify_module_marks_pending(self):
        self.assertEqual(cert.REAL_DATA_VALIDATION_STATUS, "PENDING")


if __name__ == "__main__":
    unittest.main(verbosity=2)
