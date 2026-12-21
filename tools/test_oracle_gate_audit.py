#!/usr/bin/env python3
"""Unit and real-data regression tests for oracle_gate_audit.py."""
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle_gate_audit as audit

class OracleGateAuditTest(unittest.TestCase):
    def test_df2_closed_form_matches_registered_critical_value(self):
        self.assertAlmostEqual(audit.df2_quantile(0.9875), audit.DF2_T_09875, places=13)
        # Independent 60-digit Decimal evaluation of the same closed form.
        self.assertAlmostEqual(audit.df2_quantile(0.975), 4.302652729749464, places=12)

    def test_toy_oracle_metrics_and_stable_ece(self):
        targets = np.full((10, 2), 0.5, dtype=np.float32)
        outcomes = np.array([0, 1] * 5, dtype=np.uint8)
        metrics = audit.oracle_metrics(targets, outcomes)
        self.assertAlmostEqual(metrics["val_nll"], math.log(2.0), places=15)
        self.assertEqual(metrics["val_brier"], 0.0)
        self.assertEqual(metrics["val_kl"], 0.0)
        self.assertEqual(metrics["val_acc"], 1.0)
        self.assertEqual(metrics["val_acc_sampled"], 0.5)
        # Every confidence is tied at 0.5. Stable order puts alternating hits
        # in every one-row bin, so each bin contributes 0.1 * 0.5.
        self.assertAlmostEqual(metrics["val_ece"], 0.5, places=15)

    def test_first_index_argmax_breaks_ties(self):
        targets = np.array([[0.5, 0.5], [0.2, 0.8]], dtype=np.float32)
        outcomes = np.array([1, 1], dtype=np.uint8)
        metrics = audit.oracle_metrics(targets, outcomes)
        self.assertEqual(metrics["val_acc"], 1.0)
        self.assertEqual(metrics["val_acc_sampled"], 0.5)

    def test_gate_requires_every_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            done_dir = Path(tmp)
            baseline = {
                "val_nll": 0.8,
                "val_brier": 0.2,
                "val_ece": 0.01,
                "val_acc": 0.5,
            }
            for index in range(3):
                # Positive ECE delta with a non-zero interval crosses zero;
                # the other three deltas are constant and pass their directions.
                metrics = dict(baseline)
                metrics["val_ece"] += [0.001, 0.003, 0.005][index]
                (done_dir / f"job{index}.json").write_text(json.dumps({"metrics": metrics}))
            oracle = {
                "val_nll": 0.7,
                "val_brier": 0.1,
                "val_ece": 0.013,
                "val_acc": 0.6,
            }
            report = audit.audit_group("synthetic", ["job0", "job1", "job2"], oracle, done_dir)
            self.assertTrue(report["comparisons"]["val_nll"]["keep_direction_passes"])
            self.assertTrue(report["comparisons"]["val_brier"]["keep_direction_passes"])
            self.assertTrue(report["comparisons"]["val_acc"]["keep_direction_passes"])
            self.assertFalse(report["comparisons"]["val_ece"]["keep_direction_passes"])
            self.assertFalse(report["all_current_keep_gates_pass"])

    def test_zero_width_bounds_use_registered_inclusivity(self):
        with tempfile.TemporaryDirectory() as tmp:
            done_dir = Path(tmp)
            oracle = {
                "val_nll": 0.7,
                "val_brier": 0.1,
                "val_ece": 0.02,
                "val_acc": 0.6,
            }
            baseline = dict(oracle)
            baseline["val_nll"] = 0.8
            for index in range(3):
                (done_dir / f"job{index}.json").write_text(json.dumps({"metrics": baseline}))
            report = audit.audit_group("boundaries", ["job0", "job1", "job2"], oracle, done_dir)
            # NLL is strictly below zero. The other three deltas are exactly
            # zero and pass because their registered bounds are inclusive.
            self.assertTrue(report["all_current_keep_gates_pass"])

    def test_zero_width_nll_equality_fails_strict_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            done_dir = Path(tmp)
            oracle = {"val_nll": 0.7, "val_brier": 0.1, "val_ece": 0.02, "val_acc": 0.6}
            for index in range(3):
                (done_dir / f"job{index}.json").write_text(json.dumps({"metrics": oracle}))
            report = audit.audit_group("nll-boundary", ["job0", "job1", "job2"], oracle, done_dir)
            self.assertFalse(report["comparisons"]["val_nll"]["keep_direction_passes"])
            self.assertTrue(report["comparisons"]["val_brier"]["keep_direction_passes"])
            self.assertTrue(report["comparisons"]["val_ece"]["keep_direction_passes"])
            self.assertTrue(report["comparisons"]["val_acc"]["keep_direction_passes"])
            self.assertFalse(report["all_current_keep_gates_pass"])

    def test_real_validation_oracle_regression(self):
        targets, outcomes, ks = audit.load_validation(audit.DEFAULT_DATA_DIR)
        metrics = audit.oracle_metrics(targets, outcomes, ks)
        self.assertEqual(targets.shape[0], 5000)
        self.assertAlmostEqual(metrics["val_nll"], 0.6940483176722725, places=13)
        self.assertEqual(metrics["val_brier"], 0.0)
        self.assertAlmostEqual(metrics["val_kl"], -1.2658e-14, places=17)
        self.assertEqual(metrics["val_acc"], 1.0)
        self.assertEqual(metrics["val_acc_sampled"], 0.7038)
        self.assertAlmostEqual(metrics["val_ece"], 0.020238049995899215, places=15)

    def test_fixture_hash_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "fixture"
            shutil.copytree(audit.DEFAULT_DATA_DIR, fixture)
            target = fixture / "val_k.bin"
            payload = bytearray(target.read_bytes())
            payload[0] ^= 1
            target.write_bytes(payload)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                audit.load_validation(fixture)

    def test_public_inputs_reproduce_complete_report(self):
        groups = [
            ("canonical", ["40c98e52", "5e67c6fa", "7c8481ae"]),
            ("loop13A", ["8add7baa", "9d2ec9e8", "12153bc9"]),
        ]
        report = audit.build_report(
            audit.DEFAULT_DATA_DIR,
            None,
            groups,
            baselines_file=audit.DEFAULT_BASELINES_FILE,
            ledger_path=audit.DEFAULT_LEDGER,
        )
        self.assertFalse(report["groups"]["canonical"]["all_current_keep_gates_pass"])
        loop = report["groups"]["loop13A"]
        self.assertFalse(loop["all_current_keep_gates_pass"])
        self.assertFalse(loop["comparisons"]["val_ece"]["keep_direction_passes"])
        for metric in ("val_nll", "val_brier", "val_acc"):
            self.assertTrue(loop["comparisons"][metric]["keep_direction_passes"])
        self.assertAlmostEqual(
            report["descriptive_gap_closure_first_to_second"]["fraction"],
            0.9091239458672064,
            places=15,
        )
        provenance = report["input_provenance"]
        self.assertEqual(
            provenance["baseline_extract_sha256"],
            audit.sha256(audit.DEFAULT_BASELINES_FILE),
        )
        self.assertIsNotNone(provenance["validation_manifest_sha256"])


if __name__ == "__main__":
    unittest.main()
