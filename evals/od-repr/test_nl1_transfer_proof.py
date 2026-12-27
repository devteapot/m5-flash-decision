#!/usr/bin/env python3
"""test_nl1_transfer_proof.py — unittest wrapper for the NL1 rawLM→decision
transfer interface proof (Stage-0 package D, seat pod-nl-native).

Runs evals/od-repr/nl1_transfer_proof.py end-to-end in a temp dir (both arms,
plain + ASan/UBSan harness builds) and asserts every check passes, plus
targeted unit tests for the manifest-layer step pin (N4) and the Python
layout replica (P2 cross-check anchor).

Synthetic fixtures only; no old checkpoint or vocab is read; no OD rows.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "od-adapter"))

import nl1_transfer_proof as proof  # noqa: E402


class TestLayoutReplica(unittest.TestCase):
    """The independent Python replica must match production compute_layout
    (anchored by the harness cross-check inside the full proof)."""

    def test_replica_matches_known_probe_shape(self):
        # d=128/L=4/ff=512/k_max=8 probe shape used by arm1 prior art:
        # num_params = 920704 + 128*V (evals/od-repr/arm1_build.py:71-72)
        for v in (162, 354, 16384):
            rep = proof.replicate_layout(v, 128, 512, 4, 8)
            self.assertEqual(rep["num_params"], 920704 + 128 * v)

    def test_replica_plan_shape(self):
        rep = proof.replicate_layout(354, 256, 1024, 4, 8)
        self.assertEqual(rep["off_tok_emb"], 0)
        self.assertEqual(rep["num_params"], 3734272)  # harness-observed value


class TestTransferManifest(unittest.TestCase):
    """N4: manifest-layer step pin fails closed (native format binds no
    step field — proven gap recorded in the proof record)."""

    def _manifest(self) -> dict:
        return proof.build_transfer_manifest(
            "nl1-mock", "stage1-rawlm", "a" * 64, "b" * 64, "c" * 64,
            "d" * 64, 1000, proof.STAGE1_STEPS_PIN)

    def test_matching_pin_passes(self):
        m = self._manifest()
        proof.verify_transfer_manifest(
            m, expected_arm="nl1-mock", expected_stage="stage1-rawlm",
            expected_step=proof.STAGE1_STEPS_PIN,
            expected_ckpt_sha256="a" * 64, expected_identity="b" * 64)

    def test_step_mismatch_fails_closed(self):
        m = self._manifest()
        with self.assertRaises(ValueError) as ctx:
            proof.verify_transfer_manifest(
                m, expected_arm="nl1-mock", expected_stage="stage1-rawlm",
                expected_step=proof.STAGE1_STEPS_PIN + 1,
                expected_ckpt_sha256="a" * 64, expected_identity="b" * 64)
        self.assertIn("STEP MISMATCH", str(ctx.exception))

    def test_identity_mismatch_fails_closed(self):
        m = self._manifest()
        with self.assertRaises(ValueError):
            proof.verify_transfer_manifest(
                m, expected_arm="nl1-mock", expected_stage="stage1-rawlm",
                expected_step=proof.STAGE1_STEPS_PIN,
                expected_ckpt_sha256="a" * 64, expected_identity="e" * 64)

    def test_optimizer_state_must_be_fresh(self):
        m = self._manifest()
        m["optimizer_state"] = "carried"
        with self.assertRaises(ValueError):
            proof.verify_transfer_manifest(
                m, expected_arm="nl1-mock", expected_stage="stage1-rawlm",
                expected_step=proof.STAGE1_STEPS_PIN,
                expected_ckpt_sha256="a" * 64, expected_identity="b" * 64)

    def test_arm_mismatch_fails_closed(self):
        m = self._manifest()
        with self.assertRaises(ValueError):
            proof.verify_transfer_manifest(
                m, expected_arm="incumbent-control", expected_stage="stage1-rawlm",
                expected_step=proof.STAGE1_STEPS_PIN,
                expected_ckpt_sha256="a" * 64, expected_identity="b" * 64)


class TestFullProof(unittest.TestCase):
    """End-to-end proof: both arms x {plain, ASan/UBSan} builds."""

    def test_full_proof_passes(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "work"
            out = Path(d) / "record.json"
            record = proof.run_proof(work, out)
            self.assertTrue(out.exists())
            on_disk = json.loads(out.read_text())
            self.assertEqual(on_disk["verdict"], "PASS")
            self.assertEqual(record["verdict"], "PASS",
                             f"failed checks: "
                             f"{[k for a in record['arms'].values() for k, v in a['checks'].items() if not v['pass']]}")
            self.assertEqual(record["failed_checks"], 0)
            self.assertGreater(record["total_checks"], 100)
            # both build tags present, sanitized build actually sanitized
            self.assertIn("plain", record["builds"])
            self.assertIn("asan_ubsan", record["builds"])
            self.assertTrue(record["builds"]["asan_ubsan"]["sanitize"])
            self.assertIn("-fsanitize=address,undefined",
                          record["builds"]["asan_ubsan"]["flags"])
            # both arms proven with identical Stage-1/Stage-2 vocab
            for arm_name in ("incumbent-control", "nl1-mock"):
                arm = record["arms"][arm_name]
                self.assertTrue(arm["stage1_stage2_vocab_identical"])
                self.assertEqual(arm["stage1_vocab_sha256"],
                                 arm["stage2_vocab_sha256"])
                # double-build byte identity proven under both build tags
                for tag in ("plain", "asan_ubsan"):
                    self.assertTrue(
                        arm["checks"][f"{tag}.P3_double_build_byte_identity"]["pass"])
                    self.assertTrue(
                        arm["checks"][f"{tag}.P4_roundtrip_byte_identical"]["pass"])
                    self.assertTrue(
                        arm["checks"][f"{tag}.N4_step_mismatch_fail_closed"]["pass"])
                    self.assertTrue(
                        arm["checks"][f"{tag}.O1_optimizer_state_reset_format"]["pass"])
                    self.assertTrue(
                        arm["checks"][f"{tag}.P5_span_guard_accepts_all_rows"]["pass"])
            # cross-arm negatives fail closed under both build tags
            for key, val in record["cross_arm"].items():
                self.assertTrue(val["pass"], key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
