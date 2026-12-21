#!/usr/bin/env python3
"""Clean-checkout tests for the tracked operating-audit evidence."""
import hashlib
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "docs" / "research"
SUMMARY_PATH = RESEARCH / "operating-audit-20261221.json"
GPU_PATH = RESEARCH / "operating-audit-20261221-gpu-records.json"
EFFORT_PATH = RESEARCH / "operating-audit-20261221-effort-raw.json"
SOURCES_PATH = RESEARCH / "operating-audit-20261221-sources.json"


def load(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OperatingAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = load(SUMMARY_PATH)
        cls.gpu = load(GPU_PATH)
        cls.effort = load(EFFORT_PATH)
        cls.sources = load(SOURCES_PATH)

    def test_source_manifest_hashes_and_sizes(self):
        for name, expected in self.sources["files"].items():
            path = RESEARCH / name
            self.assertEqual(path.stat().st_size, expected["bytes"], name)
            self.assertEqual(sha256(path), expected["sha256"], name)
        self.assertFalse(self.sources["local_only_original_provenance"]["required_for_clean_checkout"])

    def test_gpu_aggregates_recompute_from_records(self):
        records = self.gpu["records"]
        raw = self.gpu["summary"]
        published = self.summary["gpu"]
        self.assertEqual(len(records), 24)
        self.assertEqual(len(records), raw["jobs"])
        self.assertEqual(len(records), published["completed_jobs"])
        self.assertTrue(math.isclose(sum(r["hours"] for r in records), raw["hours_total"], abs_tol=1e-12))
        self.assertTrue(math.isclose(sum(r["hours"] for r in records), published["runner_wall_hours"], abs_tol=1e-12))
        valid = [r for r in records if r["valid_full"]]
        self.assertEqual(len(valid), 15)
        self.assertTrue(math.isclose(sum(r["hours"] for r in valid), raw["valid_full_hours"], abs_tol=1e-12))
        for category in {r["category"] for r in records}:
            subset = [r for r in records if r["category"] == category]
            expected = raw["by_category"][category]
            self.assertEqual(len(subset), expected["jobs"])
            self.assertTrue(math.isclose(sum(r["hours"] for r in subset), expected["hours"], abs_tol=1e-12))
        self.assertEqual({r["provider"] for r in records}, {"modal"})
        self.assertEqual(published["qualified_merges"], 0)
        self.assertEqual(published["verified_merged_gain_per_runner_wall_hour"], 0)

    def test_gpu_record_provenance_and_c10_exclusion(self):
        excluded = set(self.gpu["provenance"]["c10_ids_excluded"])
        self.assertEqual(len(excluded), 20)
        for record in self.gpu["records"]:
            job_id = record["id"]
            self.assertNotIn(job_id, excluded)
            self.assertNotIn(job_id, set(self.summary["inspection_incident"]["job_ids"]))
            self.assertEqual(len(record["commit_full"]), 40)
            self.assertEqual(len(record["done_sha256"]), 64)
            self.assertEqual(len(record["log_sha256"]), 64)
            self.assertEqual(record["local_exit"], 0)
            self.assertEqual(record["exit_code"], 0)
            self.assertEqual(record["provider"], "modal")
            self.assertIn("Modal", record["provider_evidence"])
            self.assertIn("seed", record)
            self.assertTrue(record["finished_utc"].endswith("Z"))

    def test_effort_ratios_recompute(self):
        mapping = {
            ("strict", "all_refs"): "strict_all_refs",
            ("strict", "head"): "strict_head",
            ("boundary_sensitive_from_12_00", "all_refs"): "from_12_00_all_refs",
            ("boundary_sensitive_from_12_00", "head"): "from_12_00_head",
        }
        for (window, ref), published_key in mapping.items():
            raw = self.effort["windows"][window][ref]
            published = self.summary["effort"][published_key]
            categories = raw["categories"]
            non_model = sum(v["added"] for k, v in categories.items() if k != "model_code")
            model = categories["model_code"]["added"]
            self.assertEqual(raw["commit_count"], len(raw["commits"]))
            self.assertEqual(raw["commit_count"], published["commits"])
            self.assertEqual(non_model, published["non_model_added_lines"])
            self.assertEqual(model, published["model_code_added_lines"])
            self.assertTrue(math.isclose(non_model / model, published["ratio"], abs_tol=1e-12))

    def test_uncommitted_total_includes_tracked_and_untracked(self):
        local = self.effort["local_at_pause"]
        untracked = local["untracked_modified_in_window"]
        untracked_total = sum(v["added"] for v in untracked.values())
        tracked_total = sum(v["added"] for v in local["tracked_diff"].values())
        self.assertEqual(untracked_total, 21524)
        self.assertEqual(tracked_total, 42)
        self.assertEqual(untracked_total + tracked_total, 21566)
        published = self.summary["effort"]["uncommitted_at_pause"]
        self.assertEqual(published["total_non_model_added_lines"], 21566)

    def test_summary_oracle_provenance_matches_public_inputs(self):
        provenance = self.summary["oracle"]["input_provenance"]
        self.assertEqual(
            provenance["baseline_extract_sha256"],
            sha256(RESEARCH / "oracle-baselines.json"),
        )
        self.assertEqual(
            provenance["validation_manifest_sha256"],
            sha256(RESEARCH / "oracle-validation" / "manifest.json"),
        )
        self.assertEqual(self.summary["oracle"]["oracle"]["val_nll"], 0.6940483176722725)
        self.assertEqual(self.summary["public_reproduction"]["local_test_result"], "9/9 tests passed")
        clean = self.summary["public_reproduction"]["clean_checkout_test"]
        self.assertEqual(clean["result"], "9/9 tests passed")
        self.assertTrue(clean["report_byte_identical_to_working_tree"])


if __name__ == "__main__":
    unittest.main()
