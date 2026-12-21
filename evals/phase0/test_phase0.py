#!/usr/bin/env python3
"""Offline fixture tests for the manager-authorized Phase 0 tooling.

Run the pinned fetch once before this suite so the official-scorer integration
test can use the cached, hash-verified score.py; the tests themselves use no
network and never read the real dataset rows.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PHASE_DIR = Path(__file__).resolve().parent
if str(PHASE_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE_DIR))

import phase0  # noqa: E402

FIXTURES = PHASE_DIR / "fixtures"


class FixtureScorer:
    """Small test double for the scorer normalized() interface.

    The real pinned scorer is exercised by the integration test and by the
    Phase 0 predict/score commands.  This double isolates validation wiring
    and verifies that it calls the supplied scorer for every row.
    """

    def __init__(self) -> None:
        self.calls = 0

    def normalized(self, task, probs):
        self.calls += 1
        values = {label: float(probs.get(label, 0.0)) for label in task["labels"]}
        if any(not math.isfinite(value) or value < 0 for value in values.values()):
            raise ValueError("invalid fixture probability")
        if abs(sum(values.values()) - 1.0) > 0.01:
            raise ValueError("invalid fixture probability sum")
        return values


class Phase0FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = phase0.read_jsonl(FIXTURES / "tiny.jsonl")
        cls.vocab = json.loads((FIXTURES / "vocab.json").read_text(encoding="utf-8"))

    def test_fixture_schema_and_unique_ids(self) -> None:
        self.assertEqual(len(self.tasks), 3)
        self.assertEqual(len({task["id"] for task in self.tasks}), 3)
        self.assertEqual(
            [task["question"]["type"] for task in self.tasks], ["choice", "noul", "score"]
        )
        self.assertIsInstance(self.tasks[1]["state"], dict)
        self.assertIsInstance(self.tasks[2]["expected"], int)

    def test_unicode_line_separator_is_not_a_jsonl_delimiter(self) -> None:
        row = copy.deepcopy(self.tasks[0])
        row["state"] = "left\u2028right"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unicode.jsonl"
            path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            loaded = phase0.read_jsonl(path)
        self.assertEqual(len(loaded), 1)
        self.assertIn("\u2028", loaded[0]["state"])

    def test_uniform_predictions_cover_every_item_and_use_scorer(self) -> None:
        predictions = phase0.generate_uniform_predictions(self.tasks)
        scorer = FixtureScorer()
        result = phase0.validate_predictions_with_scorer(self.tasks, predictions, scorer)
        self.assertEqual(scorer.calls, len(self.tasks))
        self.assertEqual(result["prediction_rows"], 3)
        self.assertEqual(result["unique_prediction_ids"], 3)
        self.assertEqual(result["missing_prediction_rows"], 0)
        self.assertTrue(result["all_probability_sums_within_scorer_tolerance"])
        self.assertTrue(result["all_rows_cover_item_labels"])
        for task, prediction in zip(self.tasks, predictions):
            self.assertEqual(prediction["id"], task["id"])
            self.assertEqual(set(prediction["probs"]), set(task["labels"]))
            for probability in prediction["probs"].values():
                self.assertEqual(probability, 1.0 / len(task["labels"]))

    def test_validation_rejects_duplicate_ids(self) -> None:
        predictions = phase0.generate_uniform_predictions(self.tasks)
        predictions[1]["id"] = predictions[0]["id"]
        with self.assertRaises(ValueError):
            phase0.validate_predictions_with_scorer(self.tasks, predictions, FixtureScorer())

    def test_validation_rejects_unknown_ids(self) -> None:
        predictions = phase0.generate_uniform_predictions(self.tasks)
        predictions[0]["id"] = "not-a-fixture-id"
        with self.assertRaises(ValueError):
            phase0.validate_predictions_with_scorer(self.tasks, predictions, FixtureScorer())

    def test_validation_rejects_invalid_probability_sum(self) -> None:
        predictions = phase0.generate_uniform_predictions(self.tasks)
        predictions[0]["probs"] = {"a": 0.9, "b": 0.9}
        with self.assertRaises(ValueError):
            phase0.validate_predictions_with_scorer(self.tasks, predictions, FixtureScorer())

    def test_tokenization_and_percentile_conventions(self) -> None:
        text = "Alpha, BETA! 12"
        self.assertEqual(phase0.regex_tokens(text), ["alpha", ",", "beta", "!", "12"])
        self.assertEqual(phase0.whitespace_tokens(text), ["Alpha,", "BETA!", "12"])
        stats = phase0.length_stats([1, 2, 3, 4])
        self.assertEqual(stats["min"], 1)
        self.assertEqual(stats["p50"], 2.5)
        self.assertAlmostEqual(stats["p95"], 3.85)
        self.assertEqual(stats["max"], 4)

    def test_aggregate_only_output_has_no_raw_rows(self) -> None:
        measured = phase0.measure_tasks(self.tasks, self.vocab, current_max_seq_len=10, current_k_max=2, sample_size=2)
        self.assertEqual(measured["row_count"], 3)
        self.assertIn("state", measured["top_level_field_names"])
        self.assertIn("target_probs", measured["top_level_field_names"])
        self.assertEqual(measured["question_field_names"], ["criteria", "instructions", "type"])
        self.assertEqual(measured["question_type_counts"], {"choice": 1, "noul": 1, "score": 1})
        self.assertEqual(measured["k_distribution"], {"2": 2, "3": 1})
        self.assertEqual((measured["k_min"], measured["k_max"]), (2, 3))
        self.assertEqual(measured["k_rows_exceeding_current_k_max"], 1)
        self.assertEqual(measured["target_probs"]["non_null_rows"], 2)
        self.assertEqual(measured["target_probs"]["exact_target_probs_rows"], 2)
        self.assertEqual(measured["target_probs"]["exact_label_key_set_rows"], 1)
        self.assertEqual(measured["target_probs"]["rows_with_omitted_label_keys"], 1)
        self.assertEqual(measured["target_probs"]["expected_argmax_match_rows"], 2)
        self.assertEqual(measured["groups"]["non_null_rows"], 2)
        self.assertEqual(measured["groups"]["distinct_non_null_groups"], 1)
        self.assertEqual(measured["groups"]["group_size_distribution"], {"2": 1})
        self.assertEqual(measured["groups"]["by_family"]["pair_family"]["groups"], 1)
        self.assertFalse(measured["groups"]["pair_field_present"])
        self.assertEqual(measured["state_container_counts"], {"dict": 1, "str": 2})
        self.assertEqual(measured["expected_type_counts_by_question_type"]["score"], {"int": 1})
        self.assertEqual(
            measured["provenance_license_counts"],
            {"Apache-2.0": 1, "CC BY-SA 4.0": 1, "MIT": 1},
        )
        serialized = json.dumps(measured, ensure_ascii=False)
        for task in self.tasks:
            self.assertNotIn(task["id"], serialized)
        for raw_marker in ("Alpha beta.", "Alpha option.", "Choose truth.", "Gamma", "Delta", "True option."):
            self.assertNotIn(raw_marker, serialized)

    def test_target_omitted_key_breakdown_and_evidence_are_aggregate(self) -> None:
        measured = phase0.measure_tasks(self.tasks, self.vocab)
        target = measured["target_probs"]
        breakdown = target["omitted_key_breakdown"]
        self.assertEqual(breakdown["rows"], 1)
        self.assertEqual(breakdown["question_type_counts"], {"score": 1})
        self.assertEqual(breakdown["family_counts"], {"other": 1})
        self.assertEqual(breakdown["omitted_label_key_type_counts"], {"str": 1})
        self.assertEqual(breakdown["target_object_key_type_counts"], {"str": 2})
        self.assertEqual(breakdown["omitted_labels_per_row_distribution"], {"1": 1})
        self.assertFalse(breakdown["raw_keys_or_rows_included"])
        self.assertEqual(target["source_evidence"]["semantic_tag"], "exact_posterior")
        self.assertEqual(target["source_evidence"]["readme_line"], 142)
        self.assertEqual(target["source_evidence"]["arxiv_id"], "arXiv:2610.17205")
        self.assertIn("target.get(lab, 0.0)", target["scorer_missing_key_handling"])

    def test_lengths_and_oov_are_internally_consistent(self) -> None:
        measured = phase0.measure_tasks(self.tasks, self.vocab, sample_size=2)
        primary = measured["text_measurement"]["lengths"]["state_plus_question"]
        expected_lengths = [len(phase0.regex_tokens(phase0.text_scopes(task)["state_plus_question"])) for task in self.tasks]
        self.assertEqual(primary["prepare_regex"]["count"], 3)
        self.assertEqual(primary["prepare_regex"]["min"], min(expected_lengths))
        self.assertEqual(primary["prepare_regex"]["max"], max(expected_lengths))
        oov = measured["oov"]["by_scope"]["state_plus_question"]
        self.assertEqual(oov["total_regex_tokens"], sum(expected_lengths))
        self.assertGreaterEqual(oov["oov_regex_tokens"], 0)
        self.assertLessEqual(oov["oov_regex_tokens"], oov["total_regex_tokens"])
        self.assertEqual(measured["oov"]["first_200_sample"]["rows"], 2)

    def test_length_threshold_curve_and_special_token_overhead(self) -> None:
        measured = phase0.measure_tasks(self.tasks, self.vocab)
        curve = measured["text_measurement"]["length_threshold_curve"]
        raw = [len(phase0.regex_tokens(phase0.text_scopes(task)["state_plus_question"])) for task in self.tasks]
        overhead = [len(task["labels"]) + 4 for task in self.tasks]
        adjusted = [value + extra for value, extra in zip(raw, overhead)]
        self.assertEqual(curve["thresholds"], [256, 512, 1024, 2048])
        for threshold in curve["thresholds"]:
            self.assertEqual(curve["raw_prepare_regex"][str(threshold)], sum(value > threshold for value in raw))
            self.assertEqual(
                curve["raw_plus_existing_layout_special_token_ids"][str(threshold)],
                sum(value > threshold for value in adjusted),
            )
        details = curve["special_token_overhead"]
        self.assertFalse(details["included_in_raw_prepare_regex"])
        self.assertTrue(details["one_id_per_special_token"])
        self.assertEqual(details["distribution"]["min"], 6)
        self.assertEqual(details["distribution"]["max"], 7)
        self.assertEqual(details["adjusted_lengths"]["max"], max(adjusted))

    def test_official_scorer_integration_with_fixtures(self) -> None:
        self.assertTrue(
            phase0.SCORER_PATH.is_file(),
            "run python3 evals/phase0/phase0.py fetch before the offline fixture suite",
        )
        predictions = phase0.generate_uniform_predictions(self.tasks)
        with tempfile.TemporaryDirectory() as directory:
            prediction_path = Path(directory) / "predictions.jsonl"
            phase0.write_jsonl(prediction_path, predictions)
            command = [
                sys.executable,
                str(phase0.SCORER_PATH),
                str(prediction_path),
                "--data",
                str(FIXTURES / "tiny.jsonl"),
                "--json",
            ]
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            cli_result = json.loads(completed.stdout)
        direct_result = phase0.load_official_scorer(phase0.SCORER_PATH).score(self.tasks, predictions)
        self.assertEqual(cli_result, direct_result)
        self.assertEqual(cli_result["items"], 3)
        self.assertEqual(cli_result["predicted"], 3)
        self.assertEqual(cli_result["calibration_items"], 2)

    def _fetch_fixture(self, directory: Path):
        cache = directory / "cache"
        manifest_path = directory / "source-manifest.json"
        calls = []

        def downloader(name, destination):
            calls.append(name)
            payload = ("synthetic fixture for " + name).encode("utf-8")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
            return (
                {
                    "file": name,
                    "url": phase0.source_url(name),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "bytes": len(payload),
                },
                phase0.PIN,
            )

        result = phase0.fetch_pinned(manifest_path, cache, downloader)
        return result, manifest_path, cache, calls, downloader

    def test_fetch_allowlist_manifest_and_online_verification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result, manifest_path, cache, calls, downloader = self._fetch_fixture(Path(directory))
            self.assertTrue(result["ok"])
            self.assertEqual(calls, list(phase0.FILES))
            manifest = phase0.load_manifest(manifest_path)
            self.assertEqual(manifest["pin"], phase0.PIN)
            self.assertEqual(set(manifest["files"]), set(phase0.FILES))
            verified = phase0.verify_pinned(manifest, cache, online=True, downloader=downloader)
            self.assertTrue(verified["ok"])
            self.assertEqual(len(verified["online_files"]), 4)
            self.assertEqual(set(verified["remote_commit_headers"].values()), {phase0.PIN})

    def test_fetch_rejects_changed_pinned_bytes_without_replacing_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _, manifest_path, cache, _, downloader = self._fetch_fixture(Path(directory))
            manifest = phase0.load_manifest(manifest_path)
            before = phase0.sha256_file(cache / "README.md")

            def changed_downloader(name, destination):
                record, commit = downloader(name, destination)
                if name == "README.md":
                    destination.write_bytes(b"changed pinned bytes")
                    record["sha256"] = hashlib.sha256(b"changed pinned bytes").hexdigest()
                    record["bytes"] = len(b"changed pinned bytes")
                return record, commit

            with self.assertRaises(ValueError):
                phase0.fetch_pinned(manifest_path, cache, changed_downloader)
            with self.assertRaises(ValueError):
                phase0.verify_pinned(manifest, cache, online=True, downloader=changed_downloader)
            self.assertEqual(phase0.sha256_file(cache / "README.md"), before)

    def test_cached_verification_detects_tampering_and_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _, manifest_path, cache, _, _ = self._fetch_fixture(Path(directory))
            manifest = phase0.load_manifest(manifest_path)
            (cache / "score.py").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                phase0.check_cached_files(manifest, cache)
        with self.assertRaises(ValueError):
            phase0.source_url("not-authorized.txt")


if __name__ == "__main__":
    unittest.main()
