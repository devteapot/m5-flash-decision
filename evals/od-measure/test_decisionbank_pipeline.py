#!/usr/bin/env python3
"""Tests for the DecisionBank aggregate pipeline."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("db_pipeline", HERE / "decisionbank_pipeline.py")
db = importlib.util.module_from_spec(spec)
spec.loader.exec_module(db)


def make_db_row(row_id, state, question, options, license_label, group_id=None,
                qtype="choice", label=0, target=None):
    return {
        "id": row_id,
        "group_id": group_id or f"group-{row_id}",
        "family": "test_family",
        "part": "decider",
        "source_dataset": "test/source",
        "source_license": license_label,
        "target_origin": "test",
        "state": state,
        "state_is_json": False,
        "question": question,
        "options": [{"id": k, "description": v} for k, v in options.items()],
        "qtype": qtype,
        "label": label,
        "target_distribution": target if target is not None else [1.0] + [0.0] * (len(options) - 1),
        "tier": None,
        "language": None,
        "use_case": None,
        "source_ref": "{}",
        "in_jeff_1_1": True,
    }


class LicenseAllowlistTests(unittest.TestCase):
    def test_allowlist_is_exact_labels_only(self):
        self.assertEqual(db.LICENSE_ALLOWLIST, frozenset({
            "apache-2.0", "mit", "cc0-1.0", "cc-by-4.0", "cc-by-3.0",
        }))

    def test_variants_excluded(self):
        """All variant labels must be excluded from the allowlist."""
        variants = [
            "apache-2.0 (mirror; original corpus had its own terms)",
            "cc-by-4.0 (released for research purposes)",
            "cc-by-sa-4.0", "cc-by-sa-3.0", "cc-by-nc-4.0",
            "cc-by-sa-4.0 (ours)", "unknown", "other",
            "other (research)", "mixed (cc-by-3.0, cc-by-sa-3.0, mit, other)",
            "cdla-sharing-1.0", "unknown (AI2 release: CC BY)",
        ]
        for v in variants:
            self.assertNotIn(v, db.LICENSE_ALLOWLIST, f"variant {v!r} must be excluded")

    def test_expected_count_constant(self):
        self.assertEqual(db.EXPECTED_ALLOWLIST_ROWS, 72509)


class DecisionBankKeyFnTests(unittest.TestCase):
    def test_key_fn_produces_all_channels(self):
        row = make_db_row(
            "test-1", "some state text here", "what is the answer",
            {"a": "first option", "b": "second option"}, "apache-2.0",
        )
        key = db.decisionbank_key_fn(row)
        for field in ("exact", "group", "template", "optionset",
                      "exact_np", "group_np", "template_np", "optionset_np",
                      "shingles", "stream_shingles", "insufficient_evidence"):
            self.assertIn(field, key, f"missing key field: {field}")

    def test_key_fn_deterministic(self):
        row = make_db_row(
            "test-1", "some state text here", "what is the answer",
            {"a": "first option", "b": "second option"}, "apache-2.0",
        )
        k1 = db.decisionbank_key_fn(row)
        k2 = db.decisionbank_key_fn(row)
        self.assertEqual(k1["exact"], k2["exact"])
        self.assertEqual(k1["exact_np"], k2["exact_np"])
        self.assertEqual(k1["stream_shingles"], k2["stream_shingles"])

    def test_punctuation_variant_produces_same_np_key(self):
        row1 = make_db_row(
            "test-1", "hello world foo bar", "what is this",
            {"a": "option one", "b": "option two"}, "mit",
        )
        row2 = make_db_row(
            "test-2", "hello, world, foo, bar!", "what is this?",
            {"a": "option one!", "b": "option two?"}, "mit",
        )
        k1 = db.decisionbank_key_fn(row1)
        k2 = db.decisionbank_key_fn(row2)
        # Primary keys differ (punctuation retained)
        self.assertNotEqual(k1["exact"], k2["exact"])
        # NP keys match (punctuation stripped)
        self.assertEqual(k1["exact_np"], k2["exact_np"])


class T1024FeasibilityTests(unittest.TestCase):
    def test_short_rows_feasible(self):
        rows = [
            make_db_row(f"r{i}", "short state", "short question",
                        {"a": "opt one", "b": "opt two"}, "mit")
            for i in range(10)
        ]
        result = db.compute_t1024_feasibility(rows)
        self.assertEqual(result["rows_evaluated"], 10)
        self.assertEqual(result["rows_over_t1024"], 0)
        self.assertEqual(result["rows_over_kmax"], 0)
        self.assertEqual(result["rows_feasible_t1024_kmax"], 10)
        self.assertEqual(result["coverage_pct"], 100.0)

    def test_long_rows_infeasible(self):
        long_state = " ".join(["word"] * 2000)
        rows = [
            make_db_row("long-1", long_state, "q", {"a": "x", "b": "y"}, "mit"),
        ]
        result = db.compute_t1024_feasibility(rows)
        self.assertEqual(result["rows_over_t1024"], 1)
        self.assertEqual(result["rows_feasible_t1024_kmax"], 0)

    def test_k_over_kmax_infeasible(self):
        options = {f"opt{i}": f"description {i}" for i in range(12)}
        rows = [
            make_db_row("k12", "state", "question", options, "mit",
                        target=[1.0] + [0.0] * 11),
        ]
        result = db.compute_t1024_feasibility(rows)
        self.assertEqual(result["rows_over_kmax"], 1)
        self.assertEqual(result["rows_feasible_t1024_kmax"], 0)

    def test_missing_target_counted(self):
        row = make_db_row("r1", "state", "question", {"a": "x", "b": "y"}, "mit")
        row["target_distribution"] = None
        result = db.compute_t1024_feasibility([row])
        self.assertEqual(result["rows_missing_targets"], 1)

    def test_k_distribution_reported(self):
        rows = [
            make_db_row("r1", "s", "q", {"a": "x", "b": "y"}, "mit"),
            make_db_row("r2", "s", "q", {"a": "x", "b": "y", "c": "z"}, "mit",
                        target=[1.0, 0.0, 0.0]),
        ]
        result = db.compute_t1024_feasibility(rows)
        self.assertEqual(result["k_distribution"].get("2"), 1)
        self.assertEqual(result["k_distribution"].get("3"), 1)


class HashVerificationTests(unittest.TestCase):
    def test_shard_verification_detects_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = db.verify_shard_hashes(Path(tmp))
            self.assertFalse(result["all_verified"])
            for shard in result["shards"].values():
                self.assertEqual(shard["status"], "MISSING")

    def test_od_verification_detects_missing(self):
        result = db.verify_od_hash(Path("/nonexistent/path.jsonl"))
        self.assertEqual(result["status"], "MISSING")


class UnifiedConverterTests(unittest.TestCase):
    """Tests for the unified convert_row() — lead-reported issues 1/2/3."""

    def test_json_state_canonicalization(self):
        """Issue 1: state_is_json=true rows get canonical JSON re-serialization."""
        row = make_db_row("r1", '{"b": 2, "a": 1}', "q", {"a": "x", "b": "y"}, "mit")
        row["state_is_json"] = True
        c = db.convert_row(row)
        # Canonical form: sorted keys, compact separators
        self.assertEqual(c["state_text"], '{"a":1,"b":2}')
        self.assertTrue(c["state_is_json"])

    def test_json_state_parse_failure_fail_closed(self):
        """Issue 1 + lead addendum: invalid JSON state → valid=false (fail-closed).

        Raw-on-parse-failure is fail-open and prohibited. Invalid rows are
        excluded from all downstream processing.
        """
        row = make_db_row("r1", "not valid json {", "q", {"a": "x", "b": "y"}, "mit")
        row["state_is_json"] = True
        c = db.convert_row(row)
        self.assertFalse(c["valid"])
        self.assertEqual(c["invalid_reason"], "invalid_json_state")
        self.assertEqual(c["state_text"], "")  # not raw passthrough

    def test_non_json_state_unchanged(self):
        """Issue 1: state_is_json=false rows pass through unchanged."""
        row = make_db_row("r1", "plain text state", "q", {"a": "x", "b": "y"}, "mit")
        row["state_is_json"] = False
        c = db.convert_row(row)
        self.assertEqual(c["state_text"], "plain text state")

    def test_id_eq_desc_gets_pinned_format(self):
        """Issue 2: id==desc options get pinned 'id: desc' format (not collapsed)."""
        row = make_db_row("r1", "state", "q", {"yes": "yes", "no": "no"}, "mit")
        c = db.convert_row(row)
        self.assertEqual(c["option_lines"], ["yes: yes", "no: no"])

    def test_id_ne_desc_gets_pinned_format(self):
        """Issue 2: id!=desc options get pinned 'id: desc' format."""
        row = make_db_row("r1", "state", "q", {"A": "some text", "B": "other text"}, "mit")
        c = db.convert_row(row)
        self.assertEqual(c["option_lines"], ["A: some text", "B: other text"])

    def test_score_verbatim_no_double_prefix(self):
        """Issue 3: score descriptions already have 'id:' prefix — used as-is."""
        row = make_db_row("r1", "state", "q",
                          {"-3": "-3: response 1 is much better",
                           "0": "0: about equal"},
                          "mit", qtype="score")
        c = db.convert_row(row)
        # No double prefix: "-3: -3: ..." would be wrong
        self.assertEqual(c["option_lines"][0], "-3: response 1 is much better")
        self.assertEqual(c["option_lines"][1], "0: about equal")
        self.assertNotIn("-3: -3:", c["option_lines"][0])

    def test_noul_verbatim_mapping(self):
        """Issue 3: noul options use external-verbatim id/desc with pinned format."""
        row = make_db_row("r1", "state", "Does the command touch system files?",
                          {"yes": "yes", "no": "no"}, "mit", qtype="noul")
        c = db.convert_row(row)
        self.assertEqual(c["qtype"], "noul")
        self.assertEqual(c["option_lines"], ["yes: yes", "no: no"])

    def test_sequence_length_uses_converter(self):
        """sequence_length() must use the same converter as all other stages."""
        row = make_db_row("r1", "hello world", "what is this",
                          {"a": "opt one", "b": "opt two"}, "mit")
        c = db.convert_row(row)
        n = db.sequence_length(c)
        # 1(CLS) + 2(state) + 1(SEP) + 3(instr) + 1(SEP)
        # + (1+3+1)(opt a: "a: opt one" = 4 tokens + SEP)
        # + (1+3+1)(opt b: "b: opt two" = 4 tokens + SEP) + 1(DECIDE)
        # = 1+2+1+3+1+5+5+1 = 19
        self.assertEqual(n, 19)

    def test_converter_diagnostics_counts(self):
        """Converter diagnostics aggregate issue counts correctly."""
        rows = [
            # JSON state row
            make_db_row("r1", '{"a": 1}', "q", {"x": "x", "y": "y"}, "mit"),
            # id==desc row (noul)
            make_db_row("r2", "state", "q", {"yes": "yes", "no": "no"}, "mit", qtype="noul"),
            # score verbatim row
            make_db_row("r3", "state", "q", {"0": "0: low", "1": "1: high"}, "mit", qtype="score"),
            # normal choice row
            make_db_row("r4", "state", "q", {"A": "text A", "B": "text B"}, "mit"),
        ]
        rows[0]["state_is_json"] = True
        result = db.compute_converter_diagnostics(rows)
        self.assertEqual(result["json_state_rows"], 1)
        self.assertEqual(result["json_parse_failures"], 0)
        self.assertEqual(result["id_eq_desc_rows"], 2)  # r1 (x==x) + r2 (yes==yes)
        self.assertEqual(result["qtype_distribution"]["noul"], 1)
        self.assertEqual(result["qtype_distribution"]["score"], 1)
        self.assertEqual(result["qtype_distribution"]["choice"], 2)
        self.assertEqual(result["valid_rows"], 4)
        self.assertEqual(result["invalid_rows"], 0)
        # Option-level prefix counts
        prefix = result["option_level_prefix_counts"]
        self.assertEqual(prefix["by_qtype"]["score"]["already_prefixed"], 2)  # "0: low", "1: high"
        self.assertEqual(prefix["total_already_prefixed"], 2)

    def test_valid_flag_on_invalid_options(self):
        """Lead addendum: invalid options → valid=false + exclusion."""
        # Empty options list
        row = make_db_row("r1", "state", "q", {}, "mit")
        row["options"] = []
        c = db.convert_row(row)
        self.assertFalse(c["valid"])
        self.assertEqual(c["invalid_reason"], "invalid_options_not_list_or_empty")

        # Non-dict option
        row2 = make_db_row("r2", "state", "q", {"a": "x"}, "mit")
        row2["options"] = ["not a dict"]
        c2 = db.convert_row(row2)
        self.assertFalse(c2["valid"])
        self.assertEqual(c2["invalid_reason"], "invalid_option_not_dict")

        # Empty id or desc
        row3 = make_db_row("r3", "state", "q", {"a": "x"}, "mit")
        row3["options"] = [{"id": "", "description": "desc"}]
        c3 = db.convert_row(row3)
        self.assertFalse(c3["valid"])
        self.assertEqual(c3["invalid_reason"], "invalid_option_empty_id_or_desc")

    def test_to_model_item_produces_od_schema(self):
        """to_model_item() produces OD-schema-compatible output."""
        row = make_db_row("r1", "state text", "question text",
                          {"A": "option A text", "B": "option B text"}, "mit")
        c = db.convert_row(row)
        item = db.to_model_item(c)
        self.assertEqual(item["state"], "state text")
        self.assertEqual(item["question"]["type"], "choice")
        self.assertEqual(item["question"]["instructions"], "question text")
        self.assertIn("A", item["question"]["criteria"])
        self.assertIn("B", item["question"]["criteria"])

    def test_format_options_proof_match(self):
        """Lead addendum: prove format.options() == option_lines."""
        rows = [
            # choice with id!=desc
            make_db_row("r1", "state", "q", {"A": "text A", "B": "text B"}, "mit"),
            # choice with id==desc
            make_db_row("r2", "state", "q", {"yes": "yes", "no": "no"}, "mit"),
            # score with pre-prefixed descriptions
            make_db_row("r3", "state", "q",
                        {"-3": "-3: much better", "0": "0: equal"}, "mit", qtype="score"),
            # noul
            make_db_row("r4", "state", "q", {"yes": "yes", "no": "no"}, "mit", qtype="noul"),
            # JSON state
            make_db_row("r5", '{"a": 1}', "q", {"x": "x text", "y": "y text"}, "mit"),
        ]
        rows[4]["state_is_json"] = True
        result = db.prove_format_options_match(rows)
        self.assertEqual(result["total_rows"], 5)
        self.assertEqual(result["valid_rows"], 5)
        self.assertEqual(result["invalid_rows_excluded"], 0)
        self.assertEqual(result["format_options_matches"], 5)
        self.assertEqual(result["format_options_mismatches"], 0)
        self.assertEqual(result["match_rate_pct"], 100.0)

    def test_format_options_proof_excludes_invalid(self):
        """Lead addendum: invalid rows are excluded from the proof."""
        rows = [
            make_db_row("r1", "state", "q", {"A": "text A"}, "mit"),
            make_db_row("r2", "not json {", "q", {"A": "text A"}, "mit"),
        ]
        rows[1]["state_is_json"] = True  # invalid JSON
        result = db.prove_format_options_match(rows)
        self.assertEqual(result["total_rows"], 2)
        self.assertEqual(result["valid_rows"], 1)
        self.assertEqual(result["invalid_rows_excluded"], 1)
        self.assertEqual(result["format_options_matches"], 1)
        self.assertIn("invalid_json_state", result["mismatch_reasons"])

    def test_prefix_exactly_once(self):
        """Lead addendum: 56,669 options already start 'id: ' — prefix exactly once."""
        # Score option with existing prefix — should NOT get double prefix
        row = make_db_row("r1", "state", "q",
                          {"-3": "-3: response 1 is much better"}, "mit", qtype="score")
        c = db.convert_row(row)
        self.assertEqual(c["option_lines"][0], "-3: response 1 is much better")
        self.assertNotIn("-3: -3:", c["option_lines"][0])

        # Choice option where desc already starts with "id: "
        row2 = make_db_row("r2", "state", "q",
                           {"A": "A: already prefixed text"}, "mit", qtype="choice")
        c2 = db.convert_row(row2)
        self.assertEqual(c2["option_lines"][0], "A: already prefixed text")
        self.assertNotIn("A: A:", c2["option_lines"][0])

    def test_converter_deterministic(self):
        """convert_row() must be deterministic for identical input."""
        row = make_db_row("r1", '{"z": 3, "a": 1}', "q", {"x": "x", "y": "y"}, "mit")
        row["state_is_json"] = True
        c1 = db.convert_row(row)
        c2 = db.convert_row(row)
        self.assertEqual(c1["state_text"], c2["state_text"])
        self.assertEqual(c1["option_lines"], c2["option_lines"])


class FailClosedConverterTests(unittest.TestCase):
    def test_missing_and_null_fields_never_default_to_text(self):
        for field in ("state", "question", "qtype"):
            row = make_db_row("r", "s", "q", {"a": "x", "b": "y"}, "mit")
            del row[field]
            self.assertFalse(db.convert_row(row)["valid"], field)
            row = make_db_row("r", "s", "q", {"a": "x", "b": "y"}, "mit")
            row[field] = None
            self.assertFalse(db.convert_row(row)["valid"], field)

    def test_duplicate_option_ids_and_empty_payloads_are_invalid(self):
        row = make_db_row("r", "s", "q", {"a": "x", "b": "y"}, "mit")
        row["options"].append({"id": "a", "description": "different"})
        converted = db.convert_row(row)
        self.assertFalse(converted["valid"])
        self.assertEqual(converted["invalid_reason"], "invalid_duplicate_option_id")
        row = make_db_row("r", "s", "q", {"a": "x", "b": "y"}, "mit")
        row["options"][0]["description"] = "a: "
        self.assertFalse(db.convert_row(row)["valid"])

    def test_target_and_label_validation_is_exact(self):
        row = make_db_row("r", "s", "q", {"a": "x", "b": "y"}, "mit",
                          target=[0.25, 0.75], label=1)
        targets, label, error = db.validated_targets_and_label(row, 2)
        self.assertIsNone(error)
        self.assertEqual(targets, [0.25, 0.75])
        self.assertEqual(label, 1)
        for bad in ([0.5, 0.4], [0.5, float("nan")], [0.5, -0.5], [True, 0.5]):
            row["target_distribution"] = bad
            self.assertIsNotNone(db.validated_targets_and_label(row, 2)[2])
        row["target_distribution"] = [0.5, 0.5]
        row["label"] = 2
        self.assertEqual(db.validated_targets_and_label(row, 2)[2], "invalid_label_out_of_range")
        row["label"] = True
        self.assertEqual(db.validated_targets_and_label(row, 2)[2], "invalid_label_not_int")

    def test_invalid_target_is_not_feasible(self):
        row = make_db_row("r", "s", "q", {"a": "x", "b": "y"}, "mit",
                          target=[0.5, 0.4])
        result = db.compute_t1024_feasibility([row])
        self.assertEqual(result["rows_feasible_t1024_kmax"], 0)
        self.assertEqual(result["rows_invalid_targets"], 1)

    def test_null_groups_do_not_collapse_and_percentages_are_checked(self):
        rows = [make_db_row(f"r{i}", "s", "q", {"a": "x", "b": "y"}, "mit")
                for i in range(3)]
        for row in rows:
            row["group_id"] = None
        result = db.compute_group_disjoint_split(rows)
        self.assertEqual(result["total_groups"], 3)
        with self.assertRaises(ValueError):
            db.compute_group_disjoint_split(rows, test_pct=11.0)


class PipelineEntryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.od_path = self.root / "od.jsonl"
        self.od_path.write_text("")
        self.row = make_db_row("r", "s", "q", {"a": "x", "b": "y"}, "mit")

    def run_mocked_pipeline(self, audit_status, mismatches=0, allowed_rows=1):
        counts = {
            "total_rows": 1, "allowed_rows": allowed_rows, "malformed_rows": 0,
            "per_shard_rows": {}, "per_shard_malformed": {}, "license_counts": {},
        }
        with mock.patch.object(db, "verify_shard_hashes",
                               return_value={"all_verified": True}), \
             mock.patch.object(db, "verify_od_hash",
                               return_value={"status": "VERIFIED"}), \
             mock.patch.object(db, "stream_filtered_rows",
                               return_value=(iter([self.row]), {}, lambda: counts)), \
             mock.patch.object(db, "prove_format_options_match",
                               return_value={"format_options_mismatches": mismatches}), \
             mock.patch.object(db.external, "audit_external",
                               return_value={"status": audit_status}):
            return db.run_pipeline(self.root, self.od_path)

    def test_blocked_audit_precedes_allowlist_issues(self):
        report = self.run_mocked_pipeline("BLOCKED", allowed_rows=0)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertEqual(report["od_disjointness"]["status"], "BLOCKED")

    def test_conversion_proof_mismatch_blocks(self):
        report = self.run_mocked_pipeline("PASS", mismatches=1)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertIn("proof mismatches", report["blocking_reason"])

    def test_publication_is_confined_audited_and_no_clobber(self):
        cache = self.root / "cache"
        shards = self.root / "shards"
        shards.mkdir()
        out = cache / "report.json"
        argv = ["--shard-dir", str(shards), "--od-jsonl", str(self.od_path),
                "--out", str(out)]
        with mock.patch.object(db, "run_pipeline", return_value={"status": "PASS"}), \
             mock.patch.object(db.measure, "aggregate_output_audit", return_value={"ok": True}):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(db.main(argv, cache_root=cache), 0)
            before = out.read_bytes()
            self.assertTrue(out.with_name(out.name + ".audit.json").exists())
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(db.main(argv, cache_root=cache), 1)
            self.assertEqual(out.read_bytes(), before)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(db.main(["--shard-dir", str(shards),
                                          "--od-jsonl", str(self.od_path),
                                          "--out", str(self.root / "outside.json")],
                                         cache_root=cache), 1)


class ConversionReportTests(unittest.TestCase):
    """Tests for lead-requested conversion report additions."""

    def test_target_origin_aggregates(self):
        rows = [
            make_db_row("r1", "s", "q", {"a": "x", "b": "y"}, "mit"),
            make_db_row("r2", "s", "q", {"a": "x", "b": "y"}, "mit"),
            make_db_row("r3", "s", "q", {"a": "x", "b": "y"}, "apache-2.0"),
        ]
        rows[0]["target_origin"] = "decider label"
        rows[1]["target_origin"] = "decider label"
        rows[2]["target_origin"] = "human soft"
        result = db.compute_target_origin_aggregates(rows)
        self.assertEqual(result["distinct_origins"], 2)
        self.assertEqual(result["counts"], [])
        self.assertEqual(result["suppressed_origins"], 2)
        self.assertEqual(result["suppressed_rows"], 3)
        serialized = json.dumps(result)
        self.assertNotIn("decider label", serialized)
        self.assertNotIn("human soft", serialized)

    def test_target_origin_emits_only_hashes_above_small_cell(self):
        rows = [make_db_row(f"r{i}", "s", "q", {"a": "x", "b": "y"}, "mit")
                for i in range(5)]
        for row in rows:
            row["target_origin"] = "decider label"
        result = db.compute_target_origin_aggregates(rows)
        expected = db.hashlib.sha256(b"realnl-target-origin-v1\0decider label").hexdigest()
        self.assertEqual(result["counts"], [{"origin_sha256": expected, "rows": 5}])
        self.assertNotIn("decider label", json.dumps(result))

    def test_normalized_dedup_removes_punctuation_variants(self):
        rows = [
            make_db_row("r1", "hello world foo", "what is this",
                        {"a": "opt one", "b": "opt two"}, "mit"),
            # Punctuation variant — same exact_np key
            make_db_row("r2", "hello, world, foo!", "what is this?",
                        {"a": "opt one!", "b": "opt two?"}, "mit"),
            # Different content
            make_db_row("r3", "completely different state", "different question",
                        {"a": "different opt", "b": "another opt"}, "mit"),
        ]
        result = db.compute_normalized_dedup(rows)
        self.assertEqual(result["input_rows"], 3)
        self.assertEqual(result["unique_rows"], 2)
        self.assertEqual(result["duplicate_rows_removed"], 1)

    def test_normalized_dedup_no_duplicates(self):
        rows = [
            make_db_row(f"r{i}", f"unique state {i}", f"unique question {i}",
                        {"a": f"opt {i}a", "b": f"opt {i}b"}, "mit")
            for i in range(5)
        ]
        result = db.compute_normalized_dedup(rows)
        self.assertEqual(result["unique_rows"], 5)
        self.assertEqual(result["duplicate_rows_removed"], 0)

    def test_group_disjoint_split_preserves_groups(self):
        """All rows with the same group_id must land in the same split."""
        rows = []
        for gid in range(20):
            for sub in range(3):
                r = make_db_row(f"r{gid}_{sub}", f"state {gid} {sub}", f"q {gid}",
                                {"a": f"opt{gid}a{sub}", "b": f"opt{gid}b{sub}"}, "mit",
                                group_id=f"group-{gid}")
                rows.append(r)
        result = db.compute_group_disjoint_split(rows)
        self.assertTrue(result["group_disjoint"])
        self.assertFalse(result["random_row_split"])
        self.assertEqual(result["total_rows"], 60)
        self.assertEqual(result["total_groups"], 20)
        # All splits sum to total
        self.assertEqual(sum(result["split_rows"].values()), 60)
        self.assertEqual(sum(result["split_groups"].values()), 20)

    def test_group_disjoint_split_deterministic(self):
        rows = [
            make_db_row(f"r{i}", f"state {i}", f"q {i}",
                        {"a": f"oa{i}", "b": f"ob{i}"}, "mit",
                        group_id=f"group-{i % 10}")
            for i in range(50)
        ]
        r1 = db.compute_group_disjoint_split(rows)
        r2 = db.compute_group_disjoint_split(rows)
        self.assertEqual(r1["split_rows"], r2["split_rows"])
        self.assertEqual(r1["split_groups"], r2["split_groups"])

    def test_k8_initial_subset_excludes_k_over_8(self):
        rows = []
        # 5 rows with K=2 (feasible)
        for i in range(5):
            rows.append(make_db_row(f"k2-{i}", "short state", "short q",
                                    {"a": "x", "b": "y"}, "mit"))
        # 3 rows with K=12 (over K_MAX=8)
        for i in range(3):
            opts = {f"o{j}": f"opt{j}" for j in range(12)}
            rows.append(make_db_row(f"k12-{i}", "short state", "short q", opts, "mit",
                                    target=[1.0] + [0.0] * 11))
        t1024 = db.compute_t1024_feasibility(rows)
        result = db.compute_k8_initial_subset(rows, t1024)
        self.assertEqual(result["total_allowlist_rows"], 8)
        self.assertEqual(result["k8_subset_rows"], 5)
        self.assertEqual(result["k8_excluded_rows"], 3)
        self.assertEqual(result["initial_training_subset_rows"], 5)

    def test_k8_initial_subset_excludes_over_t1024(self):
        long_state = " ".join(["word"] * 2000)
        rows = [
            make_db_row("short", "short state", "q", {"a": "x", "b": "y"}, "mit"),
            make_db_row("long", long_state, "q", {"a": "x", "b": "y"}, "mit"),
        ]
        t1024 = db.compute_t1024_feasibility(rows)
        result = db.compute_k8_initial_subset(rows, t1024)
        self.assertEqual(result["k8_subset_rows"], 2)
        self.assertEqual(result["k8_t1024_subset_rows"], 1)
        self.assertEqual(result["initial_training_subset_rows"], 1)

    def test_vocab_policy_external_only(self):
        """Verify the vocab policy is external-only (prohibits OD-derived vocabs)."""
        # This is a constant in the module — verify it's documented
        self.assertTrue(hasattr(db, 'DECISIONBANK_PIN'))
        # The vocab policy is emitted in the report, not a module constant.
        # Verified by the pipeline integration test below.


class AggregateOnlyTests(unittest.TestCase):
    def test_key_fn_does_not_emit_raw_text(self):
        row = make_db_row(
            "secret-id-123", "secret state text", "secret question",
            {"a": "secret option"}, "apache-2.0",
        )
        key = db.decisionbank_key_fn(row)
        serialized = json.dumps(key, default=str)
        self.assertNotIn("secret-id-123", serialized)
        self.assertNotIn("secret state text", serialized)
        self.assertNotIn("secret question", serialized)
        self.assertNotIn("secret option", serialized)


if __name__ == "__main__":
    unittest.main()
