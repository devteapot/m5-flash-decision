"""Additional synthetic prep tests; no raw OD data and no model execution."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from format import (
    DECIDE_ID, SPECIAL_TOKENS, a1_option_spans, build_option_roles, build_split,
    build_vocab, format_a1_tokens, format_a1_tokens_stats, state_text, tokenize,
)
from test_expanded_infrastructure import (
    REPO, run_format, synthetic_counts, write_json,
)
from test_format import make_synthetic_item, write_items


def load_legacy_formatter(root: Path):
    path = root / "legacy_format.py"
    path.write_bytes(subprocess.check_output([
        "git", "-C", str(REPO), "show",
        "b572021defa58d58b16ea952cdaf3f3173eb6b9f:evals/od-adapter/format.py",
    ]))
    spec = importlib.util.spec_from_file_location("legacy_prep_format", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestAdditionalPrep(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="od-prep-additional-")
        self.root = Path(self._tmp.name)
        self.items = [make_synthetic_item("choice", "prep-a"),
                      make_synthetic_item("noul", "prep-b")]
        self.items_path = self.root / "items.jsonl"
        write_items(self.items_path, self.items)
        self.actual_counts = dict(synthetic_counts(self.items))

    def tearDown(self):
        self._tmp.cleanup()

    def assert_no_outputs(self, out: Path):
        self.assertEqual(list(out.iterdir()) if out.exists() else [], [])

    def write_counts(self, name, counts, *, source_sha=None, source_rows=None):
        path = self.root / name
        write_json(path, {
            "schema": "od-token-counts-v1",
            "source_data_sha256": source_sha or hashlib.sha256(
                self.items_path.read_bytes()).hexdigest(),
            "source_rows": len(self.items) if source_rows is None else source_rows,
            "counts": dict(counts),
        })
        return path

    def test_deterministic_legacy_and_p1_matrix(self):
        criteria_cases = [
            {"a:b": "x"}, {"": ""}, {"A B": "Multi word"}, {"0": "Zero"},
            {"é": "Unicode ١"}, {"x": "option 1 : 9"},
            {"a": "", "b": "text"},
            {"a": "x", "b": "y", "c": "z", "d": "w",
             "e": "v", "f": "u", "g": "t", "h": "s"},
        ]
        states = ["", "alpha beta", {"b": 2, "a": 1}, "Unicode ١"]
        instructions = ["", "choose", "Multi  space\nline"]
        legacy = load_legacy_formatter(self.root)
        legacy_checked = 0
        p1_checked = 0
        for ci, criteria in enumerate(criteria_cases):
            for si, state in enumerate(states):
                for ii, instruction in enumerate(instructions):
                    item = {
                        "id": f"matrix-{ci}-{si}-{ii}", "state": state,
                        "question": {"type": "choice", "instructions": instruction,
                                     "criteria": criteria},
                        "labels": list(criteria), "expected": next(iter(criteria)),
                    }
                    old_vocab = legacy.build_vocab([item])
                    new_vocab = build_vocab([item])
                    self.assertEqual(old_vocab, new_vocab, item["id"])
                    self.assertEqual(
                        legacy.format_a1_tokens(item, old_vocab, 512),
                        format_a1_tokens(item, new_vocab, 512), item["id"])
                    legacy_checked += 1

                    role_vocab = build_vocab([item], include_option_roles=True)
                    _, full_len = format_a1_tokens(item, role_vocab, 512)
                    state_len = len(tokenize(state_text(state)))
                    nonstate = full_len - state_len
                    roles = build_option_roles(role_vocab)
                    for target in (nonstate, nonstate + 2,
                                   max(nonstate, full_len - 1), full_len):
                        if target < 1 or target > 512:
                            continue
                        ids, valid_len, _ = format_a1_tokens_stats(
                            item, role_vocab, target, truncate_state=True)
                        spans = a1_option_spans(
                            item, ids, valid_len, role_vocab, roles,
                            truncate_state=True)
                        self.assertEqual(len(spans), len(criteria))
                        self.assertEqual(ids[valid_len - 1], DECIDE_ID)
                        p1_checked += 1
        self.assertEqual(legacy_checked, 96)
        self.assertEqual(p1_checked, 384)

    def test_p1_role_guard_scans_full_state_before_truncation(self):
        item = make_synthetic_item("choice", "prep-guard")
        item["state"] = "safe safe " + " ".join(
            f"w{index}" for index in range(20)) + " option 1 : 9"
        vocab = build_vocab([item], include_option_roles=True)
        full_len = format_a1_tokens(item, vocab, 512)[1]
        state_len = len(tokenize(item["state"]))
        target = full_len - state_len + 2  # keeps only the two safe tokens
        ids, valid_len = format_a1_tokens(
            item, vocab, target, truncate_state=True)
        self.assertEqual(valid_len, target)
        self.assertNotIn(vocab["option"], ids[1:3])

        out = self.root / "guard-out"
        with self.assertRaisesRegex(ValueError, "pre-SEP state prose"):
            build_split([item], vocab, target, "val", out,
                        validate_k_bounds=True, p1_truncation=True)
        self.assert_no_outputs(out)

    def test_require_full_coverage_rejects_bad_counts(self):
        missing_token = sorted(self.actual_counts)[0]
        incomplete = dict(self.actual_counts)
        incomplete.pop(missing_token)
        mismatched = dict(self.actual_counts)
        mismatched[missing_token] += 1
        for name, counts in (("incomplete", incomplete), ("empty", {}),
                             ("mismatched", mismatched)):
            with self.subTest(name=name):
                counts_path = self.write_counts(f"{name}.json", counts)
                out = self.root / f"{name}-out"
                result = run_format(
                    self.items_path, out, "--emit-option-roles",
                    "--expand-counts", counts_path,
                    "--vocab-target", len(SPECIAL_TOKENS) + len(counts),
                    "--require-full-coverage", "--max-seq-len", 512)
                self.assertNotEqual(result.returncode, 0,
                                    result.stdout + result.stderr)
                self.assertIn("count", result.stderr.lower())
                self.assert_no_outputs(out)

    def test_source_provenance_mismatch_fails_before_output(self):
        cases = (
            ("sha", {"source_sha": "0" * 64}, "source_data_sha256"),
            ("rows", {"source_rows": len(self.items) + 1}, "source_rows"),
        )
        for name, kwargs, error in cases:
            with self.subTest(name=name):
                counts_path = self.write_counts(
                    f"provenance-{name}.json", self.actual_counts, **kwargs)
                out = self.root / f"provenance-{name}-out"
                result = run_format(
                    self.items_path, out, "--emit-option-roles",
                    "--expand-counts", counts_path,
                    "--vocab-target", len(SPECIAL_TOKENS) + len(self.actual_counts),
                    "--require-full-coverage", "--max-seq-len", 512)
                self.assertNotEqual(result.returncode, 0,
                                    result.stdout + result.stderr)
                self.assertIn(error, result.stderr)
                self.assert_no_outputs(out)

    def test_superset_counts_pass_with_aggregate_binding_report(self):
        counts = dict(self.actual_counts)
        counts["zzextra"] = 2
        counts_path = self.write_counts("superset.json", counts)
        out = self.root / "superset-out"
        result = run_format(
            self.items_path, out, "--emit-option-roles",
            "--expand-counts", counts_path,
            "--vocab-target", len(SPECIAL_TOKENS) + len(counts),
            "--require-full-coverage", "--max-seq-len", 512)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((out / "format_report.json").read_text())
        binding = report["count_binding"]
        self.assertTrue(binding["actual_count_match"])
        self.assertFalse(binding["exact_manifest_match"])
        self.assertEqual(binding["extra_unique_tokens"], 1)
        self.assertEqual(binding["extra_occurrences"], 2)
        self.assertEqual(report["coverage"]["oov_unique_tokens"], 0)
        self.assertNotIn("zzextra", json.dumps(report, sort_keys=True))

    def test_plain_mismatch_fails_before_output(self):
        other_items = [{
            "id": "synthetic-plain-other",
            "state": "zzother state",
            "question": {
                "type": "choice",
                "instructions": "zzother instructions",
                "criteria": {"z": "zzother description"},
            },
            "labels": ["z"],
            "expected": "z",
            "tier": "synthetic",
        }]
        other_counts = dict(synthetic_counts(other_items))
        self.assertNotEqual(other_counts, self.actual_counts)
        counts_path = self.root / "plain-mismatch.json"
        write_json(counts_path, other_counts)
        out = self.root / "plain-mismatch-out"
        result = run_format(
            self.items_path, out, "--emit-option-roles",
            "--expand-counts", counts_path,
            "--vocab-target", len(SPECIAL_TOKENS) + len(other_counts),
            "--require-full-coverage", "--max-seq-len", 512)
        self.assertNotEqual(result.returncode, 0,
                            result.stdout + result.stderr)
        self.assertIn("count", result.stderr.lower())
        self.assert_no_outputs(out)

    def test_empty_expand_inputs_fail_closed(self):
        items_sha = hashlib.sha256(self.items_path.read_bytes()).hexdigest()
        cases = (
            ("plain", {}),
            ("structured", {
                "schema": "od-token-counts-v1",
                "source_data_sha256": items_sha,
                "source_rows": len(self.items),
                "counts": {},
            }),
        )
        for name, payload in cases:
            with self.subTest(name=name):
                counts_path = self.root / f"empty-{name}.json"
                write_json(counts_path, payload)
                out = self.root / f"empty-{name}-out"
                result = run_format(
                    self.items_path, out, "--emit-option-roles",
                    "--expand-counts", counts_path,
                    "--vocab-target", len(SPECIAL_TOKENS), "--max-seq-len", 512)
                self.assertNotEqual(result.returncode, 0,
                                    result.stdout + result.stderr)
                self.assertIn("empty", result.stderr.lower())
                self.assert_no_outputs(out)

        for name, flags in (
                ("plain-path", ()),
                ("full-coverage-path", ("--require-full-coverage",)),
                ("p1-path", ("--p1-truncate",))):
            with self.subTest(empty_expand_path=name):
                out = self.root / f"empty-{name}-out"
                result = run_format(
                    self.items_path, out, "--emit-option-roles",
                    "--expand-counts", "", "--vocab-target", len(SPECIAL_TOKENS),
                    "--max-seq-len", 512, *flags)
                self.assertNotEqual(result.returncode, 0,
                                    result.stdout + result.stderr)
                self.assertIn("empty", result.stderr.lower())
                self.assert_no_outputs(out)

    def test_real_od_structured_manifest_gate(self):
        target = len(SPECIAL_TOKENS) + len(self.actual_counts)

        def run(counts_path, out, *flags):
            return run_format(
                self.items_path, out, "--emit-option-roles",
                "--expand-counts", counts_path, "--vocab-target", target,
                "--require-full-coverage", "--max-seq-len", 512, *flags)

        plain_path = self.root / "plain-exact.json"
        write_json(plain_path, self.actual_counts)
        for flag in ("--real-od", "--require-structured-manifest"):
            with self.subTest(flag=flag):
                out = self.root / f"gate-{flag[2:]}-out"
                result = run(plain_path, out, flag)
                self.assertNotEqual(result.returncode, 0,
                                    result.stdout + result.stderr)
                self.assertIn("structured", result.stderr.lower())
                self.assert_no_outputs(out)

        missing_path = self.root / "missing-provenance.json"
        write_json(missing_path, {
            "schema": "od-token-counts-v1", "counts": self.actual_counts,
        })
        for name, flags in (("default", ()), ("real-od", ("--real-od",))):
            with self.subTest(missing_provenance=name):
                out = self.root / f"missing-{name}-out"
                result = run(missing_path, out, *flags)
                self.assertNotEqual(result.returncode, 0,
                                    result.stdout + result.stderr)
                self.assertIn("source_data_sha256", result.stderr)
                self.assert_no_outputs(out)

        structured_path = self.write_counts("real-od-no-full.json", self.actual_counts)
        out = self.root / "real-od-no-full-out"
        result = run_format(
            self.items_path, out, "--emit-option-roles",
            "--expand-counts", structured_path,
            "--vocab-target", len(SPECIAL_TOKENS), "--real-od",
            "--max-seq-len", 512)
        self.assertNotEqual(result.returncode, 0,
                            result.stdout + result.stderr)
        self.assertIn("verified", result.stderr.lower())
        self.assert_no_outputs(out)

    def test_source_provenance_report_distinguishes_unverified_input(self):
        target = len(SPECIAL_TOKENS) + len(self.actual_counts)
        items_sha = hashlib.sha256(self.items_path.read_bytes()).hexdigest()
        plain_path = self.root / "plain-report.json"
        write_json(plain_path, self.actual_counts)
        plain_out = self.root / "plain-report-out"
        result = run_format(
            self.items_path, plain_out, "--emit-option-roles",
            "--expand-counts", plain_path, "--vocab-target", target,
            "--require-full-coverage", "--max-seq-len", 512)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((plain_out / "format_report.json").read_text())
        self.assertFalse(report["source_provenance_verified"])
        self.assertIsNone(report["source_data_sha256"])
        self.assertIsNone(report["source_rows"])
        self.assertEqual(report["items_sha256"], items_sha)

        structured_path = self.write_counts("verified-report.json", self.actual_counts)
        verified_out = self.root / "verified-report-out"
        result = run_format(
            self.items_path, verified_out, "--emit-option-roles",
            "--expand-counts", structured_path, "--vocab-target", target,
            "--require-full-coverage", "--real-od", "--max-seq-len", 512)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((verified_out / "format_report.json").read_text())
        self.assertTrue(report["source_provenance_verified"])
        self.assertEqual(report["source_data_sha256"], items_sha)
        self.assertEqual(report["source_rows"], len(self.items))


if __name__ == "__main__":
    unittest.main()
