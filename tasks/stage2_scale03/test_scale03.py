#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import common
import build_data
import eval_data
import generate
import merge_eval


def good_row(plan: dict, index: int = 0) -> dict:
    stem = " ".join(
        f"scenario{index} constraint{j} evidence{j} decision{j}" for j in range(6)
    ) + " which option should the team choose"
    options = [
        f"measure {j + 1} scenario {index} protects safety and funding"
        for j in range(plan["option_count"])
    ]
    k = len(options)
    if plan["calibration"] == "tie":
        weights = [1.0, 1.0] + [0.5] * (k - 2)
    elif plan["calibration"] == "uncertain":
        weights = [2.0] + [1.0] * (k - 1)
    else:
        weights = [6.0] + [1.0] * (k - 1)
    return {
        "row_id": plan["row_id"], "domain": plan["domain"],
        "reasoning_type": plan["reasoning_type"], "structure": plan["structure"],
        "question_stem": stem, "options": options,
        "soft_labels": common.normalize_labels(weights),
        "difficulty": plan["difficulty"],
    }


def write_export(call: Path, input_tokens: int, output_tokens: int, *,
                 exit_code: int = 0, outcome: str = "finished") -> None:
    export = call / "export"
    export.mkdir(exist_ok=True)
    value = {
        "exit_code": exit_code, "outcome": outcome, "steps": 1,
        "usage": {
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        "config": {"active_model": "test"},
    }
    (export / "export.json").write_text(json.dumps(value))


class PlanAndValidationTests(unittest.TestCase):
    def test_plan_is_balanced_and_bounded(self):
        plan = common.make_plan(256, seed=7)
        self.assertEqual(len({row["row_id"] for row in plan}), 256)
        for field, values in (("domain", common.DOMAINS),
                              ("reasoning_type", common.REASONING_TYPES),
                              ("structure", common.STRUCTURES)):
            counts = {value: sum(row[field] == value for row in plan) for value in values}
            self.assertTrue(all(count > 0 for count in counts.values()), (field, counts))
        self.assertEqual(sum(row["difficulty"] == "easy" for row in plan), 77)
        self.assertTrue(all(2 <= row["option_count"] <= 8 for row in plan))
        self.assertTrue({row["calibration"] for row in plan} <= set(common.CALIBRATION_TARGETS))

    def test_finalize_valid_row(self):
        for index, plan in enumerate(common.make_plan(30, seed=11)):
            row = good_row(plan, index)
            self.assertEqual(common.validate_row(row, plan), [], (index, plan, row))
            final = common.finalize_row(row, plan, call_id="call-0001", model="test", total_tokens=10)
            self.assertEqual(common.validate_row(final, plan, final=True), [])
            self.assertAlmostEqual(sum(final["soft_labels"]), 1.0, places=6)

    def test_validation_rejects_bad_calibration_reference_and_plan(self):
        plan = common.make_plan(1, seed=3)[0]
        plan["calibration"] = "uncertain"
        plan["option_count"] = 2
        row = good_row(plan)
        row["soft_labels"] = [0.9, 0.1]
        self.assertIn("calibration_not_uncertain", common.validate_row(row, plan))
        row = good_row(plan)
        row["question_stem"] = "According to this benchmark " + row["question_stem"]
        self.assertIn("forbidden_reference_in_stem", common.validate_row(row, plan))
        row = good_row(plan)
        row["domain"] = "unknown"
        self.assertIn("bad_domain", common.validate_row(row, plan))
        self.assertIn("plan_mismatch_domain", common.validate_row(row, plan))

    def test_validation_rejects_extra_plan_fields(self):
        plan = common.make_plan(1, seed=3)[0]
        for field in ("calibration", "option_count"):
            with self.subTest(field=field):
                row = good_row(plan)
                row[field] = plan[field]
                self.assertIn("field_set_mismatch", common.validate_row(row, plan))
                with self.assertRaises(ValueError):
                    common.finalize_row(row, plan, call_id="call-0001", model="test", total_tokens=10)

    def test_prompts_explicitly_forbid_plan_fields_in_output(self):
        plan = common.make_plan(1, seed=3)[0]
        prompt = generate.make_prompt([plan])
        self.assertIn("Do not copy either key into any output row", prompt)
        self.assertIn("Never output option_count, calibration", generate.SYSTEM_PROMPT)
        self.assertIn("expressed only through soft_labels", generate.SYSTEM_PROMPT)

    def test_normalize_labels(self):
        self.assertEqual(common.normalize_labels([2, 1, 1]), [0.5, 0.25, 0.25])
        self.assertAlmostEqual(sum(common.normalize_labels([1, 1, 1, 1, 1, 1, 1])), 1.0, places=6)
        with self.assertRaises(ValueError):
            common.normalize_labels([0, 0])
        with self.assertRaises(ValueError):
            common.normalize_labels([True, 1])


class ExtractionTests(unittest.TestCase):
    def test_extract_answer_ignores_user_plan(self):
        plan = common.make_plan(1)[0]
        answer = [good_row(plan)]
        payload = [
            {"role": "user", "content": [{"type": "text", "text": json.dumps(plan) + " question_stem"}]},
            {"role": "assistant", "content": [{"type": "text", "text": json.dumps(answer)}]},
        ]
        self.assertEqual(common.extract_answer(json.dumps(payload).encode()), answer)

    def test_extract_answer_rejects_ambiguity(self):
        plan = common.make_plan(2)[0:2]
        first = [good_row(plan[0], 0)]
        second = [good_row(plan[1], 1)]
        payload = [
            {"role": "assistant", "content": json.dumps(first)},
            {"role": "assistant", "content": json.dumps(second)},
        ]
        with self.assertRaises(ValueError):
            common.extract_answer(json.dumps(payload).encode())

    def test_export_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "export.json"
            value = {"exit_code": 0, "outcome": "finished", "steps": 1,
                     "usage": {"input_tokens": 5, "output_tokens": 7, "total_tokens": 12},
                     "config": {"active_model": "test"}}
            path.write_text(json.dumps(value))
            self.assertEqual(common.read_export(path)["model"], "test")
            self.assertEqual(common.read_export_usage(path)["total_tokens"], 12)
            path.write_text(json.dumps(value) + " tool_call")
            with self.assertRaises(ValueError):
                common.read_export(path)

    def test_export_usage_rejects_missing_or_inconsistent_components(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "export.json"
            for usage in ({"total_tokens": 12},
                          {"input_tokens": 5, "output_tokens": 8, "total_tokens": 12},
                          {"input_tokens": True, "output_tokens": 7, "total_tokens": 12}):
                with self.subTest(usage=usage):
                    path.write_text(json.dumps({"usage": usage}))
                    with self.assertRaises(ValueError):
                        common.read_export_usage(path)


class ScreeningTests(unittest.TestCase):
    def fake_od_row(self):
        return {
            "id": "synthetic-control",
            "state": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu",
            "question": {
                "type": "choice",
                "instructions": "which careful choice protects alpha beta gamma delta epsilon zeta eta theta",
                "criteria": {
                    "1": "first choice considers alpha beta gamma delta epsilon zeta eta theta",
                    "2": "second choice considers mu kappa lambda iota theta eta zeta epsilon",
                },
            },
            "labels": ["1", "2"], "expected": "1",
        }

    def test_positive_control_and_short_evidence(self):
        row = self.fake_od_row()
        index = common.ODIndex([row])
        self.assertTrue(index.positive_control([row]))
        base, _, targets = common.od_row_fields(row)
        matches, _ = index.match([*base, *targets])
        self.assertEqual(set(matches), set(common.CHANNELS))
        _, alpha = index.match(["x", "y"])
        self.assertLess(alpha, common.INSUFFICIENT_ALPHA)

    def test_dedup_exact_and_shingle(self):
        plan = common.make_plan(1)[0]
        row = good_row(plan, 0)
        row["question_stem"] = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
        index = common.DedupIndex([row])
        self.assertIn("exact_stem", index.match(row))
        variant = dict(row)
        variant["question_stem"] = row["question_stem"] + " additional ending words"
        self.assertIn("stem_shingle", index.match(variant))


class TokenAccountingTests(unittest.TestCase):
    def test_failed_call_preserves_export_usage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(
                out=root, vibe=Path("/fake/vibe"), per_call_max_tokens=24576,
                time_limit=1, dedup_index=common.DedupIndex([]),
            )

            def fake_run(command, **kwargs):
                write_export(root / "calls" / "call-0001", 8917, 16056,
                             exit_code=3, outcome="turn_limit")
                return subprocess.CompletedProcess(command, 3, stdout=b"", stderr=b"stopped")

            with mock.patch.object(generate.subprocess, "run", side_effect=fake_run):
                accepted, report = generate.run_call(
                    args, "call-0001", common.make_plan(1, seed=3)
                )
            self.assertEqual(accepted, [])
            self.assertEqual(report["status"], "rejected")
            self.assertEqual(report["usage"]["total_tokens"], 24973)
            self.assertEqual(report["usage"]["input_tokens"], 8917)
            self.assertEqual(report["usage"]["output_tokens"], 16056)
            self.assertIn("vibe exit 3", report["error"])
            self.assertNotIn("accounting_error", report)

    def test_timeout_preserves_export_usage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(
                out=root, vibe=Path("/fake/vibe"), per_call_max_tokens=24576,
                time_limit=1, dedup_index=common.DedupIndex([]),
            )

            def fake_run(command, **kwargs):
                write_export(root / "calls" / "call-0001", 8917, 16056,
                             exit_code=124, outcome="timeout")
                raise subprocess.TimeoutExpired(
                    command, kwargs["timeout"], output=b"partial", stderr=b"late"
                )

            with mock.patch.object(generate.subprocess, "run", side_effect=fake_run):
                accepted, report = generate.run_call(
                    args, "call-0001", common.make_plan(1, seed=3)
                )
            self.assertEqual(accepted, [])
            self.assertEqual(report["returncode"], 124)
            self.assertEqual(report["usage"]["total_tokens"], 24973)
            self.assertIn("vibe exit 124", report["error"])
            self.assertNotIn("accounting_error", report)

    def test_run_call_exit_mismatch_flags_accounting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(
                out=root, vibe=Path("/fake/vibe"), per_call_max_tokens=24576,
                time_limit=1, dedup_index=common.DedupIndex([]),
            )

            def fake_run(command, **kwargs):
                write_export(root / "calls" / "call-0001", 4, 6,
                             exit_code=3, outcome="turn_limit")
                return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")

            with mock.patch.object(generate.subprocess, "run", side_effect=fake_run):
                accepted, report = generate.run_call(
                    args, "call-0001", common.make_plan(1, seed=3)
                )
            self.assertEqual(accepted, [])
            self.assertEqual(report["status"], "rejected")
            self.assertIn("exit mismatch", report["accounting_error"])
            self.assertFalse((root / "calls" / "call-0001" / "accepted.jsonl").exists())

    def test_missing_failed_call_usage_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(
                out=root, vibe=Path("/fake/vibe"), per_call_max_tokens=24576,
                time_limit=1, dedup_index=common.DedupIndex([]),
            )
            result = subprocess.CompletedProcess(["fake"], 3, stdout=b"", stderr=b"stopped")
            with mock.patch.object(generate.subprocess, "run", return_value=result):
                accepted, report = generate.run_call(
                    args, "call-0001", common.make_plan(1, seed=3)
                )
            self.assertEqual(accepted, [])
            self.assertEqual(report["usage"], {})
            self.assertIn("accounting_error", report)
            self.assertIn("failing closed", report["error"])

    def test_token_cap_precheck_uses_full_reserve(self):
        self.assertIsNone(generate.token_cap_pause(800000, 900000, 65536))
        pause = generate.token_cap_pause(869663, 900000, 65536)
        self.assertEqual(pause["cap_overshoot_tokens"], 0)
        self.assertEqual(pause["cap_headroom_tokens"], 30337)
        exact = generate.token_cap_pause(900000, 900000, 0)
        self.assertEqual(exact["cap_overshoot_tokens"], 0)
        self.assertEqual(exact["cap_headroom_tokens"], 0)

    def test_reserve_includes_observed_input_and_output_overage(self):
        reports = [{
            "call_id": "call-0001",
            "usage": {"input_tokens": 8918, "output_tokens": 27472, "total_tokens": 36390},
        }]
        self.assertEqual(generate.call_reserve([], 24576, 24576), 24576)
        self.assertEqual(generate.call_reserve(reports, 24576, 24576), 36390)
        self.assertEqual(generate.call_reserve(reports, 24576, 65536), 65536)

    def test_excessive_effective_reserve_pauses_for_disposition(self):
        reports = [{
            "call_id": "call-0001",
            "usage": {"input_tokens": 500000, "output_tokens": 500000, "total_tokens": 1000000},
        }]
        reserve = generate.call_reserve(reports, 24576, 65536)
        self.assertEqual(reserve, 1000000)
        pause = generate.token_cap_pause(1000000, 1500000, reserve)
        self.assertEqual(pause["cap_overshoot_tokens"], 0)
        self.assertEqual(pause["cap_headroom_tokens"], 500000)

    def test_token_cap_argument_validation(self):
        generate.validate_token_caps(900000, 24576, 65536)
        for values in ((900000, 24576, 1024), (900000, 0, 65536), (1000, 24576, 65536)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                generate.validate_token_caps(*values)

    def _run_main(self, root: Path, run_call: mock.Mock, *,
                  cap: int = 900000, reserve: int = 65536,
                  target: int = 2, max_calls: int = 2) -> int:
        od = root / "od.jsonl"
        od.write_text("")
        regression = root / "regression.jsonl"
        regression.write_text('{"question_stem":"synthetic","options":[]}\n')
        dedup = root / "dedup.jsonl"
        dedup.write_text(
            '{"question_stem":"synthetic dedup reference","options":["first option","second option"]}\n'
        )
        od_index = mock.Mock()
        od_index.positive_control.return_value = True
        od_index.aggregate.return_value = {}
        argv = [
            "--out", str(root), "--od-jsonl", str(od),
            "--regression-jsonl", str(regression), "--dedup-against", str(dedup),
            "--target-rows", str(target), "--batch-size", "1", "--max-calls", str(max_calls),
            "--max-total-tokens", str(cap), "--per-call-reserve-tokens", str(reserve),
        ]
        with (
            mock.patch.object(generate.common, "ODIndex", return_value=od_index),
            mock.patch.object(generate, "screen_regression", return_value={
                "label": "scale01", "rows": 1, "matched": 0, "insufficient": 0, "channels": {},
            }),
            mock.patch.object(generate, "usage_pct", return_value=38),
            mock.patch.object(generate, "run_call", run_call),
            mock.patch("builtins.print"),
        ):
            return generate.main(argv)

    def _write_complete_call(self, root: Path, input_tokens: int, output_tokens: int) -> None:
        call = root / "calls" / "call-0001"
        call.mkdir(parents=True)
        plan = common.make_plan(1)[0]
        total_tokens = input_tokens + output_tokens
        row = common.finalize_row(
            good_row(plan), plan, call_id="call-0001", model="test", total_tokens=total_tokens
        )
        (call / "accepted.jsonl").write_text(json.dumps(row) + "\n")
        report = {
            "call_id": "call-0001", "status": "completed", "returncode": 0,
            "plan_start_index": 0, "plan_count": 1,
            "rows_total": 1, "rows_accepted": 1, "rows_rejected": 0,
            "usage": {
                "input_tokens": input_tokens, "output_tokens": output_tokens,
                "total_tokens": total_tokens,
            },
        }
        (call / "report.json").write_text(json.dumps(report))
        write_export(call, input_tokens, output_tokens)

    def test_report_export_exit_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_complete_call(root, 4, 6)
            export_path = root / "calls" / "call-0001" / "export" / "export.json"
            export = json.loads(export_path.read_text())
            export["exit_code"] = 3
            export["outcome"] = "turn_limit"
            export_path.write_text(json.dumps(export))
            with self.assertRaisesRegex(RuntimeError, "exit mismatch"):
                generate.load_completed(root, common.make_plan(1))

    def test_report_export_status_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_complete_call(root, 4, 6)
            call = root / "calls" / "call-0001"
            report_path = call / "report.json"
            report = json.loads(report_path.read_text())
            report["returncode"] = 3
            report_path.write_text(json.dumps(report))
            export_path = call / "export" / "export.json"
            export = json.loads(export_path.read_text())
            export["exit_code"] = 3
            export["outcome"] = "turn_limit"
            export_path.write_text(json.dumps(export))
            with self.assertRaisesRegex(RuntimeError, "status mismatch"):
                generate.load_completed(root, common.make_plan(1))

    def test_accepted_row_count_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_complete_call(root, 4, 6)
            report_path = root / "calls" / "call-0001" / "report.json"
            report = json.loads(report_path.read_text())
            report["rows_accepted"] = 0
            report["rows_rejected"] = 1
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(RuntimeError, "accepted row count mismatch"):
                generate.load_completed(root, common.make_plan(1))

    def test_accepted_rows_validate_against_noncontiguous_plan_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            call = root / "calls" / "call-0001"
            call.mkdir(parents=True)
            plan = common.make_plan(3)
            rows = [
                common.finalize_row(good_row(plan[index], index), plan[index],
                                    call_id="call-0001", model="test", total_tokens=10)
                for index in (0, 2)
            ]
            (call / "accepted.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
            report = {
                "call_id": "call-0001", "status": "completed", "returncode": 0,
                "plan_start": plan[0]["row_id"], "plan_start_index": 0, "plan_count": 3,
                "rows_total": 3, "rows_accepted": 2, "rows_rejected": 1,
                "usage": {"input_tokens": 4, "output_tokens": 6, "total_tokens": 10},
            }
            (call / "report.json").write_text(json.dumps(report))
            write_export(call, 4, 6)
            accepted, reports, next_call, next_plan, total = generate.load_completed(root, plan)
            self.assertEqual([row["row_id"] for row in accepted],
                             [plan[0]["row_id"], plan[2]["row_id"]])
            self.assertEqual((next_call, next_plan, total), (2, 3, 10))

    def test_accepted_row_plan_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_complete_call(root, 4, 6)
            rows_path = root / "calls" / "call-0001" / "accepted.jsonl"
            row = json.loads(rows_path.read_text())
            row["domain"] = next(value for value in common.DOMAINS if value != row["domain"])
            rows_path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(RuntimeError, "invalid accepted row"):
                generate.load_completed(root, common.make_plan(1))

    def test_accepted_row_token_provenance_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_complete_call(root, 4, 6)
            rows_path = root / "calls" / "call-0001" / "accepted.jsonl"
            row = json.loads(rows_path.read_text())
            row["provenance"]["call_total_tokens"] = 999
            rows_path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(RuntimeError, "token provenance mismatch"):
                generate.load_completed(root, common.make_plan(1))

    def test_main_complete_over_cap_resume_returns_cap_pause(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_complete_call(root, 500000, 500000)
            run_call = mock.Mock()
            self.assertEqual(self._run_main(root, run_call, target=1, max_calls=1), 4)
            run_call.assert_not_called()
            progress = json.loads((root / "progress.json").read_text())
            self.assertEqual(progress["status"], "paused_token_cap")
            self.assertEqual(progress["accepted_rows"], 1)
            self.assertEqual(progress["total_tokens"], 1000000)
            self.assertEqual(progress["cap_overshoot_tokens"], 100000)

    def test_main_complete_within_cap_resume_returns_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_complete_call(root, 4, 6)
            run_call = mock.Mock()
            self.assertEqual(self._run_main(root, run_call, target=1, max_calls=1), 0)
            run_call.assert_not_called()
            progress = json.loads((root / "progress.json").read_text())
            self.assertEqual(progress["status"], "complete")
            self.assertEqual(progress["total_tokens"], 10)

    def test_main_recovers_export_total_and_launches_no_call_over_cap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            call = root / "calls" / "call-0001"
            call.mkdir(parents=True)
            report = {
                "call_id": "call-0001", "status": "rejected", "returncode": 3,
                "plan_start_index": 0, "plan_count": 1,
                "rows_total": 0, "rows_accepted": 0, "rows_rejected": 0, "usage": {},
            }
            (call / "report.json").write_text(json.dumps(report))
            write_export(call, 300000, 618551, exit_code=3, outcome="turn_limit")
            run_call = mock.Mock()
            self.assertEqual(self._run_main(root, run_call), 4)
            run_call.assert_not_called()
            progress = json.loads((root / "progress.json").read_text())
            self.assertEqual(progress["status"], "paused_token_cap")
            self.assertEqual(progress["total_tokens"], 918551)
            self.assertEqual(progress["input_tokens"], 300000)
            self.assertEqual(progress["output_tokens"], 618551)
            self.assertEqual(progress["cap_overshoot_tokens"], 18551)
            self.assertTrue(progress["accounting_complete"])
            self.assertEqual(progress["recovered_usage_calls"], ["call-0001"])

    def test_main_post_call_actual_usage_pauses_with_overshoot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = {
                "call_id": "call-0001", "status": "completed", "returncode": 0,
                "rows_rejected": 0,
                "usage": {"input_tokens": 300000, "output_tokens": 618551, "total_tokens": 918551},
            }
            run_call = mock.Mock(return_value=([], report))
            self.assertEqual(self._run_main(root, run_call), 4)
            run_call.assert_called_once()
            progress = json.loads((root / "progress.json").read_text())
            self.assertEqual(progress["status"], "paused_token_cap")
            self.assertEqual(progress["total_tokens"], 918551)
            self.assertEqual(progress["cap_overshoot_tokens"], 18551)
            self.assertEqual(progress["completed_calls"], 1)

    def test_main_observed_output_overage_increases_reserve(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = {
                "call_id": "call-0001", "status": "completed", "returncode": 0,
                "rows_rejected": 0,
                "usage": {"input_tokens": 8918, "output_tokens": 27472, "total_tokens": 36390},
            }
            run_call = mock.Mock(return_value=([], report))
            self.assertEqual(self._run_main(root, run_call, cap=70000, reserve=24576), 4)
            run_call.assert_called_once()
            self.assertIsNone(generate.token_cap_pause(36390, 70000, 24576))
            progress = json.loads((root / "progress.json").read_text())
            self.assertEqual(progress["status"], "paused_token_cap")
            self.assertEqual(progress["total_tokens"], 36390)
            self.assertEqual(progress["cap_overshoot_tokens"], 0)
            self.assertEqual(progress["configured_per_call_reserve_tokens"], 24576)
            self.assertEqual(progress["per_call_reserve_tokens"], 36390)
            self.assertEqual(progress["last_call_output_overage_tokens"], 2896)

    def test_main_missing_usage_pauses_accounting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = {
                "call_id": "call-0001", "status": "rejected", "returncode": 3,
                "rows_rejected": 0, "usage": {}, "accounting_error": "missing export",
            }
            run_call = mock.Mock(return_value=([], report))
            self.assertEqual(self._run_main(root, run_call), 6)
            run_call.assert_called_once()
            progress = json.loads((root / "progress.json").read_text())
            self.assertEqual(progress["status"], "paused_accounting")
            self.assertIsNone(progress["total_tokens"])
            self.assertEqual(progress["known_total_tokens"], 0)
            self.assertFalse(progress["accounting_complete"])


class GenerationGuardTests(unittest.TestCase):
    def test_missing_or_empty_regression_jsonl_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(RuntimeError):
                generate.load_regression_rows(root / "missing.jsonl")
            empty = root / "empty.jsonl"
            empty.write_text("")
            with self.assertRaises(RuntimeError):
                generate.load_regression_rows(empty)
            valid = root / "valid.jsonl"
            valid.write_text('{"question_stem":"synthetic","options":[]}\n')
            self.assertEqual(len(generate.load_regression_rows(valid)), 1)

    def test_missing_or_empty_dedup_reference_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(RuntimeError):
                generate.load_dedup_rows([root / "missing.jsonl"])
            empty = root / "empty.jsonl"
            empty.write_text("")
            with self.assertRaises(RuntimeError):
                generate.load_dedup_rows([empty])
            valid = root / "valid.jsonl"
            valid.write_text('{"question_stem":"synthetic","options":[]}\n')
            self.assertEqual(len(generate.load_dedup_rows([valid])), 1)

    def test_hard_usage_cap_never_exceeds_sixty(self):
        generate.validate_usage_caps(58, 60)
        generate.validate_usage_caps(50, 55)
        for pause, hard in ((58, 61), (60, 60), (0, 60), (59, 50)):
            with self.assertRaises(ValueError):
                generate.validate_usage_caps(pause, hard)


class ResumeTests(unittest.TestCase):
    def test_completed_call_resume_and_atomic_progress(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            call = root / "calls" / "call-0001"
            call.mkdir(parents=True)
            plan = common.make_plan(2)
            rows = [common.finalize_row(good_row(p, i), p, call_id="call-0001", model="test", total_tokens=10)
                    for i, p in enumerate(plan)]
            (call / "accepted.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            report = {"status": "completed", "returncode": 0,
                      "plan_start_index": 0, "plan_count": 2,
                      "rows_total": 2, "rows_accepted": 2, "rows_rejected": 0,
                      "usage": {"input_tokens": 4, "output_tokens": 6, "total_tokens": 10}}
            (call / "report.json").write_text(json.dumps(report))
            write_export(call, 4, 6)
            accepted, reports, next_call, next_plan, total = generate.load_completed(root)
            self.assertEqual((len(accepted), len(reports), next_call, next_plan, total), (2, 1, 2, 2, 10))
            generate.write_json(root / "progress.json", {"value": 1})
            generate.write_json(root / "progress.json", {"value": 2})
            self.assertEqual(json.loads((root / "progress.json").read_text())["value"], 2)

    def test_missing_export_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            call = root / "calls" / "call-0001"
            call.mkdir(parents=True)
            report = {"status": "rejected", "plan_start_index": 0, "plan_count": 1, "usage": {}}
            (call / "report.json").write_text(json.dumps(report))
            with self.assertRaises(RuntimeError):
                generate.load_completed(root)

    def test_orphaned_export_with_missing_or_invalid_report_fails_closed(self):
        for report_text in (None, "{not-json"):
            with self.subTest(report_text=report_text), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                call = root / "calls" / "call-0001"
                call.mkdir(parents=True)
                if report_text is not None:
                    (call / "report.json").write_text(report_text)
                write_export(call, 8917, 16056, exit_code=3, outcome="turn_limit")
                with self.assertRaises(RuntimeError):
                    generate.load_completed(root)
                self.assertTrue(call.exists())

    def test_inconsistent_export_fails_closed_on_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            call = root / "calls" / "call-0001"
            call.mkdir(parents=True)
            report = {"status": "rejected", "plan_start_index": 0, "plan_count": 1, "usage": {}}
            (call / "report.json").write_text(json.dumps(report))
            export = call / "export"
            export.mkdir()
            (export / "export.json").write_text(json.dumps({
                "usage": {"input_tokens": 5, "output_tokens": 8, "total_tokens": 12},
            }))
            with self.assertRaises(RuntimeError):
                generate.load_completed(root)

    def test_conflicting_report_export_usage_fails_closed_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            call = root / "calls" / "call-0001"
            call.mkdir(parents=True)
            report = {
                "status": "completed", "returncode": 0,
                "plan_start_index": 0, "plan_count": 1,
                "rows_total": 1, "rows_accepted": 0, "rows_rejected": 1,
                "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
            }
            report_path = call / "report.json"
            report_text = json.dumps(report)
            report_path.write_text(report_text)
            write_export(call, 4, 6)
            with self.assertRaisesRegex(RuntimeError, "usage mismatch"):
                generate.load_completed(root)
            self.assertEqual(report_path.read_text(), report_text)

    def test_empty_report_usage_recovers_from_export_with_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            call = root / "calls" / "call-0015"
            call.mkdir(parents=True)
            report = {"status": "rejected", "returncode": 3,
                      "plan_start_index": 14, "plan_count": 64,
                      "rows_total": 0, "rows_accepted": 0, "rows_rejected": 0, "usage": {}}
            report_path = call / "report.json"
            report_text = json.dumps(report)
            report_path.write_text(report_text)
            write_export(call, 8917, 16056, exit_code=3, outcome="turn_limit")
            accepted, reports, next_call, next_plan, total = generate.load_completed(root)
            self.assertEqual((accepted, next_call, next_plan, total), ([], 16, 78, 24973))
            self.assertTrue(reports[0]["accounting_recovered_from_export"])
            self.assertEqual(report_path.read_text(), report_text)


class BinaryBuildTests(unittest.TestCase):
    def test_synthetic_end_to_end_build(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = common.make_plan(10, seed=19)
            rows = [common.finalize_row(good_row(p, i), p, call_id="call-0001", model="test", total_tokens=10)
                    for i, p in enumerate(plan)]
            rows_path = root / "rows.jsonl"
            rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            entries = [build_data.convert_row(row, i) for i, row in enumerate(rows)]
            vocab = build_data.fmt.build_vocab(
                [entry["item"] for entry in entries], include_option_roles=True)
            roles = build_data.fmt.build_option_roles(vocab)
            vocab_path = root / "vocab.json"
            vocab_bytes = json.dumps(vocab, sort_keys=True).encode()
            vocab_path.write_bytes(vocab_bytes)
            vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
            role_sha = roles["role_image_sha256"]
            base_meta = {
                "vocab_sha256": vocab_sha, "role_image_sha256": role_sha,
                "checkpoint_identity_sha256": build_data.checkpoint_identity(role_sha, vocab_sha),
                "option_roles": roles, "tokenizer": {"name": "unit-test"},
            }
            base_meta_path = root / "base-meta.json"
            base_meta_path.write_text(json.dumps(base_meta))
            out = root / "pack"
            args = argparse.Namespace(
                rows=[rows_path], out=out, vocab=vocab_path, base_meta=base_meta_path,
                max_seq_len=256, seed=42, all_train=False, no_dedup=False,
            )
            report = build_data.build_pack(args)
            self.assertEqual(report["split_rows"], {"train": 8, "val": 1, "test": 1})
            self.assertEqual(report["dedup"]["dropped"], 0)
            self.assertFalse((out / "manifest.json").exists())
            self.assertEqual(out.stat().st_mode & 0o777, 0o700)
            for path in out.iterdir():
                self.assertEqual(path.stat().st_mode & 0o777, 0o600, path)
            meta = json.loads((out / "meta.json").read_text())
            self.assertEqual(meta["num_examples"], 10)
            self.assertEqual(meta["num_train"], 8)
            build_data.fmt.validate_metadata(meta, build_data.fmt.load_vocab_json(out / "vocab.json"))


class MergeTests(unittest.TestCase):
    def write_phase(self, root: Path, name: str, ids: list[str], offset: float = 0.0) -> Path:
        phase = root / name
        phase.mkdir()
        predictions = [{"id": row_id, "probs": [0.6 + offset, 0.4 - offset]} for row_id in ids]
        positions = [{"id": row_id, "position_probs": [0.6 + offset, 0.4 - offset]} for row_id in ids]
        (phase / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in predictions))
        (phase / "position_probs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in positions))
        return phase

    def write_items(self, root: Path, name: str, ids: list[str]) -> Path:
        path = root / name
        path.write_text("".join(json.dumps({"id": row_id}) + "\n" for row_id in ids))
        return path

    def test_merge_and_control_tamper_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline_items = self.write_items(root, "baseline.jsonl", ["a", "b", "c"])
            overt_items = self.write_items(root, "overt.jsonl", ["a", "d"])
            rga_items = self.write_items(root, "rga.jsonl", ["e"])
            rgb_items = self.write_items(root, "rgb.jsonl", ["f"])
            baseline = self.write_phase(root, "baseline", ["a", "b", "c"])
            overt = self.write_phase(root, "overt", ["a", "d"])
            rga = self.write_phase(root, "rga", ["e"])
            rgb = self.write_phase(root, "rgb", ["f"])
            plan = {"overt": {"index_role": ["control_choice", "over_t"]}}
            source = [{"id": row_id} for row_id in ("a", "b", "c", "d", "e", "f")]
            expected = {"baseline": 3, "overt": 2, "controls": 1, "over_t": 1,
                        "recovered": 3, "total": 6}
            result = merge_eval.merge_phase_data(
                source, baseline_items, overt_items, rga_items, rgb_items, plan,
                baseline, overt, rga, rgb, expected=expected)
            self.assertEqual(set(result["merged"]), {row["id"] for row in source})
            self.assertEqual(result["control_max_diff"], 0.0)
            tampered = self.write_phase(root, "tampered", ["a", "d"], offset=0.1)
            with self.assertRaises(ValueError):
                merge_eval.merge_phase_data(
                    source, baseline_items, overt_items, rga_items, rgb_items, plan,
                    baseline, tampered, rga, rgb, expected=expected)


class EvalItemTests(unittest.TestCase):
    def test_reconstruct_items_compact_and_ordered(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [{"id": "a", "value": 1}, {"id": "b", "value": 2}, {"id": "c", "value": 3}]
            source = root / "source.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            probs = root / "probs.jsonl"
            probs.write_text('{"id":"a"}\n{"id":"c"}\n')
            out = root / "items.jsonl"
            result = eval_data.reconstruct_items(source, probs, out)
            self.assertEqual(result["rows"], 2)
            self.assertEqual(out.read_bytes(), b'{"id":"a","value":1}\n{"id":"c","value":3}\n')


if __name__ == "__main__":
    unittest.main()
