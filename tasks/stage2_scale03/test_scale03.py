#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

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
                     "usage": {"total_tokens": 12}, "config": {"active_model": "test"}}
            path.write_text(json.dumps(value))
            self.assertEqual(common.read_export(path)["model"], "test")
            path.write_text(json.dumps(value) + " tool_call")
            with self.assertRaises(ValueError):
                common.read_export(path)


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
            report = {"status": "completed", "plan_start_index": 0, "plan_count": 2,
                      "usage": {"total_tokens": 10}}
            (call / "report.json").write_text(json.dumps(report))
            accepted, reports, next_call, next_plan, total = generate.load_completed(root)
            self.assertEqual((len(accepted), len(reports), next_call, next_plan, total), (2, 1, 2, 2, 10))
            generate.write_json(root / "progress.json", {"value": 1})
            generate.write_json(root / "progress.json", {"value": 2})
            self.assertEqual(json.loads((root / "progress.json").read_text())["value"], 2)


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
