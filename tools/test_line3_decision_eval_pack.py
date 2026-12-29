#!/usr/bin/env python3
"""Hermetic CPU tests for the Line-3 Stage-2 decision eval pack.

No real OD rows are read. The only score.py invocation is through the pinned
score driver on synthetic items + synthetic known-answer position probs.
Native loader tests use synthetic items encoded with the real V16645 vocab /
role / tokenizer, never real OD content. NO GPU/Modal/submit.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C
import line3_decision_eval_pack as D
import line3_synthetic_fixture as F

fmt, fnl, adapter_mod, ADAPTER_DIR = C.load_formatter(WORKTREE, verify_pins=True)
PACK = TOOLS_DIR / "line3_decision_eval_pack.py"
FIXTURE = TOOLS_DIR / "line3_synthetic_fixture.py"
LOADER_SRC = TOOLS_DIR / "line3_decision_eval_loader.cpp"
INFER_HOST_SRC = TOOLS_DIR / "line3_decision_infer_host.cpp"
SCORE_DRIVER = TOOLS_DIR / "line3_score_driver.py"
CANONICAL_EMITTER = Path(
    "/home/carlid/dev/m5-rig/wt/pod-data-scale/tools/line3_stage2_a1_emit.py")


def run_python(script: Path, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), *args],
                          capture_output=True, text=True, cwd=str(WORKTREE))


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    os.chmod(path, 0o600)


class DecisionPackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="l3-decision-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.fixture = self.tmp / "fixture"
        result = run_python(FIXTURE, ["--out-dir", str(self.fixture),
                                     "--items", "12", "--seed", "20261229",
                                     "--trained-max-t", "64"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.items_path = self.fixture / "items.jsonl"
        self.vocab_path = self.fixture / "vocab.json"
        self.arm_meta_path = self.fixture / "arm_meta.json"

    def build(self, name: str = "pack", items: Path | None = None,
              extra: list[str] | None = None) -> subprocess.CompletedProcess:
        return run_python(PACK, [
            "--synthetic", "--items", str(items or self.items_path),
            "--vocab", str(self.vocab_path), "--arm-meta", str(self.arm_meta_path),
            "--word-level", "--out-dir", str(self.tmp / name),
            "--report", str(self.tmp / f"{name}_report.json"),
            *(extra or [])])

    def test_01_happy_path_contract_census_and_modes(self) -> None:
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        pack = self.tmp / "pack"
        report_path = self.tmp / "pack_report.json"
        report = json.loads(report_path.read_text())
        self.assertEqual(summary["verdict"], "PASS__DECISION_PACK_BUILT_AND_VERIFIED")
        self.assertEqual(sorted(os.listdir(pack)),
                         ["meta.json", "odreal_k.bin", "odreal_len.bin",
                          "odreal_tokens.bin", "vocab.json"])
        self.assertEqual(mode(pack), 0o700)
        for path in pack.iterdir():
            self.assertEqual(mode(path), 0o600, path.name)
        self.assertEqual(mode(report_path), 0o600)
        meta = json.loads((pack / "meta.json").read_text())
        self.assertEqual(meta["lm_mode_required"], 0)
        self.assertEqual(meta["a1_pool_required"], 1)
        self.assertIs(meta["eval_only"], True)
        self.assertEqual(meta["max_seq_len"], report["eval_T"])
        self.assertEqual(meta["num_examples"], 12)
        self.assertEqual(meta["num_train"], 0)
        self.assertEqual(meta["num_val"], 12)
        self.assertTrue(fmt.validate_metadata(
            meta, fmt.load_vocab_json(pack / "vocab.json"), meta["k_max"]))
        self.assertNotIn("odreal_target.bin", os.listdir(pack))
        self.assertNotIn("odreal_outcome.bin", os.listdir(pack))
        lens = struct.unpack("<12i", (pack / "odreal_len.bin").read_bytes())
        ks = struct.unpack("<12i", (pack / "odreal_k.bin").read_bytes())
        self.assertEqual(max(lens), report["eval_T"])
        self.assertEqual(sum(ks), report["census"]["option_probability_values_sum_k"])
        self.assertEqual(sum(lens), report["census"]["valid_tokens"])
        self.assertEqual(report["census"]["qtype_census"],
                         {"choice": 4, "noul": 4, "score": 4})
        replay = report["verification"]["parse_adapter_replay"]
        self.assertEqual(replay["strict_examples"], 12)
        self.assertEqual(replay["parse_infer_examples"], 12)
        self.assertEqual(replay["adapter_examples"], 12)
        gold_log = D.make_synthetic_infer_log(
            list(lens), list(ks), items=read_jsonl(self.items_path))
        self.assertEqual(replay["infer_log_sha256"],
                         hashlib.sha256(gold_log.encode()).hexdigest())
        self.assertFalse(replay["model_forward_executed"])
        self.assertFalse(replay["score_py_invoked"])
        self.assertFalse(report["authority"]["submit_authorized"])
        self.assertFalse(report["authority"]["gpu_used"])
        self.assertFalse(report["authority"]["modal_used"])

    def test_02_explicit_T_must_equal_derived_strict_longest(self) -> None:
        first = self.build("pack_a")
        self.assertEqual(first.returncode, 0, first.stderr)
        eval_t = json.loads(first.stdout)["eval_T"]
        match = self.build("pack_match", extra=["--eval-T", str(eval_t)])
        self.assertEqual(match.returncode, 0, match.stderr)
        for name, bad_t in (("pack_low", eval_t - 1), ("pack_high", eval_t + 1)):
            with self.subTest(name=name):
                result = self.build(name, extra=["--eval-T", str(bad_t)])
                self.assertEqual(result.returncode, 2)
                self.assertIn("eval_T_not_strict_longest", result.stderr)
                self.assertFalse((self.tmp / name).exists())
                self.assertFalse((self.tmp / f"{name}_report.json").exists())

    def test_03_oexcl_preserves_existing_pack_and_report(self) -> None:
        first = self.build()
        self.assertEqual(first.returncode, 0, first.stderr)
        report_path = self.tmp / "pack_report.json"
        before_report = report_path.read_bytes()
        before_files = {p.name: p.read_bytes() for p in (self.tmp / "pack").iterdir()}
        second = self.build()
        self.assertEqual(second.returncode, 2)
        self.assertIn("O_EXCL", second.stderr)
        self.assertEqual(report_path.read_bytes(), before_report)
        self.assertEqual({p.name: p.read_bytes() for p in (self.tmp / "pack").iterdir()},
                         before_files)

    def test_04_adapter_mapping_tamper_fails_before_write(self) -> None:
        items = read_jsonl(self.items_path)
        choice_index = next(i for i, item in enumerate(items)
                            if item["question"]["type"] == "choice")
        labels = items[choice_index]["labels"]
        labels[0], labels[1] = labels[1], labels[0]
        tampered = self.tmp / "tampered_items.jsonl"
        write_jsonl(tampered, items)
        result = self.build("pack_tampered", items=tampered)
        self.assertEqual(result.returncode, 2)
        self.assertIn("choice_score_label_mapping", result.stderr)
        self.assertFalse((self.tmp / "pack_tampered").exists())
        self.assertFalse((self.tmp / "pack_tampered_report.json").exists())

    def test_05_synthetic_parse_adapter_score_py_known_answer(self) -> None:
        C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py pre-test")
        built = self.build("pack_score")
        self.assertEqual(built.returncode, 0, built.stderr)
        pack = self.tmp / "pack_score"
        items = read_jsonl(self.items_path)
        n = len(items)
        lens = struct.unpack(f"<{n}i", (pack / "odreal_len.bin").read_bytes())
        ks = struct.unpack(f"<{n}i", (pack / "odreal_k.bin").read_bytes())
        log = self.tmp / "synthetic_infer.log"
        log.write_text(D.make_synthetic_infer_log(list(lens), list(ks), items=items),
                       encoding="utf-8")
        os.chmod(log, 0o600)
        positions = self.tmp / "positions.jsonl"
        parsed = run_python(ADAPTER_DIR / "parse_infer.py", [
            "--infer-output", str(log), "--items", str(self.items_path),
            "--out", str(positions)])
        self.assertEqual(parsed.returncode, 0, parsed.stderr)
        predictions = self.tmp / "predictions.jsonl"
        adapted = run_python(ADAPTER_DIR / "adapter.py", [
            "--items", str(self.items_path), "--probs", str(positions),
            "--out", str(predictions)])
        self.assertEqual(adapted.returncode, 0, adapted.stderr)
        position_rows = read_jsonl(positions)
        prediction_rows = read_jsonl(predictions)
        self.assertEqual(len(position_rows), n)
        self.assertEqual(len(prediction_rows), n)
        for index, (item, position, row) in enumerate(
                zip(items, position_rows, prediction_rows)):
            self.assertEqual(row["id"], item["id"])
            self.assertEqual(set(row["probs"]), set(item["labels"]))
            self.assertAlmostEqual(sum(row["probs"].values()), 1.0, places=12)
            gold = D.gold_position(item, index)
            self.assertEqual(max(range(len(position["position_probs"])),
                                 key=lambda pos: position["position_probs"][pos]), gold)
            expected_label = str(item["expected"])
            self.assertEqual(max(row["probs"], key=row["probs"].get), expected_label)
        score_report = self.tmp / "score_report.json"
        scored = run_python(SCORE_DRIVER, [
            "--predictions", str(predictions), "--data", str(self.items_path),
            "--report", str(score_report), "--evidence-class", "synthetic",
            "--label", "SYNTHETIC_KNOWN_ANSWER"])
        self.assertEqual(scored.returncode, 0, scored.stderr)
        score = json.loads(scored.stdout)
        self.assertEqual(score["verdict"], "PASS__SCORED")
        self.assertEqual(score["items"], n)
        self.assertEqual(score["predicted"], n)
        self.assertGreater(score["intelligence"], 0.0)
        self.assertGreater(score["capability"], 0.0)
        self.assertTrue(json.loads(score_report.read_text())["score_py_unmodified_verified"])
        C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py post-test")
        for path in (log, positions, predictions, score_report):
            self.assertNotIn("jb16-", path.read_text())

    def test_06_colab_render_and_do_not_submit_plan(self) -> None:
        built = self.build("pack_plan")
        self.assertEqual(built.returncode, 0, built.stderr)
        report_path = self.tmp / "pack_plan_report.json"
        report = json.loads(report_path.read_text())
        render = D.render_colab_preflight(WORKTREE, report["eval_T"], "odreal")
        self.assertTrue(render["required_markers_present"])
        self.assertTrue(render["lm_gold_eval_absent"])
        self.assertTrue(render["train_absent"])
        self.assertIn("parser_and_render_only", render["mode"])
        plan = D.build_argv_plan(
            WORKTREE, {"head": "0" * 40, "tree": "1" * 40, "dirty": ""},
            self.tmp / "pack_plan", report_path, "2" * 64, "odreal",
            report["eval_T"], report["census"],
            report["pack_files"], {"marker": "synthetic-test-loader"}, render,
            self.items_path, report["trained_max_T"])
        self.assertTrue(plan["status"].startswith("DO NOT SUBMIT"))
        self.assertFalse(plan["authority"]["submit_authorized"])
        self.assertFalse(plan["authority"]["retry_authorized"])
        self.assertFalse(plan["authority"]["stage1_lm_checkpoint_accepted_for_stage2"])
        self.assertFalse(plan["authority"]["train_eval_a1_pool_mapping_confirmed"])
        self.assertFalse(plan["readout_mapping"]["confirmed"])
        self.assertIn("strict_collect_eval_only_argv_template", plan["argv"])
        self.assertEqual(set(plan["pack"]["data_manifest_template"]["files"]),
                         {f"data/{name}" for name in report["pack_files"]})
        extra = plan["argv"]["pool_extra_argv"]
        for flag in ("--infer", "--eval-only", "--strict-seq-len", "--a1-pool",
                     "--compute-dtype fp32"):
            self.assertIn(flag, extra)
        self.assertNotIn("--lm-gold-eval", extra)
        self.assertIn(f"--seq-len {report['eval_T']}", extra)
        self.assertIn("<LEAD-GO:seed>", extra)
        self.assertIn("--checkpoint checkpoint.bin", extra)
        self.assertNotIn("<LEAD-GO:local-stage2-decision-checkpoint>", extra)
        self.assertEqual(plan["expected_checkpoint_at_future_go"]["staging_path_literal"],
                         "checkpoint.bin")
        self.assertEqual(plan["expected_markers"]["loaded_checkpoint"],
                         "loaded checkpoint: checkpoint.bin")
        self.assertEqual(plan["expected_markers"]["remote_exit_any_of"],
                         ["REMOTE_EXIT_CODE=0", "REMOTE EXIT: 0"])
        self.assertEqual(plan["expected_checkpoint_at_future_go"]["num_params_derived_by_native_layout"],
                         D.DECISION_NUM_PARAMS)
        self.assertEqual(plan["expected_checkpoint_at_future_go"]["file_bytes_derived"],
                         92 + 4 * D.DECISION_NUM_PARAMS)
        self.assertEqual(plan["expected_markers"]["score_items_and_predicted"], 12)
        out = self.tmp / "argv_plan.json"
        C.write_json_600_oxcl(out, plan)
        self.assertEqual(mode(out), 0o600)
        self.assertIn("DO NOT SUBMIT", out.read_text())

    def test_07_real_mode_rejects_supplied_probe_binaries(self) -> None:
        result = run_python(PACK, [
            "--eval-T", "1752", "--out-dir", str(self.tmp / "real-pack"),
            "--report", str(self.tmp / "real-report.json"),
            "--argv-plan", str(self.tmp / "real-argv.json"),
            "--loader-probe-src", "tools/line3_decision_eval_loader.cpp",
            "--loader-probe-bin", "/bin/false",
            "--infer-host-src", "tools/line3_decision_infer_host.cpp",
            "--lm-reference-pack", "unused", "--lm-reference-report", "unused"])
        self.assertEqual(result.returncode, 2)
        self.assertIn("real_mode_compiles_probes_from_source", result.stderr)
        self.assertFalse((self.tmp / "real-pack").exists())
        self.assertFalse((self.tmp / "real-report.json").exists())
        self.assertFalse((self.tmp / "real-argv.json").exists())

    def test_08_real_mode_source_only_passes_probe_pair_gate(self) -> None:
        out_dir = self.tmp / "real-source-only-pack"
        report = self.tmp / "real-source-only-report.json"
        argv_plan = self.tmp / "real-source-only-argv.json"
        missing_items = self.tmp / "deliberately-missing-items.jsonl"
        args = D.build_arg_parser().parse_args([
            "--eval-T", "1752", "--items", str(missing_items),
            "--items-sha256", "f2882f267eb2149c0cf40cec00bc1fb002fd2b9118953c9e5490514b678ab690",
            "--out-dir", str(out_dir), "--report", str(report),
            "--argv-plan", str(argv_plan),
            "--loader-probe-src", "tools/line3_decision_eval_loader.cpp",
            "--infer-host-src", "tools/line3_decision_infer_host.cpp",
            "--lm-reference-pack", "unused", "--lm-reference-report", "unused"])
        clean_git = {"head": "0" * 40, "tree": "1" * 40, "dirty": ""}
        with mock.patch.object(D, "_git_state", return_value=clean_git):
            with self.assertRaises(C.Line3EvalError) as caught:
                D.run(args)
        self.assertIn("canonical items", str(caught.exception))
        self.assertFalse(out_dir.exists())
        self.assertFalse(report.exists())
        self.assertFalse(argv_plan.exists())

    def test_09_a1_pool0_additive_pack_render_and_plan(self) -> None:
        pooled = self.build("pool1")
        legacy = self.build("pool0", extra=["--a1-pool", "0"])
        self.assertEqual(pooled.returncode, 0, pooled.stderr)
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        self.assertEqual(json.loads(legacy.stdout)["a1_pool"], 0)
        pooled_pack = self.tmp / "pool1"
        legacy_pack = self.tmp / "pool0"
        for name in ("odreal_tokens.bin", "odreal_len.bin", "odreal_k.bin", "vocab.json"):
            self.assertEqual((pooled_pack / name).read_bytes(),
                             (legacy_pack / name).read_bytes(), name)
        pooled_meta = json.loads((pooled_pack / "meta.json").read_text())
        legacy_meta = json.loads((legacy_pack / "meta.json").read_text())
        delta = {key: (pooled_meta.get(key), legacy_meta.get(key))
                 for key in set(pooled_meta) | set(legacy_meta)
                 if pooled_meta.get(key) != legacy_meta.get(key)}
        self.assertEqual(delta, {"a1_pool_required": (1, 0)})
        report_path = self.tmp / "pool0_report.json"
        report = json.loads(report_path.read_text())
        self.assertEqual(report["identity"]["a1_pool"], 0)
        self.assertFalse(report["authority"]["train_eval_a1_pool_mapping_confirmed"])
        render = D.render_colab_preflight(
            WORKTREE, report["eval_T"], "odreal", a1_pool=0)
        self.assertTrue(render["required_markers_present"])
        for template in render["templates_at_dummy_values"].values():
            self.assertNotIn("--a1-pool", template)
        ruling = {"path": "synthetic-test-ruling", "sha256": "0" * 64,
                  "mapping_confirmed": True}
        plan = D.build_argv_plan(
            WORKTREE, {"head": "0" * 40, "tree": "1" * 40, "dirty": "synthetic"},
            legacy_pack, report_path, "2" * 64, "odreal",
            report["eval_T"], report["census"], report["pack_files"],
            {"marker": "synthetic-test-loader"}, render,
            self.items_path, report["trained_max_T"], a1_pool=0,
            a1_pool_ruling=ruling, mapping_confirmed=True)
        self.assertTrue(plan["authority"]["train_eval_a1_pool_mapping_confirmed"])
        self.assertTrue(plan["readout_mapping"]["confirmed"])
        self.assertEqual(plan["readout_mapping"]["eval_a1_pool"], 0)
        self.assertIsNone(plan["readout_mapping"]["infer_flag"])
        self.assertFalse(plan["authority"]["submit_authorized"])
        for key in ("pool_extra_argv", "remote_infer_argv", "colab_direct_wrapper_argv"):
            self.assertNotIn("--a1-pool", plan["argv"][key])
        collector = plan["argv"]["strict_collect_eval_only_argv_template"]
        index = collector.index("--expected-a1-pool")
        self.assertEqual(collector[index + 1], "0")
        self.assertEqual(plan["expected_markers"]["a1_pool"], "a1_pool=0")
        self.assertFalse(any("lead resolves train/eval" in gate
                             for gate in plan["remaining_gates"]))

    def test_10_real_a1_pool0_requires_additive_inputs(self) -> None:
        out_dir = self.tmp / "real-pool0"
        report = self.tmp / "real-pool0-report.json"
        argv_plan = self.tmp / "real-pool0-argv.json"
        result = run_python(PACK, [
            "--eval-T", "1752", "--a1-pool", "0",
            "--out-dir", str(out_dir), "--report", str(report),
            "--argv-plan", str(argv_plan),
            "--loader-probe-src", "tools/line3_decision_eval_loader.cpp",
            "--infer-host-src", "tools/line3_decision_infer_host.cpp",
            "--lm-reference-pack", "unused", "--lm-reference-report", "unused"])
        self.assertEqual(result.returncode, 2)
        self.assertIn("real_a1_pool0_requires_ruling_emitter_and_t1009z_refs",
                      result.stderr)
        self.assertFalse(out_dir.exists())
        self.assertFalse(report.exists())
        self.assertFalse(argv_plan.exists())
        synthetic = self.build("pool0-real-arg", extra=[
            "--a1-pool", "0", "--a1-pool-ruling", "synthetic-not-allowed"])
        self.assertEqual(synthetic.returncode, 2)
        self.assertIn("real_only_verification_arg_in_synthetic_mode", synthetic.stderr)
        self.assertFalse((self.tmp / "pool0-real-arg").exists())

    def test_11_a1_pool0_ruling_validation(self) -> None:
        ruling = self.tmp / "ruling.md"
        ruling.write_text(
            "CANONICAL_A1_POOL_0_FOR_TRAIN_AND_EVAL\n"
            "a1_pool_required=0\n"
            "collect_eval_only.py --expected-a1-pool 0\n"
            "DO-NOT-USE for this Stage-2 run\n"
            "CPU-only ruling; no GPU submit\n"
            "No official eval GPU job is authorized\n", encoding="utf-8")
        os.chmod(ruling, 0o600)
        digest = hashlib.sha256(ruling.read_bytes()).hexdigest()
        with mock.patch.object(D, "A1_POOL0_RULING_SHA256", digest):
            verified = D.verify_a1_pool0_ruling(ruling, digest)
            self.assertTrue(verified["mapping_confirmed"])
            self.assertEqual(verified["sha256"], digest)
            ruling.write_text(ruling.read_text() + "tamper\n", encoding="utf-8")
            os.chmod(ruling, 0o600)
            with self.assertRaises(C.Line3EvalError):
                D.verify_a1_pool0_ruling(ruling, digest)
        ruling.write_text("CANONICAL_A1_POOL_0_FOR_TRAIN_AND_EVAL\n", encoding="utf-8")
        os.chmod(ruling, 0o600)
        changed = hashlib.sha256(ruling.read_bytes()).hexdigest()
        with mock.patch.object(D, "A1_POOL0_RULING_SHA256", changed):
            with self.assertRaises(D.DecisionPackError) as caught:
                D.verify_a1_pool0_ruling(ruling, changed)
        self.assertIn("a1_pool0_ruling_marker_mismatch", str(caught.exception))
        with self.assertRaises(D.DecisionPackError) as caught:
            D.verify_a1_pool0_ruling(ruling, digest)
        self.assertIn("a1_pool0_ruling_sha256_not_pinned", str(caught.exception))

    def test_12_t1009z_cross_check_delta_and_tamper_guards(self) -> None:
        self.assertEqual(self.build("reference-pool1").returncode, 0)
        self.assertEqual(self.build("additive-pool0", extra=[
            "--a1-pool", "0"]).returncode, 0)
        reference = self.tmp / "reference-pool1"
        additive = self.tmp / "additive-pool0"
        head = "0" * 40
        report_obj = {
            "identity": {"head": head}, "pack_dir": str(reference),
            "pack_files": {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                           for path in reference.iterdir()}}
        report_path = self.tmp / "reference-report.json"
        report_sha = C.write_json_600_oxcl(report_path, report_obj)
        plan_obj = {
            "generated_by": {"head": head},
            "pack": {"path": str(reference), "report_sha256": report_sha},
            "readout_mapping": {"eval_a1_pool": 1},
            "argv": {"pool_extra_argv": "--infer --a1-pool"}}
        argv_path = self.tmp / "reference-argv.json"
        argv_sha = C.write_json_600_oxcl(argv_path, plan_obj)
        with mock.patch.multiple(D, T1009Z_HEAD=head,
                                 T1009Z_REPORT_SHA256=report_sha,
                                 T1009Z_ARGV_SHA256=argv_sha):
            checked = D.cross_check_t1009z(
                reference, report_path, argv_path, additive, "odreal")
            self.assertTrue(checked["token_len_k_vocab_byte_identical"])
            self.assertEqual(checked["meta_delta"], {
                "a1_pool_required": {"t1009z": 1, "additive": 0}})
            meta_path = additive / "meta.json"
            original_meta = meta_path.read_bytes()
            meta = json.loads(original_meta)
            meta["unexpected"] = True
            meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
            os.chmod(meta_path, 0o600)
            with self.assertRaises(D.DecisionPackError) as caught:
                D.cross_check_t1009z(reference, report_path, argv_path, additive, "odreal")
            self.assertIn("t1009z_meta_delta_mismatch", str(caught.exception))
            meta_path.write_bytes(original_meta)
            os.chmod(meta_path, 0o600)
            tokens_path = additive / "odreal_tokens.bin"
            tokens = bytearray(tokens_path.read_bytes())
            tokens[0] ^= 1
            tokens_path.write_bytes(tokens)
            os.chmod(tokens_path, 0o600)
            with self.assertRaises(D.DecisionPackError) as caught:
                D.cross_check_t1009z(reference, report_path, argv_path, additive, "odreal")
            self.assertIn("t1009z_byte_mismatch", str(caught.exception))

    def test_13_real_ruling_and_items_sha_are_pinned(self) -> None:
        ruling = Path(
            "/home/carlid/dev/m5-rig/private/lead-line3-stage2-run-20261229"
            "/EVAL-READOUT-MAPPING-RULING.md")
        verified = D.verify_a1_pool0_ruling(ruling, D.A1_POOL0_RULING_SHA256)
        self.assertTrue(verified["mapping_confirmed"])
        out_dir = self.tmp / "nonpinned-items-pack"
        report = self.tmp / "nonpinned-items-report.json"
        argv_plan = self.tmp / "nonpinned-items-argv.json"
        args = D.build_arg_parser().parse_args([
            "--eval-T", "1752", "--items", str(self.tmp / "missing-items.jsonl"),
            "--items-sha256", "0" * 64,
            "--out-dir", str(out_dir), "--report", str(report),
            "--argv-plan", str(argv_plan),
            "--loader-probe-src", "tools/line3_decision_eval_loader.cpp",
            "--infer-host-src", "tools/line3_decision_infer_host.cpp",
            "--lm-reference-pack", "unused", "--lm-reference-report", "unused"])
        clean_git = {"head": "0" * 40, "tree": "1" * 40, "dirty": ""}
        with mock.patch.object(D, "_git_state", return_value=clean_git):
            with self.assertRaises(D.DecisionPackError) as caught:
                D.run(args)
        self.assertIn("canonical_items_sha256_not_pinned", str(caught.exception))
        self.assertFalse(out_dir.exists())
        self.assertFalse(report.exists())
        self.assertFalse(argv_plan.exists())

    def test_14_failed_post_write_outputs_are_cleaned(self) -> None:
        fake_host = self.tmp / "fake-host"
        fake_host.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        os.chmod(fake_host, 0o700)
        result = self.build("failed-post-write", extra=[
            "--infer-host-bin", str(fake_host),
            "--infer-host-src", str(INFER_HOST_SRC)])
        self.assertEqual(result.returncode, 2)
        self.assertIn("host_infer_params_marker_missing", result.stderr)
        self.assertFalse((self.tmp / "failed-post-write").exists())
        self.assertFalse((self.tmp / "failed-post-write_report.json").exists())

        pack = self.tmp / "mock-failed-pack"
        report = self.tmp / "mock-failed-report.json"
        argv_plan = self.tmp / "mock-failed-argv.json"
        def fail_after_writes(args) -> int:
            pack.mkdir(mode=0o700)
            (pack / "meta.json").write_bytes(b"{}\n")
            report.write_text("PASS\n", encoding="utf-8")
            argv_plan.write_text("PASS\n", encoding="utf-8")
            raise D.DecisionPackError("injected_post_report_failure")
        with mock.patch.object(D, "run", side_effect=fail_after_writes), \
                mock.patch.object(sys, "stderr", new=io.StringIO()):
            rc = D.main(["--synthetic", "--out-dir", str(pack),
                         "--report", str(report), "--argv-plan", str(argv_plan)])
        self.assertEqual(rc, 2)
        self.assertFalse(pack.exists())
        self.assertFalse(report.exists())
        self.assertFalse(argv_plan.exists())


class NativeLoaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="l3-decision-native-"))
        cls.binary = cls.tmp / "line3_decision_eval_loader"
        compiled = subprocess.run([
            "g++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
            f"-I{WORKTREE}", str(LOADER_SRC), "-o", str(cls.binary)],
            capture_output=True, text=True)
        if compiled.returncode != 0:
            raise AssertionError(compiled.stderr[:3000])
        cls.host_binary = cls.tmp / "line3_decision_infer_host"
        compiled_host = subprocess.run([
            "g++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
            f"-I{WORKTREE}", str(INFER_HOST_SRC), "-o", str(cls.host_binary)],
            capture_output=True, text=True)
        if compiled_host.returncode != 0:
            raise AssertionError(compiled_host.stderr[:3000])
        cls.items = F.generate_items(4, 4, 4, seed=20261229)
        cls.rows = len(cls.items)
        cls.items_path = cls.tmp / "items.jsonl"
        write_jsonl(cls.items_path, cls.items)
        cls.pack = cls.tmp / "pack"
        cls.report = cls.tmp / "report.json"
        built = run_python(PACK, [
            "--synthetic", "--items", str(cls.items_path),
            "--vocab", str(C.LINE3_ARM_DIR / "vocab.json"),
            "--arm-meta", str(C.LINE3_ARM_DIR / "meta.json"),
            "--tokenizer", str(C.LINE3_TOKENIZER_PATH),
            "--infer-host-bin", str(cls.host_binary),
            "--infer-host-src", str(INFER_HOST_SRC),
            "--out-dir", str(cls.pack), "--report", str(cls.report)])
        if built.returncode != 0:
            raise AssertionError(built.stderr[-3000:])
        cls.summary = json.loads(built.stdout)
        cls.eval_t = cls.summary["eval_T"]

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def raw_loader(self, pack: Path, *, role: str = C.LINE3_ROLE_IMAGE_SHA256,
                   eval_t: int | None = None, rows: int | None = None,
                   params: int = D.DECISION_NUM_PARAMS,
                   a1_pool: int = 1) -> subprocess.CompletedProcess:
        return subprocess.run([
            str(self.binary), str(pack), "odreal", role, C.LINE3_VOCAB_SHA256,
            str(eval_t or self.eval_t), "8", str(self.rows if rows is None else rows),
            str(params), str(a1_pool)],
            capture_output=True, text=True)

    def copy_pack(self, name: str) -> Path:
        destination = self.tmp / name
        shutil.copytree(self.pack, destination)
        os.chmod(destination, 0o700)
        for path in destination.iterdir():
            os.chmod(path, 0o600)
        return destination

    def rewrite_meta(self, pack: Path, **updates) -> None:
        path = pack / "meta.json"
        meta = json.loads(path.read_text())
        meta.update(updates)
        path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        os.chmod(path, 0o600)

    def test_01_positive_production_loader_and_layout(self) -> None:
        result = D.run_compiled_native_loader(
            LOADER_SRC, self.pack, "odreal", self.eval_t, self.rows, 8)
        self.assertTrue(result["binary_is_fresh_from_source"])
        self.assertEqual(result["fresh_compile"]["returncode"], 0)
        marker = result["marker"]
        self.assertIn(f"rows={self.rows}", marker)
        self.assertIn(f"T={self.eval_t}", marker)
        self.assertIn(f"decision_params={D.DECISION_NUM_PARAMS}", marker)
        self.assertIn(f"lm_params={D.LM_NUM_PARAMS}", marker)
        self.assertIn("lm_mode_required=0", marker)
        self.assertIn("a1_pool_required=1", marker)
        self.assertIn(f"option_values={self.summary['option_probability_values']}", marker)
        self.assertIn("overlong=0 missing_decide=0 bad_padding=0 bad_cls=0", marker)
        report = json.loads(self.report.read_text())
        self.assertEqual(report["verification"]["host_infer"]["example_lines"], self.rows)
        self.assertEqual(report["verification"]["parse_adapter_replay"]["mode"],
                         report["verification"]["host_infer"]["mode"])

    def test_02_fail_closed_meta_dataset_and_layout_negatives(self) -> None:
        wrong_role = self.raw_loader(self.pack, role="0" * 64)
        self.assertNotEqual(wrong_role.returncode, 0)
        wrong_t = self.raw_loader(self.pack, eval_t=self.eval_t + 1)
        self.assertNotEqual(wrong_t.returncode, 0)
        wrong_rows = self.raw_loader(self.pack, rows=self.rows - 1)
        self.assertNotEqual(wrong_rows.returncode, 0)
        wrong_params = self.raw_loader(self.pack, params=D.DECISION_NUM_PARAMS + 1)
        self.assertNotEqual(wrong_params.returncode, 0)

        lm_pack = self.copy_pack("pack_lm_meta")
        self.rewrite_meta(lm_pack, lm_mode_required=1)
        result = self.raw_loader(lm_pack)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("lm_mode_required", result.stderr)

        no_a1 = self.copy_pack("pack_no_a1")
        self.rewrite_meta(no_a1, a1_pool_required=0)
        result = self.raw_loader(no_a1)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("a1_pool_required", result.stderr)

        for suffix in ("target", "outcome"):
            with self.subTest(forbidden_file=suffix):
                labeled = self.copy_pack(f"pack_with_{suffix}")
                path = labeled / f"odreal_{suffix}.bin"
                path.write_bytes(b"\0" * 4)
                os.chmod(path, 0o600)
                result = self.raw_loader(labeled)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("eval-only", result.stderr)

        bad_k = self.copy_pack("pack_bad_k")
        path = bad_k / "odreal_k.bin"
        data = bytearray(path.read_bytes())
        struct.pack_into("<i", data, 0, 99)
        path.write_bytes(data)
        os.chmod(path, 0o600)
        self.assertNotEqual(self.raw_loader(bad_k).returncode, 0)

        bad_decide = self.copy_pack("pack_bad_decide")
        len0 = struct.unpack_from("<i", (bad_decide / "odreal_len.bin").read_bytes(), 0)[0]
        path = bad_decide / "odreal_tokens.bin"
        data = bytearray(path.read_bytes())
        struct.pack_into("<H", data, (len0 - 1) * 2, 0)
        path.write_bytes(data)
        os.chmod(path, 0o600)
        result = self.raw_loader(bad_decide)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("DECIDE", result.stderr)

    def test_03_actual_infer_cpp_host_stub_full_path(self) -> None:
        info, log_text = D.run_compiled_host_infer(
            INFER_HOST_SRC, self.pack, "odreal", self.eval_t, self.rows,
            expected_decision_params=D.DECISION_NUM_PARAMS)
        self.assertTrue(info["binary_is_fresh_from_source"])
        self.assertEqual(info["fresh_compile"]["returncode"], 0)
        self.assertEqual(info["example_lines"], self.rows)
        self.assertEqual(info["decision_params"], D.DECISION_NUM_PARAMS)
        self.assertFalse(info["real_checkpoint_read"])
        self.assertFalse(info["device_model_executed"])
        self.assertFalse(info["model_quality_claimed"])
        lens = struct.unpack(f"<{self.rows}i", (self.pack / "odreal_len.bin").read_bytes())
        ks = struct.unpack(f"<{self.rows}i", (self.pack / "odreal_k.bin").read_bytes())
        replay = D.replay_parse_adapter(
            WORKTREE, self.items, list(lens), list(ks), self.eval_t, adapter_mod,
            log_text=log_text, log_mode=info["mode"])
        self.assertEqual(replay["strict_examples"], self.rows)
        self.assertEqual(replay["parse_infer_examples"], self.rows)
        self.assertEqual(replay["adapter_examples"], self.rows)
        self.assertEqual(replay["infer_log_sha256"], info["log_sha256"])
        self.assertFalse(replay["score_py_invoked"])

        # Complete the actual infer.cpp -> parse -> adapter -> score.py path on
        # synthetic items. Metrics are format smoke only, not quality evidence.
        with tempfile.TemporaryDirectory(prefix="l3-host-chain-") as tmp:
            root = Path(tmp)
            log = root / "infer.log"
            log.write_text(log_text, encoding="utf-8")
            os.chmod(log, 0o600)
            positions = root / "positions.jsonl"
            parsed = run_python(ADAPTER_DIR / "parse_infer.py", [
                "--infer-output", str(log), "--items", str(self.items_path),
                "--out", str(positions)])
            self.assertEqual(parsed.returncode, 0, parsed.stderr)
            predictions = root / "predictions.jsonl"
            adapted = run_python(ADAPTER_DIR / "adapter.py", [
                "--items", str(self.items_path), "--probs", str(positions),
                "--out", str(predictions)])
            self.assertEqual(adapted.returncode, 0, adapted.stderr)
            score_report = root / "score.json"
            scored = run_python(SCORE_DRIVER, [
                "--predictions", str(predictions), "--data", str(self.items_path),
                "--report", str(score_report), "--evidence-class", "synthetic",
                "--label", "HOST_STUB_FORMAT_SMOKE_NOT_QUALITY"])
            self.assertEqual(scored.returncode, 0, scored.stderr)
            score = json.loads(scored.stdout)
            self.assertEqual(score["verdict"], "PASS__SCORED")
            self.assertEqual(score["items"], self.rows)
            self.assertEqual(score["predicted"], self.rows)

        lm_pack = self.copy_pack("pack_actual_infer_lm_meta")
        self.rewrite_meta(lm_pack, lm_mode_required=1)
        with self.assertRaises(D.DecisionPackError) as caught:
            D.run_host_infer(self.host_binary, INFER_HOST_SRC, lm_pack,
                             "odreal", self.eval_t, self.rows,
                             expected_decision_params=D.DECISION_NUM_PARAMS)
        self.assertIn("host_infer_rejected", str(caught.exception))

    def test_04_relative_binary_source_and_pack_paths(self) -> None:
        for source in (LOADER_SRC, INFER_HOST_SRC):
            shutil.copyfile(source, self.tmp / source.name)
            os.chmod(self.tmp / source.name, 0o600)
        previous = Path.cwd()
        os.chdir(self.tmp)
        try:
            loader = D.run_native_loader(
                Path(self.binary.name), Path(LOADER_SRC.name), Path(self.pack.name),
                "odreal", self.eval_t, self.rows, 8)
            info, log_text = D.run_host_infer(
                Path(self.host_binary.name), Path(INFER_HOST_SRC.name),
                Path(self.pack.name), "odreal", self.eval_t, self.rows,
                expected_decision_params=D.DECISION_NUM_PARAMS)
        finally:
            os.chdir(previous)
        self.assertIn(f"rows={self.rows}", loader["marker"])
        self.assertEqual(info["example_lines"], self.rows)
        self.assertTrue(log_text.startswith("meta: vocab_size=16645"))

    def test_05_marker_mismatch_fails_closed(self) -> None:
        fake = self.tmp / "fake-loader"
        fake.write_text("#!/bin/sh\necho 'DECISION_EVAL_LOADER_PASS rows=0'\n")
        os.chmod(fake, 0o700)
        with self.assertRaises(D.DecisionPackError) as caught:
            D.run_native_loader(fake, LOADER_SRC, self.pack,
                                "odreal", self.eval_t, self.rows, 8)
        self.assertIn("native_loader_marker_mismatch", str(caught.exception))

    def test_06_a1_pool0_native_and_actual_infer_host(self) -> None:
        legacy = self.copy_pack("pack_legacy_a1_pool0")
        self.rewrite_meta(legacy, a1_pool_required=0)
        loaded = D.run_native_loader(
            self.binary, LOADER_SRC, legacy, "odreal", self.eval_t,
            self.rows, 8, a1_pool=0)
        self.assertIn("a1_pool_required=0", loaded["marker"])
        self.assertEqual(loaded["argv"][-1], "0")
        self.assertNotEqual(self.raw_loader(legacy, a1_pool=1).returncode, 0)
        self.assertNotEqual(self.raw_loader(self.pack, a1_pool=0).returncode, 0)
        info, log_text = D.run_host_infer(
            self.host_binary, INFER_HOST_SRC, legacy, "odreal", self.eval_t,
            self.rows, expected_decision_params=D.DECISION_NUM_PARAMS, a1_pool=0)
        self.assertEqual(info["a1_pool"], 0)
        self.assertNotIn("--a1-pool", info["argv"])
        self.assertIn("device=cpu-stub a1_pool=0", log_text)
        self.assertEqual(info["example_lines"], self.rows)
        lens = struct.unpack(f"<{self.rows}i", (legacy / "odreal_len.bin").read_bytes())
        ks = struct.unpack(f"<{self.rows}i", (legacy / "odreal_k.bin").read_bytes())
        replay = D.replay_parse_adapter(
            WORKTREE, self.items, list(lens), list(ks), self.eval_t, adapter_mod,
            log_text=log_text, log_mode=info["mode"])
        self.assertEqual(replay["strict_examples"], self.rows)
        self.assertEqual(replay["parse_infer_examples"], self.rows)
        self.assertEqual(replay["adapter_examples"], self.rows)
        with self.assertRaises(D.DecisionPackError) as caught:
            D.run_host_infer(self.host_binary, INFER_HOST_SRC, self.pack,
                             "odreal", self.eval_t, self.rows, a1_pool=0)
        self.assertIn("host_infer_a1_pool_mapping_mismatch", str(caught.exception))

    @unittest.skipUnless(CANONICAL_EMITTER.is_file(), "pinned canonical emitter unavailable")
    def test_07_canonical_emitter_byte_replay_and_tamper(self) -> None:
        legacy = self.copy_pack("pack_emitter_a1_pool0")
        self.rewrite_meta(legacy, a1_pool_required=0)
        vocab = fmt.load_vocab_json(C.LINE3_ARM_DIR / "vocab.json")
        roles = fmt.build_option_roles(vocab, 8)
        tok = fnl.load_tokenizer_module(C.LINE3_TOKENIZER_PATH, vocab)
        records = D.build_records(self.items, fmt, fnl, tok, roles, 1, 0, 8)
        meta = json.loads((legacy / "meta.json").read_text())
        replay = D.replay_canonical_emitter(
            CANONICAL_EMITTER, self.items, records, meta, tok, fmt,
            self.eval_t, 0, 8, legacy, "odreal")
        self.assertEqual(replay["rows_compared"], self.rows)
        self.assertEqual(replay["token_layout_mismatches"], 0)
        self.assertEqual(replay["over_T"], 0)
        self.assertFalse(replay["training_invoked"])
        self.assertFalse(replay["target_or_outcome_emitted"])
        self.assertTrue(all(item["byte_identical"]
                            for item in replay["comparisons"].values()))
        bad_records = list(records)
        first = dict(bad_records[0])
        first["ids"] = list(first["ids"])
        first["ids"][0] = (first["ids"][0] + 1) % len(vocab)
        bad_records[0] = first
        with self.assertRaises(D.DecisionPackError) as caught:
            D.replay_canonical_emitter(
                CANONICAL_EMITTER, self.items, bad_records, meta, tok, fmt,
                self.eval_t, 0, 8, legacy, "odreal")
        self.assertIn("canonical_emitter_layout_mismatch", str(caught.exception))

    def test_08_marker_prefix_tamper_rejected(self) -> None:
        good_native = D.run_native_loader(
            self.binary, LOADER_SRC, self.pack, "odreal", self.eval_t,
            self.rows, 8)
        bad_marker = good_native["marker"].replace(
            f"rows={self.rows} ", f"rows={self.rows}3 ", 1)
        self.assertNotEqual(bad_marker, good_native["marker"])
        fake = self.tmp / "fake-marker"
        fake.write_text(f"#!/usr/bin/env python3\nprint({bad_marker!r})\n",
                        encoding="utf-8")
        os.chmod(fake, 0o700)
        with self.assertRaises(D.DecisionPackError) as caught:
            D.run_native_loader(fake, LOADER_SRC, self.pack, "odreal",
                                self.eval_t, self.rows, 8)
        self.assertIn("native_loader_marker_mismatch", str(caught.exception))

        _, good_log = D.run_host_infer(
            self.host_binary, INFER_HOST_SRC, self.pack, "odreal",
            self.eval_t, self.rows, expected_decision_params=D.DECISION_NUM_PARAMS)
        bad_log = good_log.replace(
            f"infer_examples:  {self.rows}", f"infer_examples:  {self.rows}3", 1)
        self.assertNotEqual(bad_log, good_log)
        fake.write_text(
            f"#!/usr/bin/env python3\nprint({bad_log!r}, end='')\n",
            encoding="utf-8")
        os.chmod(fake, 0o700)
        with self.assertRaises(D.DecisionPackError) as caught:
            D.run_host_infer(fake, INFER_HOST_SRC, self.pack, "odreal",
                             self.eval_t, self.rows,
                             expected_decision_params=D.DECISION_NUM_PARAMS)
        self.assertIn("host_infer_marker_mismatch", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
