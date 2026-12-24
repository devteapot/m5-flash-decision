import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rawlm_colab_run as runner
import rawlm_early_stop_collect as collector
import rawlm_evidence as evidence
import rawlm_modal_volume as volume

PACK = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
VOCAB = ("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/"
         "candidate-amend2048-20261223/vocab.json")


def sha_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def nll(value):
    return format(value, ".10g")


def best_line(prefix, state):
    return (f"{prefix}checkpoint-best.bin origin: {state['origin']} "
            f"new_local_step: {state['new_local_step']} "
            f"header_step: {state['header_step']} "
            f"global_step: {state['global_step']} "
            f"val_lm_nll: {nll(state['val_lm_nll'])}")


class RawLMEarlyStopTest(unittest.TestCase):
    def args(self, root):
        checkpoint = Path(root) / "unique" / "checkpoint.bin"
        args = runner.build_parser().parse_args([
            "--rawlm", "--run-profile", runner.B_BEST_PROFILE,
            "--run-tag", "test-bbest", "--rawlm-pack", PACK,
            "--rawlm-vocab", VOCAB, "--checkpoint-out", str(checkpoint),
        ])
        for name, value in runner.RUN_PROFILES[runner.B_BEST_PROFILE].items():
            setattr(args, name, value)
        return args

    def make_log(self, args, values):
        actual = len(values) * args.eval_every
        self.assertLessEqual(actual, args.max_steps)
        init_global = args.init_global_step
        best = {
            "origin": "init", "new_local_step": 0,
            "header_step": runner.B_BEST_INIT_LOCAL_STEP,
            "global_step": init_global, "val_lm_nll": args.init_best_val_nll,
        }
        initial = dict(best)
        consecutive = 0
        trigger = None
        evals = []
        updates = []
        states = []
        for index, value in enumerate(values):
            step = (index + 1) * args.eval_every
            previous = best["val_lm_nll"]
            improved = value < previous
            if improved:
                best = {"origin": "run", "new_local_step": step, "header_step": step,
                        "global_step": init_global + step, "val_lm_nll": value}
                updates.append(dict(best))
                consecutive = 0
            else:
                consecutive += 1
            evals.append((step, value))
            states.append((step, value, previous, dict(best), consecutive, improved))
            if consecutive >= args.early_stop_patience and trigger is None:
                trigger = index
        self.assertEqual(trigger, len(values) - 1 if trigger is not None else None)
        if trigger is not None:
            reason = "patience"
        elif actual == args.max_steps:
            reason = "max_steps"
        else:
            reason = "time_budget"

        schedule, lr_markers = volume.expected_continuation_lr_markers(args, actual)
        log_steps = sorted(set([1] + list(range(args.log_every, actual + 1, args.log_every))))
        lr_by_step = dict(zip(log_steps, lr_markers))
        lines = [
            f"init: warm-start checkpoint=init.bin saved_step={runner.B_BEST_INIT_LOCAL_STEP}",
            f"init_global_step: {init_global}",
            f"init_local_step: {runner.B_BEST_INIT_LOCAL_STEP}",
            f"cursor_start: {args.start_row}",
            f"data: train_rows={args.max_rows} val_rows={args.val_rows} train_tokens=1000",
            schedule,
            f"init_best_val_nll: {nll(args.init_best_val_nll)}",
            best_line("best_checkpoint_init: ", initial),
        ]
        eval_index = 0
        elapsed = 0.0
        for step in range(1, actual + 1):
            if step == 1 or step % args.log_every == 0:
                elapsed += 0.01
                lines.append(f"step: {step} train_lm_nll: 10 predicted_positions: 1023 "
                             f"elapsed_sec: {elapsed:.10g}")
                lines.append(lr_by_step[step])
            if step % args.save_every == 0:
                lines.append(f"periodic_checkpoint: checkpoint-step{step:08d}.bin step: {step}")
            if step % args.eval_every == 0:
                eval_step, value, previous, state, count, improved = states[eval_index]
                self.assertEqual(step, eval_step)
                lines.append(f"eval_step: {step} val_lm_nll: {nll(value)}")
                if improved:
                    lines.append(best_line("best_checkpoint: ", state))
                lines.append(
                    f"early_stop_eval: step: {step} global_step: {init_global + step} "
                    f"val_lm_nll: {nll(value)} previous_best_val_lm_nll: {nll(previous)} "
                    f"best_val_lm_nll: {nll(state['val_lm_nll'])} "
                    f"consecutive_non_improving: {count} improved: {1 if improved else 0}")
                eval_index += 1
                if step == actual:
                    lines.append(
                        f"early_stop: reason={reason} step: {step} "
                        f"global_step: {init_global + step} "
                        f"consecutive_non_improving: {consecutive} "
                        f"best_origin: {best['origin']} "
                        f"best_new_local_step: {best['new_local_step']} "
                        f"best_header_step: {best['header_step']} "
                        f"best_global_step: {best['global_step']} "
                        f"best_val_lm_nll: {nll(best['val_lm_nll'])}")
        final_nll = values[-1]
        lines.extend([
            f"cursor_end: {args.start_row + actual * args.batch_size}",
            f"global_step_end: {init_global + actual}",
            best_line("best_checkpoint_final: ", best),
            f"num_steps: {actual}",
            "train_lm_nll: 8.5",
            f"train_predicted_positions: {actual * 1023}",
            f"val_nll: {nll(final_nll)}",
            f"val_lm_nll: {nll(final_nll)}",
            f"val_predicted_positions: {args.val_rows * 1023}",
            "checkpoint: checkpoint.bin",
            f"final_checkpoint: checkpoint.bin header_step: {actual} "
            f"global_step: {init_global + actual} val_lm_nll: {nll(final_nll)}",
            "peak_vram_mb: 565",
            "vram_samples: 30",
            "REMOTE_EXIT_CODE=0",
        ])
        return lines

    def add_local_markers(self, lines, args, checkpoint_count):
        actual = len([line for line in lines if line.startswith("eval_step: ")]) * args.eval_every
        train_positions = actual * 1023
        val_positions = args.val_rows * 1023
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            volume.validate_run_log(lines, args, train_positions, val_positions)
        lines.extend(output.getvalue().splitlines())
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            runner.report_eval_trend(lines)
        lines.extend(output.getvalue().splitlines())
        lines.append(f"REPEAT_COMPARE_SKIP profile={args.run_profile} "
                     "reason=warm-start-init-and-row-cursor local_steps_restart_at=0")
        details = runner.early_stop_log_details(lines, args)
        lines.append(
            f"RAWLM_STRICT_RUN_VERIFY_PASS profile={args.run_profile} run_tag={args.run_tag} "
            f"steps={actual} train_positions={train_positions} val_positions={val_positions} "
            f"checkpoints={checkpoint_count} reference_jobs=0 max_steps={args.max_steps} "
            f"stop_reason={details['stop_reason']}")
        return lines

    def add_checkpoint_records(self, lines, args):
        details = runner.early_stop_log_details(lines, args)
        actual = details["actual_steps"]
        expected = runner.expected_checkpoint_steps(args, actual)
        expected["checkpoint-best.bin"] = details["best"]["header_step"]
        records = {}
        for name in sorted(expected):
            digest = sha_bytes(name.encode())
            records[name] = (runner.CHECKPOINT_BYTES, digest)
            lines.append(f"RAWLM_CHECKPOINT_REMOTE name={name} "
                         f"bytes={runner.CHECKPOINT_BYTES} sha256={digest}")
        lines.append(f"RAWLM_CHECKPOINT_MANIFEST_PASS files={len(records)} "
                     f"bytes={len(records) * runner.CHECKPOINT_BYTES}")
        return records, expected

    def lengths(self, args):
        return [1024] * args.max_rows, [1024] * args.val_rows

    def test_bbest_profile_command_and_legacy_command_identity(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            runner.validate_run_profile(args)
            self.assertEqual(args.max_steps, 12288)
            self.assertEqual(args.max_rows, 153600)
            self.assertEqual(args.start_row, 141312)
            self.assertEqual(args.init_global_step, 141312)
            self.assertEqual(args.early_stop_patience, 2)
            self.assertEqual(args.init_best_val_nll, 4.678250118)
            command = runner.build_run_command(args)
            self.assertIn("--max-steps 12288 --max-rows 153600", command)
            self.assertIn("--start-row 141312 --init-global-step 141312", command)
            self.assertIn("--early-stop-patience 2 --init-best-val-nll 4.678250118", command)
            self.assertEqual(len(runner.expected_checkpoint_steps(args)), 8)
            for name, value in (("early_stop_patience", 1), ("max_steps", 16384),
                                ("init_best_val_nll", 4.6), ("start_row", 10240)):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    runner.validate_run_profile(drifted)

            expected_hashes = {
                runner.DECAY_SCALE_PROFILE: "feb217908498d911af4e068b35ad2b5ffa50f5851265caecd92184a97aed2226",
                runner.CONSTANT_SCALE_PROFILE: "d318b687aaead9ef74061d232064c20f7c245dc639bfb57c6182390a00887b09",
            }
            for profile, expected in expected_hashes.items():
                old = self.args(root)
                old.run_profile = profile
                old.run_tag = "test-" + profile
                for name, value in runner.RUN_PROFILES[profile].items():
                    setattr(old, name, value)
                old.init_from = runner.continuation_init_spec(old)["init_from"]
                old.checkpoint_out = str(Path(root) / "unique" / "checkpoint.bin")
                old.early_stop_patience = 0
                old.init_best_val_nll = -1.0
                command = runner.build_run_command(old)
                self.assertNotIn("--early-stop", command)
                self.assertNotIn("--init-best-val-nll", command)
                self.assertEqual(sha_bytes(command.encode()), expected)
                old.early_stop_patience = 2
                with self.assertRaisesRegex(ValueError, "does not support"):
                    runner.validate_run_profile(old)

    def test_python_parser_rejects_invalid_early_stop_combinations(self):
        with tempfile.TemporaryDirectory() as root:
            base = self.args(root)
            base.run_profile = None
            cases = [
                ("early_stop_patience", -1),
                ("early_stop_patience", 7),
                ("eval_every", 0),
                ("eval_every", 4097),
                ("max_steps", 0),
                ("unique_checkpoints", False),
                ("init_best_val_nll", -1.0),
                ("init_global_step", 0),
                ("init_best_val_nll", float("nan")),
            ]
            for name, value in cases:
                with self.subTest(name=name, value=value):
                    args = copy.copy(base)
                    setattr(args, name, value)
                    with self.assertRaises(ValueError):
                        runner.validate_inputs(args)
            overflow = copy.copy(base)
            overflow.init_global_step = (1 << 64) - 1
            overflow.start_row = 1
            with self.assertRaisesRegex(ValueError, "overflow"):
                runner.validate_inputs(overflow)
            modal = runner.build_parser().parse_args([
                "--rawlm", "--run-profile", "smoke1", "--early-stop-patience", "2"])
            with self.assertRaisesRegex(ValueError, "Modal"):
                volume.validate_smoke_args(modal)
            with self.assertRaisesRegex(ValueError, "unsupported Modal"):
                volume.validate_smoke_args(self.args(root))

            legacy = copy.copy(base)
            legacy.early_stop_patience = 0
            legacy.init_best_val_nll = -1.0
            for function in (runner.expected_checkpoint_steps,
                             volume.expected_run_positions,
                             volume.expected_continuation_lr_markers):
                with self.subTest(function=function.__name__), \
                        self.assertRaisesRegex((ValueError, RuntimeError),
                                               "partial actual-step override"):
                    function(legacy, legacy.eval_every)

    def make_init_fixture(self, root, args, *, step=10240, name="checkpoint-best.bin",
                          seed=44, num_params=2):
        pack = Path(root) / "pack"
        pack.mkdir(exist_ok=True)
        meta = {"vocab_size": 16374, "max_seq_len": 1024,
                "special_ids": {"pad_id": 0, "unk_id": 1, "bos_id": 2,
                                "eos_id": 3, "rejected_decide_id": 4}}
        (pack / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        args.rawlm_pack = str(pack)
        fields = (16374, 128, 4, 4, 512, 1024, 0, 1, 2, 3, 4)
        header = runner.CHECKPOINT_HEADER.pack(b"M5RAWLM1", 1, *fields, seed, step, num_params)
        path = Path(root) / name
        path.write_bytes(header + bytes(num_params * 4))
        path.chmod(0o600)
        args.init_from = str(path)
        return path

    def init_patches(self, path, *, num_params=2, forbidden=None):
        payload = Path(path).read_bytes()
        values = {
            "B_BEST_INIT_FROM": str(path),
            "B_BEST_INIT_BYTES": len(payload),
            "B_BEST_INIT_SHA256": sha_bytes(payload),
            "B_BEST_INIT_NUM_PARAMS": num_params,
        }
        if forbidden is not None:
            values["B_BEST_FORBIDDEN_FINAL_SHA256"] = forbidden
        return patch.multiple(runner, **values)

    def test_bbest_init_header_cursor_mode_and_final_rejection(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            path = self.make_init_fixture(root, args)
            with self.init_patches(path):
                self.assertEqual(runner.validate_continuation_init(args), {
                    "init_local_step": 10240, "init_global_step": 141312,
                    "cursor_start": 141312,
                })
                for name, value in (("start_row", 10240), ("start_row", 141311),
                                    ("init_global_step", 10240),
                                    ("init_global_step", 141311)):
                    bad = copy.copy(args)
                    setattr(bad, name, value)
                    with self.subTest(name=name, value=value), \
                            self.assertRaisesRegex(ValueError, "cursor"):
                        runner.validate_continuation_init(bad)
                path.chmod(0o644)
                with self.assertRaisesRegex(ValueError, "mode"):
                    runner.validate_continuation_init(args)
                path.chmod(0o600)
            for step in (10239, 10241, 141312):
                with self.subTest(step=step), tempfile.TemporaryDirectory() as other:
                    bad_args = self.args(other)
                    bad_path = self.make_init_fixture(other, bad_args, step=step)
                    with self.init_patches(bad_path), \
                            self.assertRaisesRegex(ValueError, "header"):
                        runner.validate_continuation_init(bad_args)

            final = self.make_init_fixture(root, args, name="checkpoint.bin")
            with self.init_patches(final), self.assertRaisesRegex(ValueError, "final weights"):
                runner.validate_continuation_init(args)
            renamed = self.make_init_fixture(root, args, name="checkpoint-best.bin")
            digest = sha_bytes(Path(renamed).read_bytes())
            with self.init_patches(renamed, forbidden=digest), \
                    self.assertRaisesRegex(ValueError, "known final-weight"):
                runner.validate_continuation_init(args)

    @unittest.skipUnless(Path(runner.B_BEST_INIT_FROM).exists() and Path(PACK, "meta.json").exists(),
                         "pinned B-best local evidence is unavailable")
    def test_real_bbest_header_hash_mode_and_step_identity(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            record = runner.validate_continuation_init(args)
            self.assertEqual(record, {"init_local_step": 10240,
                                      "init_global_step": 141312,
                                      "cursor_start": 141312})
            init = Path(runner.B_BEST_INIT_FROM)
            periodic = init.with_name("checkpoint-step00010240.bin")
            self.assertEqual(collector.mode(init), 0o600)
            self.assertEqual(collector.sha_file(init), (20965968, runner.B_BEST_INIT_SHA256))
            self.assertEqual(collector.sha_file(periodic), collector.sha_file(init))
            self.assertNotEqual(runner.B_BEST_INIT_SHA256, runner.B_BEST_FORBIDDEN_FINAL_SHA256)
            with init.open("rb") as handle:
                header = runner.CHECKPOINT_HEADER.unpack(
                    handle.read(runner.CHECKPOINT_HEADER.size))
            self.assertEqual(header[0], b"M5RAWLM1")
            self.assertEqual(header[-2], 10240)
            self.assertEqual(header[-1], 5241472)

    def test_positive_log_markers_positions_and_actual_checkpoint_schedule(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            lines = self.make_log(args, [4.6, 4.6, 4.7])
            details = runner.early_stop_log_details(lines, args)
            self.assertEqual(details["actual_steps"], 6144)
            self.assertEqual(details["stop_reason"], "patience")
            self.assertEqual(details["best"]["origin"], "run")
            self.assertEqual(details["best"]["header_step"], 2048)
            self.assertEqual(details["final_val_nll"], 4.7)
            train, val = self.lengths(args)
            with patch.object(volume, "_read_lengths", side_effect=lambda _pack, split, _rows:
                              train if split == "train" else val):
                self.assertEqual(volume.expected_run_positions(args), (12288 * 1023, args.val_rows * 1023))
                self.assertEqual(volume.expected_run_positions(args, 6144), (6144 * 1023, args.val_rows * 1023))
                records, expected = self.add_checkpoint_records(lines, args)
                parsed_records, parsed_expected = runner.validate_checkpoint_manifest(lines, args)
                self.assertEqual(parsed_records, records)
                self.assertEqual(parsed_expected, expected)
                self.assertEqual(parsed_expected["checkpoint.bin"], 6144)
                self.assertEqual(parsed_expected["checkpoint-best.bin"], 2048)
                self.assertEqual(len(records), 5)
                self.add_local_markers(lines, args, len(records))
                report = collector.validate_actual_coverage(
                    lines, args, train, val, 6144 * 1023, args.val_rows * 1023,
                    checkpoint_count=len(records))
            self.assertEqual(report["rows"], [141312, 147455])
            self.assertEqual(report["global_step_end"], 147456)
            self.assertEqual(report["upticks"], 1)
            self.assertEqual(report["best_val_nll"], 4.6)
            self.assertEqual(report["final_val_nll"], 4.7)

    def test_log_and_collector_negative_gaps_positions_reasons_and_cursors(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            original = self.make_log(args, [4.6, 4.6, 4.7])
            train, val = self.lengths(args)

            def reject(lines, pattern):
                with self.assertRaisesRegex(RuntimeError, pattern):
                    runner.early_stop_log_details(lines, args)

            gap = [line for line in original if not line.startswith("eval_step: 4096 ")]
            reject(gap, "eval gap")
            wrong_reason = [line.replace("early_stop: reason=patience", "early_stop: reason=max_steps")
                            for line in original]
            reject(wrong_reason, "wrong early-stop reason/step")
            wrong_step = [line.replace("early_stop: reason=patience step: 6144",
                                       "early_stop: reason=patience step: 8192")
                          for line in original]
            reject(wrong_step, "wrong early-stop reason/step")
            wrong_cursor = [line.replace("cursor_end: 147456", "cursor_end: 147457")
                            for line in original]
            reject(wrong_cursor, "cursor marker mismatch")
            wrong_tie = [line.replace("consecutive_non_improving: 1 improved: 0",
                                      "consecutive_non_improving: 1 improved: 1")
                         for line in original]
            reject(wrong_tie, "state mismatch")
            extra = original + ["eval_step: 8192 val_lm_nll: 4.8"]
            reject(extra, "eval gap")

            records, expected = self.add_checkpoint_records(original, args)
            with patch.object(volume, "_read_lengths", side_effect=lambda _pack, split, _rows:
                              train if split == "train" else val):
                self.add_local_markers(original, args, len(records))
                wrong_positions = [line.replace("predicted_positions: 1023",
                                                "predicted_positions: 1022", 1)
                                   for line in original]
                with self.assertRaisesRegex(RuntimeError, "wrong logged train position"):
                    collector.validate_actual_coverage(
                        wrong_positions, args, train, val, 6144 * 1023, args.val_rows * 1023,
                        checkpoint_count=len(records))
                wrong_total = [line.replace(f"train_predicted_positions: {6144 * 1023}",
                                            f"train_predicted_positions: {6144 * 1023 - 1}")
                               for line in original]
                with self.assertRaisesRegex(RuntimeError, "logged actual train/val position"):
                    collector.validate_actual_coverage(
                        wrong_total, args, train, val, 6144 * 1023, args.val_rows * 1023,
                        checkpoint_count=len(records))
                with self.assertRaisesRegex(RuntimeError, "independent actual train/val position"):
                    collector.validate_actual_coverage(
                        original, args, train, val, 6144 * 1023 - 1, args.val_rows * 1023,
                        checkpoint_count=len(records))

            missing = [line for line in original if not line.startswith(
                "RAWLM_CHECKPOINT_REMOTE name=checkpoint-step00002048.bin")]
            with self.assertRaisesRegex(RuntimeError, "manifest totals|file set mismatch"):
                runner.validate_checkpoint_manifest(missing, args)
            wrong_size = [line.replace(f"bytes={runner.CHECKPOINT_BYTES}", "bytes=1", 1)
                          for line in original]
            with self.assertRaisesRegex(RuntimeError, "manifest totals|unexpected checkpoint size"):
                runner.validate_checkpoint_manifest(wrong_size, args)

    def test_max_stop_and_init_origin_positive_fixtures(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            max_lines = self.make_log(args, [4.6, 4.5, 4.4, 4.3, 4.2, 4.1])
            details = runner.early_stop_log_details(max_lines, args)
            self.assertEqual(details["stop_reason"], "max_steps")
            self.assertEqual(details["actual_steps"], 12288)
            self.assertEqual(details["best"]["header_step"], 12288)
            self.assertEqual(details["final_val_nll"], 4.1)

            init_lines = self.make_log(args, [4.7, args.init_best_val_nll])
            init_details = runner.early_stop_log_details(init_lines, args)
            self.assertEqual(init_details["stop_reason"], "patience")
            self.assertEqual(init_details["actual_steps"], 4096)
            self.assertEqual(init_details["best"]["origin"], "init")
            self.assertEqual(init_details["best"]["header_step"], 10240)
            self.assertEqual(init_details["best"]["global_step"], 141312)
            self.assertEqual(init_details["final_val_nll"], args.init_best_val_nll)

    def test_frozen_plan_markers_are_exact_and_tamper_evident(self):
        with tempfile.TemporaryDirectory() as root:
            plan = Path(root) / "plan.md"
            frozen = (b"<!-- FROZEN-PLAN-BEGIN -->\n"
                      b"rule: strict improvement; patience=2\n"
                      b"<!-- FROZEN-PLAN-END -->\n")
            plan.write_bytes(b"# Plan\n\n" + frozen + b"\nEvidence appendix\n")
            self.assertEqual(evidence.frozen_plan_bytes(plan), frozen)
            digest = evidence.sha_bytes(frozen)
            plan.write_bytes(plan.read_bytes() + b"preflight SHA: local-evidence\n")
            self.assertEqual(evidence.sha_bytes(evidence.frozen_plan_bytes(plan)), digest)
            plan.write_bytes(plan.read_bytes().replace(b"patience=2", b"patience=1"))
            self.assertNotEqual(evidence.sha_bytes(evidence.frozen_plan_bytes(plan)), digest)
            plan.write_bytes(b"no markers\n")
            with self.assertRaisesRegex(RuntimeError, "marker pair"):
                evidence.frozen_plan_bytes(plan)

    def test_strict_run_uses_actual_stop_for_positions_and_markers(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            lines = self.make_log(args, [4.6, 4.6, 4.7])
            result = SimpleNamespace(stdout="\n".join(lines), returncode=0)
            records = {"checkpoint.bin": (runner.CHECKPOINT_BYTES, "0" * 64)}
            steps = {"checkpoint.bin": 6144}
            stdout = io.StringIO()
            with patch.object(volume, "expected_run_positions", return_value=(123, 45)) as positions, \
                    patch.object(volume, "validate_run_log") as runlog, \
                    patch.object(runner, "validate_checkpoint_manifest",
                                 return_value=(records, steps)) as manifest, \
                    patch.object(runner, "download_strict_checkpoints") as download, \
                    patch.object(runner, "report_eval_trend"), \
                    patch.object(runner, "load_reference_logs") as references, \
                    contextlib.redirect_stdout(stdout):
                runner.validate_strict_run(result, args)
            positions.assert_called_once_with(args, 6144)
            self.assertEqual(runlog.call_args.args[2:4], (123, 45))
            self.assertEqual(runlog.call_args.args[4]["actual_steps"], 6144)
            manifest.assert_called_once()
            download.assert_called_once()
            references.assert_not_called()
            self.assertIn("steps=6144 train_positions=123 val_positions=45 checkpoints=1",
                          stdout.getvalue())
            self.assertIn("max_steps=12288 stop_reason=patience", stdout.getvalue())

    def artifact_fixture(self, root, args, lines):
        details = runner.early_stop_log_details(lines, args)
        actual = details["actual_steps"]
        expected = runner.expected_checkpoint_steps(args, actual)
        expected["checkpoint-best.bin"] = details["best"]["header_step"]
        artifact = Path(root) / "artifact"
        artifact.mkdir(mode=0o700)
        header_bytes = bytes(runner.CHECKPOINT_HEADER.size)
        total = len(header_bytes) + 8
        records = {}
        download_lines = []
        for name, step in sorted(expected.items()):
            payload = header_bytes + struct.pack("<2f", float(step), 1.0)
            path = artifact / name
            path.write_bytes(payload)
            path.chmod(0o600)
            digest = sha_bytes(payload)
            records[name] = (total, digest)
            download_lines.append(
                f"CHECKPOINT_DOWNLOAD_PASS name={name} path={path} bytes={total} "
                f"sha256={digest} step={step} mode=0600")
        download_lines.append(f"CHECKPOINTS_VERIFY_PASS files={len(records)} "
                              f"bytes={len(records) * total}")
        init = Path(root) / "init.bin"
        init_step = details["init_local_step"] if details["best"]["origin"] == "init" else 1
        init.write_bytes(header_bytes + struct.pack("<2f", float(init_step), 1.0))
        init.chmod(0o600)
        if details["best"]["origin"] == "init":
            init.write_bytes((artifact / "checkpoint-best.bin").read_bytes())
            init.chmod(0o600)
        return details, records, expected, artifact, init, download_lines, total

    def test_strict_collector_checkpoint_identity_mode_and_init_origin(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            lines = self.make_log(args, [4.6, 4.6, 4.7])
            details, records, expected, artifact, init, markers, total = \
                self.artifact_fixture(root, args, lines)
            with patch.multiple(runner, CHECKPOINT_BYTES=total, CHECKPOINT_NUM_PARAMS=2), \
                    patch.object(runner, "verify_checkpoint_header"):
                report = collector.validate_checkpoint_artifacts(
                    markers, args, details, records, expected, artifact, init)
                self.assertFalse(report["best_final_byte_identity"])
                self.assertFalse(report["expected_best_final_byte_identity"])
                self.assertEqual(report["future_init"]["eligible_path"],
                                 str(artifact / "checkpoint-best.bin"))
                self.assertFalse(report["future_init"]["final_checkpoint_eligible"])

                best = artifact / "checkpoint-best.bin"
                best.chmod(0o644)
                with self.assertRaisesRegex(RuntimeError, "regular/mode"):
                    collector.validate_checkpoint_artifacts(
                        markers, args, details, records, expected, artifact, init)
                best.chmod(0o600)
                payload = best.read_bytes()
                best.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
                with self.assertRaisesRegex(RuntimeError, "identity"):
                    collector.validate_checkpoint_artifacts(
                        markers, args, details, records, expected, artifact, init)
                best.write_bytes(payload)
                best.chmod(0o600)
                (artifact / "extra.bin").write_bytes(b"extra")
                with self.assertRaisesRegex(RuntimeError, "file set"):
                    collector.validate_checkpoint_artifacts(
                        markers, args, details, records, expected, artifact, init)
                (artifact / "extra.bin").unlink()

        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            lines = self.make_log(args, [4.7, args.init_best_val_nll])
            details, records, expected, artifact, init, markers, total = \
                self.artifact_fixture(root, args, lines)
            with patch.multiple(runner, CHECKPOINT_BYTES=total, CHECKPOINT_NUM_PARAMS=2), \
                    patch.object(runner, "verify_checkpoint_header"):
                report = collector.validate_checkpoint_artifacts(
                    markers, args, details, records, expected, artifact, init)
                self.assertEqual(details["best"]["origin"], "init")
                self.assertEqual(report["checkpoints"][0]["name"], "checkpoint-best.bin")
                init.write_bytes(b"tampered")
                with self.assertRaisesRegex(RuntimeError, "init-origin best"):
                    collector.validate_checkpoint_artifacts(
                        markers, args, details, records, expected, artifact, init)


if __name__ == "__main__":
    unittest.main()
