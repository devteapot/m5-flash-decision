"""Hermetic CPU tests for the bounded real-pack Modal Raw-LM runner."""

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rawlm_modal_volume as real


def identity(path):
    data = Path(path).read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


class RawLMModalVolumeTest(unittest.TestCase):
    def valid_args(self, profile="smoke1"):
        common = '''
            --rawlm --gpu L4 --time-budget 1800
            --rawlm-pack /tmp/pack --rawlm-vocab /tmp/vocab.json
            --checkpoint-out /tmp/step1.bin
            --self-test --measure-vram --validate-pack --rawlm-skip-test
            --batch-size 1 --seq-len 1024 --d-model 128 --n-heads 4
            --n-layers 4 --d-ff 512 --lr 0.0003 --seed 44
            --save-every 0
        '''
        profiles = {
            "smoke1": "--max-steps 1 --max-rows 2 --val-rows 1 --eval-every 0 --eval-batches 1",
            "scale64": ("--run-profile scale64 --max-steps 64 --max-rows 64 "
                        "--val-rows 16 --eval-every 16 --eval-batches 16"),
            "scale4096": ("--run-profile scale4096 --max-steps 4096 --max-rows 4096 "
                          "--val-rows 256 --eval-every 512 --eval-batches 256 --log-every 64"),
            "scale16384": ("--run-profile scale16384 --max-steps 16384 --max-rows 16384 "
                           "--val-rows 1024 --eval-every 2048 --eval-batches 1024 --log-every 256"),
            "scale32768": ("--run-profile scale32768 --max-steps 32768 --max-rows 32768 "
                           "--val-rows 2048 --eval-every 4096 --eval-batches 2048 --log-every 512"),
        }
        return real.build_parser().parse_args((common + profiles[profile]).split())

    def valid_log(self, args, train_positions=123, val_positions=45):
        lines = [
            f"init: from-scratch seed={args.seed}",
            f"data: train_rows={args.max_rows} val_rows={args.val_rows} train_tokens=1000",
        ]
        log_steps = sorted(set([1] + list(range(
            args.log_every, args.max_steps + 1, args.log_every))))
        for index, step in enumerate(log_steps, 1):
            lines.append(f"step: {step} train_lm_nll: 10.0 predicted_positions: 1 "
                         f"elapsed_sec: {index * 0.01}")
        if args.eval_every > 0:
            for step in range(args.eval_every, args.max_steps + 1, args.eval_every):
                lines.append(f"eval_step: {step} val_lm_nll: 9.0")
        lines.extend([
            f"num_steps: {args.max_steps}",
            "train_lm_nll: 8.5",
            f"train_predicted_positions: {train_positions}",
            "val_lm_nll: 7.5",
            f"val_predicted_positions: {val_positions}",
            "peak_vram_mb: 565",
            "vram_samples: 30",
            "REMOTE_EXIT_CODE=0",
        ])
        return lines

    def test_exact_smoke_bound_and_drift_rejection(self):
        args = self.valid_args()
        real.validate_smoke_args(args)
        for name, value in (
            ("batch_size", 2), ("seq_len", 512), ("d_model", 64),
            ("n_heads", 2), ("n_layers", 2), ("d_ff", 256),
            ("max_steps", 0), ("max_rows", 0), ("val_rows", 0),
            ("eval_batches", 0), ("measure_vram", False),
            ("validate_pack", False), ("self_test", False),
            ("rawlm_skip_test", False), ("time_budget", 7200.0),
        ):
            with self.subTest(name=name):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_smoke_args(drifted)

    def test_scale64_profile_and_drift_rejection(self):
        args = self.valid_args("scale64")
        real.validate_smoke_args(args)
        self.assertEqual(args.run_profile, "scale64")
        for name, value in (
            ("max_steps", 0), ("max_steps", 128), ("max_rows", 2),
            ("val_rows", 1), ("eval_every", 0), ("eval_batches", 1),
            ("time_budget", 7200.0),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_smoke_args(drifted)
        smoke_args = self.valid_args("smoke1")
        smoke_args.run_profile = "scale64"
        with self.assertRaises(ValueError):
            real.validate_smoke_args(smoke_args)
        reuse_drift = copy.copy(args)
        reuse_drift.upload_pack = True
        with self.assertRaisesRegex(ValueError, "upload-pack is forbidden"):
            real.validate_smoke_args(reuse_drift)
        reuse_drift = copy.copy(args)
        reuse_drift.volume = "another-volume"
        with self.assertRaisesRegex(ValueError, "requires volume"):
            real.validate_smoke_args(reuse_drift)

    def test_scale4096_profile_and_drift_rejection(self):
        args = self.valid_args("scale4096")
        real.validate_smoke_args(args)
        self.assertEqual(args.log_every, 64)
        for name, value in (
            ("max_steps", 4095), ("max_steps", 0), ("max_rows", 363145),
            ("val_rows", 16), ("eval_every", 256), ("eval_batches", 16),
            ("log_every", 1), ("time_budget", 1801.0),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_smoke_args(drifted)
        drifted = copy.copy(args)
        drifted.upload_pack = True
        with self.assertRaisesRegex(ValueError, "upload-pack is forbidden"):
            real.validate_smoke_args(drifted)

    def test_scale16384_profile_and_drift_rejection(self):
        args = self.valid_args("scale16384")
        real.validate_smoke_args(args)
        self.assertEqual(args.log_every, 256)
        for name, value in (
            ("max_steps", 16383), ("max_steps", 0), ("max_rows", 363145),
            ("val_rows", 256), ("eval_every", 1024), ("eval_batches", 256),
            ("log_every", 64), ("time_budget", 1801.0),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_smoke_args(drifted)
        drifted = copy.copy(args)
        drifted.upload_pack = True
        with self.assertRaisesRegex(ValueError, "upload-pack is forbidden"):
            real.validate_smoke_args(drifted)

    def test_scale32768_profile_and_drift_rejection(self):
        args = self.valid_args("scale32768")
        real.validate_smoke_args(args)
        self.assertEqual(args.log_every, 512)
        self.assertEqual(args.eval_every, 4096)
        self.assertEqual(args.val_rows, 2048)
        self.assertEqual(args.eval_batches, 2048)
        for name, value in (
            ("max_steps", 16384), ("max_steps", 0), ("max_rows", 363145),
            ("val_rows", 1024), ("eval_every", 2048), ("eval_batches", 0),
            ("log_every", 256), ("time_budget", 1801.0),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_smoke_args(drifted)
        drifted = copy.copy(args)
        drifted.upload_pack = True
        with self.assertRaisesRegex(ValueError, "upload-pack is forbidden"):
            real.validate_smoke_args(drifted)
        drifted = copy.copy(args)
        drifted.volume = "another-volume"
        with self.assertRaisesRegex(ValueError, "requires volume"):
            real.validate_smoke_args(drifted)

    def reference_lines(self):
        args = self.valid_args("scale16384")
        lines = self.valid_log(args)
        lines.append("RUN_LOG_VERIFY_PASS profile=scale16384 steps=16384 "
                     "train_positions=123 val_positions=45 evals=8")
        return lines

    def replace_step_nll(self, lines, step, value):
        updated = lines.copy()
        prefix = f"step: {step} "
        index = next(i for i, line in enumerate(updated) if line.startswith(prefix))
        updated[index] = re.sub(r"train_lm_nll: \S+", f"train_lm_nll: {value}", updated[index])
        return updated

    def test_scale32768_reference_comparison_bound_and_positions(self):
        args = self.valid_args("scale32768")
        current = self.valid_log(args)
        reference = self.reference_lines()
        deltas = real.validate_reference_comparison(current, reference, args)
        self.assertEqual(len(deltas), 33)
        self.assertEqual(set(deltas), set([1] + list(range(512, 16385, 512))))
        self.assertTrue(all(delta == 0 for delta in deltas.values()))

        boundary_current = self.replace_step_nll(current, 512, "0.002")
        boundary_reference = self.replace_step_nll(reference, 512, "0")
        real.validate_reference_comparison(boundary_current, boundary_reference, args)
        excessive_current = self.replace_step_nll(current, 512, "0.002001")
        excessive_reference = self.replace_step_nll(reference, 512, "0")
        with self.assertRaisesRegex(RuntimeError, "REFERENCE_COMPARE_ISSUES step=512"):
            real.validate_reference_comparison(excessive_current, excessive_reference, args)

        wrong_positions = current.copy()
        index = next(i for i, line in enumerate(wrong_positions) if line.startswith("step: 512 "))
        wrong_positions[index] = wrong_positions[index].replace("predicted_positions: 1",
                                                                 "predicted_positions: 2")
        with self.assertRaisesRegex(RuntimeError, "position mismatch"):
            real.validate_reference_comparison(wrong_positions, reference, args)
        missing = [line for line in reference if not line.startswith("step: 512 ")]
        with self.assertRaisesRegex(RuntimeError, "schedule mismatch|missing shared step"):
            real.validate_reference_comparison(current, missing, args)

    def test_reference_comparison_precedes_checkpoint_download(self):
        source = Path(real.__file__).read_text(encoding="utf-8")
        main = source[source.index("def main("):]
        self.assertLess(main.index("validate_reference_comparison(lines, reference_lines, args)"),
                        main.index("download_checkpoint(args, remote_path"))

    def test_run_log_guards_all_profiles(self):
        for profile in real.RUN_PROFILES:
            with self.subTest(profile=profile):
                args = self.valid_args(profile)
                lines = self.valid_log(args)
                real.validate_run_log(lines, args, 123, 45)
                incomplete = ["num_steps: 0" if line.startswith("num_steps:") else line
                              for line in lines]
                with self.assertRaisesRegex(RuntimeError, "incomplete run"):
                    real.validate_run_log(incomplete, args, 123, 45)
                warm = ["init: warm-start checkpoint=x" if line.startswith("init:") else line
                        for line in lines]
                with self.assertRaisesRegex(RuntimeError, "from-scratch"):
                    real.validate_run_log(warm, args, 123, 45)
                with self.assertRaisesRegex(RuntimeError, "coverage mismatch"):
                    real.validate_run_log(lines, args, 124, 45)

    def test_run_log_rejects_bad_timing_log_and_eval_schedules(self):
        args = self.valid_args("scale4096")
        lines = self.valid_log(args)
        bad_timing = lines.copy()
        index = next(i for i, line in enumerate(bad_timing) if line.startswith("step: "))
        bad_timing[index] = bad_timing[index].replace("elapsed_sec: 0.01", "elapsed_sec: 0")
        with self.assertRaisesRegex(RuntimeError, "invalid step log"):
            real.validate_run_log(bad_timing, args, 123, 45)
        missing_log = [line for line in lines if not line.startswith("step: 64 ")]
        with self.assertRaisesRegex(RuntimeError, "log-every schedule"):
            real.validate_run_log(missing_log, args, 123, 45)
        missing_eval = [line for line in lines if not line.startswith("eval_step: 512 ")]
        with self.assertRaisesRegex(RuntimeError, "eval schedule mismatch"):
            real.validate_run_log(missing_eval, args, 123, 45)

    def test_expected_positions_from_lengths(self):
        with tempfile.TemporaryDirectory(prefix="rawlm-positions-") as tmp:
            Path(tmp, "train_lengths.bin").write_bytes(struct.pack("<4i", 1023, 1022, 2, 1))
            Path(tmp, "val_lengths.bin").write_bytes(struct.pack("<2i", 1023, 8))
            args = SimpleNamespace(rawlm_pack=tmp, max_rows=4, val_rows=2,
                                   max_steps=5, batch_size=1)
            self.assertEqual(real.expected_run_positions(args), (3066, 1029))

    def test_step_elapsed_is_post_optimizer(self):
        source_path = Path(real.__file__).parent / "rawlm" / "rawlm_train.cpp"
        source = source_path.read_text(encoding="utf-8")
        training = source[source.index("int run_training"):]
        adamw = training.index("model.adamw_step(args.lr, step);")
        elapsed = training.index("const double step_elapsed", adamw)
        log = training.index('" elapsed_sec: " << step_elapsed', elapsed)
        self.assertLess(adamw, elapsed)
        self.assertLess(elapsed, log)
        self.assertNotIn('" elapsed_sec: " << elapsed <<', training)

    def make_pack(self, root):
        pack = root / "pack"
        pack.mkdir()
        vocab_dir = root / "vocabdir"
        vocab_dir.mkdir()
        vocab = vocab_dir / "vocab.json"
        vocab.write_bytes(b'{"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"[DECIDE]":4}')
        vocab_sha = identity(vocab)[1]
        splits = {}
        for split in ("train", "val", "test"):
            files = {}
            for suffix in ("tokens", "offsets", "lengths", "flags"):
                path = pack / f"{split}_{suffix}.bin"
                path.write_bytes(f"{split}-{suffix}".encode())
                size, sha = identity(path)
                files[suffix] = {"bytes": size, "sha256": sha}
            splits[split] = {"files": files}
        meta = {
            "splits": splits,
            "tokenizer_identity": {"vocab_sha256": vocab_sha},
        }
        meta_path = pack / "meta.json"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return pack, vocab, identity(meta_path)[1], vocab_sha

    def test_accepted_pack_and_vocab_identity(self):
        with tempfile.TemporaryDirectory(prefix="rawlm-modal-test-") as tmp:
            pack, vocab, meta_sha, vocab_sha = self.make_pack(Path(tmp))
            args = SimpleNamespace(rawlm_pack=str(pack), rawlm_vocab=str(vocab),
                                   rawlm_skip_test=True)
            with (patch.object(real, "ACCEPTED_PACK_NAME", "pack"),
                  patch.object(real, "ACCEPTED_PACK_META_SHA256", meta_sha),
                  patch.object(real, "ACCEPTED_VOCAB_SHA256", vocab_sha)):
                entries, pack_remote, vocab_remote = real.build_input_manifest(args)
                self.assertEqual(len(entries), 10)
                self.assertEqual(pack_remote, "packs/pack")
                self.assertEqual(vocab_remote, "vocab/vocabdir-vocab.json")
                self.assertFalse(any("/test_" in entry["remote"] for entry in entries))
                with patch.object(real, "ACCEPTED_PACK_META_SHA256", "0" * 64):
                    with self.assertRaisesRegex(ValueError, "meta.json SHA-256"):
                        real.build_input_manifest(args)
                vocab.write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "vocab|SHA-256"):
                    real.build_input_manifest(args)

    def test_render_and_placeholder_collision(self):
        args = self.valid_args()
        entries = [{"local": "/tmp/a", "remote": "packs/p/a",
                    "bytes": 1, "sha256": "0" * 64}]
        source = real.render_app_source(args, "echo ok", "m5-rawlm-real-test",
                                        "run-test", entries)
        compile(source, "<test-modal-app>", "exec")
        self.assertIn("INPUT_VERIFY_PASS", source)
        self.assertIn("CHECKPOINT_VOLUME_SHA256", source)
        with self.assertRaisesRegex(ValueError, "placeholder collision"):
            real.render_app_source(args, "echo ok", "m5-rawlm-real-test",
                                   "__COMMAND__", entries)

    def test_checkpoint_download_verifies_hash_mode_and_absence(self):
        with tempfile.TemporaryDirectory(prefix="rawlm-download-test-") as tmp:
            payload = b"rawlm-checkpoint-test" * 1000
            sha = hashlib.sha256(payload).hexdigest()
            target = os.path.join(tmp, "out", "step1.bin")
            args = SimpleNamespace(volume="v", checkpoint_out=target)

            def fake_run(argv, **kwargs):
                self.assertEqual(argv[:4], ["modal", "volume", "get", "v"])
                Path(argv[-1], "checkpoint.bin").write_bytes(payload)
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

            with patch("rawlm_modal_volume.subprocess.run", side_effect=fake_run):
                real.download_checkpoint(args, "runs/test/checkpoint.bin", len(payload), sha)
            self.assertEqual(Path(target).read_bytes(), payload)
            self.assertEqual(stat.S_IMODE(os.stat(target).st_mode), 0o600)
            with self.assertRaisesRegex(RuntimeError, "already exists"):
                real.download_checkpoint(args, "runs/test/checkpoint.bin", len(payload), sha)

            bad_target = os.path.join(tmp, "bad.bin")
            args.checkpoint_out = bad_target
            with patch("rawlm_modal_volume.subprocess.run", side_effect=fake_run):
                with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
                    real.download_checkpoint(args, "runs/test/checkpoint.bin",
                                             len(payload), "0" * 64)
            self.assertFalse(os.path.exists(bad_target))

    def test_modal_rejects_global_continuation_cursor(self):
        args = self.valid_args()
        args.init_global_step = 131072
        with self.assertRaisesRegex(ValueError, "continuation"):
            real.validate_smoke_args(args)

    def test_volume_list_shape_fails_closed(self):
        proc = subprocess.CompletedProcess(["modal"], 0, stdout="{}", stderr="")
        with patch("rawlm_modal_volume.run_checked", return_value=proc):
            with self.assertRaisesRegex(RuntimeError, "JSON shape"):
                real.ensure_volume("v", create=False)


if __name__ == "__main__":
    unittest.main()
