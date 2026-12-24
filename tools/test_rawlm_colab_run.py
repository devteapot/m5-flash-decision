import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rawlm_colab_run as real


class RawLMColabRunTest(unittest.TestCase):
    def valid_args(self, root):
        checkpoint = Path(root) / "unique" / "checkpoint.bin"
        return real.build_parser().parse_args(f"""
            --rawlm --gpu T4 --time-budget 3600 --exec-timeout 5400 --upload-chunk-mib 32 --run-profile scale65536
            --run-tag test-s65536 --rawlm-pack /tmp/pack --rawlm-vocab /tmp/vocab.json
            --checkpoint-out {checkpoint} --self-test --measure-vram --validate-pack
            --rawlm-skip-test --batch-size 1 --seq-len 1024 --d-model 128
            --n-heads 4 --n-layers 4 --d-ff 512 --lr 0.0003 --seed 44
            --max-steps 65536 --max-rows 65536 --val-rows 2048
            --eval-every 4096 --eval-batches 2048 --log-every 512
            --save-every 4096 --unique-checkpoints --vram-cap-mb 14000
        """.split())

    def continuation_args(self, root, profile="best122880-fixed8192"):
        checkpoint = Path(root) / "unique" / "checkpoint.bin"
        args = real.build_parser().parse_args([
            "--rawlm", "--run-profile", profile, "--run-tag", "test-" + profile,
            "--rawlm-pack", "/tmp/pack", "--rawlm-vocab", "/tmp/vocab.json",
            "--checkpoint-out", str(checkpoint),
        ])
        for name, value in real.RUN_PROFILES[profile].items():
            setattr(args, name, value)
        return args

    def make_init_fixture(self, root, args, *, magic=b"M5RAWLM1", seed=44,
                          step=122880, num_params=2):
        pack = Path(root) / "pack"
        pack.mkdir(exist_ok=True)
        meta = {"vocab_size": 16374, "max_seq_len": 1024,
                "special_ids": {"pad_id": 0, "unk_id": 1, "bos_id": 2,
                                "eos_id": 3, "rejected_decide_id": 4}}
        (pack / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        args.rawlm_pack = str(pack)
        fields = (16374, 128, 4, 4, 512, 1024, 0, 1, 2, 3, 4)
        header = real.CHECKPOINT_HEADER.pack(
            magic, 1, *fields, seed, step, num_params)
        path = Path(root) / "init.bin"
        path.write_bytes(header + bytes(num_params * 4))
        path.chmod(0o600)
        args.init_from = str(path)
        return path

    def init_identity_patches(self, path, *, num_params=2):
        payload = Path(path).read_bytes()
        return patch.multiple(
            real,
            CONTINUATION_INIT_FROM=str(path),
            CONTINUATION_INIT_BYTES=len(payload),
            CONTINUATION_INIT_SHA256=hashlib.sha256(payload).hexdigest(),
            CONTINUATION_INIT_NUM_PARAMS=num_params,
        )

    def continuation_log(self, args, init_line):
        import rawlm_modal_volume as volume
        schedule, lr_markers = volume.expected_continuation_lr_markers(args)
        lines = [
            init_line,
            f"cursor_start: {args.start_row}",
            f"data: train_rows={args.max_rows} val_rows={args.val_rows} train_tokens=1000",
            schedule,
        ]
        log_steps = sorted(set([1] + list(range(
            args.log_every, args.max_steps + 1, args.log_every))))
        for index, step in enumerate(log_steps, 1):
            lines.append(f"step: {step} train_lm_nll: 10.0 predicted_positions: 1 "
                         f"elapsed_sec: {index * 0.01}")
            lines.append(lr_markers[index - 1])
        for step in range(args.eval_every, args.max_steps + 1, args.eval_every):
            lines.append(f"eval_step: {step} val_lm_nll: 9.0")
        lines.extend([
            f"num_steps: {args.max_steps}",
            "train_lm_nll: 8.5",
            "train_predicted_positions: 123",
            "val_lm_nll: 7.5",
            "val_predicted_positions: 45",
            "peak_vram_mb: 565",
            "vram_samples: 30",
            "REMOTE_EXIT_CODE=0",
        ])
        return lines

    def test_scale65536_profile_and_drift_rejection(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            real.validate_run_profile(args)
            for name, value in (
                ("gpu", "L4"), ("time_budget", 1800.0), ("exec_timeout", 3600.0),
                ("upload_chunk_mib", 0), ("upload_chunk_mib", 48), ("batch_size", 2),
                ("seq_len", 512), ("d_model", 64), ("n_heads", 2),
                ("n_layers", 2), ("d_ff", 256), ("lr", 0.001), ("seed", 43),
                ("max_steps", 32768), ("max_rows", 32768), ("val_rows", 1024),
                ("eval_every", 2048), ("eval_batches", 1024), ("log_every", 256),
                ("save_every", 0), ("unique_checkpoints", False),
                ("validate_pack", False), ("self_test", False),
                ("measure_vram", False), ("rawlm_skip_test", False),
            ):
                with self.subTest(name=name):
                    drifted = copy.copy(args)
                    setattr(drifted, name, value)
                    with self.assertRaises(ValueError):
                        real.validate_run_profile(drifted)
            for name, value in (("run_tag", None), ("run_tag", "../bad"),
                                ("init_from", "/tmp/init.bin"), ("checkpoint_out", None)):
                with self.subTest(name=name, value=value):
                    drifted = copy.copy(args)
                    setattr(drifted, name, value)
                    with self.assertRaises(ValueError):
                        real.validate_run_profile(drifted)

    def test_scale131072_profile_schedule_and_drift_rejection(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "unique" / "checkpoint.bin"
            args = real.build_parser().parse_args(f"""
                --rawlm --gpu T4 --time-budget 7200 --exec-timeout 9000 --upload-chunk-mib 32
                --run-profile scale131072 --run-tag test-s131072
                --rawlm-pack /tmp/pack --rawlm-vocab /tmp/vocab.json
                --checkpoint-out {checkpoint} --self-test --measure-vram --validate-pack
                --rawlm-skip-test --batch-size 1 --seq-len 1024 --d-model 128
                --n-heads 4 --n-layers 4 --d-ff 512 --lr 0.0003 --seed 44
                --max-steps 131072 --max-rows 131072 --val-rows 2048
                --eval-every 8192 --eval-batches 2048 --log-every 512
                --save-every 8192 --unique-checkpoints --vram-cap-mb 14000
            """.split())
            real.validate_run_profile(args)
            expected = real.expected_checkpoint_steps(args)
            self.assertEqual(len(expected), 18)
            self.assertEqual(expected["checkpoint-step00008192.bin"], 8192)
            self.assertEqual(expected["checkpoint-step00131072.bin"], 131072)
            self.assertEqual(expected["checkpoint.bin"], 131072)
            self.assertIsNone(expected["checkpoint-best.bin"])
            command = real.build_run_command(args)
            self.assertEqual(len(command.encode()), 765)
            self.assertEqual(hashlib.sha256(command.encode()).hexdigest(),
                             "d15a45a8114667028b682c04db6e3adb340a6b94e80e512a59b60e5d91dd47f1")
            self.assertIn("--time-budget 7200.0", command)
            self.assertIn("--max-steps 131072 --max-rows 131072", command)
            self.assertIn("--val-rows 2048 --eval-every 8192 --eval-batches 2048", command)
            self.assertIn("--log-every 512 --save-every 8192", command)
            logged = {1, *range(512, 131073, 512)}
            self.assertEqual(len(logged), 257)
            for reference_steps, _sha in real.REFERENCE_LOGS.values():
                shared = {1, *range(512, min(reference_steps, args.max_steps) + 1, 512)}
                self.assertTrue(shared <= logged)
            for name, value in (("time_budget", 3600.0), ("exec_timeout", 5400.0),
                                ("max_steps", 65536), ("max_rows", 65536),
                                ("val_rows", 4096), ("eval_every", 4096),
                                ("save_every", 4096), ("log_every", 1024),
                                ("seed", 43), ("init_from", "/tmp/init.bin")):
                with self.subTest(name=name, value=value):
                    drifted = copy.copy(args)
                    setattr(drifted, name, value)
                    with self.assertRaises(ValueError):
                        real.validate_run_profile(drifted)

    def scale_d256_l4_args(self, root):
        """The exact directive EXTRA plus the pool-provided launch fields."""
        pool = ["--gpu", "T4", "--session", "pool-test",
                "--exec-timeout", "9000.0", "--time-budget", "7200.0"]
        extra = """
            --rawlm --exec-timeout 9000 --upload-chunk-mib 32 --run-profile scale-d256-l4
            --run-tag scale-d256-l4-20261224T1915Z
            --rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223
            --rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json
            --checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-scale-d256-l4-20261224T1915Z/checkpoint.bin
            --self-test --measure-vram --validate-pack --rawlm-skip-test
            --batch-size 1 --seq-len 1024 --d-model 256 --n-heads 8 --n-layers 4 --d-ff 1024
            --lr 0.0003 --lr-final -1.0 --seed 44 --max-steps 16384 --max-rows 16384
            --val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512
            --save-every 2048 --unique-checkpoints --early-stop-patience 2 --vram-cap-mb 14000
        """.split()
        return real.build_parser().parse_args(pool + extra)

    def test_scale_d256_l4_profile_schedule_and_drift_rejection(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.scale_d256_l4_args(root)
            real.validate_run_profile(args)
            self.assertEqual(real.RUN_PROFILES["scale-d256-l4"], {
                "gpu": "T4", "time_budget": 7200.0, "exec_timeout": 9000.0,
                "upload_chunk_mib": 32, "batch_size": 1, "seq_len": 1024,
                "d_model": 256, "n_heads": 8, "n_layers": 4, "d_ff": 1024,
                "lr": 3e-4, "lr_final": -1.0, "seed": 44, "max_steps": 16384,
                "max_rows": 16384, "val_rows": 2048, "eval_every": 2048,
                "eval_batches": 2048, "log_every": 512, "save_every": 2048,
                "unique_checkpoints": True, "early_stop_patience": 2,
                "allow_truncate": False, "validate_pack": True, "self_test": True,
                "rawlm_skip_test": True, "measure_vram": True,
                "vram_cap_mb": 14000.0,
            })
            # Parameter count and checkpoint bytes, recomputed independently
            # from the rawlm_common.h compute_layout formula on V16374.
            vocab, d_model, n_layers, d_ff = 16374, 256, 4, 1024
            per_layer = 2 * d_model + 4 * d_model * d_model + 3 * d_model * d_ff
            num_params = 2 * vocab * d_model + n_layers * per_layer + d_model
            self.assertEqual(num_params, 12580096)
            self.assertEqual(real.SCALE_D256_L4_NUM_PARAMS, num_params)
            self.assertEqual(real.SCALE_D256_L4_CHECKPOINT_BYTES,
                             real.CHECKPOINT_HEADER.size + num_params * 4)
            self.assertEqual(real.SCALE_D256_L4_CHECKPOINT_BYTES, 50320464)
            self.assertEqual(real.expected_checkpoint_num_params(args), num_params)
            self.assertEqual(real.expected_checkpoint_bytes(args), 50320464)
            # The incumbent D128 default is unchanged.
            legacy = self.valid_args(root)
            self.assertEqual(real.expected_checkpoint_num_params(legacy),
                             real.CHECKPOINT_NUM_PARAMS)
            self.assertEqual(real.CHECKPOINT_NUM_PARAMS, 5241472)
            self.assertEqual(real.expected_checkpoint_bytes(legacy), real.CHECKPOINT_BYTES)
            self.assertEqual(real.CHECKPOINT_BYTES, 20965968)
            expected = real.expected_checkpoint_steps(args)
            self.assertEqual(len(expected), 10)
            self.assertEqual(expected["checkpoint-step00002048.bin"], 2048)
            self.assertEqual(expected["checkpoint-step00016384.bin"], 16384)
            self.assertEqual(expected["checkpoint.bin"], 16384)
            self.assertIsNone(expected["checkpoint-best.bin"])
            stopped = real.expected_checkpoint_steps(args, 10240)
            self.assertEqual(len(stopped), 7)
            self.assertEqual(stopped["checkpoint-step00010240.bin"], 10240)
            self.assertEqual(stopped["checkpoint.bin"], 10240)
            command = real.build_run_command(args)
            self.assertIn("--seq-len 1024 --d-model 256", command)
            self.assertIn("--n-heads 8 --n-layers 4", command)
            self.assertIn("--d-ff 1024 --lr 0.0003 --seed 44", command)
            self.assertIn("--max-steps 16384 --max-rows 16384", command)
            self.assertIn("--val-rows 2048 --eval-every 2048 --eval-batches 2048", command)
            self.assertIn("--log-every 512 --save-every 2048", command)
            self.assertIn("--unique-checkpoints", command)
            self.assertIn("--early-stop-patience 2", command)
            self.assertIn("--measure-vram --vram-cap-mb 14000.0", command)
            self.assertIn("--time-budget 7200.0", command)
            self.assertIn("ctest --test-dir build-rawlm", command)
            self.assertIn("rawlm_verify_inputs.py", command)
            self.assertIn("rawlm_checkpoint_manifest.py --directory . --require-best", command)
            self.assertNotIn("--init-from", command)
            self.assertNotIn("--start-row", command)
            self.assertNotIn("--lr-final", command)
            self.assertNotIn("--init-best-val-nll", command)
            for name, value in (
                ("gpu", "L4"), ("time_budget", 3600.0), ("exec_timeout", 5400.0),
                ("upload_chunk_mib", 0), ("upload_chunk_mib", 48), ("batch_size", 2),
                ("seq_len", 512), ("d_model", 128), ("n_heads", 4),
                ("n_layers", 2), ("d_ff", 512), ("lr", 0.001), ("lr_final", 0.00003),
                ("seed", 43), ("max_steps", 8192), ("max_rows", 8192),
                ("val_rows", 1024), ("eval_every", 4096), ("eval_batches", 1024),
                ("log_every", 256), ("save_every", 4096), ("save_every", 0),
                ("unique_checkpoints", False), ("early_stop_patience", 0),
                ("early_stop_patience", 1), ("early_stop_patience", 3),
                ("allow_truncate", True), ("validate_pack", False),
                ("self_test", False), ("measure_vram", False),
                ("rawlm_skip_test", False), ("vram_cap_mb", 8000.0),
                ("run_tag", None), ("run_tag", "../bad"),
                ("init_from", "/tmp/init.bin"), ("start_row", 1),
                ("init_global_step", 1), ("checkpoint_out", None),
            ):
                with self.subTest(name=name, value=value):
                    drifted = copy.copy(args)
                    setattr(drifted, name, value)
                    with self.assertRaises(ValueError):
                        real.validate_run_profile(drifted)
            drifted = copy.copy(args)
            drifted.checkpoint_out = str(Path(root) / "unique" / "other.bin")
            with self.assertRaises(ValueError):
                real.validate_run_profile(drifted)

    def test_scale_d256_l4_checkpoint_header_and_manifest_gates(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.scale_d256_l4_args(root)
            pack = Path(root) / "pack"
            pack.mkdir()
            meta = {"vocab_size": 16374, "max_seq_len": 1024,
                    "special_ids": {"pad_id": 0, "unk_id": 1, "bos_id": 2,
                                    "eos_id": 3, "rejected_decide_id": 4}}
            (pack / "meta.json").write_text(json.dumps(meta))
            args.rawlm_pack = str(pack)
            args.checkpoint_out = str(Path(root) / "unique" / "checkpoint.bin")
            path = Path(root) / "checkpoint.bin"
            fields = (16374, 256, 8, 4, 1024, 1024, 0, 1, 2, 3, 4)
            header = real.CHECKPOINT_HEADER.pack(
                b"M5RAWLM1", 1, *fields, 44, 16384, real.SCALE_D256_L4_NUM_PARAMS)
            with path.open("wb") as handle:
                handle.write(header)
                handle.truncate(real.SCALE_D256_L4_CHECKPOINT_BYTES)
            real.verify_checkpoint_header(path, args, 16384)
            with self.assertRaises(RuntimeError):
                real.verify_checkpoint_header(path, args, 10240)
            bad_params = Path(root) / "bad-params.bin"
            bad_params.write_bytes(real.CHECKPOINT_HEADER.pack(
                b"M5RAWLM1", 1, *fields, 44, 16384, real.CHECKPOINT_NUM_PARAMS))
            with bad_params.open("ab") as handle:
                handle.truncate(real.SCALE_D256_L4_CHECKPOINT_BYTES)
            with self.assertRaisesRegex(RuntimeError, "parameter mismatch"):
                real.verify_checkpoint_header(bad_params, args, 16384)
            bad_shape = Path(root) / "bad-shape.bin"
            bad_shape.write_bytes(real.CHECKPOINT_HEADER.pack(
                b"M5RAWLM1", 1, 16374, 128, 4, 4, 512, 1024, 0, 1, 2, 3, 4,
                44, 16384, real.SCALE_D256_L4_NUM_PARAMS))
            with bad_shape.open("ab") as handle:
                handle.truncate(real.SCALE_D256_L4_CHECKPOINT_BYTES)
            with self.assertRaisesRegex(RuntimeError, "header mismatch"):
                real.verify_checkpoint_header(bad_shape, args, 16384)
            short = Path(root) / "short.bin"
            short.write_bytes(header)
            with self.assertRaises(RuntimeError):
                real.verify_checkpoint_header(short, args, 16384)
            wrong_size = Path(root) / "wrong-size.bin"
            wrong_size.write_bytes(header)
            with wrong_size.open("ab") as handle:
                handle.truncate(real.CHECKPOINT_BYTES)
            with self.assertRaisesRegex(RuntimeError, "payload size mismatch"):
                real.verify_checkpoint_header(wrong_size, args, 16384)
            # The remote manifest size gate uses the D256 checkpoint bytes.
            details = {"actual_steps": 16384, "stop_reason": "max_steps",
                       "best": {"header_step": 16384}}
            names = sorted(real.expected_checkpoint_steps(args, 16384))
            self.assertEqual(len(names), 10)

            def manifest_lines(size):
                lines = []
                for name in names:
                    sha = hashlib.sha256(name.encode()).hexdigest()
                    lines.append(f"RAWLM_CHECKPOINT_REMOTE name={name} "
                                 f"bytes={size} sha256={sha}")
                lines.append(f"RAWLM_CHECKPOINT_MANIFEST_PASS files={len(names)} "
                             f"bytes={len(names) * size}")
                return lines

            with patch.object(real, "early_stop_log_details", return_value=details):
                records, steps = real.validate_checkpoint_manifest(
                    manifest_lines(real.SCALE_D256_L4_CHECKPOINT_BYTES), args)
                self.assertEqual(set(records), set(names))
                self.assertEqual(steps["checkpoint-best.bin"], 16384)
                with self.assertRaisesRegex(RuntimeError, "unexpected checkpoint size"):
                    real.validate_checkpoint_manifest(
                        manifest_lines(real.CHECKPOINT_BYTES), args)

    def test_scale_d256_l4_early_stop_and_repeat_compare_gates(self):
        import rawlm_modal_volume as volume
        with tempfile.TemporaryDirectory() as root:
            args = self.scale_d256_l4_args(root)
            args.checkpoint_out = str(Path(root) / "unique" / "checkpoint.bin")
            self.assertTrue(real.skips_repeat_compare(args))
            self.assertFalse(real.skips_repeat_compare(self.valid_args(root)))
            self.assertTrue(real.skips_repeat_compare(
                self.continuation_args(root)))
            # Existing profiles keep their early-stop rejection.
            legacy = self.valid_args(root)
            legacy.early_stop_patience = 2
            with self.assertRaisesRegex(ValueError, "early-stopping"):
                real.validate_run_profile(legacy)
            real.validate_run_profile(self.continuation_args(root, real.B_BEST_PROFILE))
            # From-scratch early stopping still forbids an init-best baseline.
            drifted = copy.copy(args)
            drifted.init_best_val_nll = 4.5
            with self.assertRaisesRegex(ValueError, "from-scratch early stopping"):
                real.validate_inputs(drifted)
            # The repeat-delta gate is skipped without loading reference logs.
            stdout = io.StringIO()
            with patch.object(real, "load_reference_logs") as load_references, \
                    contextlib.redirect_stdout(stdout):
                self.assertEqual(real.report_repeat_deltas([], args), {})
            load_references.assert_not_called()
            self.assertIn("REPEAT_COMPARE_SKIP profile=scale-d256-l4", stdout.getvalue())
            self.assertIn("architecture-not-reference-comparable", stdout.getvalue())
            # Strict run validation skips only the repeat-delta comparison.
            result = SimpleNamespace(stdout="remote", returncode=0)
            records = {"checkpoint.bin": (real.SCALE_D256_L4_CHECKPOINT_BYTES, "0" * 64)}
            steps = {"checkpoint.bin": args.max_steps}
            details = {"actual_steps": args.max_steps, "stop_reason": "max_steps",
                       "best": {"header_step": args.max_steps}}
            stdout = io.StringIO()
            with patch.object(volume, "expected_run_positions", return_value=(1, 1)), \
                 patch.object(volume, "validate_run_log") as runlog, \
                 patch.object(real, "early_stop_log_details", return_value=details), \
                 patch.object(real, "validate_checkpoint_manifest",
                              return_value=(records, steps)) as manifest, \
                 patch.object(real, "download_strict_checkpoints") as download, \
                 patch.object(real, "report_eval_trend") as trend, \
                 patch.object(real, "report_repeat_deltas") as repeat, \
                 patch.object(real, "load_reference_logs") as load_references, \
                 contextlib.redirect_stdout(stdout):
                real.validate_strict_run(result, args)
            runlog.assert_called_once()
            manifest.assert_called_once()
            download.assert_called_once()
            trend.assert_called_once()
            repeat.assert_not_called()
            load_references.assert_not_called()
            self.assertIn("REPEAT_COMPARE_SKIP profile=scale-d256-l4", stdout.getvalue())
            self.assertIn("reference_jobs=0", stdout.getvalue())
            self.assertIn("RAWLM_STRICT_RUN_VERIFY_PASS profile=scale-d256-l4",
                          stdout.getvalue())

    def test_capture4096_profile_and_checkpoint_schedule(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            args.run_profile = "capture4096"
            args.run_tag = "capture4096-test"
            for name, value in real.RUN_PROFILES["capture4096"].items():
                setattr(args, name, value)
            real.validate_run_profile(args)
            expected = real.expected_checkpoint_steps(args)
            self.assertEqual(len(expected), 10)
            self.assertEqual(expected["checkpoint-step00000512.bin"], 512)
            self.assertEqual(expected["checkpoint-step00004096.bin"], 4096)
            self.assertEqual(expected["checkpoint.bin"], 4096)
            self.assertIsNone(expected["checkpoint-best.bin"])
            command = real.build_run_command(args)
            self.assertIn("--max-steps 4096 --max-rows 4096", command)
            self.assertIn("--val-rows 256 --eval-every 512 --eval-batches 256", command)
            self.assertIn("--log-every 64 --save-every 512", command)
            self.assertIn("ctest --test-dir build-rawlm", command)
            self.assertIn("rawlm_checkpoint_manifest.py", command)
            drifted = copy.copy(args)
            drifted.seed = 45
            with self.assertRaises(ValueError):
                real.validate_run_profile(drifted)
            drifted = copy.copy(args)
            drifted.unique_checkpoints = False
            with self.assertRaises(ValueError):
                real.validate_run_profile(drifted)

    def test_capture4096_pool_timeout_override(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "unique" / "checkpoint.bin"
            extra = f"""
                --rawlm --exec-timeout 2400 --upload-chunk-mib 32 --run-profile capture4096
                --run-tag capture4096-pool-test --rawlm-pack /tmp/pack --rawlm-vocab /tmp/vocab.json
                --checkpoint-out {checkpoint} --self-test --measure-vram --validate-pack
                --rawlm-skip-test --batch-size 1 --seq-len 1024 --d-model 128
                --n-heads 4 --n-layers 4 --d-ff 512 --lr 0.0003 --seed 44
                --max-steps 4096 --max-rows 4096 --val-rows 256
                --eval-every 512 --eval-batches 256 --log-every 64 --save-every 512
                --unique-checkpoints --vram-cap-mb 14000
            """.split()
            pool = ["--gpu", "T4", "--session", "pool-test",
                    "--exec-timeout", "3600.0", "--time-budget", "1800.0"]
            parser = real.build_parser()
            args = parser.parse_args(pool + extra)
            self.assertEqual(args.exec_timeout, 2400.0)
            real.validate_run_profile(args)
            without_override = list(extra)
            index = without_override.index("--exec-timeout")
            del without_override[index:index + 2]
            drifted = parser.parse_args(pool + without_override)
            self.assertEqual(drifted.exec_timeout, 3600.0)
            with self.assertRaisesRegex(ValueError, "exec-timeout 2400.0"):
                real.validate_run_profile(drifted)

    def test_checkpoint_names_targets_and_oexcl_parent(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            expected = real.expected_checkpoint_steps(args)
            self.assertEqual(len(expected), 18)
            self.assertEqual(expected["checkpoint-step00004096.bin"], 4096)
            self.assertEqual(expected["checkpoint-step00065536.bin"], 65536)
            self.assertIsNone(expected["checkpoint-best.bin"])
            self.assertEqual(expected["checkpoint.bin"], 65536)
            edge = copy.copy(args)
            edge.save_every = 0
            self.assertEqual(set(real.expected_checkpoint_steps(edge)),
                             {"checkpoint-best.bin", "checkpoint.bin"})
            real.validate_checkpoint_targets(args)
            os.mkdir(Path(root) / "unique", 0o700)
            with self.assertRaises(ValueError):
                real.validate_checkpoint_targets(args)

    def test_strict_and_legacy_command_boundaries(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            command = real.build_run_command(args)
            self.assertIn("--unique-checkpoints", command)
            self.assertIn("rawlm_checkpoint_manifest.py --directory . --require-best", command)
            self.assertIn("rawlm_verify_inputs.py --manifest rawlm_input_manifest.json --require-gpu T4", command)
            self.assertIn("ctest --test-dir build-rawlm --output-on-failure", command)
            self.assertIn("--max-steps 65536 --max-rows 65536", command)
            self.assertIn("--val-rows 2048 --eval-every 4096 --eval-batches 2048", command)
            self.assertIn("--time-budget 3600.0", command)
            self.assertIn("--measure-vram --vram-cap-mb 14000.0", command)
            legacy = copy.copy(args)
            legacy.run_profile = "scale32768"
            legacy.unique_checkpoints = False
            legacy_command = real.build_run_command(legacy)
            self.assertNotIn("--unique-checkpoints", legacy_command)
            self.assertNotIn("rawlm_checkpoint_manifest.py", legacy_command)
            self.assertNotIn("rawlm_verify_inputs.py", legacy_command)
            self.assertNotIn("ctest --test-dir", legacy_command)

    def test_remote_checkpoint_manifest_script(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("checkpoint.bin", "checkpoint-best.bin", "checkpoint-step00004096.bin"):
                (Path(root) / name).write_bytes(name.encode())
            script = Path(real.__file__).with_name("rawlm_checkpoint_manifest.py")
            result = subprocess.run(
                [sys.executable, str(script), "--directory", root, "--require-best"],
                text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("RAWLM_CHECKPOINT_MANIFEST_PASS files=3", result.stdout)
            for name in ("checkpoint.bin", "checkpoint-best.bin", "checkpoint-step00004096.bin"):
                sha = hashlib.sha256(name.encode()).hexdigest()
                self.assertIn(f"name={name} bytes={len(name)} sha256={sha}", result.stdout)
            (Path(root) / "checkpoint-best.bin").unlink()
            missing = subprocess.run(
                [sys.executable, str(script), "--directory", root, "--require-best"],
                text=True, capture_output=True, check=False)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("missing required checkpoints", missing.stderr)

    def manifest_lines(self, args):
        lines = []
        expected = real.expected_checkpoint_steps(args)
        records = {}
        evals = []
        updates = []
        best = None
        for step in range(4096, 65537, 4096):
            name = f"checkpoint-step{step:08d}.bin"
            lines.append(f"periodic_checkpoint: {name} step: {step}")
            nll = 10.0 - step * 0.0001
            evals.append((step, nll))
            lines.append(f"eval_step: {step} val_lm_nll: {nll:.10g}")
            best = (step, float(f"{nll:.10g}"))
            updates.append(("checkpoint-best.bin", step, float(f"{nll:.10g}")))
            lines.append(f"best_checkpoint: checkpoint-best.bin step: {step} val_lm_nll: {nll:.10g}")
        final_nll = float(f"{10.0 - 65536 * 0.0001:.10g}")
        lines.extend([
            "num_steps: 65536",
            f"val_lm_nll: {final_nll:.10g}",
            f"best_checkpoint_final: checkpoint-best.bin step: 65536 val_lm_nll: {final_nll:.10g}",
        ])
        for name in expected:
            sha = hashlib.sha256(name.encode()).hexdigest()
            records[name] = (real.CHECKPOINT_BYTES, sha)
            lines.append(f"RAWLM_CHECKPOINT_REMOTE name={name} bytes={real.CHECKPOINT_BYTES} sha256={sha}")
        lines.append(f"RAWLM_CHECKPOINT_MANIFEST_PASS files={len(records)} bytes={len(records) * real.CHECKPOINT_BYTES}")
        return lines, records

    def test_checkpoint_manifest_and_best_gates(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            lines, records = self.manifest_lines(args)
            parsed, steps = real.validate_checkpoint_manifest(lines, args)
            self.assertEqual(parsed, records)
            self.assertEqual(steps["checkpoint-best.bin"], 65536)
            with self.assertRaises(RuntimeError):
                real.validate_checkpoint_manifest(lines[:-2], args)
            wrong_size = list(lines)
            wrong_size[-2] = wrong_size[-2].replace(str(real.CHECKPOINT_BYTES), "1", 1)
            with self.assertRaises(RuntimeError):
                real.validate_checkpoint_manifest(wrong_size, args)
            bad_best = [line.replace("best_checkpoint_final: checkpoint-best.bin step: 65536",
                                     "best_checkpoint_final: checkpoint-best.bin step: 4096")
                        for line in lines]
            with self.assertRaises(RuntimeError):
                real.validate_checkpoint_manifest(bad_best, args)

    def test_checkpoint_header_verification(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            pack = Path(root) / "pack"
            pack.mkdir()
            meta = {"vocab_size": 16374, "max_seq_len": 1024,
                    "special_ids": {"pad_id": 0, "unk_id": 1, "bos_id": 2,
                                    "eos_id": 3, "rejected_decide_id": 4}}
            (pack / "meta.json").write_text(json.dumps(meta))
            args.rawlm_pack = str(pack)
            path = Path(root) / "checkpoint.bin"
            fields = (16374, 128, 4, 4, 512, 1024, 0, 1, 2, 3, 4)
            header = real.CHECKPOINT_HEADER.pack(
                b"M5RAWLM1", 1, *fields, 44, 65536, real.CHECKPOINT_NUM_PARAMS)
            with path.open("wb") as handle:
                handle.write(header)
                handle.truncate(real.CHECKPOINT_BYTES)
            real.verify_checkpoint_header(path, args, 65536)
            with self.assertRaises(RuntimeError):
                real.verify_checkpoint_header(path, args, 4096)
            bad = Path(root) / "bad.bin"
            bad.write_bytes(header)
            with self.assertRaises(RuntimeError):
                real.verify_checkpoint_header(bad, args, 65536)

    def test_strict_download_modes_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            args.max_steps = 8192
            expected = real.expected_checkpoint_steps(args)
            expected["checkpoint-best.bin"] = 4096
            records = {name: (3, hashlib.sha256(b"abc").hexdigest()) for name in expected}
            def fake_download(_auth, _session, local, remote_path=None):
                Path(local).write_bytes(b"abc")
                os.chmod(local, 0o600)
            with patch.object(real.base, "download_checkpoint", side_effect=fake_download), \
                 patch.object(real.base, "verify_checkpoint", return_value=True), \
                 patch.object(real, "verify_checkpoint_header"), \
                 contextlib.redirect_stdout(io.StringIO()):
                real.download_strict_checkpoints(args, records, expected)
            parent = Path(args.checkpoint_out).parent
            self.assertEqual(stat.S_IMODE(parent.stat().st_mode), 0o700)
            self.assertEqual(len(list(parent.iterdir())), 4)
            for path in parent.iterdir():
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                self.assertEqual(path.read_bytes(), b"abc")
            with self.assertRaises(FileExistsError):
                real.download_strict_checkpoints(args, records, expected)

    def test_chunk_upload_boundaries_and_cleanup(self):
        chunk = 32 * 1024 * 1024
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            for size in (1, chunk - 1, chunk, chunk + 1, 2 * chunk):
                with self.subTest(size=size):
                    expected = b"x" * size
                    tarball = Path(root) / f"payload-{size}.bin"
                    tarball.write_bytes(expected)
                    calls = []
                    def fake_upload(_auth, argv, timeout=120):
                        calls.append((argv[4], Path(argv[3]).read_bytes()))
                        return subprocess.CompletedProcess(
                            argv, 0, stdout="stdout-marker\n", stderr="stderr-marker\n")
                    stdout, stderr = io.StringIO(), io.StringIO()
                    with patch.object(real.base, "run_colab", side_effect=fake_upload), \
                         contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                        upload = real.upload_tarball_chunked(args, str(tarball))
                    parts = [(remote, payload) for remote, payload in calls if ".part" in remote]
                    self.assertEqual(len(parts), (size + chunk - 1) // chunk)
                    self.assertTrue(all(len(payload) <= chunk for _remote, payload in parts))
                    self.assertEqual(b"".join(payload for _remote, payload in parts), expected)
                    self.assertEqual(upload["size"], size)
                    self.assertEqual(upload["sha256"], hashlib.sha256(expected).hexdigest())
                    self.assertEqual(calls[-1][0], real.ASSEMBLER_REMOTE)
                    self.assertEqual(list(Path(root).glob("chunk-*.bin")), [])
                    self.assertIn("stdout-marker", stdout.getvalue())
                    self.assertIn("stderr-marker", stderr.getvalue())
            empty = Path(root) / "empty.bin"
            empty.write_bytes(b"")
            with patch.object(real.base, "run_colab") as mocked:
                with self.assertRaises(ValueError):
                    real.upload_tarball_chunked(args, str(empty))
                mocked.assert_not_called()
            args.upload_chunk_mib = 49
            with patch.object(real.base, "run_colab") as mocked:
                with self.assertRaises(ValueError):
                    real.upload_tarball_chunked(args, str(tarball))
                mocked.assert_not_called()

    def test_chunk_upload_failure_captures_streams_without_retry(self):
        chunk = 32 * 1024 * 1024
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            tarball = Path(root) / "payload.bin"
            tarball.write_bytes(b"x" * (chunk + 1))
            calls = []
            def fake_upload(_auth, argv, timeout=120):
                calls.append(argv)
                if len(calls) == 1:
                    return subprocess.CompletedProcess(argv, 0, stdout="first-ok\n", stderr="")
                return subprocess.CompletedProcess(
                    argv, 1, stdout="visible-stdout-error\n", stderr="visible-stderr-error\n")
            stdout, stderr = io.StringIO(), io.StringIO()
            with patch.object(real.base, "run_colab", side_effect=fake_upload), \
                 contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                with self.assertRaisesRegex(RuntimeError, "chunk-001"):
                    real.upload_tarball_chunked(args, str(tarball))
            self.assertEqual(len(calls), 2)
            self.assertIn("visible-stdout-error", stdout.getvalue())
            self.assertIn("visible-stderr-error", stderr.getvalue())

    def test_remote_assembler_success_and_failure_boundaries(self):
        script = Path(real.__file__).with_name("rawlm_assemble.py")
        def invoke(root, parts, size, sha):
            return subprocess.run(
                [sys.executable, str(script), "--output", str(Path(root) / "assembled.bin"),
                 "--size", str(size), "--sha256", sha, "--parts", *map(str, parts)],
                text=True, capture_output=True, check=False)
        with tempfile.TemporaryDirectory() as root:
            first, second = Path(root) / "p0", Path(root) / "p1"
            first.write_bytes(b"abc"); second.write_bytes(b"def")
            expected = b"abcdef"
            result = invoke(root, [first, second], len(expected), hashlib.sha256(expected).hexdigest())
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((Path(root) / "assembled.bin").read_bytes(), expected)
            self.assertFalse(first.exists() and second.exists())
            self.assertIn("REMOTE_TARBALL_ASSEMBLY_PASS chunks=2", result.stdout)
            self.assertIn("REMOTE_TARBALL_PART_CLEANUP_PASS chunks=2", result.stdout)
        for mode in ("missing", "sha", "size"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as root:
                first, second = Path(root) / "p0", Path(root) / "p1"
                first.write_bytes(b"abc"); second.write_bytes(b"def")
                expected = b"abcdef"
                parts = [first, second]
                size, sha = len(expected), hashlib.sha256(expected).hexdigest()
                if mode == "missing":
                    parts.append(Path(root) / "missing")
                elif mode == "sha":
                    sha = "0" * 64
                else:
                    size += 1
                result = invoke(root, parts, size, sha)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((Path(root) / "assembled.bin").exists())
                self.assertTrue(first.exists() and second.exists())
                self.assertEqual(list(Path(root).glob("*.assembling-*")), [])

    def test_runner_assembly_and_legacy_stream_capture(self):
        upload = {"parts": ["/content/payload.part000"], "size": 3, "sha256": "a" * 64,
                  "assembler": {"remote": real.ASSEMBLER_REMOTE, "bytes": 10, "sha256": "b" * 64}}
        rendered = real.render_chunked_runner("before\n# 1. Extract the repo\nafter", upload)
        compile(rendered, "<chunked-runner>", "exec")
        self.assertLess(rendered.index("assembler SHA-256 mismatch"),
                        rendered.index("subprocess.run"))
        self.assertLess(rendered.index("os.remove(ASSEMBLER)"),
                        rendered.index("# 1. Extract the repo"))
        stderr = io.StringIO()
        failure = subprocess.CompletedProcess(
            ["upload"], 1, stdout="legacy-stdout-error\n", stderr="legacy-stderr-error\n")
        with patch.object(real.base, "run_colab", return_value=failure) as mocked, \
             contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit):
                real.base.upload_tarball("adc", "session", "/tmp/unused.tar.gz")
        self.assertEqual(mocked.call_count, 2)
        self.assertIn("legacy-stdout-error", stderr.getvalue())
        self.assertIn("legacy-stderr-error", stderr.getvalue())

    def test_rendered_runner_executes_assembly_with_string_size(self):
        with tempfile.TemporaryDirectory() as root_name:
            root = Path(root_name)
            payload = b"abcdef"
            first = root / "payload.part000"
            second = root / "payload.part001"
            first.write_bytes(payload[:3])
            second.write_bytes(payload[3:])
            assembler = root / "rawlm_assemble.py"
            assembler_bytes = Path(real.__file__).with_name("rawlm_assemble.py").read_bytes()
            assembler.write_bytes(assembler_bytes)
            tarball = root / "assembled.tar.gz"
            upload = {
                "parts": [str(first), str(second)],
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "assembler": {"remote": str(assembler), "bytes": len(assembler_bytes),
                              "sha256": hashlib.sha256(assembler_bytes).hexdigest()},
            }
            runner_src = (
                "import hashlib, os, shutil, subprocess, sys, tarfile\n"
                f"WORKDIR={str(root / 'work')!r}\n"
                f"TARBALL={str(tarball)!r}\n"
                "RUN_CMD='true'\n"
                "WANT_CHECKPOINT=False\n"
                "# 1. Extract the repo\n"
            )
            rendered = real.render_chunked_runner(runner_src, upload)
            self.assertIn("assembler_argv = [str(arg) for arg in", rendered)
            self.assertIn("capture_output=True", rendered)
            self.assertIn("REMOTE_ASSEMBLER_STDOUT_BEGIN", rendered)
            # Execute the exact generated assembly path, stopping only before extraction/build.
            assembly_only = rendered.replace("# 1. Extract the repo", "sys.exit(0)", 1)
            script = root / "assembly_only.py"
            script.write_text(assembly_only, encoding="utf-8")
            result = subprocess.run([sys.executable, str(script)], text=True,
                                    capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(tarball.read_bytes(), payload)
            self.assertFalse(first.exists() or second.exists() or assembler.exists())
            self.assertIn("REMOTE_TARBALL_ASSEMBLY_PASS chunks=2 bytes=6", result.stdout)
            self.assertIn("REMOTE_TARBALL_PART_CLEANUP_PASS chunks=2", result.stdout)
            self.assertIn("REMOTE_ASSEMBLER_CLEANUP_PASS", result.stdout)
            self.assertIn("REMOTE_ASSEMBLER_STDOUT_BEGIN", result.stdout)
            self.assertIn("REMOTE_ASSEMBLER_STDOUT_END", result.stdout)
            self.assertEqual(result.stdout.count("REMOTE_TARBALL_ASSEMBLY_PASS"), 1)
            self.assertEqual(result.stdout.count("REMOTE_TARBALL_PART_CLEANUP_PASS"), 1)

    def test_rendered_runner_captures_failed_assembler_streams(self):
        with tempfile.TemporaryDirectory() as root_name:
            root = Path(root_name)
            part = root / "payload.part000"
            part.write_bytes(b"abc")
            assembler = root / "assembler.py"
            assembler_bytes = (b"import sys\n"
                               b"print('assembler-out-marker')\n"
                               b"print('assembler-err-marker', file=sys.stderr)\n"
                               b"sys.exit(7)\n")
            assembler.write_bytes(assembler_bytes)
            tarball = root / "assembled.tar.gz"
            upload = {
                "parts": [str(part)], "size": 3, "sha256": "a" * 64,
                "assembler": {"remote": str(assembler), "bytes": len(assembler_bytes),
                              "sha256": hashlib.sha256(assembler_bytes).hexdigest()},
            }
            runner_src = (
                "import hashlib, os, shutil, subprocess, sys, tarfile\n"
                f"WORKDIR={str(root / 'work')!r}\n"
                f"TARBALL={str(tarball)!r}\n"
                "RUN_CMD='true'\nWANT_CHECKPOINT=False\n"
                "# 1. Extract the repo\n"
            )
            rendered = real.render_chunked_runner(runner_src, upload)
            assembly_only = rendered.replace("# 1. Extract the repo", "sys.exit(0)", 1)
            script = root / "assembly_only.py"
            script.write_text(assembly_only, encoding="utf-8")
            result = subprocess.run([sys.executable, str(script)], text=True,
                                    capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("REMOTE_ASSEMBLER_STDOUT_BEGIN", result.stdout)
            self.assertIn("assembler-out-marker", result.stdout)
            self.assertIn("REMOTE_ASSEMBLER_STDERR_BEGIN", result.stdout)
            self.assertIn("assembler-err-marker", result.stdout)
            self.assertIn("both streams captured", result.stderr)
            self.assertNotIn("REMOTE_ASSEMBLER_CLEANUP_PASS", result.stdout)
            self.assertTrue(assembler.exists() and part.exists())
            self.assertFalse(tarball.exists())

    def test_chunk_evidence_markers_fail_closed(self):
        records = [
            {"remote": "/content/payload.part000", "bytes": 3, "sha256": "a" * 64},
            {"remote": "/content/payload.part001", "bytes": 2, "sha256": "b" * 64},
        ]
        upload = {"parts": [r["remote"] for r in records], "part_records": records,
                  "size": 5, "sha256": "c" * 64, "chunk_bytes": 32 * 1024 * 1024,
                  "assembler": {"remote": real.ASSEMBLER_REMOTE, "bytes": 10, "sha256": "d" * 64}}
        lines = [
            "RAWLM_UPLOAD_PASS label=chunk-000 bytes=3 sha256=" + "a" * 64 + " remote=/content/payload.part000",
            "RAWLM_UPLOAD_PASS label=chunk-001 bytes=2 sha256=" + "b" * 64 + " remote=/content/payload.part001",
            "RAWLM_UPLOAD_PASS label=assembler bytes=10 sha256=" + "d" * 64 + " remote=" + real.ASSEMBLER_REMOTE,
            "RAWLM_CHUNKED_UPLOAD_PASS chunks=2 bytes=5 sha256=" + "c" * 64 + " chunk_bytes=33554432",
            "REMOTE_TARBALL_ASSEMBLY_PASS chunks=2 bytes=5 sha256=" + "c" * 64,
            "REMOTE_TARBALL_PART_CLEANUP_PASS chunks=2",
            "REMOTE_ASSEMBLER_CLEANUP_PASS",
        ]
        upload["local_markers"] = lines[:4]
        remote_lines = lines[4:]
        real.validate_chunked_upload_log(remote_lines, upload)
        missing_local = copy.copy(upload)
        missing_local["local_markers"] = lines[1:4]
        with self.assertRaisesRegex(RuntimeError, "missing chunk/assembly evidence"):
            real.validate_chunked_upload_log(remote_lines, missing_local)
        for marker in (lines[-2], lines[-1]):
            with self.subTest(marker=marker):
                with self.assertRaisesRegex(RuntimeError, "missing chunk/assembly evidence"):
                    real.validate_chunked_upload_log(
                        [line for line in remote_lines if line != marker], upload)

    def test_strict_run_separates_local_and_remote_marker_streams(self):
        import rawlm_modal_volume as volume
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            remote = "/content/payload.part000"
            record = {"remote": remote, "bytes": 3, "sha256": "a" * 64,
                      "marker": "RAWLM_UPLOAD_PASS label=chunk-000 bytes=3 sha256=" + "a" * 64 + " remote=" + remote}
            assembler_marker = ("RAWLM_UPLOAD_PASS label=assembler bytes=10 sha256=" + "d" * 64
                                + " remote=" + real.ASSEMBLER_REMOTE)
            summary = "RAWLM_CHUNKED_UPLOAD_PASS chunks=1 bytes=3 sha256=" + "c" * 64 + " chunk_bytes=33554432"
            upload = {"parts": [remote], "part_records": [record], "size": 3, "sha256": "c" * 64,
                      "chunk_bytes": 32 * 1024 * 1024,
                      "assembler": {"remote": real.ASSEMBLER_REMOTE, "bytes": 10, "sha256": "d" * 64},
                      "local_markers": [record["marker"], assembler_marker, summary]}
            remote_lines = [
                "REMOTE_TARBALL_ASSEMBLY_PASS chunks=1 bytes=3 sha256=" + "c" * 64,
                "REMOTE_TARBALL_PART_CLEANUP_PASS chunks=1",
                "REMOTE_ASSEMBLER_CLEANUP_PASS",
            ]
            result = SimpleNamespace(stdout="\n".join(remote_lines), returncode=0)
            self.assertNotIn("RAWLM_UPLOAD_PASS", result.stdout)
            with patch.object(volume, "expected_run_positions", return_value=(1, 1)), \
                 patch.object(volume, "validate_run_log"), \
                 patch.object(real, "validate_checkpoint_manifest",
                              return_value=({"checkpoint.bin": (real.CHECKPOINT_BYTES, "0" * 64)},
                                            {"checkpoint.bin": 65536})), \
                 patch.object(real, "report_eval_trend"), \
                 patch.object(real, "download_strict_checkpoints") as download, \
                 patch.object(real, "report_repeat_deltas", return_value={"ref": {}}), \
                 contextlib.redirect_stdout(io.StringIO()):
                real.validate_strict_run(result, args, {"ref": (1, {})}, upload)
            download.assert_called_once()

    def test_checkpoint_download_precedes_marker_failure(self):
        import rawlm_modal_volume as volume
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            result = SimpleNamespace(stdout="remote", returncode=0)
            events = []
            records = {"checkpoint.bin": (real.CHECKPOINT_BYTES, "0" * 64)}
            steps = {"checkpoint.bin": 65536}
            def manifest(_lines, _args):
                events.append("manifest")
                return records, steps
            def download(_args, _records, _steps):
                events.append("download")
            def marker_failure(_lines, _upload):
                events.append("marker")
                raise RuntimeError("marker gate failed")
            with patch.object(volume, "expected_run_positions", return_value=(1, 1)), \
                 patch.object(volume, "validate_run_log",
                              side_effect=lambda *_args: events.append("runlog")), \
                 patch.object(real, "validate_checkpoint_manifest", side_effect=manifest), \
                 patch.object(real, "download_strict_checkpoints", side_effect=download), \
                 patch.object(real, "validate_chunked_upload_log", side_effect=marker_failure), \
                 patch.object(real, "report_eval_trend",
                              side_effect=lambda *_args: events.append("trend")), \
                 patch.object(real, "report_repeat_deltas",
                              side_effect=lambda *_args: events.append("repeat")), \
                 contextlib.redirect_stdout(io.StringIO):
                with self.assertRaisesRegex(RuntimeError, "marker gate failed"):
                    real.validate_strict_run(result, args, {"ref": (1, {})}, object())
            self.assertEqual(events, ["runlog", "manifest", "download", "marker"])

    def test_exec_timeout_is_caught_and_returns_failure(self):
        import rawlm_modal_volume as volume
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            class Parser:
                def parse_args(self, _argv):
                    return args
                def error(self, message):
                    raise AssertionError(message)
            def run_colab(_auth, argv, timeout=120):
                if argv[0] == "exec":
                    raise subprocess.TimeoutExpired("colab exec", timeout)
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
            stderr = io.StringIO()
            def fake_tarball(dest, _args, _entries):
                Path(dest).write_bytes(b"tar")
                return 0
            with patch.object(real, "build_parser", return_value=Parser()), \
                 patch.object(real, "validate_inputs"), \
                 patch.object(real, "build_run_command", return_value="true"), \
                 patch.object(real, "load_reference_logs", return_value={}), \
                 patch.object(real, "make_tarball", side_effect=fake_tarball), \
                 patch.object(volume, "build_input_manifest", return_value=([], None, None)), \
                 patch.object(real.base, "ensure_session"), \
                 patch.object(real.base, "upload_tarball"), \
                 patch.object(real.base, "run_colab", side_effect=run_colab), \
                 contextlib.redirect_stderr(stderr):
                rc = real.main([])
            self.assertEqual(rc, 1)
            self.assertIn("remote exec timeout", stderr.getvalue())

    def test_position_mismatch_fails_after_artifact_preservation(self):
        import rawlm_modal_volume as volume
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            result = SimpleNamespace(stdout="", returncode=0)
            events = []
            def fail_repeat(*_args):
                events.append("repeat")
                raise RuntimeError("REPEAT_COMPARE_ISSUES")
            with patch.object(volume, "expected_run_positions", return_value=(1, 1)), \
                 patch.object(volume, "validate_run_log"), \
                 patch.object(real, "validate_checkpoint_manifest",
                              return_value=({"checkpoint.bin": (real.CHECKPOINT_BYTES, "0" * 64)},
                                            {"checkpoint.bin": 65536})), \
                 patch.object(real, "report_eval_trend"), \
                 patch.object(real, "download_strict_checkpoints",
                              side_effect=lambda *_args: events.append("download")), \
                 patch.object(real, "report_repeat_deltas", side_effect=fail_repeat):
                with self.assertRaisesRegex(RuntimeError, "REPEAT_COMPARE_ISSUES"):
                    real.validate_strict_run(result, args, {"reference": (1, {})})
            self.assertEqual(events, ["download", "repeat"])

    def test_tarball_remote_input_and_gpu_verification(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.valid_args(root)
            pack = Path(root) / "pack"
            pack.mkdir()
            args.rawlm_pack = str(pack)
            vocab = Path(root) / "vocab.json"
            args.rawlm_vocab = str(vocab)
            files = [pack / "meta.json"]
            files.extend(pack / f"{split}_{suffix}.bin"
                         for split in ("train", "val")
                         for suffix in real.PACK_SUFFIXES)
            files.append(vocab)
            entries = []
            for index, path in enumerate(files):
                payload = f"fixture-{index}-{path.name}".encode()
                path.write_bytes(payload)
                entries.append({"local": str(path), "bytes": len(payload),
                                "sha256": hashlib.sha256(payload).hexdigest()})
            tarball = Path(root) / "payload.tar.gz"
            real.make_tarball(tarball, args, entries)
            extracted = Path(root) / "extracted"
            extracted.mkdir()
            with tarfile.open(tarball) as archive:
                self.assertEqual(archive.getmember("rawlm_input_manifest.json").mode, 0o600)
                archive.extractall(extracted, filter="data")
            script = extracted / "rawlm_verify_inputs.py"
            result = subprocess.run(
                [sys.executable, str(script), "--manifest", "rawlm_input_manifest.json"],
                cwd=extracted, text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("REMOTE_INPUT_VERIFY_PASS files=10", result.stdout)
            fake_bin = Path(root) / "bin"
            fake_bin.mkdir()
            nvidia_smi = fake_bin / "nvidia-smi"
            nvidia_smi.write_text("#!/bin/sh\necho 'Tesla T4'\n")
            nvidia_smi.chmod(0o700)
            env = dict(os.environ, PATH=f"{fake_bin}:{os.environ['PATH']}")
            gpu = subprocess.run(
                [sys.executable, str(script), "--manifest", "rawlm_input_manifest.json",
                 "--require-gpu", "T4"],
                cwd=extracted, env=env, text=True, capture_output=True, check=False)
            self.assertEqual(gpu.returncode, 0, gpu.stderr)
            self.assertIn("REMOTE_GPU_VERIFY_PASS name=Tesla T4", gpu.stdout)
            nvidia_smi.write_text("#!/bin/sh\necho 'L4'\n")
            wrong_gpu = subprocess.run(
                [sys.executable, str(script), "--manifest", "rawlm_input_manifest.json",
                 "--require-gpu", "T4"],
                cwd=extracted, env=env, text=True, capture_output=True, check=False)
            self.assertNotEqual(wrong_gpu.returncode, 0)
            (extracted / "rawlm_vocab.json").write_bytes(b"corrupted")
            corrupted = subprocess.run(
                [sys.executable, str(script), "--manifest", "rawlm_input_manifest.json"],
                cwd=extracted, text=True, capture_output=True, check=False)
            self.assertNotEqual(corrupted.returncode, 0)
            self.assertIn("identity mismatch", corrupted.stderr)

    def test_repeat_deltas_shorter_run_uses_shared_prefix(self):
        import rawlm_modal_volume as volume
        current = [
            "step: 1 train_lm_nll: 10 predicted_positions: 100 elapsed_sec: 1",
            "step: 512 train_lm_nll: 9.75 predicted_positions: 200 elapsed_sec: 2",
        ]
        reference_lines = current + [
            "step: 1024 train_lm_nll: 9.5 predicted_positions: 300 elapsed_sec: 3",
        ]
        references = {"ref": (16384, volume._training_step_records(reference_lines))}
        args = SimpleNamespace(max_steps=512)
        with contextlib.redirect_stdout(io.StringIO()):
            summaries = real.report_repeat_deltas(current, args, references)
        self.assertEqual(summaries["ref"]["shared_steps"], 2)
        self.assertEqual(summaries["ref"]["max_step"], 1)
        self.assertAlmostEqual(summaries["ref"]["max_abs_dnll"], 0.0)

    def test_repeat_deltas_and_position_mismatch(self):
        import rawlm_modal_volume as volume
        steps = sorted(set([1] + list(range(512, 32769, 512))))
        current = [f"step: {step} train_lm_nll: 10 predicted_positions: 1 elapsed_sec: {i + 1}"
                   for i, step in enumerate(steps)]
        def reference(job, limit):
            lines = [f"num_steps: {limit}", "REMOTE_EXIT_CODE=0",
                     f"RUN_LOG_VERIFY_PASS profile=scale{limit} steps={limit}"]
            ref_steps = sorted(set([1] + list(range(512, limit + 1, 512))))
            lines.extend(f"step: {step} train_lm_nll: 9.5 predicted_positions: 1 elapsed_sec: {i + 1}"
                         for i, step in enumerate(ref_steps))
            return "\n".join(lines)
        payloads = {job: reference(job, 32768 if job == "173c86bf" else 16384).encode()
                    for job in ("32bf9032", "173c86bf", "37f46601")}
        pins = {job: (32768 if job == "173c86bf" else 16384,
                      hashlib.sha256(payload).hexdigest())
                for job, payload in payloads.items()}
        def fake_open(path, *args, **kwargs):
            job = Path(path).name.split(".")[0]
            return io.BytesIO(payloads[job])
        with patch.object(real, "REFERENCE_LOGS", pins), \
             patch("builtins.open", side_effect=fake_open), contextlib.redirect_stdout(io.StringIO()):
            summaries = real.report_repeat_deltas(current, None)
        self.assertEqual(summaries["32bf9032"]["shared_steps"], 33)
        self.assertEqual(summaries["173c86bf"]["shared_steps"], 65)
        self.assertEqual(summaries["37f46601"]["max_abs_dnll"], 0.5)
        mismatch = list(current)
        mismatch[1] = mismatch[1].replace("predicted_positions: 1", "predicted_positions: 2")
        with patch.object(real, "REFERENCE_LOGS", pins), \
             patch("builtins.open", side_effect=fake_open), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "REPEAT_COMPARE_ISSUES"):
                real.report_repeat_deltas(mismatch, None)
        bad_pins = dict(pins)
        bad_pins["32bf9032"] = (16384, "0" * 64)
        with patch.object(real, "REFERENCE_LOGS", bad_pins), \
             patch("builtins.open", side_effect=fake_open):
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                real.load_reference_logs()


    def test_continuation_profiles_render_and_legacy_default_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            legacy = self.valid_args(root)
            legacy_command = real.build_run_command(legacy)
            self.assertNotIn("--lr-final", legacy_command)
            self.assertNotIn("--start-row", legacy_command)
            for name, value in (("lr_final", 0.00003), ("start_row", 1)):
                drifted = copy.copy(legacy)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_run_profile(drifted)

            commands = {}
            for profile, final in (("best122880-fixed8192", -1.0),
                                   ("best122880-decay8192", 0.00003)):
                with self.subTest(profile=profile):
                    args = self.continuation_args(root, profile)
                    real.validate_run_profile(args)
                    self.assertEqual(args.lr_final, final)
                    self.assertEqual(args.start_row, 122880)
                    self.assertEqual(args.max_steps, 8192)
                    self.assertEqual(args.max_rows, 131072)
                    command = real.build_run_command(args)
                    commands[profile] = command
                    self.assertIn(f"--lr-final {final}", command)
                    self.assertIn("--start-row 122880", command)
                    self.assertIn("--init-from init.bin", command)
                    self.assertIn("--max-steps 8192 --max-rows 131072", command)
                    expected = real.expected_checkpoint_steps(args)
                    self.assertEqual(len(expected), 6)
                    self.assertEqual(expected["checkpoint-step00002048.bin"], 2048)
                    self.assertEqual(expected["checkpoint-step00008192.bin"], 8192)
                    self.assertEqual(expected["checkpoint.bin"], 8192)
                    for name, value in (("lr_final", 0.0002), ("start_row", 0),
                                        ("init_from", None), ("max_steps", 8191)):
                        drifted = copy.copy(args)
                        setattr(drifted, name, value)
                        with self.assertRaises(ValueError):
                            real.validate_run_profile(drifted)
            self.assertEqual(
                commands["best122880-fixed8192"].replace(
                    "--lr-final -1.0", "--lr-final 3e-05"),
                commands["best122880-decay8192"])

    def test_continuation_invalid_numeric_args_fail_locally(self):
        with tempfile.TemporaryDirectory() as root:
            base = self.continuation_args(root)
            cases = [
                ("lr_final", 0.001, None),
                ("lr_final", -0.5, None),
                ("lr_final", float("nan"), None),
                ("lr_final", float("inf"), None),
                ("lr_final", 0.00003, 0),
                ("start_row", -1, None),
                ("start_row", 131072, None),
                ("start_row", 122880, 8193),
            ]
            for name, value, max_steps in cases:
                with self.subTest(name=name, value=value, max_steps=max_steps):
                    args = copy.copy(base)
                    # Bypass profile drift checking so the numeric validator is
                    # exercised directly before any pack/file access.
                    args.run_profile = None
                    setattr(args, name, value)
                    if max_steps is not None:
                        args.max_steps = max_steps
                    with self.assertRaises(ValueError):
                        real.validate_inputs(args)

    def test_continuation_init_identity_mode_and_header_gates(self):
        self.assertEqual(real.CONTINUATION_INIT_BYTES, 20965968)
        self.assertEqual(real.CONTINUATION_INIT_SHA256,
                         "5e189367b6292860dd0968ae496e5e90e73b8cbdf3e5329713fb9be526f3e93d")
        self.assertEqual(real.CONTINUATION_INIT_STEP, 122880)
        self.assertEqual(real.CONTINUATION_INIT_SEED, 44)
        self.assertEqual(real.CONTINUATION_INIT_NUM_PARAMS, 5241472)
        with tempfile.TemporaryDirectory() as root:
            args = self.continuation_args(root)
            path = self.make_init_fixture(root, args)
            original = path.read_bytes()
            with self.init_identity_patches(path):
                real.validate_continuation_init(args)
                path.chmod(0o644)
                with self.assertRaisesRegex(ValueError, "mode"):
                    real.validate_continuation_init(args)
                path.chmod(0o600)
                with patch.object(real, "CONTINUATION_INIT_SHA256", "0" * 64):
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        real.validate_continuation_init(args)
                with path.open("ab") as handle:
                    handle.write(b"x")
                with self.assertRaisesRegex(ValueError, "size"):
                    real.validate_continuation_init(args)
                path.write_bytes(original)
                path.chmod(0o600)
                args.init_from = str(Path(root) / "other.bin")
                with self.assertRaisesRegex(ValueError, "exact pinned"):
                    real.validate_continuation_init(args)
                args.init_from = str(path)

        for kwargs in ({"step": 122881}, {"seed": 45}, {"magic": b"BADMAGIC"}):
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as root:
                args = self.continuation_args(root)
                path = self.make_init_fixture(root, args, **kwargs)
                # Re-pin the bytes so the header check, rather than the SHA
                # check, is the gate exercised by each case.
                with self.init_identity_patches(path):
                    with self.assertRaisesRegex(ValueError, "header"):
                        real.validate_continuation_init(args)

        with tempfile.TemporaryDirectory() as root:
            args = self.continuation_args(root)
            path = self.make_init_fixture(root, args, num_params=2)
            with self.init_identity_patches(path, num_params=3):
                with self.assertRaisesRegex(ValueError, "header"):
                    real.validate_continuation_init(args)

        with tempfile.TemporaryDirectory() as root:
            args = self.continuation_args(root)
            path = self.make_init_fixture(root, args)
            link = Path(root) / "init-link.bin"
            link.symlink_to(path)
            args.init_from = str(link)
            with self.init_identity_patches(link):
                with self.assertRaisesRegex(ValueError, "regular"):
                    real.validate_continuation_init(args)

    def test_continuation_manifest_and_remote_init_tamper(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.continuation_args(root)
            init = self.make_init_fixture(root, args)
            pack = Path(args.rawlm_pack)
            files = [pack / "meta.json"]
            for split in ("train", "val"):
                for suffix in real.PACK_SUFFIXES:
                    path = pack / f"{split}_{suffix}.bin"
                    path.write_bytes(f"{split}-{suffix}".encode())
                    path.chmod(0o600)
                    files.append(path)
            vocab = Path(root) / "vocab.json"
            vocab.write_bytes(b"{}")
            vocab.chmod(0o600)
            args.rawlm_vocab = str(vocab)
            files.append(vocab)
            entries = []
            for path in files:
                payload = path.read_bytes()
                entries.append({"local": str(path), "bytes": len(payload),
                                "sha256": hashlib.sha256(payload).hexdigest()})
            init_payload = init.read_bytes()
            entries.append({"local": str(init), "bytes": len(init_payload),
                            "sha256": hashlib.sha256(init_payload).hexdigest()})
            with self.init_identity_patches(init):
                tarball = Path(root) / "payload.tar.gz"
                real.make_tarball(tarball, args, entries)
                with tarfile.open(tarball) as archive:
                    manifest = json.load(archive.extractfile("rawlm_input_manifest.json"))
                    self.assertEqual(manifest["init.bin"], {
                        "bytes": len(init_payload),
                        "sha256": hashlib.sha256(init_payload).hexdigest(),
                    })
                    self.assertEqual(archive.getmember("init.bin").mode, 0o600)
                    extracted = Path(root) / "extracted"
                    extracted.mkdir()
                    archive.extractall(extracted, filter="data")
                script = extracted / "rawlm_verify_inputs.py"
                result = subprocess.run(
                    [sys.executable, str(script), "--manifest", "rawlm_input_manifest.json"],
                    cwd=extracted, text=True, capture_output=True, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("REMOTE_INPUT_VERIFY_PASS files=11", result.stdout)

                with self.assertRaisesRegex(ValueError, "missing init.bin"):
                    real.make_tarball(Path(root) / "missing-init.tar.gz", args, entries[:-1])

                extracted_init = extracted / "init.bin"
                extracted_init.write_bytes(b"tampered")
                tampered = subprocess.run(
                    [sys.executable, str(script), "--manifest", "rawlm_input_manifest.json"],
                    cwd=extracted, text=True, capture_output=True, check=False)
                self.assertNotEqual(tampered.returncode, 0)
                self.assertIn("identity mismatch", tampered.stderr)

                extracted_init.write_bytes(init_payload)
                extracted_init.unlink()
                missing = subprocess.run(
                    [sys.executable, str(script), "--manifest", "rawlm_input_manifest.json"],
                    cwd=extracted, text=True, capture_output=True, check=False)
                self.assertNotEqual(missing.returncode, 0)

                (extracted / "actual-init.bin").write_bytes(init_payload)
                extracted_init.symlink_to("actual-init.bin")
                symlinked = subprocess.run(
                    [sys.executable, str(script), "--manifest", "rawlm_input_manifest.json"],
                    cwd=extracted, text=True, capture_output=True, check=False)
                self.assertNotEqual(symlinked.returncode, 0)
                self.assertIn("unsafe extracted input", symlinked.stderr)
                extracted_init.unlink()
                (extracted / "actual-init.bin").unlink()

                extracted_init.write_bytes(init_payload)
                manifest["init.bin"]["sha256"] = "0" * 64
                (extracted / "rawlm_input_manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8")
                bad_manifest = subprocess.run(
                    [sys.executable, str(script), "--manifest", "rawlm_input_manifest.json"],
                    cwd=extracted, text=True, capture_output=True, check=False)
                self.assertNotEqual(bad_manifest.returncode, 0)

    def test_continuation_expected_positions_and_wrap_rejection(self):
        import rawlm_modal_volume as volume
        train = [1023, 1022, 2, 1, 5, 6, 7, 8]
        val = [1023, 8]
        def lengths(_pack, split, _rows):
            return train if split == "train" else val
        args = SimpleNamespace(rawlm_pack="unused", max_rows=8, val_rows=2,
                               max_steps=4, batch_size=1, start_row=4,
                               run_profile="best122880-fixed8192")
        with patch.object(volume, "_read_lengths", side_effect=lengths):
            self.assertEqual(volume.expected_run_positions(args), (22, 1029))
            wrap = copy.copy(args)
            wrap.start_row = 5
            with self.assertRaisesRegex(ValueError, "wrap"):
                volume.expected_run_positions(wrap)
            batch_wrap = copy.copy(args)
            batch_wrap.max_steps = 3
            batch_wrap.batch_size = 2
            with self.assertRaisesRegex(ValueError, "wrap"):
                volume.expected_run_positions(batch_wrap)
            incomplete = copy.copy(args)
            incomplete.max_steps = 3
            with self.assertRaisesRegex(ValueError, "exactly once"):
                volume.expected_run_positions(incomplete)
            outside = copy.copy(args)
            outside.start_row = 8
            with self.assertRaisesRegex(ValueError, "outside"):
                volume.expected_run_positions(outside)
            legacy = copy.copy(args)
            legacy.run_profile = "scale65536"
            legacy.start_row = 0
            legacy.max_steps = 5
            self.assertEqual(volume.expected_run_positions(legacy), (2048, 1029))

    def test_continuation_warm_start_log_and_from_scratch_rejection(self):
        import rawlm_modal_volume as volume
        with tempfile.TemporaryDirectory() as root:
            args = self.continuation_args(root)
            marker = "init: warm-start checkpoint=init.bin saved_step=122880"
            lines = self.continuation_log(args, marker)
            with contextlib.redirect_stdout(io.StringIO()):
                volume.validate_run_log(lines, args, 123, 45)
            for bad_marker in (
                    f"init: from-scratch seed={args.seed}",
                    "init: warm-start checkpoint=init.bin saved_step=122881",
                    "init: warm-start checkpoint=other.bin saved_step=122880"):
                with self.subTest(marker=bad_marker):
                    bad = [bad_marker if line.startswith("init:") else line for line in lines]
                    with self.assertRaisesRegex(RuntimeError, "warm-start"):
                        volume.validate_run_log(bad, args, 123, 45)
            duplicate = lines + [marker]
            with self.assertRaisesRegex(RuntimeError, "warm-start"):
                volume.validate_run_log(duplicate, args, 123, 45)

            legacy = self.valid_args(root)
            legacy_lines = self.continuation_log(legacy, marker)
            with self.assertRaisesRegex(RuntimeError, "from-scratch"):
                volume.validate_run_log(legacy_lines, legacy, 123, 45)

    def test_continuation_lr_schedule_and_cursor_fail_closed(self):
        import rawlm_modal_volume as volume
        with tempfile.TemporaryDirectory() as root:
            for profile in ("best122880-fixed8192", "best122880-decay8192"):
                with self.subTest(profile=profile):
                    args = self.continuation_args(root, profile)
                    marker = "init: warm-start checkpoint=init.bin saved_step=122880"
                    lines = self.continuation_log(args, marker)
                    with contextlib.redirect_stdout(io.StringIO()):
                        volume.validate_run_log(lines, args, 123, 45)

                    bad_cursor = ["cursor_start: 122881" if line.startswith("cursor_start:")
                                  else line for line in lines]
                    with self.assertRaisesRegex(RuntimeError, "cursor"):
                        volume.validate_run_log(bad_cursor, args, 123, 45)

                    bad_schedule = ["lr_schedule: lr=0.000300000014 lr_final=-1 warmup=0 max_steps=8191"
                                    if line.startswith("lr_schedule:") else line
                                    for line in lines]
                    with self.assertRaisesRegex(RuntimeError, "schedule header"):
                        volume.validate_run_log(bad_schedule, args, 123, 45)

                    missing_lr = [line for line in lines
                                  if not line.startswith("lr_step 512:")]
                    with self.assertRaisesRegex(RuntimeError, "float32 schedule"):
                        volume.validate_run_log(missing_lr, args, 123, 45)

                    bad_lr = list(lines)
                    first = next(i for i, line in enumerate(bad_lr)
                                 if line.startswith("lr_step 1:"))
                    bad_lr[first] = "lr_step 1: lr=2.99999992e-05"
                    with self.assertRaisesRegex(RuntimeError, "float32 schedule"):
                        volume.validate_run_log(bad_lr, args, 123, 45)

            decay = self.continuation_args(root, "best122880-decay8192")
            schedule, markers = volume.expected_continuation_lr_markers(decay)
            self.assertEqual(
                schedule,
                "lr_schedule: lr=0.000300000014 lr_final=2.99999992e-05 "
                "warmup=0 max_steps=8192")
            self.assertEqual(markers[0], "lr_step 1: lr=0.000300000014")
            self.assertEqual(markers[8], "lr_step 4096: lr=0.000165025893")
            self.assertEqual(markers[-1], "lr_step 8192: lr=2.99999992e-05")

            fixed = self.continuation_args(root, "best122880-fixed8192")
            _schedule, fixed_markers = volume.expected_continuation_lr_markers(fixed)
            self.assertTrue(all(line.endswith("lr=0.000300000014")
                                for line in fixed_markers))

    def test_continuation_strict_skips_only_repeat_delta(self):
        import rawlm_modal_volume as volume
        with tempfile.TemporaryDirectory() as root:
            args = self.continuation_args(root)
            result = SimpleNamespace(stdout="remote", returncode=0)
            records = {"checkpoint.bin": (real.CHECKPOINT_BYTES, "0" * 64)}
            steps = {"checkpoint.bin": args.max_steps}
            stdout = io.StringIO()
            with patch.object(volume, "expected_run_positions", return_value=(1, 1)), \
                 patch.object(volume, "validate_run_log") as runlog, \
                 patch.object(real, "validate_checkpoint_manifest",
                              return_value=(records, steps)) as manifest, \
                 patch.object(real, "download_strict_checkpoints") as download, \
                 patch.object(real, "report_eval_trend") as trend, \
                 patch.object(real, "report_repeat_deltas") as repeat, \
                 patch.object(real, "load_reference_logs") as load_references, \
                 contextlib.redirect_stdout(stdout):
                real.validate_strict_run(result, args)
            runlog.assert_called_once()
            manifest.assert_called_once()
            download.assert_called_once()
            trend.assert_called_once()
            repeat.assert_not_called()
            load_references.assert_not_called()
            self.assertIn("REPEAT_COMPARE_SKIP", stdout.getvalue())
            self.assertIn("reference_jobs=0", stdout.getvalue())
            with patch.object(real, "load_reference_logs") as load_references, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(real.report_repeat_deltas([], args), {})
            load_references.assert_not_called()


    def test_chained_decay_scale_profiles_render_and_drift(self):
        with tempfile.TemporaryDirectory() as root:
            for profile in (real.DECAY_SCALE_PROFILE, real.CONSTANT_SCALE_PROFILE):
                with self.subTest(profile=profile):
                    args = self.continuation_args(root, profile)
                    real.validate_run_profile(args)
                    self.assertEqual(args.init_global_step, 131072)
                    self.assertEqual(args.start_row, 131072)
                    self.assertEqual(args.max_steps, 16384)
                    self.assertEqual(args.max_rows, 147456)
                    command = real.build_run_command(args)
                    self.assertIn("--init-global-step 131072", command)
                    self.assertIn("--start-row 131072", command)
                    self.assertIn("--max-steps 16384 --max-rows 147456", command)
                    self.assertEqual(len(real.expected_checkpoint_steps(args)), 10)
                    if profile == real.DECAY_SCALE_PROFILE:
                        self.assertEqual(args.lr, 0.0003)
                        self.assertEqual(args.lr_final, 0.00003)
                        self.assertIn("--lr 0.0003", command)
                        self.assertIn("--lr-final 3e-05", command)
                    else:
                        self.assertEqual(args.lr, 0.00003)
                        self.assertEqual(args.lr_final, -1.0)
                        self.assertIn("--lr 3e-05", command)
                        self.assertIn("--lr-final -1.0", command)
                    for name, value in (("init_global_step", 122880),
                                        ("start_row", 122880), ("max_steps", 8192),
                                        ("init_from", None)):
                        drifted = copy.copy(args)
                        setattr(drifted, name, value)
                        with self.assertRaises(ValueError):
                            real.validate_run_profile(drifted)
            for profile in ("best122880-fixed8192", "best122880-decay8192"):
                args = self.continuation_args(root, profile)
                self.assertNotIn("--init-global-step", real.build_run_command(args))

    def test_chained_init_local_global_header_and_cursor_gates(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.continuation_args(root, real.DECAY_SCALE_PROFILE)
            path = self.make_init_fixture(root, args, step=8192, num_params=2)
            payload = Path(path).read_bytes()
            with patch.multiple(
                    real, DECAY_SCALE_INIT_FROM=str(path),
                    DECAY_SCALE_INIT_BYTES=len(payload),
                    DECAY_SCALE_INIT_SHA256=hashlib.sha256(payload).hexdigest(),
                    DECAY_SCALE_INIT_NUM_PARAMS=2):
                record = real.validate_continuation_init(args)
                self.assertEqual(record, {"init_local_step": 8192,
                                          "init_global_step": 131072,
                                          "cursor_start": 131072})
                for start_row in (8192, 131071, 131073):
                    with self.subTest(start_row=start_row):
                        bad = copy.copy(args)
                        bad.start_row = start_row
                        with self.assertRaisesRegex(ValueError, "cursor"):
                            real.validate_continuation_init(bad)
                for global_step in (0, 4096, 122880):
                    with self.subTest(global_step=global_step):
                        bad = copy.copy(args)
                        bad.init_global_step = global_step
                        with self.assertRaisesRegex(ValueError, "cursor"):
                            real.validate_continuation_init(bad)
            trap = self.make_init_fixture(root, args, step=131072, num_params=2)
            payload = Path(trap).read_bytes()
            with patch.multiple(
                    real, DECAY_SCALE_INIT_FROM=str(trap),
                    DECAY_SCALE_INIT_BYTES=len(payload),
                    DECAY_SCALE_INIT_SHA256=hashlib.sha256(payload).hexdigest(),
                    DECAY_SCALE_INIT_NUM_PARAMS=2):
                with self.assertRaisesRegex(ValueError, "header"):
                    real.validate_continuation_init(args)

    def test_chained_global_local_log_markers_fail_closed(self):
        import rawlm_modal_volume as volume
        with tempfile.TemporaryDirectory() as root:
            args = self.continuation_args(root, real.DECAY_SCALE_PROFILE)
            marker = "init: warm-start checkpoint=init.bin saved_step=8192"
            lines = self.continuation_log(args, marker)
            lines[1:1] = ["init_global_step: 131072", "init_local_step: 8192"]
            end = next(i for i, line in enumerate(lines) if line.startswith("num_steps:"))
            lines[end:end] = ["cursor_end: 147456", "global_step_end: 147456"]
            with contextlib.redirect_stdout(io.StringIO()):
                volume.validate_run_log(lines, args, 123, 45)
            for prefix, bad_marker in (
                    ("init_global_step:", "init_global_step: 131071"),
                    ("init_local_step:", "init_local_step: 131072"),
                    ("cursor_end:", "cursor_end: 147455"),
                    ("global_step_end:", "global_step_end: 147457")):
                with self.subTest(prefix=prefix):
                    bad = [bad_marker if line.startswith(prefix) else line for line in lines]
                    with self.assertRaisesRegex(RuntimeError, "cursor marker"):
                        volume.validate_run_log(bad, args, 123, 45)
            missing = [line for line in lines if not line.startswith("cursor_end:")]
            with self.assertRaisesRegex(RuntimeError, "cursor marker"):
                volume.validate_run_log(missing, args, 123, 45)

    def test_chained_expected_positions_and_wrap_rejection(self):
        import rawlm_modal_volume as volume
        train = [1024] * 147456
        val = [1023, 8]
        def lengths(_pack, split, _rows):
            return train if split == "train" else val
        args = SimpleNamespace(rawlm_pack="unused", max_rows=147456, val_rows=2,
                               max_steps=16384, batch_size=1, start_row=131072,
                               run_profile=real.DECAY_SCALE_PROFILE)
        with patch.object(volume, "_read_lengths", side_effect=lengths):
            self.assertEqual(volume.expected_run_positions(args), (16760832, 1029))
            wrap = copy.copy(args)
            wrap.max_steps = 16385
            with self.assertRaisesRegex(ValueError, "wrap"):
                volume.expected_run_positions(wrap)
            incomplete = copy.copy(args)
            incomplete.max_steps = 8192
            with self.assertRaisesRegex(ValueError, "exactly once"):
                volume.expected_run_positions(incomplete)
            outside = copy.copy(args)
            outside.start_row = 147456
            with self.assertRaisesRegex(ValueError, "outside"):
                volume.expected_run_positions(outside)


if __name__ == "__main__":
    unittest.main()
