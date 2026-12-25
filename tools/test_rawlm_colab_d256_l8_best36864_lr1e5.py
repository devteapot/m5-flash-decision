import copy
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rawlm_colab_run as real

PROFILE = "d256-l8-best36864-lr1e5-8192"
TAG = "d256-l8-best36864-lr1e5-8192-20261225T0357Z"
PREVIOUS_PROFILE = "d256-l8-best24576-lr3e5-8192"
PREVIOUS_TAG = "d256-l8-best24576-lr3e5-8192-20261225T0136Z"
OLD_PROFILE = "d256-best36864-lowlr8192"
OLD_TAG = "d256-best36864-lowlr8192-20261224T2210Z"
BEST32768_PROFILE = "d256-l8-best32768-lr3e5-8192"
BEST32768_TAG = "d256-l8-best32768-lr3e5-8192-20261225T0308Z"
LR1E5_PROFILE = "d256-best36864-lr1e5"
LR1E5_TAG = "d256-best36864-lr1e5-20261224T2251Z"
PACK = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
VOCAB = ("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/"
         "candidate-amend2048-20261223/vocab.json")
INIT = ("/home/carlid/dev/m5-rig/artifacts/"
        "pod-oov-stage1-d256-l8-best32768-lr3e5-8192-20261225T0308Z/checkpoint-best.bin")
INIT_SHA = "196d795e36dc22e188a39d499d67c524fc537294f7ee76f85cd72daf4d6fc98b"
INIT_FINAL_SHA = "15a6504be76291a1aef86d1857b884750fd333a5df66b14b38486b7cc8fc48ff"
CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
              "pod-oov-stage1-d256-l8-best36864-lr1e5-8192-20261225T0357Z/checkpoint.bin")
PREVIOUS_CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
                       "pod-oov-stage1-d256-l8-best24576-lr3e5-8192-20261225T0136Z/checkpoint.bin")
PREVIOUS_LOG = "/home/carlid/dev/m5-flash-decision/pool/logs/64699ced.log"
OLD_CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
                  "pod-oov-stage1-d256-best36864-lowlr8192-20261224T2210Z/checkpoint.bin")
BEST32768_CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
                        "pod-oov-stage1-d256-l8-best32768-lr3e5-8192-20261225T0308Z/checkpoint.bin")
LR1E5_CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
                    "pod-oov-stage1-d256-best36864-lr1e5-20261224T2251Z/checkpoint.bin")
EXPECTED_COMMAND_SHA = "61a7ebf86cb343e5af091c5fe6cff7991253770096b1a604425aa9f41d898a6a"
EXPECTED_MANIFEST_SHA = "72f6dfd0b7cf9f5ecc7df1dbc5e221c4711896b28163f16b6054b0de5a869cab"
EXTRA = (
    "--rawlm --exec-timeout 5400 --upload-chunk-mib 32 --run-profile d256-l8-best36864-lr1e5-8192 "
    "--run-tag d256-l8-best36864-lr1e5-8192-20261225T0357Z "
    "--rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 "
    "--rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json "
    "--init-from /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d256-l8-best32768-lr3e5-8192-20261225T0308Z/checkpoint-best.bin "
    "--checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d256-l8-best36864-lr1e5-8192-20261225T0357Z/checkpoint.bin "
    "--self-test --measure-vram --validate-pack --rawlm-skip-test "
    "--batch-size 1 --seq-len 1024 --d-model 256 --n-heads 8 --n-layers 8 --d-ff 341 "
    "--lr 0.00001 --lr-final -1.0 --seed 44 --max-steps 8192 --max-rows 45056 "
    "--start-row 36864 --init-global-step 36864 "
    "--val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 "
    "--save-every 0 --unique-checkpoints --early-stop-patience 2 "
    "--init-best-val-nll 4.547010202 --vram-cap-mb 14000"
)
EXPECTED_COMMAND = (
    "python3 rawlm_verify_inputs.py --manifest rawlm_input_manifest.json --require-gpu T4 && "
    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && "
    "cmake --build build-rawlm -j$(nproc) && "
    "ctest --test-dir build-rawlm --output-on-failure && "
    "./build-rawlm/rawlm_train --data rawlm_pack --vocab rawlm_vocab.json "
    "--output checkpoint.bin --time-budget 3600.0 --batch-size 1 --seq-len 1024 "
    "--d-model 256 --n-heads 8 --n-layers 8 --d-ff 341 --lr 1e-05 --seed 44 "
    "--max-steps 8192 --max-rows 45056 --val-rows 2048 --eval-every 2048 "
    "--eval-batches 2048 --log-every 512 --save-every 0 --lr-final -1.0 "
    "--start-row 36864 --init-global-step 36864 --init-from init.bin "
    "--validate-pack --self-test --measure-vram --vram-cap-mb 14000.0 "
    "--unique-checkpoints --early-stop-patience 2 --init-best-val-nll 4.547010202 && "
    "python3 rawlm_checkpoint_manifest.py --directory . --require-best"
)


def continuation_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "5400.0", "--time-budget", "3600.0"]
    return real.build_parser().parse_args(pool + EXTRA.split())


def profile_args(args, profile, tag, checkpoint):
    configured = copy.copy(args)
    configured.run_profile = profile
    configured.run_tag = tag
    configured.checkpoint_out = checkpoint
    for name, value in real.RUN_PROFILES[profile].items():
        setattr(configured, name, value)
    return configured


def file_identity(path):
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def read_lengths(pack, split, start, count):
    path = os.path.join(pack, f"{split}_lengths.bin")
    with open(path, "rb") as handle:
        handle.seek(start * 4)
        payload = handle.read(count * 4)
    if len(payload) != count * 4:
        raise RuntimeError(f"short lengths file: {path}")
    return struct.unpack(f"<{count}i", payload)


def positions(lengths):
    return sum(length - 1 for length in lengths if length >= 2)


def payload_nll(value):
    return format(value, ".10g")


def payload_best_line(prefix, state):
    return (f"{prefix}checkpoint-best.bin origin: {state['origin']} "
            f"new_local_step: {state['new_local_step']} "
            f"header_step: {state['header_step']} "
            f"global_step: {state['global_step']} "
            f"val_lm_nll: {payload_nll(state['val_lm_nll'])}")


def make_payload_early_stop_log(args, runner, values):
    actual = len(values) * args.eval_every
    spec = runner.continuation_init_spec(args)
    init_global = args.init_global_step
    best = {"origin": "init", "new_local_step": 0,
            "header_step": spec["local_step"], "global_step": init_global,
            "val_lm_nll": args.init_best_val_nll}
    initial = dict(best)
    consecutive = 0
    trigger = None
    states = []
    for index, value in enumerate(values):
        step = (index + 1) * args.eval_every
        previous = best["val_lm_nll"]
        improved = value < previous
        if improved:
            best = {"origin": "run", "new_local_step": step, "header_step": step,
                    "global_step": init_global + step, "val_lm_nll": value}
            consecutive = 0
        else:
            consecutive += 1
        states.append((step, value, previous, dict(best), consecutive, improved))
        if consecutive >= args.early_stop_patience and trigger is None:
            trigger = index
    if trigger is not None and trigger != len(values) - 1:
        raise ValueError("invalid synthetic fixture: coverage continues after trigger")
    reason = "patience" if trigger is not None else (
        "max_steps" if actual == args.max_steps else "time_budget")
    lines = [
        f"init: warm-start checkpoint=init.bin saved_step={spec['local_step']}",
        f"init_global_step: {init_global}",
        f"init_local_step: {spec['local_step']}",
        f"cursor_start: {args.start_row}",
        f"init_best_val_nll: {payload_nll(args.init_best_val_nll)}",
        payload_best_line("best_checkpoint_init: ", initial),
    ]
    for step, value, previous, state, count, improved in states:
        lines.append(f"eval_step: {step} val_lm_nll: {payload_nll(value)}")
        if improved:
            lines.append(payload_best_line("best_checkpoint: ", state))
        lines.append(
            f"early_stop_eval: step: {step} global_step: {init_global + step} "
            f"val_lm_nll: {payload_nll(value)} "
            f"previous_best_val_lm_nll: {payload_nll(previous)} "
            f"best_val_lm_nll: {payload_nll(state['val_lm_nll'])} "
            f"consecutive_non_improving: {count} improved: {1 if improved else 0}")
        if step == actual:
            lines.append(
                f"early_stop: reason={reason} step: {step} "
                f"global_step: {init_global + step} "
                f"consecutive_non_improving: {consecutive} "
                f"best_origin: {best['origin']} "
                f"best_new_local_step: {best['new_local_step']} "
                f"best_header_step: {best['header_step']} "
                f"best_global_step: {best['global_step']} "
                f"best_val_lm_nll: {payload_nll(best['val_lm_nll'])}")
    final_nll = values[-1]
    lines.extend([
        f"cursor_end: {args.start_row + actual * args.batch_size}",
        f"global_step_end: {init_global + actual}",
        payload_best_line("best_checkpoint_final: ", best),
        f"num_steps: {actual}",
        f"val_nll: {payload_nll(final_nll)}",
        f"val_lm_nll: {payload_nll(final_nll)}",
        "checkpoint: checkpoint.bin",
        f"final_checkpoint: checkpoint.bin header_step: {actual} "
        f"global_step: {init_global + actual} val_lm_nll: {payload_nll(final_nll)}",
    ])
    return lines


class RawLMColabD256L8Best36864LR1E5Test(unittest.TestCase):
    def test_profile_lr_save_and_fresh_optimizer(self):
        args = continuation_args()
        expected = {
            "gpu": "T4", "time_budget": 3600.0, "exec_timeout": 5400.0,
            "upload_chunk_mib": 32, "batch_size": 1, "seq_len": 1024,
            "d_model": 256, "n_heads": 8, "n_layers": 8, "d_ff": 341,
            "lr": 1e-5, "lr_final": -1.0, "seed": 44,
            "max_steps": 8192, "max_rows": 45056,
            "start_row": 36864, "init_global_step": 36864, "init_from": INIT,
            "val_rows": 2048, "eval_every": 2048, "eval_batches": 2048,
            "log_every": 512, "save_every": 0, "unique_checkpoints": True,
            "early_stop_patience": 2, "init_best_val_nll": 4.547010202,
            "allow_truncate": False, "validate_pack": True, "self_test": True,
            "rawlm_skip_test": True, "measure_vram": True, "vram_cap_mb": 14000.0,
        }
        self.assertEqual(real.RUN_PROFILES[PROFILE], expected)
        self.assertEqual(real.RUN_PROFILES[PROFILE]["lr"], 0.00001)
        self.assertNotEqual(real.RUN_PROFILES[PROFILE]["lr"], 3e-5)
        self.assertEqual(EXTRA, EXTRA.strip())
        self.assertNotIn("\n", EXTRA)
        self.assertTrue(args.rawlm)
        self.assertEqual(args.run_profile, PROFILE)
        self.assertEqual(args.run_tag, TAG)
        self.assertEqual(args.rawlm_pack, PACK)
        self.assertEqual(args.rawlm_vocab, VOCAB)
        self.assertEqual(args.checkpoint_out, CHECKPOINT)
        for name, value in expected.items():
            with self.subTest(argv=name):
                self.assertEqual(getattr(args, name), value)
        real.validate_run_profile(args)
        self.assertIn(PROFILE, real.D256_PROFILES)
        self.assertIn(PROFILE, real.CONTINUATION_PROFILES)
        self.assertIn(PROFILE, real.EARLY_STOP_PROFILES)
        self.assertTrue(real.is_continuation_profile(args))
        self.assertTrue(real.is_early_stop(args))
        self.assertTrue(real.skips_repeat_compare(args))
        for name, value in (("lr", 3e-5), ("save_every", 2048),
                            ("start_row", 8192), ("init_global_step", 8192),
                            ("max_rows", 32768)):
            with self.subTest(forbidden=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_run_profile(drifted)
        source = (Path(real.__file__).parent / "rawlm" / "rawlm_model.cu").read_text()
        init_body = source.split("void CudaModel::init", 1)[1].split(
            "void CudaModel::set_batch", 1)[0]
        self.assertIn("cudaMemset(impl_->grads, 0", init_body)
        self.assertIn("cudaMemset(impl_->m, 0", init_body)
        self.assertIn("cudaMemset(impl_->v, 0", init_body)

    def test_init_header_global_cursor_and_best_only_rejection(self):
        args = continuation_args()
        spec = real.continuation_init_spec(args)
        self.assertEqual(spec, {
            "init_from": INIT, "sha256": INIT_SHA, "bytes": 50320464,
            "local_step": 4096, "global_step": 36864, "seed": 44,
            "num_params": 12580096, "best_val_nll": 4.547010202,
        })
        self.assertNotEqual(spec["local_step"], spec["global_step"])
        self.assertEqual(args.start_row, spec["global_step"] * args.batch_size)
        self.assertEqual(args.max_rows, args.start_row + args.max_steps * args.batch_size)
        info = os.lstat(INIT)
        self.assertTrue(stat.S_ISREG(info.st_mode))
        self.assertEqual(stat.S_IMODE(info.st_mode), 0o600)
        self.assertEqual(info.st_size, 50320464)
        self.assertEqual(file_identity(INIT), (50320464, INIT_SHA))
        with open(INIT, "rb") as handle:
            header = handle.read(real.CHECKPOINT_HEADER.size)
        magic, version, *rest = real.CHECKPOINT_HEADER.unpack(header)
        self.assertEqual(magic, b"M5RAWLM1")
        self.assertEqual(version, 1)
        self.assertEqual(tuple(rest[:11]),
                         (16374, 256, 8, 8, 341, 1024, 0, 1, 2, 3, 4))
        seed, local_step, num_params = rest[11:]
        self.assertEqual((seed, local_step, num_params), (44, 4096, 12580096))
        self.assertEqual(real.validate_continuation_init(args), {
            "init_local_step": 4096, "init_global_step": 36864, "cursor_start": 36864,
        })
        self.assertEqual(real.expected_checkpoint_num_params(args), 12580096)
        self.assertEqual(real.expected_checkpoint_bytes(args), 50320464)
        final = Path(INIT).with_name("checkpoint.bin")
        self.assertEqual(file_identity(final), (50320464, INIT_FINAL_SHA))
        self.assertNotEqual(file_identity(final), file_identity(INIT))
        drifted = copy.copy(args)
        drifted.init_from = str(final)
        with self.assertRaises(ValueError) as profile_error:
            real.validate_run_profile(drifted)
        self.assertIn("checkpoint-best.bin", str(profile_error.exception))
        with self.assertRaisesRegex(ValueError, "exact best path"):
            real.validate_continuation_init(drifted)
        with tempfile.TemporaryDirectory() as root:
            for name in ("wrong-init.bin", "checkpoint-best.bin", "checkpoint.bin"):
                path = Path(root) / name
                path.write_bytes(b"offline fixture")
                path.chmod(0o600)
                with self.subTest(init_substitution=path.name):
                    substituted = copy.copy(args)
                    substituted.init_from = str(path)
                    with self.assertRaises(ValueError):
                        real.validate_run_profile(substituted)
                    with self.assertRaises(ValueError):
                        real.validate_continuation_init(substituted)
            substituted = Path(root) / "checkpoint-best.bin"
            payload = bytearray(Path(INIT).read_bytes())
            payload[-1] ^= 1
            substituted.write_bytes(payload)
            substituted.chmod(0o600)
            drifted.init_from = str(substituted)
            with patch.object(real, "D256_L8_BEST36864_LR1E5_INIT_FROM", str(substituted)):
                with self.assertRaisesRegex(ValueError, "SHA-256/size mismatch"):
                    real.validate_continuation_init(drifted)
        for name in ("start_row", "init_global_step"):
            with self.subTest(cursor_mismatch=name):
                mismatched = copy.copy(args)
                setattr(mismatched, name, 8192)
                with self.assertRaises(ValueError):
                    real.validate_run_profile(mismatched)
                with self.assertRaises(ValueError):
                    real.validate_continuation_init(mismatched)

    def test_early_stop_local_global_mapping(self):
        args = continuation_args()
        cases = (
            ("init_patience", [4.56, 4.55], 4096, "patience", 40960, 2,
             {"origin": "init", "new_local_step": 0, "header_step": 4096,
              "global_step": 36864, "val_lm_nll": 4.547010202}, 4.55),
            ("run_best_patience", [4.54, 4.53, 4.54, 4.55], 8192, "patience", 45056, 2,
             {"origin": "run", "new_local_step": 4096, "header_step": 4096,
              "global_step": 40960, "val_lm_nll": 4.53}, 4.55),
            ("run_final_max", [4.54, 4.53, 4.52, 4.51], 8192, "max_steps", 45056, 0,
             {"origin": "run", "new_local_step": 8192, "header_step": 8192,
              "global_step": 45056, "val_lm_nll": 4.51}, 4.51),
        )
        for name, values, actual, reason, stop_global, consecutive, best, final in cases:
            with self.subTest(case=name):
                lines = make_payload_early_stop_log(args, real, values)
                details = real.early_stop_log_details(lines, args)
                self.assertEqual(details["actual_steps"], actual)
                self.assertEqual(details["stop_reason"], reason)
                self.assertEqual(details["stop_global_step"], stop_global)
                self.assertEqual(details["consecutive_non_improving"], consecutive)
                self.assertEqual(details["best"], {
                    "path": "checkpoint-best.bin", **best})
                self.assertEqual(details["final_val_nll"], final)
                self.assertEqual(details["init_local_step"], 4096)
                self.assertEqual(details["init_global_step"], 36864)
                self.assertEqual(details["cursor_start"], 36864)
                self.assertEqual(details["cursor_end"], 36864 + actual)
        lines = make_payload_early_stop_log(args, real, [4.54, 4.53, 4.52, 4.51])
        stale = (
            ("init_global_step: 36864", "init_global_step: 8192"),
            ("init_local_step: 4096", "init_local_step: 24576"),
            ("cursor_start: 36864", "cursor_start: 8192"),
            ("cursor_end: 45056", "cursor_end: 36864"),
            ("global_step_end: 45056", "global_step_end: 36864"),
        )
        for old, new in stale:
            with self.subTest(stale=new):
                malformed = [new if line == old else line for line in lines]
                with self.assertRaises((ValueError, RuntimeError)):
                    real.early_stop_log_details(malformed, args)
        # The full run-log validator owns the init: telemetry marker. Prove both
        # directions on the genuine prior log, whose init local/global are 24576.
        import rawlm_modal_volume as volume
        previous = profile_args(args, PREVIOUS_PROFILE, PREVIOUS_TAG, PREVIOUS_CHECKPOINT)
        previous_lines = Path(PREVIOUS_LOG).read_text().splitlines()
        previous_details = real.early_stop_log_details(previous_lines, previous)
        with contextlib.redirect_stdout(io.StringIO()):
            volume.validate_run_log(previous_lines + ["REMOTE_EXIT_CODE=0"], previous,
                                    7969842, 1955207, previous_details)
        stale_init = ["init: warm-start checkpoint=init.bin saved_step=8192"
                      if line.startswith("init:") else line for line in previous_lines]
        with self.assertRaisesRegex(RuntimeError, "exact pinned warm-start"):
            with contextlib.redirect_stdout(io.StringIO()):
                volume.validate_run_log(stale_init + ["REMOTE_EXIT_CODE=0"], previous,
                                        7969842, 1955207, previous_details)

    def test_checkpoint_schedule_and_existing_parent_rejection(self):
        args = continuation_args()
        self.assertEqual(real.expected_checkpoint_steps(args), {
            "checkpoint-best.bin": None, "checkpoint.bin": 8192,
        })
        self.assertEqual(real.expected_checkpoint_steps(args, 4096), {
            "checkpoint-best.bin": None, "checkpoint.bin": 4096,
        })
        with tempfile.TemporaryDirectory() as root:
            bounded = copy.copy(args)
            parent = Path(root) / "new-artifact"
            bounded.checkpoint_out = str(parent / "checkpoint.bin")
            targets = real.checkpoint_targets(bounded)
            self.assertEqual(set(targets), {"checkpoint-best.bin", "checkpoint.bin"})
            real.validate_checkpoint_targets(bounded)
            self.assertFalse(os.path.lexists(parent))
            existing = Path(root) / "existing-artifact"
            existing.mkdir()
            bounded.checkpoint_out = str(existing / "checkpoint.bin")
            with self.assertRaisesRegex(ValueError, "checkpoint parent already exists"):
                real.validate_checkpoint_targets(bounded)
            wrong_save = copy.copy(bounded)
            wrong_save.save_every = 2048
            self.assertEqual(len(real.expected_checkpoint_steps(wrong_save)), 6)
            with self.assertRaises(ValueError):
                real.validate_run_profile(wrong_save)

    def test_exact_remote_command(self):
        args = continuation_args()
        command = real.build_run_command(args)
        self.assertEqual(command, EXPECTED_COMMAND)
        self.assertIn("--max-rows 45056", command)
        self.assertIn("--start-row 36864 --init-global-step 36864", command)
        self.assertIn("--init-best-val-nll 4.547010202", command)
        self.assertIn("--lr 1e-05", command)
        self.assertNotIn("--lr 3e-05", command)
        self.assertIn("--save-every 0", command)
        self.assertIn("--init-from init.bin", command)
        payload = command.encode()
        self.assertEqual(len(payload), 894)
        self.assertEqual(hashlib.sha256(payload).hexdigest(), EXPECTED_COMMAND_SHA)
        lr_f32 = struct.unpack("<f", struct.pack("<f", args.lr))[0]
        self.assertEqual(repr(lr_f32), "9.999999747378752e-06")
        self.assertEqual(format(lr_f32, ".9g"), "9.99999975e-06")
        self.assertEqual(format(lr_f32, ".10g"), "9.999999747e-06")
        print(f"PIN_REMOTE_COMMAND bytes={len(payload)} "
              f"sha256={hashlib.sha256(payload).hexdigest()} "
              f"lr_f32={lr_f32!r}", flush=True)

    def test_independent_full_and_partial_positions(self):
        import rawlm_modal_volume as volume
        args = continuation_args()
        train_lengths = read_lengths(args.rawlm_pack, "train", args.start_row,
                                     args.max_steps * args.batch_size)
        val_lengths = read_lengths(args.rawlm_pack, "val", 0, args.val_rows)
        train_positions = positions(train_lengths)
        val_positions = positions(val_lengths)
        self.assertEqual(len(train_lengths), 8192)
        self.assertEqual(args.start_row + len(train_lengths), args.max_rows)
        self.assertEqual((train_positions, val_positions), (8003713, 1955207))
        self.assertEqual(volume.expected_run_positions(args),
                         (train_positions, val_positions))
        partial_lengths = train_lengths[:4096]
        partial_positions = positions(partial_lengths)
        self.assertEqual(partial_positions, 4006202)
        self.assertEqual(volume.expected_run_positions(args, 4096),
                         (partial_positions, val_positions))
        self.assertEqual(args.start_row + 4096 * args.batch_size, 40960)
        print(f"PIN_POSITIONS train_rows={args.start_row}:{args.max_rows} "
              f"train_positions={train_positions} val_rows=0:{args.val_rows} "
              f"val_positions={val_positions} partial_steps=4096 "
              f"partial_train_positions={partial_positions}", flush=True)

    def test_input_manifest_identity(self):
        import rawlm_modal_volume as volume
        args = continuation_args()
        entries, _pack, _vocab = volume.build_input_manifest(args)
        self.assertEqual(len(entries), 11)
        self.assertEqual(sum(entry["bytes"] for entry in entries), 816358612)
        manifest = {}
        for entry in entries:
            local = os.path.abspath(entry["local"])
            if local == os.path.abspath(args.rawlm_vocab):
                relative = "rawlm_vocab.json"
            elif local == os.path.abspath(args.init_from):
                relative = "init.bin"
            else:
                relative = f"rawlm_pack/{os.path.basename(local)}"
            self.assertNotIn(relative, manifest)
            manifest[relative] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}
        self.assertEqual(manifest["init.bin"], {"bytes": 50320464, "sha256": INIT_SHA})
        payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(len(payload), 1317)
        self.assertEqual(hashlib.sha256(payload).hexdigest(),
                         EXPECTED_MANIFEST_SHA)
        print(f"PIN_INPUT_MANIFEST files={len(entries)} "
              f"bytes={sum(entry['bytes'] for entry in entries)} json_bytes={len(payload)} "
              f"sha256={hashlib.sha256(payload).hexdigest()}", flush=True)

    def test_previous_profiles_unchanged(self):
        previous = profile_args(continuation_args(), PREVIOUS_PROFILE,
                                PREVIOUS_TAG, PREVIOUS_CHECKPOINT)
        real.validate_run_profile(previous)
        previous_spec = real.continuation_init_spec(previous)
        self.assertEqual((previous_spec["local_step"], previous_spec["global_step"],
                          previous_spec["best_val_nll"]), (24576, 24576, 4.771095469))
        self.assertEqual(previous_spec["sha256"],
                         "8d7204b17a04d7cecdffdc98d93e20737a077d96b80eb85487aeb51cc3e40be5")
        self.assertEqual(hashlib.sha256(real.build_run_command(previous).encode()).hexdigest(),
                         "62cdb71b59faba355ba55e176c661edbb869e27eba3de10b87dd1c6ae57c2c0b")
        old = profile_args(continuation_args(), OLD_PROFILE, OLD_TAG, OLD_CHECKPOINT)
        real.validate_run_profile(old)
        self.assertEqual(old.lr, 3e-5)
        self.assertEqual(old.save_every, 2048)
        self.assertEqual(len(real.expected_checkpoint_steps(old)), 6)
        self.assertEqual(hashlib.sha256(real.build_run_command(old).encode()).hexdigest(),
                         "83851bdbadd51912563b1f4353135eee0030271048d0a75196bac39aa465db5b")
        best32768 = profile_args(continuation_args(), BEST32768_PROFILE,
                                 BEST32768_TAG, BEST32768_CHECKPOINT)
        real.validate_run_profile(best32768)
        best32768_spec = real.continuation_init_spec(best32768)
        self.assertEqual((best32768_spec["local_step"], best32768_spec["global_step"],
                          best32768_spec["best_val_nll"]), (8192, 32768, 4.570299006))
        self.assertEqual(best32768_spec["sha256"],
                         "88a60227be346559aba75c225a70f90f563dbd8197e91e9ca780205cadc70d66")
        self.assertEqual(best32768.lr, 3e-5)
        self.assertEqual(best32768.save_every, 0)
        best32768_command = real.build_run_command(best32768).encode()
        self.assertEqual(len(best32768_command), 894)
        self.assertEqual(hashlib.sha256(best32768_command).hexdigest(),
                         "32802a30101668b5bb30542c4eb17b2d45ccd2678aca3179493e47a554eb0f7a")
        lr1e5 = profile_args(continuation_args(), LR1E5_PROFILE, LR1E5_TAG, LR1E5_CHECKPOINT)
        real.validate_run_profile(lr1e5)
        lr1e5_spec = real.continuation_init_spec(lr1e5)
        self.assertEqual((lr1e5_spec["local_step"], lr1e5_spec["global_step"],
                          lr1e5_spec["best_val_nll"]), (8192, 36864, 4.607869035))
        self.assertEqual(lr1e5_spec["sha256"],
                         "df6504dfd5fc78d8236d8c94a63b77b66e9e51fd82449ef9a96712d64d1cbce9")
        self.assertEqual(lr1e5.lr, 1e-5)
        self.assertEqual((lr1e5.n_layers, lr1e5.d_ff), (4, 1024))
        lr1e5_command = real.build_run_command(lr1e5).encode()
        self.assertEqual(len(lr1e5_command), 895)
        self.assertEqual(hashlib.sha256(lr1e5_command).hexdigest(),
                         "7f84c8c260012a62ddb1723cf8561ea353fe465997ae6da44ae17531c762cfca")

if __name__ == "__main__":
    unittest.main()
