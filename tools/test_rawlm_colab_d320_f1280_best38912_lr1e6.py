import contextlib
import copy
import hashlib
import io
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
import rawlm_modal_volume as volume

PROFILE = "d320-f1280-best38912-lr1e6-8192"
TAG = "d320-f1280-best38912-lr1e6-8192-20261225T1854Z"
PACK = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
VOCAB = ("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/"
         "candidate-amend2048-20261223/vocab.json")
INIT = ("/home/carlid/dev/m5-rig/artifacts/"
        "pod-oov-stage1-d320-f1280-best36864-lr1e5-20261225T1740Z/checkpoint-best.bin")
FINAL = ("/home/carlid/dev/m5-rig/artifacts/"
         "pod-oov-stage1-d320-f1280-best36864-lr1e5-20261225T1740Z/checkpoint.bin")
PREVIOUS_INIT = ("/home/carlid/dev/m5-rig/artifacts/"
                 "pod-oov-stage1-d320-h10-l10-f1280-cos49152-20261225T1316Z/checkpoint-best.bin")
PREVIOUS_FINAL = ("/home/carlid/dev/m5-rig/artifacts/"
                  "pod-oov-stage1-d320-h10-l10-f1280-cos49152-20261225T1316Z/checkpoint.bin")
INIT_SHA = "22c5d209cc74998ad547c3da328fdaa1666cf686fcb91931ad8db2523d5084d5"
FINAL_SHA = "ec22835f1f9cdb88d5ded1d86ebf182547767f06f4f366297db478cf2c12f6c7"
PREVIOUS_INIT_SHA = "ddcc4905c5a182cda9c1b1805d770fc7d2539564ecafeb67f1c46ca46b5d6677"
PREVIOUS_FINAL_SHA = "e7642585266cbb61d2b45ce02091bd116c7fd70792bb1a9bf1900d3c9ce3aaad"
CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
              "pod-oov-stage1-d320-f1280-best38912-lr1e6-20261225T1854Z/checkpoint.bin")
EXTRA = (
    "--rawlm --exec-timeout 5400 --upload-chunk-mib 32 --run-profile d320-f1280-best38912-lr1e6-8192 "
    "--run-tag d320-f1280-best38912-lr1e6-8192-20261225T1854Z "
    "--rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 "
    "--rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json "
    "--init-from /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-f1280-best36864-lr1e5-20261225T1740Z/checkpoint-best.bin "
    "--checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-f1280-best38912-lr1e6-20261225T1854Z/checkpoint.bin "
    "--self-test --measure-vram --validate-pack --rawlm-skip-test "
    "--batch-size 1 --seq-len 1024 --d-model 320 --n-heads 10 --n-layers 10 --d-ff 1280 "
    "--lr 0.000001 --lr-final -1.0 --seed 44 --max-steps 8192 --max-rows 47104 "
    "--start-row 38912 --init-global-step 38912 "
    "--val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 "
    "--save-every 0 --unique-checkpoints --early-stop-patience 2 "
    "--init-best-val-nll 4.339271455 --vram-cap-mb 14000"
)
EXPECTED_COMMAND = (
    "python3 rawlm_verify_inputs.py --manifest rawlm_input_manifest.json --require-gpu T4 && "
    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && "
    "cmake --build build-rawlm -j$(nproc) && "
    "ctest --test-dir build-rawlm --output-on-failure && "
    "./build-rawlm/rawlm_train --data rawlm_pack --vocab rawlm_vocab.json "
    "--output checkpoint.bin --time-budget 3600.0 --batch-size 1 --seq-len 1024 "
    "--d-model 320 --n-heads 10 --n-layers 10 --d-ff 1280 --lr 1e-06 --seed 44 "
    "--max-steps 8192 --max-rows 47104 --val-rows 2048 --eval-every 2048 "
    "--eval-batches 2048 --log-every 512 --save-every 0 --lr-final -1.0 "
    "--start-row 38912 --init-global-step 38912 --init-from init.bin "
    "--validate-pack --self-test --measure-vram --vram-cap-mb 14000.0 "
    "--unique-checkpoints --early-stop-patience 2 --init-best-val-nll 4.339271455 && "
    "python3 rawlm_checkpoint_manifest.py --directory . --require-best"
)


def lowlr_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "5400.0", "--time-budget", "3600.0"]
    return real.build_parser().parse_args(pool + EXTRA.split())


def file_identity(path):
    size = 0
    digest = hashlib.sha256()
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


def nll(value):
    return format(value, ".10g")


def best_line(prefix, state):
    return (f"{prefix}checkpoint-best.bin origin: {state['origin']} "
            f"new_local_step: {state['new_local_step']} "
            f"header_step: {state['header_step']} "
            f"global_step: {state['global_step']} "
            f"val_lm_nll: {nll(state['val_lm_nll'])}")


def make_early_log(args, values):
    actual = len(values) * args.eval_every
    if actual > args.max_steps:
        raise ValueError("too many eval values")
    spec = real.continuation_init_spec(args)
    init_global = args.init_global_step
    best = {
        "origin": "init", "new_local_step": 0,
        "header_step": spec["local_step"], "global_step": init_global,
        "val_lm_nll": args.init_best_val_nll,
    }
    initial = dict(best)
    consecutive = 0
    trigger = None
    lines = [
        f"init_global_step: {init_global}",
        f"init_local_step: {spec['local_step']}",
        f"cursor_start: {args.start_row}",
        f"init_best_val_nll: {nll(args.init_best_val_nll)}",
        best_line("best_checkpoint_init: ", initial),
    ]
    for index, value in enumerate(values):
        step = (index + 1) * args.eval_every
        previous = best["val_lm_nll"]
        improved = value < previous
        if improved:
            best = {
                "origin": "run", "new_local_step": step, "header_step": step,
                "global_step": init_global + step, "val_lm_nll": value,
            }
            consecutive = 0
        else:
            consecutive += 1
        lines.append(f"eval_step: {step} val_lm_nll: {nll(value)}")
        if improved:
            lines.append(best_line("best_checkpoint: ", best))
        lines.append(
            f"early_stop_eval: step: {step} global_step: {init_global + step} "
            f"val_lm_nll: {nll(value)} previous_best_val_lm_nll: {nll(previous)} "
            f"best_val_lm_nll: {nll(best['val_lm_nll'])} "
            f"consecutive_non_improving: {consecutive} improved: {1 if improved else 0}")
        if consecutive >= args.early_stop_patience and trigger is None:
            trigger = index
    if trigger is not None and trigger != len(values) - 1:
        raise ValueError("eval values continue after the patience trigger")
    reason = "patience" if trigger is not None else "max_steps"
    final_nll = values[-1]
    lines.extend([
        f"early_stop: reason={reason} step: {actual} "
        f"global_step: {init_global + actual} "
        f"consecutive_non_improving: {consecutive} "
        f"best_origin: {best['origin']} "
        f"best_new_local_step: {best['new_local_step']} "
        f"best_header_step: {best['header_step']} "
        f"best_global_step: {best['global_step']} "
        f"best_val_lm_nll: {nll(best['val_lm_nll'])}",
        f"cursor_end: {args.start_row + actual * args.batch_size}",
        f"global_step_end: {init_global + actual}",
        best_line("best_checkpoint_final: ", best),
        f"num_steps: {actual}",
        f"val_nll: {nll(final_nll)}",
        f"val_lm_nll: {nll(final_nll)}",
        "checkpoint: checkpoint.bin",
        f"final_checkpoint: checkpoint.bin header_step: {actual} "
        f"global_step: {init_global + actual} val_lm_nll: {nll(final_nll)}",
    ])
    return lines


class RawLMColabD320F1280Best38912LR1E6Test(unittest.TestCase):
    def test_profile_membership_argv_and_constant_lr(self):
        args = lowlr_args()
        expected = {
            "gpu": "T4", "time_budget": 3600.0, "exec_timeout": 5400.0,
            "upload_chunk_mib": 32, "batch_size": 1, "seq_len": 1024,
            "d_model": 320, "n_heads": 10, "n_layers": 10, "d_ff": 1280,
            "lr": 1e-6, "lr_final": -1.0, "seed": 44,
            "max_steps": 8192, "max_rows": 47104,
            "start_row": 38912, "init_global_step": 38912, "init_from": INIT,
            "val_rows": 2048, "eval_every": 2048, "eval_batches": 2048,
            "log_every": 512, "save_every": 0, "unique_checkpoints": True,
            "early_stop_patience": 2, "init_best_val_nll": 4.339271455,
            "allow_truncate": False, "validate_pack": True, "self_test": True,
            "rawlm_skip_test": True, "measure_vram": True, "vram_cap_mb": 14000.0,
        }
        self.assertEqual(real.RUN_PROFILES[PROFILE], expected)
        self.assertEqual(EXTRA, EXTRA.strip())
        self.assertNotIn("\n", EXTRA)
        for name, value in expected.items():
            with self.subTest(argv=name):
                self.assertEqual(getattr(args, name), value)
        self.assertEqual(args.run_profile, PROFILE)
        self.assertEqual(args.run_tag, TAG)
        self.assertEqual(args.rawlm_pack, PACK)
        self.assertEqual(args.rawlm_vocab, VOCAB)
        self.assertEqual(args.checkpoint_out, CHECKPOINT)
        real.validate_run_profile(args)
        self.assertIn(PROFILE, real.CONTINUATION_PROFILES)
        self.assertIn(PROFILE, real.EARLY_STOP_PROFILES)
        self.assertNotIn(PROFILE, real.SCALE_D320_FROM_SCRATCH_PROFILES)
        self.assertNotIn(PROFILE, real.COSINE_DECAY_FROM_SCRATCH_PROFILES)
        self.assertNotIn(PROFILE, real.SCALE_ALL_FROM_SCRATCH_PROFILES)
        self.assertNotIn(PROFILE, real.REPEAT_COMPARE_SKIP_PROFILES)
        self.assertNotIn(PROFILE, real.D256_PROFILES)
        self.assertTrue(real.is_continuation_profile(args))
        self.assertTrue(real.is_early_stop(args))
        self.assertTrue(real.skips_repeat_compare(args))
        self.assertEqual(real.expected_checkpoint_num_params(args), 26870080)
        self.assertEqual(real.expected_checkpoint_bytes(args), 107480400)
        schedule, markers = volume.expected_continuation_lr_markers(args)
        self.assertEqual(schedule, "lr_schedule: lr=9.99999997e-07 lr_final=-1 warmup=0 max_steps=8192")
        self.assertEqual(len(markers), 17)
        self.assertTrue(all(marker.endswith("lr=9.99999997e-07") for marker in markers))
        source = (Path(real.__file__).parent / "rawlm" / "rawlm_model.cu").read_text()
        init_body = source.split("void CudaModel::init", 1)[1].split("void CudaModel::set_batch", 1)[0]
        self.assertIn("cudaMemset(impl_->grads, 0", init_body)
        self.assertIn("cudaMemset(impl_->m, 0", init_body)
        self.assertIn("cudaMemset(impl_->v, 0", init_body)
        train_source = (Path(real.__file__).parent / "rawlm" / "rawlm_train.cpp").read_text()
        save_body = train_source.split("void save_checkpoint", 1)[1].split("std::vector<float> load_checkpoint", 1)[0]
        load_body = train_source.split("std::vector<float> load_checkpoint", 1)[1].split("void self_test", 1)[0]
        self.assertIn("params.size() * sizeof(float)", save_body)
        self.assertIn("params.size() * sizeof(float)", load_body)
        self.assertNotIn("impl_->m", save_body + load_body)
        self.assertNotIn("impl_->v", save_body + load_body)

    def test_profile_drift_rejection(self):
        args = lowlr_args()
        for name, value in (
            ("time_budget", 30000.0), ("exec_timeout", 32400.0),
            ("d_model", 256), ("n_heads", 8), ("n_layers", 8), ("d_ff", 1024),
            ("lr", 3e-5), ("lr", 1e-5), ("lr_final", 3e-5), ("seed", 45),
            ("max_steps", 49152), ("max_rows", 49152),
            ("start_row", 0), ("start_row", 43008),
            ("init_global_step", 0), ("init_global_step", 43008),
            ("init_best_val_nll", 4.349046341), ("early_stop_patience", 1),
            ("save_every", 2048), ("unique_checkpoints", False), ("run_tag", "../bad"),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_run_profile(drifted)

    def test_exact_remote_command(self):
        args = lowlr_args()
        command = real.build_run_command(args)
        self.assertEqual(command, EXPECTED_COMMAND)
        for fragment in ("--time-budget 3600.0", "--lr 1e-06", "--lr-final -1.0",
                         "--max-steps 8192 --max-rows 47104", "--start-row 38912",
                         "--init-global-step 38912", "--init-from init.bin",
                         "--save-every 0", "--early-stop-patience 2",
                         "--init-best-val-nll 4.339271455"):
            self.assertIn(fragment, command)
        self.assertNotIn("--lr-final 3e-05", command)
        self.assertNotIn("--save-every 2048", command)
        payload = command.encode()
        print(f"PIN_REMOTE_COMMAND bytes={len(payload)} sha256={hashlib.sha256(payload).hexdigest()}", flush=True)

    def test_real_best_init_identity_and_full_cpu_preflight(self):
        args = lowlr_args()
        spec = real.continuation_init_spec(args)
        self.assertEqual(spec, {
            "init_from": INIT, "sha256": INIT_SHA, "bytes": 107480400,
            "local_step": 2048, "global_step": 38912, "seed": 44,
            "num_params": 26870080, "best_val_nll": 4.339271455,
        })
        info = os.lstat(INIT)
        self.assertTrue(stat.S_ISREG(info.st_mode))
        self.assertEqual(stat.S_IMODE(info.st_mode), 0o600)
        self.assertEqual(info.st_size, 107480400)
        self.assertEqual(info.st_size, real.CHECKPOINT_HEADER.size + 26870080 * 4)
        # Two Adam moment payloads would add 214960640 bytes; none are present.
        self.assertEqual(2 * 26870080 * 4, 214960640)
        self.assertEqual(file_identity(INIT), (107480400, INIT_SHA))
        with open(INIT, "rb") as handle:
            header = handle.read(real.CHECKPOINT_HEADER.size)
        self.assertEqual(info.st_size - real.CHECKPOINT_HEADER.size, 26870080 * 4)
        magic, version, *rest = real.CHECKPOINT_HEADER.unpack(header)
        self.assertEqual(magic, b"M5RAWLM1")
        self.assertEqual(version, 1)
        self.assertEqual(tuple(rest[:11]), (16374, 320, 10, 10, 1280, 1024, 0, 1, 2, 3, 4))
        self.assertEqual(tuple(rest[11:]), (44, 2048, 26870080))
        self.assertEqual(real.validate_continuation_init(args), {
            "init_local_step": 2048, "init_global_step": 38912, "cursor_start": 38912,
        })
        real.validate_inputs(args)
        print("CPU_PREFLIGHT_PASS profile=d320-f1280-best38912-lr1e6-8192 init=best38912", flush=True)
        print("OPTIMIZER_STATE_PROOF payload=params_only bytes=107480400 absent_adam_bytes=214960640 init_zeroes=m,v", flush=True)

    def test_final43008_other_init_and_wrong_sha_rejected(self):
        args = lowlr_args()
        final = copy.copy(args)
        final.init_from = FINAL
        with self.assertRaisesRegex(ValueError, "final43008 is forbidden"):
            real.validate_run_profile(final)
        with self.assertRaisesRegex(ValueError, "final43008 is forbidden"):
            real.validate_continuation_init(final)
        for label, path in (("previous-init", PREVIOUS_INIT), ("previous-final", PREVIOUS_FINAL)):
            with self.subTest(forbidden=label):
                drifted = copy.copy(args)
                drifted.init_from = path
                with self.assertRaises(ValueError):
                    real.validate_run_profile(drifted)
                with self.assertRaises(ValueError):
                    real.validate_continuation_init(drifted)
        other = copy.copy(args)
        other.init_from = "/tmp/checkpoint-best.bin"
        with self.assertRaises(ValueError):
            real.validate_run_profile(other)
        with self.assertRaisesRegex(ValueError, "exact pinned absolute path"):
            real.validate_continuation_init(other)
        with tempfile.TemporaryDirectory(dir="/home/carlid/dev/m5-rig/tmp") as root:
            final_best_name = Path(root) / "checkpoint-best.bin"
            os.link(FINAL, final_best_name)
            disguised = copy.copy(args)
            disguised.init_from = str(final_best_name)
            with patch.object(real, "D320_F1280_BEST38912_LR1E6_INIT_FROM", str(final_best_name)), \
                    patch.object(real, "D320_F1280_BEST38912_LR1E6_INIT_LOCAL_STEP", 6144):
                with self.assertRaisesRegex(ValueError, "final43008 checkpoint is forbidden"):
                    real.validate_continuation_init(disguised)
            wrong = Path(root) / "wrong-sha" / "checkpoint-best.bin"
            wrong.parent.mkdir()
            with open(INIT, "rb") as source:
                header = source.read(real.CHECKPOINT_HEADER.size)
            with open(wrong, "wb") as handle:
                handle.write(header)
                handle.truncate(107480400)
            wrong.chmod(0o600)
            drifted = copy.copy(args)
            drifted.init_from = str(wrong)
            with patch.object(real, "D320_F1280_BEST38912_LR1E6_INIT_FROM", str(wrong)):
                with self.assertRaisesRegex(ValueError, "SHA-256/size mismatch"):
                    real.validate_continuation_init(drifted)
        self.assertEqual(file_identity(FINAL), (107480400, FINAL_SHA))
        self.assertEqual(file_identity(PREVIOUS_INIT), (107480400, PREVIOUS_INIT_SHA))
        self.assertEqual(file_identity(PREVIOUS_FINAL), (107480400, PREVIOUS_FINAL_SHA))
        for path in (INIT, FINAL, PREVIOUS_INIT, PREVIOUS_FINAL):
            self.assertEqual(stat.S_IMODE(os.lstat(path).st_mode), 0o600)

    def test_checkpoint_schedule_and_fresh_parent(self):
        args = lowlr_args()
        self.assertEqual(real.expected_checkpoint_steps(args), {
            "checkpoint-best.bin": None, "checkpoint.bin": 8192})
        self.assertEqual(real.expected_checkpoint_steps(args, 4096), {
            "checkpoint-best.bin": None, "checkpoint.bin": 4096})
        self.assertFalse(any(name.startswith("checkpoint-step")
                             for name in real.expected_checkpoint_steps(args)))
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

    def test_pack_order_positions_and_input_manifest(self):
        args = lowlr_args()
        self.assertEqual((args.start_row, args.init_global_step, args.max_rows),
                         (38912, 38912, 47104))
        train = read_lengths(PACK, "train", 38912, 8192)
        val = read_lengths(PACK, "val", 0, 2048)
        val_positions = positions(val)
        self.assertEqual(val_positions, 1955207)
        expected = {2048: 2014702, 4096: 4024569, 6144: 6012213, 8192: 8004995}
        expected_rows = {2048: (2048, 0), 4096: (4096, 0),
                         6144: (4096, 2048), 8192: (4096, 4096)}
        for steps, expected_train in expected.items():
            with self.subTest(steps=steps):
                raw_train = positions(train[:steps])
                self.assertEqual(raw_train, expected_train)
                self.assertEqual(volume.expected_run_positions(args, steps),
                                 (raw_train, val_positions))
                self.assertEqual((min(steps, 4096), max(0, steps - 4096)),
                                 expected_rows[steps])
        replay_positions = positions(train[:4096])
        new_positions = positions(train[4096:])
        self.assertEqual(replay_positions, 4024569)
        self.assertEqual(new_positions, 3980426)
        self.assertEqual(replay_positions + new_positions, expected[8192])
        independent = (positions(train), val_positions)
        self.assertEqual(volume.expected_run_positions(args), independent)
        entries, _pack_remote, _vocab_remote = volume.build_input_manifest(args)
        self.assertEqual(len(entries), 11)
        self.assertEqual(len({entry["remote"] for entry in entries}), 11)
        init_entries = [entry for entry in entries if entry["remote"] == "init.bin"]
        self.assertEqual(len(init_entries), 1)
        self.assertEqual(init_entries[0]["local"], INIT)
        self.assertEqual(init_entries[0]["bytes"], 107480400)
        self.assertEqual(init_entries[0]["sha256"], INIT_SHA)
        self.assertFalse(any(entry["local"] in (FINAL, PREVIOUS_INIT, PREVIOUS_FINAL)
                             for entry in entries))
        print(f"PIN_INPUT_ENTRIES entries={len(entries)} init_sha256={init_entries[0]['sha256']} "
              f"train_positions={independent[0]} val_positions={independent[1]}", flush=True)
        print(f"PIN_ROW_ESTIMAND fixed=[38912,47104) replay=[38912,43008) new=[43008,47104) "
              f"replay_rows=4096 new_rows=4096 replay_positions={replay_positions} "
              f"new_positions={new_positions}", flush=True)

    def add_checkpoint_records(self, lines, args):
        details = real.early_stop_log_details(lines, args)
        expected = real.expected_checkpoint_steps(args, details["actual_steps"])
        size = real.expected_checkpoint_bytes(args)
        records = {}
        for name in sorted(expected):
            digest = hashlib.sha256(name.encode()).hexdigest()
            records[name] = (size, digest)
            lines.append(f"RAWLM_CHECKPOINT_REMOTE name={name} bytes={size} sha256={digest}")
        lines.append(f"RAWLM_CHECKPOINT_MANIFEST_PASS files={len(records)} "
                     f"bytes={sum(value[0] for value in records.values())}")
        parsed_records, parsed_expected = real.validate_checkpoint_manifest(lines, args)
        expected["checkpoint-best.bin"] = details["best"]["header_step"]
        self.assertEqual(parsed_records, records)
        self.assertEqual(parsed_expected, expected)
        return details, parsed_expected

    def test_early_stop_local_global_and_checkpoint_manifest(self):
        args = lowlr_args()
        init_lines = make_early_log(args, [4.7, 4.8])
        init_details, init_schedule = self.add_checkpoint_records(init_lines, args)
        self.assertEqual(init_details["stop_reason"], "patience")
        self.assertEqual(init_details["actual_steps"], 4096)
        self.assertEqual(init_details["stop_global_step"], 43008)
        self.assertEqual(init_details["cursor_end"], 43008)
        self.assertEqual(init_details["best"]["origin"], "init")
        self.assertEqual(init_details["best"]["header_step"], 2048)
        self.assertEqual(init_details["best"]["global_step"], 38912)
        self.assertEqual(init_schedule, {"checkpoint-best.bin": 2048, "checkpoint.bin": 4096})

        run_lines = make_early_log(args, [4.3, 4.4, 4.5])
        run_details, run_schedule = self.add_checkpoint_records(run_lines, args)
        self.assertEqual(run_details["stop_reason"], "patience")
        self.assertEqual(run_details["actual_steps"], 6144)
        self.assertEqual(run_details["stop_global_step"], 45056)
        self.assertEqual(run_details["cursor_end"], 45056)
        self.assertEqual(run_details["best"]["origin"], "run")
        self.assertEqual(run_details["best"]["header_step"], 2048)
        self.assertEqual(run_details["best"]["global_step"], 40960)
        self.assertEqual(run_schedule, {"checkpoint-best.bin": 2048, "checkpoint.bin": 6144})
        wrong_cursor = [line.replace("global_step_end: 45056", "global_step_end: 6144")
                        for line in run_lines]
        with self.assertRaisesRegex(RuntimeError, "cursor marker"):
            real.early_stop_log_details(wrong_cursor, args)

        full_lines = make_early_log(args, [4.4, 4.3, 4.2, 4.1])
        full_details, full_schedule = self.add_checkpoint_records(full_lines, args)
        self.assertEqual(full_details["stop_reason"], "max_steps")
        self.assertEqual(full_details["actual_steps"], 8192)
        self.assertEqual(full_details["stop_global_step"], 47104)
        self.assertEqual(full_details["cursor_end"], 47104)
        self.assertEqual(full_details["best"]["header_step"], 8192)
        self.assertEqual(full_details["best"]["global_step"], 47104)
        self.assertEqual(full_schedule, {"checkpoint-best.bin": 8192, "checkpoint.bin": 8192})

    def test_repeat_skip_and_from_scratch_profile_unchanged(self):
        args = lowlr_args()
        stdout = io.StringIO()
        with patch.object(real, "load_reference_logs") as load_references, \
                contextlib.redirect_stdout(stdout):
            self.assertEqual(real.report_repeat_deltas([], args), {})
        load_references.assert_not_called()
        self.assertIn(f"REPEAT_COMPARE_SKIP profile={PROFILE}", stdout.getvalue())
        scratch = real.RUN_PROFILES[real.SCALE_D320_F1280_PROFILE]
        self.assertEqual((scratch["time_budget"], scratch["exec_timeout"], scratch["lr"],
                          scratch["lr_final"], scratch["max_steps"], scratch["max_rows"]),
                         (30000.0, 32400.0, 0.0003, 0.00003, 49152, 49152))
        self.assertNotIn("init_from", scratch)
        self.assertNotIn(real.SCALE_D320_F1280_PROFILE, real.CONTINUATION_PROFILES)


if __name__ == "__main__":
    unittest.main()
