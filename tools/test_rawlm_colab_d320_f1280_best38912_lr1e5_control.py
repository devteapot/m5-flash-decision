import copy
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rawlm_colab_run as real
import rawlm_modal_volume as volume

PROFILE = "d320-f1280-best38912-lr1e5-control-8192"
REFERENCE_PROFILE = "d320-f1280-best38912-lr1e6-8192"
TAG = PROFILE + "-20261225T2107Z"
PACK = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
VOCAB = ("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/"
         "candidate-amend2048-20261223/vocab.json")
INIT = ("/home/carlid/dev/m5-rig/artifacts/"
        "pod-oov-stage1-d320-f1280-best36864-lr1e5-20261225T1740Z/checkpoint-best.bin")
CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
              "pod-oov-stage1-d320-f1280-best38912-lr1e5-control-20261225T2107Z/checkpoint.bin")
INIT_SHA = "22c5d209cc74998ad547c3da328fdaa1666cf686fcb91931ad8db2523d5084d5"
FORBIDDEN_FINALS = (
    "/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-f1280-best36864-lr1e5-20261225T1740Z/checkpoint.bin",
    "/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-f1280-best38912-lr1e6-20261225T1854Z/checkpoint.bin",
    "/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-h10-l10-f1280-cos49152-20261225T1316Z/checkpoint.bin",
)
EXTRA = (
    "--rawlm --exec-timeout 5400 --upload-chunk-mib 32 --run-profile d320-f1280-best38912-lr1e5-control-8192 "
    "--run-tag d320-f1280-best38912-lr1e5-control-8192-20261225T2107Z "
    "--rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 "
    "--rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json "
    "--init-from /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-f1280-best36864-lr1e5-20261225T1740Z/checkpoint-best.bin "
    "--checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-f1280-best38912-lr1e5-control-20261225T2107Z/checkpoint.bin "
    "--self-test --measure-vram --validate-pack --rawlm-skip-test "
    "--batch-size 1 --seq-len 1024 --d-model 320 --n-heads 10 --n-layers 10 --d-ff 1280 "
    "--lr 0.00001 --lr-final -1.0 --seed 44 --max-steps 8192 --max-rows 47104 "
    "--start-row 38912 --init-global-step 38912 "
    "--val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 "
    "--save-every 0 --unique-checkpoints --early-stop-patience 2 "
    "--init-best-val-nll 4.339271455 --vram-cap-mb 14000"
)
EXTRA_SHA = "c53740221885f60f66114eca9d4dd80e4e75ef6486fea697bf3871e9d1e7b4f4"
EXPECTED_COMMAND = (
    "python3 rawlm_verify_inputs.py --manifest rawlm_input_manifest.json --require-gpu T4 && "
    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && "
    "cmake --build build-rawlm -j$(nproc) && "
    "ctest --test-dir build-rawlm --output-on-failure && "
    "./build-rawlm/rawlm_train --data rawlm_pack --vocab rawlm_vocab.json "
    "--output checkpoint.bin --time-budget 3600.0 --batch-size 1 --seq-len 1024 "
    "--d-model 320 --n-heads 10 --n-layers 10 --d-ff 1280 --lr 1e-05 --seed 44 "
    "--max-steps 8192 --max-rows 47104 --val-rows 2048 --eval-every 2048 "
    "--eval-batches 2048 --log-every 512 --save-every 0 --lr-final -1.0 "
    "--start-row 38912 --init-global-step 38912 --init-from init.bin "
    "--validate-pack --self-test --measure-vram --vram-cap-mb 14000.0 "
    "--unique-checkpoints --early-stop-patience 2 --init-best-val-nll 4.339271455 && "
    "python3 rawlm_checkpoint_manifest.py --directory . --require-best"
)
COMMAND_SHA = "423230875608f27b80ab34fa4623ad2880f13ce332e45894d6ffa931cedca3fd"


def control_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "5400.0", "--time-budget", "3600.0"]
    return real.build_parser().parse_args(pool + EXTRA.split())


def reference_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "5400.0", "--time-budget", "3600.0"]
    extra = EXTRA.replace("lr1e5-control-20261225T2107Z", "lr1e6-20261225T1854Z")
    extra = extra.replace(PROFILE + "-20261225T2107Z", REFERENCE_PROFILE + "-20261225T1854Z")
    extra = extra.replace(PROFILE, REFERENCE_PROFILE)
    extra = extra.replace("--lr 0.00001", "--lr 0.000001")
    return real.build_parser().parse_args(pool + extra.split())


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
        "val_nll": args.init_best_val_nll,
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
                "global_step": init_global + step, "val_nll": value,
                "val_lm_nll": value,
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


class RawLMColabD320F1280Best38912LR1E5ControlTest(unittest.TestCase):
    def test_matched_profile_argv_and_constant_lr(self):
        args = control_args()
        reference = reference_args()
        expected_diff = {
            key: (real.RUN_PROFILES[REFERENCE_PROFILE].get(key),
                  real.RUN_PROFILES[PROFILE].get(key))
            for key in set(real.RUN_PROFILES[REFERENCE_PROFILE]) | set(real.RUN_PROFILES[PROFILE])
            if real.RUN_PROFILES[REFERENCE_PROFILE].get(key) != real.RUN_PROFILES[PROFILE].get(key)
        }
        self.assertEqual(expected_diff, {"lr": (1e-6, 1e-5)})
        self.assertEqual(reference.run_profile, REFERENCE_PROFILE)
        self.assertEqual(reference.run_tag, REFERENCE_PROFILE + "-20261225T1854Z")
        self.assertEqual(reference.checkpoint_out, CHECKPOINT.replace(
            "lr1e5-control-20261225T2107Z", "lr1e6-20261225T1854Z"))
        self.assertEqual(real.continuation_init_spec(args), real.continuation_init_spec(reference))
        self.assertEqual(real.continuation_init_spec(args), {
            "init_from": INIT, "sha256": INIT_SHA, "bytes": 107480400,
            "local_step": 2048, "global_step": 38912, "seed": 44,
            "num_params": 26870080, "best_val_nll": 4.339271455,
        })
        self.assertEqual((args.run_profile, args.run_tag), (PROFILE, TAG))
        self.assertEqual((args.rawlm_pack, args.rawlm_vocab), (PACK, VOCAB))
        self.assertEqual((args.init_from, args.checkpoint_out), (INIT, CHECKPOINT))
        self.assertEqual(hashlib.sha256(EXTRA.encode()).hexdigest(), EXTRA_SHA)
        self.assertEqual(EXTRA, EXTRA.strip())
        self.assertNotIn("\n", EXTRA)
        real.validate_run_profile(args)
        self.assertIn(PROFILE, real.CONTINUATION_PROFILES)
        self.assertIn(PROFILE, real.EARLY_STOP_PROFILES)
        self.assertNotIn(PROFILE, real.SCALE_ALL_FROM_SCRATCH_PROFILES)
        self.assertTrue(real.is_continuation_profile(args))
        self.assertTrue(real.skips_repeat_compare(args))
        self.assertEqual(real.expected_checkpoint_num_params(args), 26870080)
        self.assertEqual(real.expected_checkpoint_bytes(args), 107480400)
        schedule, markers = volume.expected_continuation_lr_markers(args)
        self.assertEqual(schedule, "lr_schedule: lr=9.99999975e-06 lr_final=-1 warmup=0 max_steps=8192")
        self.assertEqual(len(markers), 17)
        self.assertTrue(all(marker.endswith("lr=9.99999975e-06") for marker in markers))

    def test_exact_remote_command(self):
        command = real.build_run_command(control_args())
        self.assertEqual(command, EXPECTED_COMMAND)
        self.assertEqual(hashlib.sha256(command.encode()).hexdigest(), COMMAND_SHA)
        for fragment in ("--time-budget 3600.0", "--lr 1e-05", "--lr-final -1.0",
                         "--max-steps 8192 --max-rows 47104", "--start-row 38912",
                         "--init-global-step 38912", "--init-from init.bin",
                         "--early-stop-patience 2", "--init-best-val-nll 4.339271455"):
            self.assertIn(fragment, command)
        self.assertNotIn("--lr 1e-06", command)
        self.assertNotIn("--lr-final 3e-05", command)

    def test_profile_drift_rejection(self):
        args = control_args()
        for name, value in (
            ("time_budget", 30000.0), ("exec_timeout", 32400.0),
            ("d_model", 256), ("n_heads", 8), ("n_layers", 8), ("d_ff", 341),
            ("lr", 1e-6), ("lr", 3e-5), ("lr_final", 3e-5), ("seed", 43),
            ("max_steps", 4096), ("max_steps", 49152),
            ("max_rows", 43008), ("max_rows", 49152),
            ("start_row", 0), ("start_row", 43008),
            ("init_global_step", 0), ("init_global_step", 43008),
            ("init_best_val_nll", 4.339879749), ("early_stop_patience", 1),
            ("eval_every", 1024), ("val_rows", 1024), ("save_every", 2048),
            ("unique_checkpoints", False), ("run_tag", "../bad"),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_run_profile(drifted)

    def test_forbidden_init_paths_rejected_before_any_checkpoint_read(self):
        args = control_args()
        paths = [*FORBIDDEN_FINALS, "/tmp/checkpoint-best.bin"]
        with patch.object(real.os, "lstat", side_effect=AssertionError("unexpected checkpoint stat")), \
                patch.object(real, "file_identity", side_effect=AssertionError("unexpected checkpoint hash")):
            for path in paths:
                with self.subTest(path=path):
                    drifted = copy.copy(args)
                    drifted.init_from = path
                    with self.assertRaises(ValueError):
                        real.validate_run_profile(drifted)
                    with self.assertRaises(ValueError):
                        real.validate_continuation_init(drifted)

    def test_checkpoint_schedule_and_fresh_parent(self):
        args = control_args()
        self.assertEqual(real.expected_checkpoint_steps(args), {
            "checkpoint-best.bin": None, "checkpoint.bin": 8192})
        self.assertEqual(real.expected_checkpoint_steps(args, 4096), {
            "checkpoint-best.bin": None, "checkpoint.bin": 4096})
        with tempfile.TemporaryDirectory() as root:
            bounded = copy.copy(args)
            parent = Path(root) / "new-artifact"
            bounded.checkpoint_out = str(parent / "checkpoint.bin")
            real.validate_checkpoint_targets(bounded)
            self.assertFalse(os.path.lexists(parent))
            existing = Path(root) / "existing-artifact"
            existing.mkdir()
            bounded.checkpoint_out = str(existing / "checkpoint.bin")
            with self.assertRaisesRegex(ValueError, "checkpoint parent already exists"):
                real.validate_checkpoint_targets(bounded)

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
        return details

    def test_synthetic_early_stop_local_global_and_checkpoint_manifest(self):
        args = control_args()
        init_best = self.add_checkpoint_records(make_early_log(args, [4.7, 4.8]), args)
        self.assertEqual(init_best["actual_steps"], 4096)
        self.assertEqual(init_best["stop_global_step"], 43008)
        self.assertEqual(init_best["cursor_end"], 43008)
        self.assertEqual(init_best["stop_reason"], "patience")
        self.assertEqual(init_best["best"]["origin"], "init")
        self.assertEqual(init_best["best"]["global_step"], 38912)
        run_best = self.add_checkpoint_records(make_early_log(args, [4.3, 4.4, 4.5]), args)
        self.assertEqual(run_best["actual_steps"], 6144)
        self.assertEqual(run_best["stop_global_step"], 45056)
        self.assertEqual(run_best["cursor_end"], 45056)
        self.assertEqual(run_best["stop_reason"], "patience")
        self.assertEqual(run_best["best"]["origin"], "run")
        self.assertEqual(run_best["best"]["header_step"], 2048)
        self.assertEqual(run_best["best"]["global_step"], 40960)

    def test_optimizer_reset_and_parameter_only_checkpoint_source(self):
        root = Path(real.__file__).parent
        model_source = (root / "rawlm" / "rawlm_model.cu").read_text()
        init_body = model_source.split("void CudaModel::init", 1)[1].split("void CudaModel::set_batch", 1)[0]
        self.assertIn("cudaMemset(impl_->grads, 0", init_body)
        self.assertIn("cudaMemset(impl_->m, 0", init_body)
        self.assertIn("cudaMemset(impl_->v, 0", init_body)
        train_source = (root / "rawlm" / "rawlm_train.cpp").read_text()
        save_body = train_source.split("void save_checkpoint", 1)[1].split("std::vector<float> load_checkpoint", 1)[0]
        load_body = train_source.split("std::vector<float> load_checkpoint", 1)[1].split("void self_test", 1)[0]
        self.assertIn("params.size() * sizeof(float)", save_body)
        self.assertIn("params.size() * sizeof(float)", load_body)
        self.assertNotIn("impl_->m", save_body + load_body)
        self.assertNotIn("impl_->v", save_body + load_body)


if __name__ == "__main__":
    unittest.main()
