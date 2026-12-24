import contextlib
import copy
import hashlib
import io
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rawlm_colab_run as real
import rawlm_modal_volume as volume

PROFILE = "scale-d256-l8f341-32768"
TAG = "scale-d256-l8f341-32768-20261224T2340Z"
PACK = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
VOCAB = ("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/"
         "candidate-amend2048-20261223/vocab.json")
CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
              "pod-oov-stage1-scale-d256-l8f341-32768-20261224T2340Z/checkpoint.bin")
EXTRA = (
    "--rawlm --exec-timeout 9000 --upload-chunk-mib 32 --run-profile scale-d256-l8f341-32768 "
    "--run-tag scale-d256-l8f341-32768-20261224T2340Z "
    "--rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 "
    "--rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json "
    "--checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-scale-d256-l8f341-32768-20261224T2340Z/checkpoint.bin "
    "--self-test --measure-vram --validate-pack --rawlm-skip-test "
    "--batch-size 1 --seq-len 1024 --d-model 256 --n-heads 8 --n-layers 8 --d-ff 341 "
    "--lr 0.0003 --lr-final -1.0 --seed 44 --max-steps 32768 --max-rows 32768 "
    "--val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 "
    "--save-every 0 --unique-checkpoints --early-stop-patience 2 --vram-cap-mb 14000"
)
EXPECTED_COMMAND = (
    "python3 rawlm_verify_inputs.py --manifest rawlm_input_manifest.json --require-gpu T4 && "
    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && "
    "cmake --build build-rawlm -j$(nproc) && "
    "ctest --test-dir build-rawlm --output-on-failure && "
    "./build-rawlm/rawlm_train --data rawlm_pack --vocab rawlm_vocab.json "
    "--output checkpoint.bin --time-budget 7200.0 --batch-size 1 --seq-len 1024 "
    "--d-model 256 --n-heads 8 --n-layers 8 --d-ff 341 --lr 0.0003 --seed 44 "
    "--max-steps 32768 --max-rows 32768 --val-rows 2048 --eval-every 2048 "
    "--eval-batches 2048 --log-every 512 --save-every 0 "
    "--validate-pack --self-test --measure-vram --vram-cap-mb 14000.0 "
    "--unique-checkpoints --early-stop-patience 2 && "
    "python3 rawlm_checkpoint_manifest.py --directory . --require-best"
)


def deep_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "9000.0", "--time-budget", "7200.0"]
    return real.build_parser().parse_args(pool + EXTRA.split())


def read_lengths(split, rows):
    path = Path(PACK) / f"{split}_lengths.bin"
    with path.open("rb") as handle:
        payload = handle.read(rows * 4)
    if len(payload) != rows * 4:
        raise RuntimeError(f"short lengths file: {path}")
    return struct.unpack(f"<{rows}i", payload)


def positions(lengths):
    return sum(length - 1 for length in lengths if length >= 2)


class RawLMColabD256DeepTest(unittest.TestCase):
    def test_parameter_matched_profile_and_membership(self):
        args = deep_args()
        expected = {**real.RUN_PROFILES["scale-d256-l4-32768"],
                    "n_layers": 8, "d_ff": 341, "save_every": 0}
        self.assertEqual(real.RUN_PROFILES[PROFILE], expected)
        self.assertIn(PROFILE, real.SCALE_D256_FROM_SCRATCH_PROFILES)
        self.assertIn(PROFILE, real.D256_PROFILES)
        self.assertIn(PROFILE, real.EARLY_STOP_PROFILES)
        self.assertIn(PROFILE, real.REPEAT_COMPARE_SKIP_PROFILES)
        self.assertNotIn(PROFILE, real.CONTINUATION_PROFILES)
        real.validate_run_profile(args)
        for layers, ff in ((2, 2390), (4, 1024), (8, 341)):
            with self.subTest(layers=layers, ff=ff):
                count = (2 * 16374 * 256 + layers *
                         (2 * 256 + 4 * 256 * 256 + 3 * 256 * ff) + 256)
                self.assertEqual(count, 12580096)
        self.assertEqual(real.expected_checkpoint_num_params(args), 12580096)
        self.assertEqual(real.expected_checkpoint_bytes(args), 50320464)

    def test_exact_argv_command_and_drift_rejection(self):
        args = deep_args()
        self.assertEqual(EXTRA, EXTRA.strip())
        self.assertNotIn("\n", EXTRA)
        self.assertEqual(args.run_profile, PROFILE)
        self.assertEqual(args.run_tag, TAG)
        self.assertEqual(args.rawlm_pack, PACK)
        self.assertEqual(args.rawlm_vocab, VOCAB)
        self.assertEqual(args.checkpoint_out, CHECKPOINT)
        command = real.build_run_command(args)
        self.assertEqual(command, EXPECTED_COMMAND)
        for fragment in ("--init-from", "--start-row", "--lr-final",
                         "--init-global-step", "--init-best-val-nll"):
            self.assertNotIn(fragment, command)
        for name, value in (
            ("time_budget", 3600.0), ("exec_timeout", 5400.0),
            ("n_layers", 4), ("d_ff", 1024), ("max_steps", 16384),
            ("max_rows", 16384), ("save_every", 2048), ("lr", 3e-5),
            ("seed", 45), ("early_stop_patience", 1),
            ("unique_checkpoints", False), ("run_tag", "../bad"),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_run_profile(drifted)

    def test_checkpoint_schedule_and_unique_parent(self):
        args = deep_args()
        self.assertEqual(real.expected_checkpoint_steps(args), {
            "checkpoint-best.bin": None, "checkpoint.bin": 32768})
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

    def test_from_scratch_early_stop_and_independent_positions(self):
        args = deep_args()
        self.assertTrue(real.is_early_stop(args))
        self.assertFalse(real.is_continuation_profile(args))
        self.assertTrue(real.skips_repeat_compare(args))
        stdout = io.StringIO()
        with patch.object(real, "load_reference_logs") as load_references, \
                contextlib.redirect_stdout(stdout):
            self.assertEqual(real.report_repeat_deltas([], args), {})
        load_references.assert_not_called()
        self.assertIn(f"REPEAT_COMPARE_SKIP profile={PROFILE}", stdout.getvalue())
        for name, value in (("init_from", "/tmp/init.bin"), ("start_row", 1),
                            ("init_global_step", 1)):
            with self.subTest(name=name):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaisesRegex(ValueError, "from-scratch"):
                    real.validate_run_profile(drifted)
        drifted = copy.copy(args)
        drifted.init_best_val_nll = 4.607869035
        with self.assertRaisesRegex(ValueError, "from-scratch early stopping"):
            real.validate_inputs(drifted)
        independent = (positions(read_lengths("train", 32768)),
                       positions(read_lengths("val", 2048)))
        self.assertEqual(independent, (31519448, 1955207))
        self.assertEqual(volume.expected_run_positions(args), independent)

    def test_existing_profiles_unchanged(self):
        long = real.RUN_PROFILES["scale-d256-l4-32768"]
        self.assertEqual((long["n_layers"], long["d_ff"], long["save_every"]),
                         (4, 1024, 2048))
        self.assertEqual((long["max_steps"], long["max_rows"]), (32768, 32768))
        base = real.RUN_PROFILES["scale-d256-l4"]
        self.assertEqual((base["max_steps"], base["max_rows"]), (16384, 16384))
        previous = real.RUN_PROFILES["d256-best36864-lr1e5"]
        self.assertEqual((previous["n_layers"], previous["d_ff"], previous["lr"],
                          previous["save_every"]), (4, 1024, 1e-5, 0))
        args = deep_args()
        args.run_profile = "d256-best36864-lr1e5"
        spec = real.continuation_init_spec(args)
        self.assertEqual((spec["local_step"], spec["global_step"]), (8192, 36864))
        self.assertEqual(spec["sha256"],
                         "df6504dfd5fc78d8236d8c94a63b77b66e9e51fd82449ef9a96712d64d1cbce9")


if __name__ == "__main__":
    unittest.main()
