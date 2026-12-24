import contextlib
import copy
import hashlib
import io
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rawlm_colab_run as real

PROFILE = "scale-d256-l4-32768"
TAG = "scale-d256-l4-32768-20261224T2010Z"
CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
              "pod-oov-stage1-scale-d256-l4-32768-20261224T2010Z/checkpoint.bin")
EXTRA = """
    --rawlm --exec-timeout 9000 --upload-chunk-mib 32 --run-profile scale-d256-l4-32768
    --run-tag scale-d256-l4-32768-20261224T2010Z
    --rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223
    --rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json
    --checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-scale-d256-l4-32768-20261224T2010Z/checkpoint.bin
    --self-test --measure-vram --validate-pack --rawlm-skip-test
    --batch-size 1 --seq-len 1024 --d-model 256 --n-heads 8 --n-layers 4 --d-ff 1024
    --lr 0.0003 --lr-final -1.0 --seed 44 --max-steps 32768 --max-rows 32768
    --val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512
    --save-every 2048 --unique-checkpoints --early-stop-patience 2 --vram-cap-mb 14000
"""


def long_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "9000.0", "--time-budget", "7200.0"]
    return real.build_parser().parse_args(pool + EXTRA.split())


class RawLMColabD256LongTest(unittest.TestCase):
    def test_long_profile_schedule_and_checkpoint_identity(self):
        args = long_args()
        real.validate_run_profile(args)
        expected = {**real.RUN_PROFILES["scale-d256-l4"],
                    "max_steps": 32768, "max_rows": 32768}
        self.assertEqual(real.RUN_PROFILES[PROFILE], expected)
        self.assertEqual(real.RUN_PROFILES["scale-d256-l4"]["max_steps"], 16384)
        self.assertEqual(real.RUN_PROFILES["scale-d256-l4"]["max_rows"], 16384)
        self.assertEqual(real.expected_checkpoint_num_params(args), 12580096)
        self.assertEqual(real.expected_checkpoint_bytes(args), 50320464)
        legacy = SimpleNamespace(run_profile="scale65536")
        self.assertEqual(real.expected_checkpoint_num_params(legacy),
                         real.CHECKPOINT_NUM_PARAMS)
        steps = real.expected_checkpoint_steps(args)
        self.assertEqual(len(steps), 18)
        self.assertEqual(steps["checkpoint-step00002048.bin"], 2048)
        self.assertEqual(steps["checkpoint-step00032768.bin"], 32768)
        self.assertEqual(steps["checkpoint.bin"], 32768)
        self.assertIsNone(steps["checkpoint-best.bin"])
        stopped = real.expected_checkpoint_steps(args, 16384)
        self.assertEqual(len(stopped), 10)
        self.assertEqual(stopped["checkpoint-step00016384.bin"], 16384)
        self.assertEqual(stopped["checkpoint.bin"], 16384)

    def test_long_profile_exact_command_and_drift_rejection(self):
        args = long_args()
        command = real.build_run_command(args)
        self.assertEqual(len(command.encode()), 788)
        self.assertEqual(hashlib.sha256(command.encode()).hexdigest(),
                         "3e2fc69df75d48e020f1c66314ee0b28679003dd8ff396cd27e90eff5ab8baf3")
        for fragment in (
            "--time-budget 7200.0", "--seq-len 1024 --d-model 256",
            "--n-heads 8 --n-layers 4 --d-ff 1024",
            "--max-steps 32768 --max-rows 32768",
            "--val-rows 2048 --eval-every 2048 --eval-batches 2048",
            "--log-every 512 --save-every 2048", "--unique-checkpoints",
            "--early-stop-patience 2", "rawlm_checkpoint_manifest.py --directory . --require-best",
        ):
            self.assertIn(fragment, command)
        for fragment in ("--init-from", "--start-row", "--lr-final",
                         "--init-best-val-nll"):
            self.assertNotIn(fragment, command)
        for name, value in (
            ("time_budget", 3600.0), ("max_steps", 16384), ("max_rows", 16384),
            ("d_model", 128), ("early_stop_patience", 1),
            ("early_stop_patience", 0), ("save_every", 4096),
            ("unique_checkpoints", False), ("run_tag", "../bad"),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_run_profile(drifted)

    def test_long_profile_early_stop_and_from_scratch_gates(self):
        args = long_args()
        self.assertTrue(real.is_early_stop(args))
        self.assertTrue(real.skips_repeat_compare(args))
        stdout = io.StringIO()
        with patch.object(real, "load_reference_logs") as load_references, \
                contextlib.redirect_stdout(stdout):
            self.assertEqual(real.report_repeat_deltas([], args), {})
        load_references.assert_not_called()
        self.assertIn(f"REPEAT_COMPARE_SKIP profile={PROFILE}", stdout.getvalue())
        self.assertIn("architecture-not-reference-comparable", stdout.getvalue())
        for name, value in (("init_from", "/tmp/init.bin"), ("start_row", 1),
                            ("init_global_step", 1)):
            with self.subTest(name=name):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaisesRegex(ValueError, "from-scratch"):
                    real.validate_run_profile(drifted)
        drifted = copy.copy(args)
        drifted.init_best_val_nll = 4.952687732
        with self.assertRaisesRegex(ValueError, "from-scratch early stopping"):
            real.validate_inputs(drifted)


if __name__ == "__main__":
    unittest.main()
