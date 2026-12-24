import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rawlm_colab_run as real

PROFILE = "d256-best20480-lowlr8192"
TAG = "d256-best20480-lowlr8192-20261224T2115Z"
INIT = ("/home/carlid/dev/m5-rig/artifacts/"
        "pod-oov-stage1-scale-d256-l4-32768-20261224T2010Z/checkpoint-best.bin")
CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
              "pod-oov-stage1-d256-best20480-lowlr8192-20261224T2115Z/checkpoint.bin")
EXTRA = """
    --rawlm --exec-timeout 5400 --upload-chunk-mib 32 --run-profile d256-best20480-lowlr8192
    --run-tag d256-best20480-lowlr8192-20261224T2115Z
    --rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223
    --rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json
    --init-from /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-scale-d256-l4-32768-20261224T2010Z/checkpoint-best.bin
    --checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d256-best20480-lowlr8192-20261224T2115Z/checkpoint.bin
    --self-test --measure-vram --validate-pack --rawlm-skip-test
    --batch-size 1 --seq-len 1024 --d-model 256 --n-heads 8 --n-layers 4 --d-ff 1024
    --lr 0.00003 --lr-final -1.0 --seed 44 --max-steps 8192 --max-rows 28672 --start-row 20480 --init-global-step 20480
    --val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512
    --save-every 2048 --unique-checkpoints --early-stop-patience 2 --init-best-val-nll 4.818081474 --vram-cap-mb 14000
"""


def lowlr_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "5400.0", "--time-budget", "3600.0"]
    return real.build_parser().parse_args(pool + EXTRA.split())


class RawLMColabD256LowLRTest(unittest.TestCase):
    def test_profile_init_and_checkpoint_schedule(self):
        args = lowlr_args()
        real.validate_run_profile(args)
        expected = {**real.RUN_PROFILES["scale-d256-l4-32768"],
                    "time_budget": 3600.0, "exec_timeout": 5400.0,
                    "lr": 3e-5, "max_steps": 8192, "max_rows": 28672,
                    "start_row": 20480, "init_global_step": 20480,
                    "init_from": INIT, "init_best_val_nll": 4.818081474}
        self.assertEqual(real.RUN_PROFILES[PROFILE], expected)
        self.assertEqual(real.RUN_PROFILES["scale-d256-l4-32768"]["lr"], 3e-4)
        self.assertEqual(real.RUN_PROFILES["scale-d256-l4-32768"]["max_steps"], 32768)
        self.assertTrue(real.is_continuation_profile(args))
        self.assertTrue(real.is_early_stop(args))
        self.assertTrue(real.skips_repeat_compare(args))
        spec = real.continuation_init_spec(args)
        self.assertEqual(spec, {
            "init_from": INIT,
            "sha256": "c9e2a68e34b45dc0e5cfca2977b38e75c7326ca6b40ce0257edc8e5742ac3663",
            "bytes": 50320464, "local_step": 20480, "global_step": 20480,
            "seed": 44, "num_params": 12580096, "best_val_nll": 4.818081474,
        })
        self.assertEqual(real.validate_continuation_init(args), {
            "init_local_step": 20480, "init_global_step": 20480, "cursor_start": 20480,
        })
        self.assertEqual(real.expected_checkpoint_num_params(args), 12580096)
        self.assertEqual(real.expected_checkpoint_bytes(args), 50320464)
        legacy = SimpleNamespace(run_profile="scale65536")
        self.assertEqual(real.expected_checkpoint_num_params(legacy),
                         real.CHECKPOINT_NUM_PARAMS)
        steps = real.expected_checkpoint_steps(args)
        self.assertEqual(len(steps), 6)
        self.assertEqual(steps["checkpoint-step00002048.bin"], 2048)
        self.assertEqual(steps["checkpoint-step00008192.bin"], 8192)
        self.assertEqual(steps["checkpoint.bin"], 8192)
        self.assertIsNone(steps["checkpoint-best.bin"])
        self.assertEqual(len(real.expected_checkpoint_steps(args, 4096)), 4)
        with tempfile.TemporaryDirectory() as root:
            args.checkpoint_out = str(Path(root) / "unique" / "checkpoint.bin")
            real.validate_inputs(args)

    def test_exact_command_input_manifest_and_positions(self):
        import rawlm_modal_volume as volume
        args = lowlr_args()
        command = real.build_run_command(args)
        self.assertEqual(len(command.encode()), 898)
        self.assertEqual(hashlib.sha256(command.encode()).hexdigest(),
                         "8e027ff3ebece77d0adfc6cf01554f16c27767dbb1a49a00b722188f3a31696a")
        for fragment in (
            "--time-budget 3600.0", "--lr 3e-05", "--max-steps 8192 --max-rows 28672",
            "--lr-final -1.0", "--start-row 20480", "--init-global-step 20480",
            "--init-from init.bin", "--early-stop-patience 2",
            "--init-best-val-nll 4.818081474", "--unique-checkpoints",
        ):
            self.assertIn(fragment, command)
        entries, _, _ = volume.build_input_manifest(args)
        self.assertEqual(len(entries), 11)
        self.assertEqual(sum(entry["bytes"] for entry in entries), 816358612)
        manifest = {}
        for entry in entries:
            local = os.path.abspath(entry["local"])
            is_init = local == os.path.abspath(args.init_from)
            relative = ("rawlm_vocab.json" if local == os.path.abspath(args.rawlm_vocab)
                        else real.CONTINUATION_REMOTE_INIT if is_init
                        else f"rawlm_pack/{os.path.basename(local)}")
            manifest[relative] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}
            if is_init:
                self.assertEqual(entry["bytes"], real.D256_LOWLR_INIT_BYTES)
                self.assertEqual(entry["sha256"], real.D256_LOWLR_INIT_SHA256)
        self.assertIn("init.bin", manifest)
        payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(payload).hexdigest(),
                         "0f5f8320156b1c6c2deb0fedd3e7c887fc86cd1cc6d7a496d61284d3a20afb2e")
        self.assertEqual(volume.expected_run_positions(args), (7979289, 1955207))
        self.assertEqual(volume.expected_run_positions(args, 4096), (3996073, 1955207))

    def test_profile_drift_and_cursor_rejection(self):
        args = lowlr_args()
        for name, value in (
            ("time_budget", 7200.0), ("lr", 3e-4), ("max_steps", 16384),
            ("max_rows", 32768), ("start_row", 0), ("init_global_step", 0),
            ("init_best_val_nll", -1.0), ("early_stop_patience", 1),
            ("early_stop_patience", 0), ("d_model", 128),
            ("init_from", "/tmp/other.bin"), ("run_tag", "../bad"),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_run_profile(drifted)

    def test_repeat_skip_and_fresh_optimizer_reset(self):
        args = lowlr_args()
        stdout = io.StringIO()
        with patch.object(real, "load_reference_logs") as load_references, \
                contextlib.redirect_stdout(stdout):
            self.assertEqual(real.report_repeat_deltas([], args), {})
        load_references.assert_not_called()
        self.assertIn(f"REPEAT_COMPARE_SKIP profile={PROFILE}", stdout.getvalue())
        source = (Path(real.__file__).parent / "rawlm" / "rawlm_model.cu").read_text()
        init_body = source.split("void CudaModel::init", 1)[1].split("void CudaModel::set_batch", 1)[0]
        self.assertIn("cudaMemset(impl_->grads, 0", init_body)
        self.assertIn("cudaMemset(impl_->m, 0", init_body)
        self.assertIn("cudaMemset(impl_->v, 0", init_body)


if __name__ == "__main__":
    unittest.main()
