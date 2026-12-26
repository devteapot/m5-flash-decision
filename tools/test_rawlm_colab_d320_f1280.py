import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rawlm_colab_run as real
import rawlm_modal_volume as volume

PROFILE = "scale-d320-h10-l10-f1280-cos49152"
REFERENCE_PROFILE = "scale-d320-h10-l10-f341-cos49152"
TAG = PROFILE + "-20261225T1316Z"
PACK = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
VOCAB = ("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/"
         "candidate-amend2048-20261223/vocab.json")
CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
              "pod-oov-stage1-d320-h10-l10-f1280-cos49152-20261225T1316Z/checkpoint.bin")
REFERENCE_DONE = Path("/home/carlid/dev/m5-flash-decision/pool/done/65182898.json")
REFERENCE_DONE_SHA = "b36db5f940cb051f6241ea93abbd9062ec897c042514a136e734d1df764ff740"
REFERENCE_COMPARE_STEPS = (36864, 40960)
FULL_EXTRA = (
    "--rawlm --exec-timeout 32400 --upload-chunk-mib 32 --run-profile scale-d320-h10-l10-f1280-cos49152 "
    "--run-tag scale-d320-h10-l10-f1280-cos49152-20261225T1316Z "
    "--rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 "
    "--rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json "
    "--checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-h10-l10-f1280-cos49152-20261225T1316Z/checkpoint.bin "
    "--self-test --measure-vram --validate-pack --rawlm-skip-test "
    "--batch-size 1 --seq-len 1024 --d-model 320 --n-heads 10 --n-layers 10 --d-ff 1280 "
    "--lr 0.0003 --lr-final 0.00003 --seed 44 --max-steps 49152 --max-rows 49152 "
    "--val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 "
    "--save-every 0 --unique-checkpoints --early-stop-patience 2 --vram-cap-mb 14000"
)
FULL_EXTRA_SHA = "4b48690fa43c6ae58233d1c5be0dad27053baf6ceaffb7175cb611b7c25992b8"
EXPECTED_FULL_COMMAND = (
    "python3 rawlm_verify_inputs.py --manifest rawlm_input_manifest.json --require-gpu T4 && "
    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && "
    "cmake --build build-rawlm -j$(nproc) && "
    "ctest --test-dir build-rawlm --output-on-failure && "
    "./build-rawlm/rawlm_train --data rawlm_pack --vocab rawlm_vocab.json "
    "--output checkpoint.bin --time-budget 30000.0 --batch-size 1 --seq-len 1024 "
    "--d-model 320 --n-heads 10 --n-layers 10 --d-ff 1280 --lr 0.0003 --seed 44 "
    "--max-steps 49152 --max-rows 49152 --val-rows 2048 --eval-every 2048 "
    "--eval-batches 2048 --log-every 512 --save-every 0 --lr-final 3e-05 "
    "--validate-pack --self-test --measure-vram --vram-cap-mb 14000.0 "
    "--unique-checkpoints --early-stop-patience 2 && "
    "python3 rawlm_checkpoint_manifest.py --directory . --require-best"
)
FULL_COMMAND_SHA = "f378aff0a1a10c9dfad4261975e97cf0fca9456c80dd84815ac26d83ce95a248"
PROBE_EXTRA = (
    "--rawlm --exec-timeout 900 --shape-probe-only "
    "--batch-size 1 --seq-len 1024 --d-model 320 --n-heads 10 --n-layers 10 --d-ff 1280 "
    "--lr 0.0003 --seed 44 --vram-cap-mb 14000"
)
PROBE_EXTRA_SHA = "b2d2d39472d4c49fb9dbb4671b813acbc7b3f3de6c8f55b8623897f12a00604b"
EXPECTED_PROBE_COMMAND = (
    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && "
    "cmake --build build-rawlm -j$(nproc) && "
    "./build-rawlm/rawlm_train --shape-probe-only --batch-size 1 --seq-len 1024 "
    "--d-model 320 --n-heads 10 --n-layers 10 --d-ff 1280 "
    "--lr 0.0003 --seed 44 --vram-cap-mb 14000.0"
)
PROBE_COMMAND_SHA = "af5c1c9923f15f7bb81a042c5f7e2194008867117be6972b10aa5be988da8b3c"
MANIFEST_SHA = "05adb7a61694fbc5105ca7174fd5c64ecd715c0145f52c12af8e17401b6bc053"


def full_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "32400.0", "--time-budget", "30000.0"]
    return real.build_parser().parse_args(pool + FULL_EXTRA.split())


def probe_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "900.0", "--time-budget", "900.0"]
    return real.build_parser().parse_args(pool + PROBE_EXTRA.split())


def reference_args():
    record = json.loads(REFERENCE_DONE.read_text())
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "32400.0", "--time-budget", "30000.0"]
    return real.build_parser().parse_args(pool + record["extra"].split())


def identity(payload):
    return len(payload), hashlib.sha256(payload).hexdigest()


def read_lengths(start, count, split="train"):
    path = Path(PACK) / f"{split}_lengths.bin"
    with path.open("rb") as handle:
        handle.seek(start * 4)
        payload = handle.read(count * 4)
    if len(payload) != count * 4:
        raise RuntimeError(f"short lengths file: {path}")
    return struct.unpack(f"<{count}i", payload)


def positions(lengths):
    return sum(length - 1 for length in lengths if length >= 2)


def manifest_payload(args, entries):
    manifest = {}
    for entry in entries:
        local = os.path.abspath(entry["local"])
        relative = ("rawlm_vocab.json" if local == os.path.abspath(args.rawlm_vocab)
                    else f"rawlm_pack/{os.path.basename(local)}")
        if relative in manifest:
            raise ValueError(f"duplicate remote input path: {relative}")
        manifest[relative] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def option_values(extra, flag):
    tokens = shlex.split(extra)
    return [tokens[i + 1] for i, token in enumerate(tokens[:-1]) if token == flag]


class RawLMColabD320F1280Test(unittest.TestCase):
    def test_profile_layout_membership_and_param_count(self):
        args = full_args()
        reference = real.RUN_PROFILES[REFERENCE_PROFILE]
        expected = {**reference, "d_ff": 1280}
        self.assertEqual(real.RUN_PROFILES[PROFILE], expected)
        self.assertEqual(reference["d_ff"], 341)
        self.assertIn(PROFILE, real.SCALE_D320_FROM_SCRATCH_PROFILES)
        self.assertIn(PROFILE, real.COSINE_DECAY_FROM_SCRATCH_PROFILES)
        self.assertIn(PROFILE, real.SCALE_ALL_FROM_SCRATCH_PROFILES)
        self.assertIn(PROFILE, real.EARLY_STOP_PROFILES)
        self.assertIn(PROFILE, real.REPEAT_COMPARE_SKIP_PROFILES)
        self.assertNotIn(PROFILE, real.CONTINUATION_PROFILES)
        self.assertNotIn(PROFILE, real.D256_PROFILES)
        self.assertFalse(real.is_continuation_profile(args))
        self.assertTrue(real.is_early_stop(args))
        self.assertTrue(real.skips_repeat_compare(args))
        count = 2 * 16374 * 320 + 10 * (2 * 320 + 4 * 320 * 320 + 3 * 320 * 1280) + 320
        self.assertEqual(count, 26870080)
        self.assertEqual(real.expected_checkpoint_num_params(args), count)
        self.assertEqual(real.expected_checkpoint_bytes(args), 107480400)
        self.assertEqual(real.expected_checkpoint_num_params(reference_args()), 17855680)
        self.assertEqual(real.expected_checkpoint_bytes(reference_args()), 71422800)
        self.assertEqual(10 * 1024 * 1024 * 4 * 12, 503316480)
        real.validate_run_profile(args)

    def test_equal_step_f341_reference_and_lr_schedule(self):
        new_profile = real.RUN_PROFILES[PROFILE]
        old_profile = real.RUN_PROFILES[REFERENCE_PROFILE]
        self.assertEqual({k: v for k, v in new_profile.items() if k != "d_ff"},
                         {k: v for k, v in old_profile.items() if k != "d_ff"})
        schedule, markers = volume.expected_continuation_lr_markers(full_args())
        ref_schedule, ref_markers = volume.expected_continuation_lr_markers(reference_args())
        self.assertEqual(schedule, ref_schedule)
        self.assertEqual(markers, ref_markers)
        self.assertEqual(schedule,
                         "lr_schedule: lr=0.000300000014 lr_final=2.99999992e-05 warmup=0 max_steps=49152")
        self.assertEqual(len(markers), 97)
        self.assertEqual(markers[0], "lr_step 1: lr=0.000300000014")
        self.assertEqual(markers[-1], "lr_step 49152: lr=2.99999992e-05")
        self.assertEqual((new_profile["max_steps"], new_profile["max_rows"],
                          old_profile["max_steps"], old_profile["max_rows"]),
                         (49152, 49152, 49152, 49152))

    def test_exact_full_argv_command_and_drift(self):
        args = full_args()
        self.assertEqual(FULL_EXTRA, FULL_EXTRA.strip())
        self.assertNotIn("\n", FULL_EXTRA)
        self.assertEqual(identity(FULL_EXTRA.encode()), (828, FULL_EXTRA_SHA))
        self.assertEqual(args.run_profile, PROFILE)
        self.assertEqual(args.run_tag, TAG)
        self.assertEqual(args.rawlm_pack, PACK)
        self.assertEqual(args.rawlm_vocab, VOCAB)
        self.assertEqual(args.checkpoint_out, CHECKPOINT)
        command = real.build_run_command(args)
        self.assertEqual(command, EXPECTED_FULL_COMMAND)
        self.assertEqual(identity(command.encode()), (805, FULL_COMMAND_SHA))
        for fragment in ("--time-budget 30000.0", "--d-ff 1280", "--lr 0.0003",
                         "--lr-final 3e-05", "--max-steps 49152 --max-rows 49152",
                         "ctest --test-dir build-rawlm --output-on-failure",
                         "--early-stop-patience 2", "--vram-cap-mb 14000.0"):
            self.assertIn(fragment, command)
        for fragment in ("--init-from", "--start-row", "--init-global-step",
                         "--init-best-val-nll", "--lr 0.000001"):
            self.assertNotIn(fragment, command)
        for name, value in (
            ("time_budget", 3600.0), ("exec_timeout", 5400.0),
            ("d_model", 256), ("n_heads", 8), ("n_layers", 8), ("d_ff", 341),
            ("lr", 1e-6), ("lr_final", -1.0), ("seed", 45),
            ("max_steps", 8192), ("max_rows", 45056), ("save_every", 2048),
            ("early_stop_patience", 1), ("unique_checkpoints", False),
            ("run_tag", "../bad"), ("init_from", "/tmp/init.bin"),
            ("start_row", 1), ("init_global_step", 1),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_run_profile(drifted)

    def test_exact_probe_argv_command_and_no_pack_guards(self):
        args = probe_args()
        self.assertIsNone(args.run_profile)
        self.assertTrue(args.shape_probe_only)
        self.assertFalse(args.self_test_only)
        self.assertIsNone(args.rawlm_pack)
        self.assertIsNone(args.rawlm_vocab)
        self.assertIsNone(args.init_from)
        self.assertIsNone(args.checkpoint_out)
        self.assertEqual(identity(PROBE_EXTRA.encode()), (170, PROBE_EXTRA_SHA))
        real.validate_inputs(args)
        command = real.build_run_command(args)
        self.assertEqual(command, EXPECTED_PROBE_COMMAND)
        self.assertEqual(identity(command.encode()), (301, PROBE_COMMAND_SHA))
        for fragment in ("--shape-probe-only", "--d-model 320", "--n-heads 10",
                         "--n-layers 10", "--d-ff 1280", "--lr 0.0003",
                         "--seed 44", "--vram-cap-mb 14000.0"):
            self.assertIn(fragment, command)
        for fragment in ("--data", "--vocab", "--init-from", "checkpoint-out",
                         "rawlm_verify_inputs", "ctest --test-dir"):
            self.assertNotIn(fragment, command)
        source = (Path(real.__file__).parent / "rawlm" / "rawlm_train.cpp").read_text()
        self.assertIn("bool shape_probe_supported(const Args& args)", source)
        self.assertIn("args.d_ff == 1280", source)
        self.assertIn("return legacy || f1280 || l13f886 || d448f1792 || d512f2048 || d576f2304 || d640f2560;", source)
        for name, value in (
            ("rawlm_pack", PACK), ("rawlm_vocab", VOCAB),
            ("init_from", "/tmp/init.bin"), ("checkpoint_out", "/tmp/checkpoint.bin"),
            ("unique_checkpoints", True), ("early_stop_patience", 2),
            ("lr_final", 3e-5), ("start_row", 1), ("init_global_step", 1),
            ("self_test_only", True),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_inputs(drifted)
        branded = copy.copy(args)
        branded.run_profile = PROFILE
        branded.run_tag = TAG
        with self.assertRaises(ValueError):
            real.validate_inputs(branded)

    def test_real_inputs_positions_and_fresh_root(self):
        args = full_args()
        root = os.path.dirname(CHECKPOINT)
        self.assertFalse(os.path.lexists(root))
        real.validate_inputs(args)
        entries, _pack, _vocab = volume.build_input_manifest(args)
        self.assertEqual(len(entries), 10)
        self.assertEqual(sum(entry["bytes"] for entry in entries), 766038148)
        payload = manifest_payload(args, entries)
        self.assertEqual(identity(payload), (1211, MANIFEST_SHA))
        independent = (positions(read_lengths(0, 49152)), positions(read_lengths(0, 2048, "val")))
        self.assertEqual(independent, (47517668, 1955207))
        self.assertEqual(volume.expected_run_positions(args), independent)
        for steps, expected in ((4096, 3834924), (36864, 35514597), (40960, 39520799)):
            with self.subTest(steps=steps):
                partial = (positions(read_lengths(0, steps)), independent[1])
                self.assertEqual(partial, (expected, 1955207))
                self.assertEqual(volume.expected_run_positions(args, steps), partial)
        self.assertFalse(os.path.lexists(root))
        print(f"PIN_INPUT_MANIFEST files={len(entries)} bytes=766038148 "
              f"json_bytes={len(payload)} sha256={MANIFEST_SHA}", flush=True)
        print(f"PIN_POSITIONS full={independent[0]} partial4096=3834924 "
              f"partial36864=35514597 partial40960=39520799 val={independent[1]}", flush=True)

    def test_checkpoint_schedule_and_existing_parent(self):
        args = full_args()
        self.assertEqual(real.expected_checkpoint_steps(args), {
            "checkpoint-best.bin": None, "checkpoint.bin": 49152})
        self.assertEqual(real.expected_checkpoint_steps(args, 4096), {
            "checkpoint-best.bin": None, "checkpoint.bin": 4096})
        self.assertFalse(any(name.startswith("checkpoint-step")
                             for name in real.expected_checkpoint_steps(args)))
        with tempfile.TemporaryDirectory() as root:
            bounded = copy.copy(args)
            parent = Path(root) / "new-artifact"
            bounded.checkpoint_out = str(parent / "checkpoint.bin")
            self.assertEqual(set(real.checkpoint_targets(bounded)),
                             {"checkpoint-best.bin", "checkpoint.bin"})
            real.validate_checkpoint_targets(bounded)
            self.assertFalse(os.path.lexists(parent))
            existing = Path(root) / "existing-artifact"
            existing.mkdir()
            bounded.checkpoint_out = str(existing / "checkpoint.bin")
            with self.assertRaisesRegex(ValueError, "checkpoint parent already exists"):
                real.validate_checkpoint_targets(bounded)

    def test_reference_done_identity_and_blocked_log_exclusion(self):
        raw = REFERENCE_DONE.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), REFERENCE_DONE_SHA)
        record = json.loads(raw)
        self.assertEqual(record["id"], "65182898")
        self.assertEqual(record["metrics"], {
            "val_nll": 4.480028489, "num_steps": 40960, "peak_vram_mb": 1297,
            "exit_code": 0, "best_val_nll": 4.442120049, "best_num_steps": 36864,
        })
        self.assertEqual(record["recovery"]["strict_full_log_collection"],
                         "BLOCKED__EARLY_STDOUT_NOT_PERSISTED")
        self.assertFalse(record["recovery"]["early_metrics_reconstructed"])
        self.assertEqual(REFERENCE_COMPARE_STEPS, (36864, 40960))
        shared_flags = (
            "--rawlm-pack", "--rawlm-vocab", "--batch-size", "--seq-len",
            "--d-model", "--n-heads", "--n-layers", "--lr", "--lr-final",
            "--seed", "--max-steps", "--max-rows", "--val-rows", "--eval-every",
            "--eval-batches", "--log-every", "--save-every",
            "--early-stop-patience", "--vram-cap-mb",
        )
        self.assertIn("--unique-checkpoints", FULL_EXTRA)
        self.assertIn("--unique-checkpoints", record["extra"])
        for flag in shared_flags:
            with self.subTest(flag=flag):
                self.assertEqual(option_values(FULL_EXTRA, flag),
                                 option_values(record["extra"], flag))
        self.assertEqual(option_values(FULL_EXTRA, "--d-ff"), ["1280"])
        self.assertEqual(option_values(record["extra"], "--d-ff"), ["341"])
        self.assertNotEqual(option_values(FULL_EXTRA, "--run-profile"),
                            option_values(record["extra"], "--run-profile"))
        self.assertNotEqual(option_values(FULL_EXTRA, "--checkpoint-out"),
                            option_values(record["extra"], "--checkpoint-out"))

    def test_prior_profiles_unchanged(self):
        reference = real.RUN_PROFILES[REFERENCE_PROFILE]
        self.assertEqual((reference["time_budget"], reference["exec_timeout"],
                          reference["d_model"], reference["n_heads"],
                          reference["n_layers"], reference["d_ff"],
                          reference["lr"], reference["lr_final"],
                          reference["max_steps"], reference["max_rows"]),
                         (30000.0, 32400.0, 320, 10, 10, 341,
                          0.0003, 0.00003, 49152, 49152))
        previous = real.RUN_PROFILES[real.D320_BEST38912_LR1E6_PROFILE]
        self.assertEqual((previous["lr"], previous["max_rows"], previous["start_row"],
                          previous["init_global_step"], previous["init_best_val_nll"]),
                         (1e-6, 47104, 38912, 38912, 4.417187811))
        self.assertEqual(previous["init_from"], real.D320_BEST38912_LR1E6_INIT_FROM)
        for name in real.D256_PROFILES:
            with self.subTest(profile=name):
                self.assertEqual(real.CHECKPOINT_NUM_PARAMS_BY_PROFILE[name], 12580096)
        legacy = copy.copy(full_args())
        legacy.run_profile = None
        self.assertEqual(real.expected_checkpoint_num_params(legacy), 5241472)


if __name__ == "__main__":
    unittest.main()
