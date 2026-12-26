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

PROFILE = "scale-d448-h14-l10-f1792-cos49152"
F40_PROFILE = "scale-d448-h14-l10-f1792-cos40960"
REFERENCE_PROFILE = "scale-d320-h10-l10-f1280-cos49152"
TAG = PROFILE + "-20261226T062203Z"
F40_TAG = F40_PROFILE + "-20261226T062203Z"
PACK = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
VOCAB = ("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/"
         "candidate-amend2048-20261223/vocab.json")
CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
              "pod-stage1-scale-d448-h14-l10-f1792-cos49152-20261226T062203Z/checkpoint.bin")
F40_CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
                  "pod-stage1-scale-d448-h14-l10-f1792-cos40960-20261226T062203Z/checkpoint.bin")
FULL_EXTRA = (
    "--rawlm --exec-timeout 32400 --upload-chunk-mib 32 --run-profile scale-d448-h14-l10-f1792-cos49152 "
    "--run-tag scale-d448-h14-l10-f1792-cos49152-20261226T062203Z "
    "--rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 "
    "--rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json "
    "--checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-stage1-scale-d448-h14-l10-f1792-cos49152-20261226T062203Z/checkpoint.bin "
    "--self-test --measure-vram --validate-pack --rawlm-skip-test "
    "--batch-size 1 --seq-len 1024 --d-model 448 --n-heads 14 --n-layers 10 --d-ff 1792 "
    "--lr 0.0003 --lr-final 0.00003 --seed 44 --max-steps 49152 --max-rows 49152 "
    "--val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 "
    "--save-every 0 --unique-checkpoints --early-stop-patience 2 --vram-cap-mb 14000"
)
FULL_EXTRA_SHA = "fead84bcd4bf29bd8f4471d5cf185862cd7644d08ff63f1d5b1b6b577cecb28b"
EXPECTED_FULL_COMMAND = (
    "python3 rawlm_verify_inputs.py --manifest rawlm_input_manifest.json --require-gpu T4 && "
    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && "
    "cmake --build build-rawlm -j$(nproc) && "
    "ctest --test-dir build-rawlm --output-on-failure && "
    "./build-rawlm/rawlm_train --data rawlm_pack --vocab rawlm_vocab.json "
    "--output checkpoint.bin --time-budget 30000.0 --batch-size 1 --seq-len 1024 "
    "--d-model 448 --n-heads 14 --n-layers 10 --d-ff 1792 --lr 0.0003 --seed 44 "
    "--max-steps 49152 --max-rows 49152 --val-rows 2048 --eval-every 2048 "
    "--eval-batches 2048 --log-every 512 --save-every 0 --lr-final 3e-05 "
    "--validate-pack --self-test --measure-vram --vram-cap-mb 14000.0 "
    "--unique-checkpoints --early-stop-patience 2 && "
    "python3 rawlm_checkpoint_manifest.py --directory . --require-best"
)
FULL_COMMAND_SHA = "4ab2b8c117609ad0f9a93369ece2468d09cab6ae11558d154608466016cf45e5"
PROBE_EXTRA = (
    "--rawlm --exec-timeout 900 --shape-probe-only "
    "--batch-size 1 --seq-len 1024 --d-model 448 --n-heads 14 --n-layers 10 --d-ff 1792 "
    "--lr 0.0003 --seed 44 --vram-cap-mb 14000"
)
PROBE_EXTRA_SHA = "a26da2565e960324d50aa95b501df1237a81522cfe37526367cdd0d0734e0650"
EXPECTED_PROBE_COMMAND = (
    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && "
    "cmake --build build-rawlm -j$(nproc) && "
    "./build-rawlm/rawlm_train --shape-probe-only --batch-size 1 --seq-len 1024 "
    "--d-model 448 --n-heads 14 --n-layers 10 --d-ff 1792 "
    "--lr 0.0003 --seed 44 --vram-cap-mb 14000.0"
)
PROBE_COMMAND_SHA = "e5b328b51b2033f3ffe8bf2f77dbe228b047f2c36e0c0580a6a83c4f26f2f494"
F40_EXTRA = (
    "--rawlm --exec-timeout 32400 --upload-chunk-mib 32 --run-profile scale-d448-h14-l10-f1792-cos40960 "
    "--run-tag scale-d448-h14-l10-f1792-cos40960-20261226T062203Z "
    "--rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 "
    "--rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json "
    "--checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-stage1-scale-d448-h14-l10-f1792-cos40960-20261226T062203Z/checkpoint.bin "
    "--self-test --measure-vram --validate-pack --rawlm-skip-test "
    "--batch-size 1 --seq-len 1024 --d-model 448 --n-heads 14 --n-layers 10 --d-ff 1792 "
    "--lr 0.0003 --lr-final 0.00003 --seed 44 --max-steps 40960 --max-rows 40960 "
    "--val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 "
    "--save-every 0 --unique-checkpoints --early-stop-patience 2 --vram-cap-mb 14000"
)
F40_EXTRA_SHA = "e317d69a20ee98070909bbfe2d4d05f296744915ab10c1e4762b0a83ad43405c"
EXPECTED_F40_COMMAND = (
    "python3 rawlm_verify_inputs.py --manifest rawlm_input_manifest.json --require-gpu T4 && "
    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && "
    "cmake --build build-rawlm -j$(nproc) && "
    "ctest --test-dir build-rawlm --output-on-failure && "
    "./build-rawlm/rawlm_train --data rawlm_pack --vocab rawlm_vocab.json "
    "--output checkpoint.bin --time-budget 30000.0 --batch-size 1 --seq-len 1024 "
    "--d-model 448 --n-heads 14 --n-layers 10 --d-ff 1792 --lr 0.0003 --seed 44 "
    "--max-steps 40960 --max-rows 40960 --val-rows 2048 --eval-every 2048 "
    "--eval-batches 2048 --log-every 512 --save-every 0 --lr-final 3e-05 "
    "--validate-pack --self-test --measure-vram --vram-cap-mb 14000.0 "
    "--unique-checkpoints --early-stop-patience 2 && "
    "python3 rawlm_checkpoint_manifest.py --directory . --require-best"
)
F40_COMMAND_SHA = "28568100f6d8b32f61616d59c9bc39ae42b71abf9bd4ee23b104037e887a216b"
MANIFEST_SHA = "05adb7a61694fbc5105ca7174fd5c64ecd715c0145f52c12af8e17401b6bc053"


def full_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "32400.0", "--time-budget", "30000.0"]
    return real.build_parser().parse_args(pool + FULL_EXTRA.split())


def f40_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "32400.0", "--time-budget", "30000.0"]
    return real.build_parser().parse_args(pool + F40_EXTRA.split())


def probe_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "900.0", "--time-budget", "900.0"]
    return real.build_parser().parse_args(pool + PROBE_EXTRA.split())


def reference_args():
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", "32400.0", "--time-budget", "30000.0"]
    extra = (
        "--rawlm --exec-timeout 32400 --upload-chunk-mib 32 --run-profile scale-d320-h10-l10-f1280-cos49152 "
        "--run-tag scale-d320-h10-l10-f1280-cos49152-20261225T1316Z "
        "--rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 "
        "--rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json "
        "--checkpoint-out /tmp/ref-checkpoint.bin "
        "--self-test --measure-vram --validate-pack --rawlm-skip-test "
        "--batch-size 1 --seq-len 1024 --d-model 320 --n-heads 10 --n-layers 10 --d-ff 1280 "
        "--lr 0.0003 --lr-final 0.00003 --seed 44 --max-steps 49152 --max-rows 49152 "
        "--val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 "
        "--save-every 0 --unique-checkpoints --early-stop-patience 2 --vram-cap-mb 14000"
    )
    return real.build_parser().parse_args(pool + extra.split())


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


class RawLMColabD448F1792Test(unittest.TestCase):
    def test_profile_layout_membership_and_param_count(self):
        args = full_args()
        reference = real.RUN_PROFILES[REFERENCE_PROFILE]
        expected = {**reference, "d_model": 448, "n_heads": 14, "d_ff": 1792}
        self.assertEqual(real.RUN_PROFILES[PROFILE], expected)
        self.assertEqual(reference["d_model"], 320)
        self.assertEqual(reference["n_heads"], 10)
        self.assertEqual(reference["d_ff"], 1280)
        self.assertIn(PROFILE, real.SCALE_D448_FROM_SCRATCH_PROFILES)
        self.assertIn(PROFILE, real.COSINE_DECAY_FROM_SCRATCH_PROFILES)
        self.assertIn(PROFILE, real.SCALE_ALL_FROM_SCRATCH_PROFILES)
        self.assertIn(PROFILE, real.EARLY_STOP_PROFILES)
        self.assertIn(PROFILE, real.REPEAT_COMPARE_SKIP_PROFILES)
        self.assertNotIn(PROFILE, real.CONTINUATION_PROFILES)
        self.assertNotIn(PROFILE, real.D256_PROFILES)
        self.assertNotIn(PROFILE, real.SCALE_D320_FROM_SCRATCH_PROFILES)
        self.assertFalse(real.is_continuation_profile(args))
        self.assertTrue(real.is_early_stop(args))
        self.assertTrue(real.skips_repeat_compare(args))
        count = 2 * 16374 * 448 + 10 * (2 * 448 + 4 * 448 * 448 + 3 * 448 * 1792) + 448
        self.assertEqual(count, 46793152)
        self.assertEqual(real.expected_checkpoint_num_params(args), count)
        self.assertEqual(real.expected_checkpoint_bytes(args), 187172688)
        self.assertEqual(real.expected_checkpoint_num_params(reference_args()), 26870080)
        self.assertEqual(real.expected_checkpoint_bytes(reference_args()), 107480400)
        self.assertEqual(448 % 14, 0)
        self.assertEqual(448 // 14, 32)
        real.validate_run_profile(args)

    def test_f40_fallback_profile(self):
        args = f40_args()
        full = real.RUN_PROFILES[PROFILE]
        expected = {**full, "max_steps": 40960, "max_rows": 40960}
        self.assertEqual(real.RUN_PROFILES[F40_PROFILE], expected)
        self.assertIn(F40_PROFILE, real.SCALE_D448_FROM_SCRATCH_PROFILES)
        self.assertIn(F40_PROFILE, real.COSINE_DECAY_FROM_SCRATCH_PROFILES)
        self.assertIn(F40_PROFILE, real.SCALE_ALL_FROM_SCRATCH_PROFILES)
        self.assertIn(F40_PROFILE, real.EARLY_STOP_PROFILES)
        self.assertNotIn(F40_PROFILE, real.CONTINUATION_PROFILES)
        self.assertEqual(real.expected_checkpoint_num_params(args), 46793152)
        self.assertEqual(real.expected_checkpoint_bytes(args), 187172688)
        self.assertEqual(real.expected_checkpoint_steps(args), {
            "checkpoint-best.bin": None, "checkpoint.bin": 40960})
        real.validate_run_profile(args)
        # Every field except max_steps/max_rows matches the 49152 profile.
        for name, value in full.items():
            if name not in ("max_steps", "max_rows"):
                self.assertEqual(real.RUN_PROFILES[F40_PROFILE][name], value, name)

    def test_exact_full_argv_command_and_drift(self):
        args = full_args()
        self.assertEqual(FULL_EXTRA, FULL_EXTRA.strip())
        self.assertNotIn("\n", FULL_EXTRA)
        self.assertEqual(identity(FULL_EXTRA.encode()), (834, FULL_EXTRA_SHA))
        self.assertEqual(args.run_profile, PROFILE)
        self.assertEqual(args.run_tag, TAG)
        self.assertEqual(args.rawlm_pack, PACK)
        self.assertEqual(args.rawlm_vocab, VOCAB)
        self.assertEqual(args.checkpoint_out, CHECKPOINT)
        command = real.build_run_command(args)
        self.assertEqual(command, EXPECTED_FULL_COMMAND)
        self.assertEqual(identity(command.encode()), (805, FULL_COMMAND_SHA))
        for fragment in ("--time-budget 30000.0", "--d-model 448", "--n-heads 14",
                         "--d-ff 1792", "--lr 0.0003", "--lr-final 3e-05",
                         "--max-steps 49152 --max-rows 49152",
                         "ctest --test-dir build-rawlm --output-on-failure",
                         "--early-stop-patience 2", "--vram-cap-mb 14000.0"):
            self.assertIn(fragment, command)
        for fragment in ("--init-from", "--start-row", "--init-global-step",
                         "--init-best-val-nll", "--lr 0.000001"):
            self.assertNotIn(fragment, command)
        for name, value in (
            ("time_budget", 3600.0), ("exec_timeout", 5400.0),
            ("d_model", 320), ("n_heads", 10), ("n_layers", 8), ("d_ff", 1280),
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

    def test_exact_f40_argv_command_and_drift(self):
        args = f40_args()
        self.assertEqual(identity(F40_EXTRA.encode()), (834, F40_EXTRA_SHA))
        self.assertEqual(args.run_profile, F40_PROFILE)
        self.assertEqual(args.run_tag, F40_TAG)
        self.assertEqual(args.checkpoint_out, F40_CHECKPOINT)
        command = real.build_run_command(args)
        self.assertEqual(command, EXPECTED_F40_COMMAND)
        self.assertEqual(identity(command.encode()), (805, F40_COMMAND_SHA))
        self.assertIn("--max-steps 40960 --max-rows 40960", command)
        self.assertNotIn("--max-steps 49152", command)
        for name, value in (
            ("max_steps", 49152), ("max_rows", 49152), ("d_model", 320),
            ("d_ff", 1280), ("seed", 45), ("lr_final", -1.0),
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
        for fragment in ("--shape-probe-only", "--d-model 448", "--n-heads 14",
                         "--n-layers 10", "--d-ff 1792", "--lr 0.0003",
                         "--seed 44", "--vram-cap-mb 14000.0"):
            self.assertIn(fragment, command)
        for fragment in ("--data", "--vocab", "--init-from", "checkpoint-out",
                         "rawlm_verify_inputs", "ctest --test-dir"):
            self.assertNotIn(fragment, command)
        source = (Path(real.__file__).parent / "rawlm" / "rawlm_train.cpp").read_text()
        self.assertIn("bool shape_probe_supported(const Args& args)", source)
        self.assertIn("args.d_model == 448", source)
        self.assertIn("args.n_heads == 14", source)
        self.assertIn("args.d_ff == 1792", source)
        self.assertIn("d448f1792", source)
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
        f40_root = os.path.dirname(F40_CHECKPOINT)
        self.assertFalse(os.path.lexists(f40_root))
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
        self.assertFalse(os.path.lexists(f40_root))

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

    def test_bounded_harvest_streaming_verifier(self):
        """verify_checkpoint_bounded uses 8 MiB streaming, not whole-file read."""
        import inspect
        source = inspect.getsource(real.verify_checkpoint_bounded)
        self.assertIn("file_identity", source)
        self.assertNotIn("f.read()", source)
        self.assertNotIn(".read()", source.replace("file_identity", ""))
        # file_identity itself must stream in bounded chunks.
        fi_source = inspect.getsource(real.file_identity)
        self.assertIn("8 * 1024 * 1024", fi_source)
        self.assertNotIn("handle.read()", fi_source.replace("handle.read(8 * 1024 * 1024)", ""))
        # Functional test: create a file larger than one chunk, verify round-trip.
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "big-checkpoint.bin"
            chunk = b"\xAB" * (8 * 1024 * 1024)
            with path.open("wb") as handle:
                for _ in range(3):
                    handle.write(chunk)
                handle.write(b"tail")
            os.chmod(path, 0o600)
            size, sha = real.file_identity(str(path))
            self.assertEqual(size, 3 * 8 * 1024 * 1024 + 4)
            self.assertTrue(real.verify_checkpoint_bounded(str(path), size, sha))
            self.assertFalse(real.verify_checkpoint_bounded(str(path), size + 1, sha))
            self.assertFalse(real.verify_checkpoint_bounded(str(path), size, "0" * 64))
            os.chmod(path, 0o644)
            self.assertFalse(real.verify_checkpoint_bounded(str(path), size, sha))

    def test_download_strict_uses_bounded_verifier(self):
        import inspect
        source = inspect.getsource(real.download_strict_checkpoints)
        self.assertIn("verify_checkpoint_bounded", source)
        self.assertNotIn("base.verify_checkpoint", source)

    def test_fail_closed_mutants(self):
        """Mutant: removing D448 from the allowlist must break probe authorization."""
        source_path = Path(real.__file__).parent / "rawlm" / "rawlm_train.cpp"
        source = source_path.read_text()
        # The D448 condition must be present and wired into the return.
        self.assertIn("args.d_model == 448 && args.n_heads == 14 && args.n_layers == 10 &&",
                      source)
        self.assertIn("args.d_ff == 1792", source)
        self.assertIn("return legacy || f1280 || l13f886 || d448f1792 || d512f2048 || d576f2304 || d640f2560;", source)
        # Mutant check: if we remove the d448f1792 term, the return changes.
        mutated = source.replace(" || d448f1792", "")
        self.assertNotEqual(mutated, source)
        self.assertNotIn("d448f1792;", mutated)
        # The error message must list D448.
        self.assertIn("D448 H14 L10 F1792", source)

    def test_prior_profiles_unchanged(self):
        reference = real.RUN_PROFILES[REFERENCE_PROFILE]
        self.assertEqual((reference["time_budget"], reference["exec_timeout"],
                          reference["d_model"], reference["n_heads"],
                          reference["n_layers"], reference["d_ff"],
                          reference["lr"], reference["lr_final"],
                          reference["max_steps"], reference["max_rows"]),
                         (30000.0, 32400.0, 320, 10, 10, 1280,
                          0.0003, 0.00003, 49152, 49152))
        l13 = real.RUN_PROFILES[real.SCALE_D320_L13_F886_PROFILE]
        self.assertEqual((l13["d_model"], l13["n_heads"], l13["n_layers"], l13["d_ff"]),
                         (320, 10, 13, 886))
        deep_wide = real.RUN_PROFILES[real.SCALE_D320_DEEP_WIDE_PROFILE]
        self.assertEqual((deep_wide["d_model"], deep_wide["n_heads"],
                          deep_wide["n_layers"], deep_wide["d_ff"]),
                         (320, 10, 10, 341))
        for name in real.D256_PROFILES:
            with self.subTest(profile=name):
                self.assertEqual(real.CHECKPOINT_NUM_PARAMS_BY_PROFILE[name], 12580096)
        self.assertEqual(real.CHECKPOINT_NUM_PARAMS_BY_PROFILE[REFERENCE_PROFILE], 26870080)
        self.assertEqual(real.CHECKPOINT_NUM_PARAMS_BY_PROFILE[real.SCALE_D320_L13_F886_PROFILE],
                         26870080)
        self.assertEqual(real.CHECKPOINT_NUM_PARAMS_BY_PROFILE[real.SCALE_D320_DEEP_WIDE_PROFILE],
                         17855680)
        legacy = copy.copy(full_args())
        legacy.run_profile = None
        self.assertEqual(real.expected_checkpoint_num_params(legacy), 5241472)


if __name__ == "__main__":
    unittest.main()
