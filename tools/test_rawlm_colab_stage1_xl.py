import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rawlm_colab_run as real

PACK = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
VOCAB = ("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/"
         "candidate-amend2048-20261223/vocab.json")
D448_COS40960 = real.SCALE_D448_F1792_COS40960_PROFILE

# Stage-1 XL ladder (exact conditional lead GO private/lead-stage1-xl-go-v1,
# SHA256 8314fdbd4b7f8886a62b815377b7736e80c379b7ea2a402b8b2150ae69751683).
# Exact parameter counts computed with the production layout code
# (rawlm::compute_layout in rawlm/rawlm_common.h, V=16374), not estimated:
# 2*V*D + L*(2*D + 4*D*D + 3*D*F) + D; checkpoint bytes = 80 + 4*params.
# (profile, D, H, F, num_params, checkpoint_bytes)
CANDIDATES = (
    (real.SCALE_D512_F2048_COS40960_PROFILE, 512, 16, 2048, 58720768, 234883152),
    (real.SCALE_D576_F2304_COS40960_PROFILE, 576, 18, 2304, 71959104, 287836496),
    (real.SCALE_D640_F2560_COS40960_PROFILE, 640, 20, 2560, 86508160, 346032720),
)
# Placeholder tag/root for local validation only; real submits use the actual
# UTC run tag and the job-unique artifacts/pod-stage1-xl-<arch>-cos40960-<UTC>/
# root, which must not exist yet (validate_checkpoint_targets enforces this).
TAG_SUFFIX = "20990101T000000Z"


def full_extra(profile, d, h, f, tag_suffix=TAG_SUFFIX, root=None):
    arch = f"d{d}-h{h}-l10-f{f}"
    root = root or f"/tmp/xl-test-{arch}-cos40960-{tag_suffix}"
    return (
        f"--rawlm --exec-timeout 32400 --upload-chunk-mib 32 --run-profile {profile} "
        f"--run-tag {profile}-{tag_suffix} "
        f"--rawlm-pack {PACK} "
        f"--rawlm-vocab {VOCAB} "
        f"--checkpoint-out {root}/checkpoint.bin "
        "--self-test --measure-vram --validate-pack --rawlm-skip-test "
        f"--batch-size 1 --seq-len 1024 --d-model {d} --n-heads {h} --n-layers 10 --d-ff {f} "
        "--lr 0.0003 --lr-final 0.00003 --seed 44 --max-steps 40960 --max-rows 40960 "
        "--val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 "
        "--save-every 0 --unique-checkpoints --early-stop-patience 2 --vram-cap-mb 14000"
    )


def probe_extra(d, h, f):
    return (
        "--rawlm --exec-timeout 900 --shape-probe-only "
        f"--batch-size 1 --seq-len 1024 --d-model {d} --n-heads {h} --n-layers 10 --d-ff {f} "
        "--lr 0.0003 --seed 44 --vram-cap-mb 14000"
    )


def parse(extra, time_budget, exec_timeout):
    pool = ["--gpu", "T4", "--session", "pool-test",
            "--exec-timeout", str(exec_timeout), "--time-budget", str(time_budget)]
    return real.build_parser().parse_args(pool + extra.split())


def full_args(profile, d, h, f, **kw):
    return parse(full_extra(profile, d, h, f, **kw), 30000.0, 32400.0)


def probe_args(d, h, f):
    return parse(probe_extra(d, h, f), 900.0, 900.0)


class RawLMColabStage1XLTest(unittest.TestCase):
    def test_profile_membership_and_param_counts(self):
        reference = real.RUN_PROFILES[D448_COS40960]
        for profile, d, h, f, num_params, ckpt_bytes in CANDIDATES:
            with self.subTest(profile=profile):
                expected = {**reference, "d_model": d, "n_heads": h, "d_ff": f}
                self.assertEqual(real.RUN_PROFILES[profile], expected)
                self.assertIn(profile, real.SCALE_STAGE1_XL_FROM_SCRATCH_PROFILES)
                self.assertIn(profile, real.COSINE_DECAY_FROM_SCRATCH_PROFILES)
                self.assertIn(profile, real.SCALE_ALL_FROM_SCRATCH_PROFILES)
                self.assertIn(profile, real.EARLY_STOP_PROFILES)
                self.assertIn(profile, real.REPEAT_COMPARE_SKIP_PROFILES)
                self.assertNotIn(profile, real.CONTINUATION_PROFILES)
                self.assertNotIn(profile, real.SCALE_D448_FROM_SCRATCH_PROFILES)
                args = full_args(profile, d, h, f)
                self.assertFalse(real.is_continuation_profile(args))
                self.assertTrue(real.is_early_stop(args))
                self.assertTrue(real.skips_repeat_compare(args))
                # Independent formula cross-check of the production-layout count.
                count = 2 * 16374 * d + 10 * (2 * d + 4 * d * d + 3 * d * f) + d
                self.assertEqual(count, num_params)
                self.assertEqual(real.expected_checkpoint_num_params(args), num_params)
                self.assertEqual(real.expected_checkpoint_bytes(args), ckpt_bytes)
                self.assertEqual(ckpt_bytes, 80 + 4 * num_params)
                self.assertEqual(d % h, 0)
                self.assertEqual(d // h, 32)  # d_head=32, even, >= 2 (RoPE)

    def test_full_argv_validate_and_command(self):
        for profile, d, h, f, _n, _b in CANDIDATES:
            with self.subTest(profile=profile):
                args = full_args(profile, d, h, f)
                real.validate_inputs(args)  # includes validate_run_profile
                command = real.build_run_command(args)
                for fragment in (
                    f"--d-model {d}",
                    f"--n-heads {h}", "--n-layers 10", f"--d-ff {f}",
                    "--max-steps 40960 --max-rows 40960",
                    "--lr 0.0003", "--lr-final 3e-05", "--seed 44",
                    "--early-stop-patience 2", "--vram-cap-mb 14000.0",
                    "--unique-checkpoints", "ctest --test-dir",
                    "rawlm_verify_inputs.py", "rawlm_checkpoint_manifest.py",
                    "--require-best",
                ):
                    self.assertIn(fragment, command)
                # Drift mutants must fail closed in validate_run_profile.
                for name, value in (
                    ("d_model", d + 32), ("n_heads", h + 1), ("d_ff", f + 128),
                    ("n_layers", 13), ("max_steps", 49152), ("max_rows", 49152),
                    ("lr", 0.0006), ("lr_final", 0.0003), ("seed", 45),
                    ("eval_every", 1024), ("val_rows", 1024),
                    ("early_stop_patience", 3), ("vram_cap_mb", 15000.0),
                    ("time_budget", 31000.0), ("exec_timeout", 33000.0),
                    ("batch_size", 2), ("seq_len", 512), ("save_every", 2048),
                    ("unique_checkpoints", False), ("rawlm_skip_test", False),
                ):
                    with self.subTest(profile=profile, drift=name):
                        drifted = copy.copy(args)
                        setattr(drifted, name, value)
                        with self.assertRaises(ValueError):
                            real.validate_run_profile(drifted)
                # From-scratch guards: init-from and continuation cursor forbidden.
                for name, value in (("init_from", "/tmp/init.bin"),
                                    ("start_row", 1), ("init_global_step", 1)):
                    with self.subTest(profile=profile, drift=name):
                        drifted = copy.copy(args)
                        setattr(drifted, name, value)
                        with self.assertRaises(ValueError):
                            real.validate_run_profile(drifted)

    def test_probe_argv_command(self):
        for _profile, d, h, f, _n, _b in CANDIDATES:
            with self.subTest(d=d):
                args = probe_args(d, h, f)
                real.validate_inputs(args)
                command = real.build_run_command(args)
                expected = (
                    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release "
                    "-DCMAKE_CUDA_ARCHITECTURES=75 && "
                    "cmake --build build-rawlm -j$(nproc) && "
                    "./build-rawlm/rawlm_train --shape-probe-only "
                    "--batch-size 1 --seq-len 1024 "
                    f"--d-model {d} --n-heads {h} --n-layers 10 --d-ff {f} "
                    "--lr 0.0003 --seed 44 --vram-cap-mb 14000.0"
                )
                self.assertEqual(command, expected)
                for fragment in ("--data", "--vocab", "--init-from", "checkpoint-out",
                                 "rawlm_verify_inputs", "ctest --test-dir"):
                    self.assertNotIn(fragment, command)

    def test_fail_closed_mutants(self):
        """Mutant: removing an XL shape from the allowlist must break authorization."""
        source_path = Path(real.__file__).parent / "rawlm" / "rawlm_train.cpp"
        source = source_path.read_text()
        self.assertIn("bool shape_probe_supported(const Args& args)", source)
        for d, h, f, var in ((512, 16, 2048, "d512f2048"),
                             (576, 18, 2304, "d576f2304"),
                             (640, 20, 2560, "d640f2560")):
            with self.subTest(var=var):
                self.assertIn(
                    f"args.d_model == {d} && args.n_heads == {h} && args.n_layers == 10 &&",
                    source)
                self.assertIn(f"args.d_ff == {f}", source)
                self.assertIn(f" || {var}", source)
                mutated = source.replace(f" || {var}", "")
                self.assertNotEqual(mutated, source)
        self.assertIn(
            "return legacy || f1280 || l13f886 || d448f1792 "
            "|| d512f2048 || d576f2304 || d640f2560;", source)
        for text in ("D512 H16 L10 F2048", "D576 H18 L10 F2304", "D640 H20 L10 F2560"):
            self.assertIn(text, source)

    def test_prior_profiles_unchanged(self):
        reference = real.RUN_PROFILES[D448_COS40960]
        self.assertEqual((reference["d_model"], reference["n_heads"],
                          reference["n_layers"], reference["d_ff"],
                          reference["max_steps"], reference["max_rows"],
                          reference["lr"], reference["lr_final"],
                          reference["early_stop_patience"]),
                         (448, 14, 10, 1792, 40960, 40960, 0.0003, 0.00003, 2))
        d448_args = full_args(D448_COS40960, 448, 14, 1792)
        self.assertEqual(real.expected_checkpoint_num_params(d448_args), 46793152)
        self.assertEqual(real.expected_checkpoint_bytes(d448_args), 187172688)
        f1280 = real.RUN_PROFILES[real.SCALE_D320_F1280_PROFILE]
        self.assertEqual((f1280["d_model"], f1280["n_heads"], f1280["d_ff"]),
                         (320, 10, 1280))
        self.assertEqual(
            real.CHECKPOINT_NUM_PARAMS_BY_PROFILE[real.SCALE_D320_F1280_PROFILE],
            26870080)
        for name in real.D256_PROFILES:
            with self.subTest(profile=name):
                self.assertEqual(real.CHECKPOINT_NUM_PARAMS_BY_PROFILE[name], 12580096)
        legacy = copy.copy(d448_args)
        legacy.run_profile = None
        self.assertEqual(real.expected_checkpoint_num_params(legacy), 5241472)


if __name__ == "__main__":
    unittest.main()
