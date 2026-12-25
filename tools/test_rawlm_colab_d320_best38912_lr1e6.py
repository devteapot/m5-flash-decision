import contextlib
import copy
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
import rawlm_modal_volume as volume

PROFILE = "d320-best38912-lr1e6-8192"
TAG = "d320-best38912-lr1e6-8192-20261225T1218Z"
PACK = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
VOCAB = ("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/"
         "candidate-amend2048-20261223/vocab.json")
INIT = ("/home/carlid/dev/m5-rig/artifacts/"
        "pod-oov-stage1-d320-best36864-lr1e5-20261225T1040Z/checkpoint-best.bin")
FINAL = ("/home/carlid/dev/m5-rig/artifacts/"
         "pod-oov-stage1-d320-best36864-lr1e5-20261225T1040Z/checkpoint.bin")
OLDER_INIT = ("/home/carlid/dev/m5-rig/artifacts/"
              "pod-oov-stage1-d320-h10-l10-f341-cos49152-20261225T0608Z/checkpoint-best.bin")
OLDER_FINAL = ("/home/carlid/dev/m5-rig/artifacts/"
               "pod-oov-stage1-d320-h10-l10-f341-cos49152-20261225T0608Z/checkpoint.bin")
INIT_SHA = "7637e643e0e7c5f2d43b056e0e664f0e5ae188731b989b4958c4da4e9e8610e1"
FINAL_SHA = "38e94f847f8551ca109b2c6a46da69202841b2e3d8728d281890a82a03fdd16b"
OLDER_INIT_SHA = "606170faa828b38b966744a168f49c621e335a19966a955b03aba04fd5856045"
OLDER_FINAL_SHA = "94942d267069185c5b4bc053d6775ae4dacd527b2fc32c12477e00b8f42ec45c"
CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
              "pod-oov-stage1-d320-best38912-lr1e6-20261225T1218Z/checkpoint.bin")
PRIOR_MANIFEST = ("/home/carlid/dev/m5-rig/private/"
                  "pod-oov-d320-lowlr-scope-27511f67/input-manifest.json")
PRIOR_MANIFEST_SHA = "74d23d3f9f9c9434c1cd56aea5916463d482d736d5b9145b3ae4053f0da170de"
OLD_TEST = Path(real.__file__).parent / "tools" / "test_rawlm_colab_d320_best36864_lr1e5.py"
OLD_TEST_SHA = "6b36f6fdb156a02e567e01904fd6f0c7eb9e5a13a120bcdcd6e8d68d17348213"
EXTRA = (
    "--rawlm --exec-timeout 5400 --upload-chunk-mib 32 --run-profile d320-best38912-lr1e6-8192 "
    "--run-tag d320-best38912-lr1e6-8192-20261225T1218Z "
    "--rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 "
    "--rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json "
    "--init-from /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-best36864-lr1e5-20261225T1040Z/checkpoint-best.bin "
    "--checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-best38912-lr1e6-20261225T1218Z/checkpoint.bin "
    "--self-test --measure-vram --validate-pack --rawlm-skip-test "
    "--batch-size 1 --seq-len 1024 --d-model 320 --n-heads 10 --n-layers 10 --d-ff 341 "
    "--lr 0.000001 --lr-final -1.0 --seed 44 --max-steps 8192 --max-rows 47104 "
    "--start-row 38912 --init-global-step 38912 "
    "--val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 "
    "--save-every 0 --unique-checkpoints --early-stop-patience 2 "
    "--init-best-val-nll 4.417187811 --vram-cap-mb 14000"
)
EXTRA_SHA = "101a004cd9741bed826747acf6c6ff0c571ee61555e6c78f37ee3250f8090a2c"
EXPECTED_COMMAND = (
    "python3 rawlm_verify_inputs.py --manifest rawlm_input_manifest.json --require-gpu T4 && "
    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && "
    "cmake --build build-rawlm -j$(nproc) && "
    "ctest --test-dir build-rawlm --output-on-failure && "
    "./build-rawlm/rawlm_train --data rawlm_pack --vocab rawlm_vocab.json "
    "--output checkpoint.bin --time-budget 3600.0 --batch-size 1 --seq-len 1024 "
    "--d-model 320 --n-heads 10 --n-layers 10 --d-ff 341 --lr 1e-06 --seed 44 "
    "--max-steps 8192 --max-rows 47104 --val-rows 2048 --eval-every 2048 "
    "--eval-batches 2048 --log-every 512 --save-every 0 --lr-final -1.0 "
    "--start-row 38912 --init-global-step 38912 --init-from init.bin "
    "--validate-pack --self-test --measure-vram --vram-cap-mb 14000.0 "
    "--unique-checkpoints --early-stop-patience 2 --init-best-val-nll 4.417187811 && "
    "python3 rawlm_checkpoint_manifest.py --directory . --require-best"
)
COMMAND_SHA = "20f2a827b22cff9c1f1aa3809e2c91c1f6255dc3cf1006d7f5b42c359560c592"
MANIFEST_SHA = "7f7e82c990fd571f653f9926e99f01686b1b157252f20b265e0c40ef2165942e"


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
        f"init: warm-start checkpoint=init.bin saved_step={spec['local_step']}",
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


def manifest_payload(args, entries):
    manifest = {}
    for entry in entries:
        local = os.path.abspath(entry["local"])
        is_init = (real.is_continuation_profile(args)
                   and local == os.path.abspath(args.init_from))
        relative = ("rawlm_vocab.json" if local == os.path.abspath(args.rawlm_vocab)
                    else real.CONTINUATION_REMOTE_INIT if is_init
                    else f"rawlm_pack/{os.path.basename(local)}")
        if relative in manifest:
            raise ValueError(f"duplicate remote input path: {relative}")
        manifest[relative] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


class RawLMColabD320Best38912LR1E6Test(unittest.TestCase):
    def test_profile_membership_argv_and_constant_lr(self):
        args = lowlr_args()
        expected = {
            "gpu": "T4", "time_budget": 3600.0, "exec_timeout": 5400.0,
            "upload_chunk_mib": 32, "batch_size": 1, "seq_len": 1024,
            "d_model": 320, "n_heads": 10, "n_layers": 10, "d_ff": 341,
            "lr": 1e-6, "lr_final": -1.0, "seed": 44,
            "max_steps": 8192, "max_rows": 47104,
            "start_row": 38912, "init_global_step": 38912, "init_from": INIT,
            "val_rows": 2048, "eval_every": 2048, "eval_batches": 2048,
            "log_every": 512, "save_every": 0, "unique_checkpoints": True,
            "early_stop_patience": 2, "init_best_val_nll": 4.417187811,
            "allow_truncate": False, "validate_pack": True, "self_test": True,
            "rawlm_skip_test": True, "measure_vram": True, "vram_cap_mb": 14000.0,
        }
        self.assertEqual(real.RUN_PROFILES[PROFILE], expected)
        self.assertEqual(EXTRA, EXTRA.strip())
        self.assertNotIn("\n", EXTRA)
        self.assertEqual(file_identity_from_bytes(EXTRA.encode()), (993, EXTRA_SHA))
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
        self.assertEqual(real.expected_checkpoint_num_params(args), 17855680)
        self.assertEqual(real.expected_checkpoint_bytes(args), 71422800)
        schedule, markers = volume.expected_continuation_lr_markers(args)
        self.assertEqual(schedule, "lr_schedule: lr=9.99999997e-07 lr_final=-1 warmup=0 max_steps=8192")
        self.assertEqual(len(markers), 17)
        self.assertTrue(all(marker.endswith("lr=9.99999997e-07") for marker in markers))
        source = (Path(real.__file__).parent / "rawlm" / "rawlm_model.cu").read_text()
        init_body = source.split("void CudaModel::init", 1)[1].split("void CudaModel::set_batch", 1)[0]
        self.assertIn("cudaMemset(impl_->grads, 0", init_body)
        self.assertIn("cudaMemset(impl_->m, 0", init_body)
        self.assertIn("cudaMemset(impl_->v, 0", init_body)

    def test_profile_drift_rejection(self):
        args = lowlr_args()
        for name, value in (
            ("time_budget", 30000.0), ("exec_timeout", 32400.0),
            ("d_model", 256), ("n_heads", 8), ("n_layers", 8), ("d_ff", 1024),
            ("lr", 1e-5), ("lr_final", 1e-6), ("seed", 45),
            ("max_steps", 49152), ("max_rows", 45056),
            ("start_row", 36864), ("init_global_step", 36864),
            ("init_best_val_nll", 4.442120049), ("early_stop_patience", 1),
            ("save_every", 2048), ("unique_checkpoints", False), ("run_tag", "../bad"),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_run_profile(drifted)

    def test_exact_extra_and_remote_command(self):
        args = lowlr_args()
        extra = EXTRA.encode()
        self.assertEqual((len(extra), hashlib.sha256(extra).hexdigest()), (993, EXTRA_SHA))
        command = real.build_run_command(args)
        self.assertEqual(command, EXPECTED_COMMAND)
        payload = command.encode()
        self.assertEqual((len(payload), hashlib.sha256(payload).hexdigest()), (896, COMMAND_SHA))
        for fragment in ("--time-budget 3600.0", "--lr 1e-06", "--lr-final -1.0",
                         "--max-steps 8192 --max-rows 47104", "--start-row 38912",
                         "--init-global-step 38912", "--init-from init.bin",
                         "--save-every 0", "--early-stop-patience 2",
                         "--init-best-val-nll 4.417187811"):
            self.assertIn(fragment, command)
        self.assertNotIn("--lr 1e-05", command)
        self.assertNotIn("--save-every 2048", command)
        print(f"PIN_EXTRA bytes={len(extra)} sha256={EXTRA_SHA}", flush=True)
        print(f"PIN_REMOTE_COMMAND bytes={len(payload)} sha256={COMMAND_SHA}", flush=True)

    def test_real_best_init_identity_and_full_cpu_preflight(self):
        args = lowlr_args()
        spec = real.continuation_init_spec(args)
        self.assertEqual(spec, {
            "init_from": INIT, "sha256": INIT_SHA, "bytes": 71422800,
            "local_step": 2048, "global_step": 38912, "seed": 44,
            "num_params": 17855680, "best_val_nll": 4.417187811,
        })
        info = os.lstat(INIT)
        self.assertTrue(stat.S_ISREG(info.st_mode))
        self.assertEqual(stat.S_IMODE(info.st_mode), 0o600)
        self.assertEqual(info.st_size, 71422800)
        self.assertEqual(file_identity(INIT), (71422800, INIT_SHA))
        with open(INIT, "rb") as handle:
            header = handle.read(real.CHECKPOINT_HEADER.size)
        magic, version, *rest = real.CHECKPOINT_HEADER.unpack(header)
        self.assertEqual(magic, b"M5RAWLM1")
        self.assertEqual(version, 1)
        self.assertEqual(tuple(rest[:11]), (16374, 320, 10, 10, 341, 1024, 0, 1, 2, 3, 4))
        self.assertEqual(tuple(rest[11:]), (44, 2048, 17855680))
        self.assertEqual(real.validate_continuation_init(args), {
            "init_local_step": 2048, "init_global_step": 38912, "cursor_start": 38912,
        })
        parent = os.path.dirname(CHECKPOINT)
        self.assertFalse(os.path.lexists(parent))
        real.validate_inputs(args)
        self.assertFalse(os.path.lexists(parent))
        print("CPU_PREFLIGHT_PASS profile=d320-best38912-lr1e6-8192 init=best38912", flush=True)

    def test_final43008_other_init_and_wrong_sha_rejected(self):
        args = lowlr_args()
        final = copy.copy(args)
        final.init_from = FINAL
        with self.assertRaisesRegex(ValueError, "final43008 is forbidden"):
            real.validate_run_profile(final)
        with self.assertRaisesRegex(ValueError, "final43008 is forbidden"):
            real.validate_continuation_init(final)
        other = copy.copy(args)
        other.init_from = "/tmp/checkpoint-best.bin"
        with self.assertRaises(ValueError):
            real.validate_run_profile(other)
        with self.assertRaisesRegex(ValueError, "exact pinned absolute path"):
            real.validate_continuation_init(other)
        for path in (OLDER_INIT, OLDER_FINAL):
            substituted = copy.copy(args)
            substituted.init_from = path
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    real.validate_run_profile(substituted)
                with self.assertRaises(ValueError):
                    real.validate_continuation_init(substituted)
        with tempfile.TemporaryDirectory(dir="/home/carlid/dev/m5-rig/tmp") as root:
            final_best_name = Path(root) / "checkpoint-best.bin"
            os.link(FINAL, final_best_name)
            disguised = copy.copy(args)
            disguised.init_from = str(final_best_name)
            with patch.object(real, "D320_BEST38912_LR1E6_INIT_FROM", str(final_best_name)), \
                    patch.object(real, "D320_BEST38912_LR1E6_INIT_LOCAL_STEP", 6144):
                with self.assertRaisesRegex(ValueError, "final43008 checkpoint is forbidden"):
                    real.validate_continuation_init(disguised)
            older_best_name = Path(root) / "older" / "checkpoint-best.bin"
            older_best_name.parent.mkdir()
            os.link(OLDER_INIT, older_best_name)
            older = copy.copy(args)
            older.init_from = str(older_best_name)
            with patch.object(real, "D320_BEST38912_LR1E6_INIT_FROM", str(older_best_name)), \
                    patch.object(real, "D320_BEST38912_LR1E6_INIT_LOCAL_STEP", 36864):
                with self.assertRaisesRegex(ValueError, "SHA-256/size mismatch"):
                    real.validate_continuation_init(older)
            wrong = Path(root) / "wrong-sha" / "checkpoint-best.bin"
            wrong.parent.mkdir()
            with open(INIT, "rb") as source:
                header = source.read(real.CHECKPOINT_HEADER.size)
            with open(wrong, "wb") as handle:
                handle.write(header)
                handle.truncate(71422800)
            wrong.chmod(0o600)
            drifted = copy.copy(args)
            drifted.init_from = str(wrong)
            with patch.object(real, "D320_BEST38912_LR1E6_INIT_FROM", str(wrong)):
                with self.assertRaisesRegex(ValueError, "SHA-256/size mismatch"):
                    real.validate_continuation_init(drifted)
        self.assertEqual(file_identity(INIT), (71422800, INIT_SHA))
        self.assertEqual(file_identity(FINAL), (71422800, FINAL_SHA))
        self.assertEqual(file_identity(OLDER_INIT), (71422800, OLDER_INIT_SHA))
        self.assertEqual(file_identity(OLDER_FINAL), (71422800, OLDER_FINAL_SHA))
        for path in (INIT, FINAL, OLDER_INIT, OLDER_FINAL):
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
        train = read_lengths(PACK, "train", 38912, 8192)
        val = read_lengths(PACK, "val", 0, 2048)
        independent = (positions(train), positions(val))
        self.assertEqual(len(train), 8192)
        self.assertEqual(38912 + len(train), 47104)
        self.assertEqual(independent, (8004995, 1955207))
        self.assertEqual(volume.expected_run_positions(args), independent)
        partial = (positions(train[:4096]), independent[1])
        self.assertEqual(partial, (4024569, 1955207))
        self.assertEqual(volume.expected_run_positions(args, 4096), partial)
        partial6144 = (positions(train[:6144]), independent[1])
        self.assertEqual(partial6144, (6012213, 1955207))
        self.assertEqual(volume.expected_run_positions(args, 6144), partial6144)
        entries, _pack_remote, _vocab_remote = volume.build_input_manifest(args)
        self.assertEqual(len(entries), 11)
        self.assertEqual(len({entry["remote"] for entry in entries}), 11)
        self.assertEqual(sum(entry["bytes"] for entry in entries), 837460948)
        init_entries = [entry for entry in entries if entry["remote"] == "init.bin"]
        self.assertEqual(len(init_entries), 1)
        self.assertEqual(init_entries[0]["local"], INIT)
        self.assertEqual(init_entries[0]["bytes"], 71422800)
        self.assertEqual(init_entries[0]["sha256"], INIT_SHA)
        self.assertFalse(any(entry["local"] in (FINAL, OLDER_INIT, OLDER_FINAL)
                             for entry in entries))
        payload = manifest_payload(args, entries)
        self.assertEqual((len(payload), hashlib.sha256(payload).hexdigest()),
                         (1317, MANIFEST_SHA))
        prior_bytes = Path(PRIOR_MANIFEST).read_bytes()
        self.assertEqual(hashlib.sha256(prior_bytes).hexdigest(), PRIOR_MANIFEST_SHA)
        prior = json.loads(prior_bytes)
        current = json.loads(payload)
        self.assertEqual(set(current), set(prior))
        for name in prior:
            if name == "init.bin":
                self.assertEqual(current[name], {"bytes": 71422800, "sha256": INIT_SHA})
            else:
                self.assertEqual(current[name], prior[name], name)
        print(f"PIN_INPUT_MANIFEST files={len(entries)} bytes=837460948 "
              f"json_bytes={len(payload)} sha256={MANIFEST_SHA}", flush=True)
        print(f"PIN_POSITIONS train_rows=38912:47104 train_positions={independent[0]} "
              f"val_rows=0:2048 val_positions={independent[1]} "
              f"partial_steps=4096 partial_train_positions={partial[0]} "
              f"partial_steps=6144 partial_train_positions={partial6144[0]}", flush=True)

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
        self.assertIn("init: warm-start checkpoint=init.bin saved_step=2048", init_lines)
        self.assertIn("init_local_step: 2048", init_lines)
        self.assertIn("cursor_start: 38912", init_lines)
        init_details, init_schedule = self.add_checkpoint_records(init_lines, args)
        self.assertEqual(init_details["stop_reason"], "patience")
        self.assertEqual(init_details["actual_steps"], 4096)
        self.assertEqual(init_details["stop_global_step"], 43008)
        self.assertEqual(init_details["cursor_end"], 43008)
        self.assertEqual(init_details["best"]["origin"], "init")
        self.assertEqual(init_details["best"]["header_step"], 2048)
        self.assertEqual(init_details["best"]["global_step"], 38912)
        self.assertEqual(init_schedule, {"checkpoint-best.bin": 2048, "checkpoint.bin": 4096})

        run_lines = make_early_log(args, [4.4, 4.5, 4.6])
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

    def test_repeat_skip_and_prior_profiles_unchanged(self):
        args = lowlr_args()
        stdout = io.StringIO()
        with patch.object(real, "load_reference_logs") as load_references, \
                contextlib.redirect_stdout(stdout):
            self.assertEqual(real.report_repeat_deltas([], args), {})
        load_references.assert_not_called()
        self.assertIn(f"REPEAT_COMPARE_SKIP profile={PROFILE}", stdout.getvalue())
        scratch = real.RUN_PROFILES[real.SCALE_D320_DEEP_WIDE_PROFILE]
        self.assertEqual((scratch["time_budget"], scratch["exec_timeout"], scratch["lr"],
                          scratch["lr_final"], scratch["max_steps"], scratch["max_rows"]),
                         (30000.0, 32400.0, 0.0003, 0.00003, 49152, 49152))
        self.assertNotIn("init_from", scratch)
        self.assertNotIn(real.SCALE_D320_DEEP_WIDE_PROFILE, real.CONTINUATION_PROFILES)
        previous = real.RUN_PROFILES[real.D320_BEST36864_LR1E5_PROFILE]
        self.assertEqual((previous["lr"], previous["max_rows"], previous["start_row"],
                          previous["init_global_step"], previous["init_best_val_nll"]),
                         (1e-5, 45056, 36864, 36864, 4.442120049))
        self.assertEqual(previous["init_from"], OLDER_INIT)
        self.assertEqual(real.continuation_init_spec(copy.copy(args))["local_step"], 2048)
        old_args = copy.copy(args)
        old_args.run_profile = real.D320_BEST36864_LR1E5_PROFILE
        self.assertEqual(real.continuation_init_spec(old_args)["sha256"], OLDER_INIT_SHA)
        self.assertEqual(file_identity(OLD_TEST), (22723, OLD_TEST_SHA))


def file_identity_from_bytes(payload):
    return len(payload), hashlib.sha256(payload).hexdigest()


if __name__ == "__main__":
    unittest.main()
