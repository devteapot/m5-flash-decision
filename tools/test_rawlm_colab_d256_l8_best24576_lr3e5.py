import copy
import hashlib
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

PROFILE = "d256-l8-best24576-lr3e5-8192"
TAG = "d256-l8-best24576-lr3e5-8192-20261225T0136Z"
OLD_PROFILE = "d256-best36864-lowlr8192"
OLD_TAG = "d256-best36864-lowlr8192-20261224T2210Z"
PACK = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
VOCAB = ("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/"
         "candidate-amend2048-20261223/vocab.json")
INIT = ("/home/carlid/dev/m5-rig/artifacts/"
        "pod-oov-stage1-scale-d256-l8f341-32768-20261224T2340Z/checkpoint-best.bin")
INIT_SHA = "8d7204b17a04d7cecdffdc98d93e20737a077d96b80eb85487aeb51cc3e40be5"
CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
              "pod-oov-stage1-d256-l8-best24576-lr3e5-8192-20261225T0136Z/checkpoint.bin")
OLD_CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
                  "pod-oov-stage1-d256-best36864-lowlr8192-20261224T2210Z/checkpoint.bin")
EXTRA = (
    "--rawlm --exec-timeout 5400 --upload-chunk-mib 32 --run-profile d256-l8-best24576-lr3e5-8192 "
    "--run-tag d256-l8-best24576-lr3e5-8192-20261225T0136Z "
    "--rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 "
    "--rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json "
    "--init-from /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-scale-d256-l8f341-32768-20261224T2340Z/checkpoint-best.bin "
    "--checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d256-l8-best24576-lr3e5-8192-20261225T0136Z/checkpoint.bin "
    "--self-test --measure-vram --validate-pack --rawlm-skip-test "
    "--batch-size 1 --seq-len 1024 --d-model 256 --n-heads 8 --n-layers 8 --d-ff 341 "
    "--lr 0.00003 --lr-final -1.0 --seed 44 --max-steps 8192 --max-rows 32768 "
    "--start-row 24576 --init-global-step 24576 "
    "--val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 "
    "--save-every 0 --unique-checkpoints --early-stop-patience 2 "
    "--init-best-val-nll 4.771095469 --vram-cap-mb 14000"
)
EXPECTED_COMMAND = ()
EXPECTED_COMMAND = (
    "python3 rawlm_verify_inputs.py --manifest rawlm_input_manifest.json --require-gpu T4 && "
    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && "
    "cmake --build build-rawlm -j$(nproc) && "
    "ctest --test-dir build-rawlm --output-on-failure && "
    "./build-rawlm/rawlm_train --data rawlm_pack --vocab rawlm_vocab.json "
    "--output checkpoint.bin --time-budget 3600.0 --batch-size 1 --seq-len 1024 "
    "--d-model 256 --n-heads 8 --n-layers 8 --d-ff 341 --lr 3e-05 --seed 44 "
    "--max-steps 8192 --max-rows 32768 --val-rows 2048 --eval-every 2048 "
    "--eval-batches 2048 --log-every 512 --save-every 0 --lr-final -1.0 "
    "--start-row 24576 --init-global-step 24576 --init-from init.bin "
    "--validate-pack --self-test --measure-vram --vram-cap-mb 14000.0 "
    "--unique-checkpoints --early-stop-patience 2 --init-best-val-nll 4.771095469 && "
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


class RawLMColabD256L8Best24576LR3E5Test(unittest.TestCase):
    def test_profile_lr_save_and_fresh_optimizer(self):
        args = continuation_args()
        expected = {
            "gpu": "T4", "time_budget": 3600.0, "exec_timeout": 5400.0,
            "upload_chunk_mib": 32, "batch_size": 1, "seq_len": 1024,
            "d_model": 256, "n_heads": 8, "n_layers": 8, "d_ff": 341,
            "lr": 3e-5, "lr_final": -1.0, "seed": 44,
            "max_steps": 8192, "max_rows": 32768,
            "start_row": 24576, "init_global_step": 24576, "init_from": INIT,
            "val_rows": 2048, "eval_every": 2048, "eval_batches": 2048,
            "log_every": 512, "save_every": 0, "unique_checkpoints": True,
            "early_stop_patience": 2, "init_best_val_nll": 4.771095469,
            "allow_truncate": False, "validate_pack": True, "self_test": True,
            "rawlm_skip_test": True, "measure_vram": True, "vram_cap_mb": 14000.0,
        }
        self.assertEqual(real.RUN_PROFILES[PROFILE], expected)
        self.assertEqual(real.RUN_PROFILES[PROFILE]["lr"], 3e-5)
        self.assertNotEqual(real.RUN_PROFILES[PROFILE]["lr"], 1e-5)
        self.assertEqual(real.RUN_PROFILES[PROFILE]["save_every"], 0)
        self.assertNotEqual(real.RUN_PROFILES[PROFILE]["save_every"], 2048)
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
        for name, value in (("lr", 1e-5), ("save_every", 2048)):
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

    def test_init_identity_cursor_and_substitution_rejection(self):
        args = continuation_args()
        spec = real.continuation_init_spec(args)
        self.assertEqual(spec, {
            "init_from": INIT,
            "sha256": INIT_SHA,
            "bytes": 50320464,
            "local_step": 24576,
            "global_step": 24576,
            "seed": 44,
            "num_params": 12580096,
            "best_val_nll": 4.771095469,
        })
        old = profile_args(args, OLD_PROFILE, OLD_TAG, OLD_CHECKPOINT)
        old_spec = real.continuation_init_spec(old)
        self.assertEqual(old_spec["init_from"],
                         "/home/carlid/dev/m5-rig/artifacts/"
                         "pod-oov-stage1-d256-best28672-lowlr8192-20261224T2138Z/checkpoint-best.bin")
        self.assertEqual(old_spec["sha256"],
                         "df6504dfd5fc78d8236d8c94a63b77b66e9e51fd82449ef9a96712d64d1cbce9")
        self.assertEqual((old_spec["local_step"], old_spec["global_step"],
                          old_spec["best_val_nll"]), (8192, 36864, 4.607869035))
        self.assertNotEqual(old_spec, spec)
        self.assertEqual(os.path.basename(spec["init_from"]), "checkpoint-best.bin")
        self.assertEqual(spec["local_step"], spec["global_step"])
        self.assertEqual(spec["local_step"], 24576)
        self.assertEqual(spec["global_step"], 24576)
        self.assertEqual(args.start_row, 24576)
        self.assertEqual(args.init_global_step, 24576)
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
        self.assertEqual((seed, local_step, num_params), (44, 24576, 12580096))
        self.assertEqual(real.validate_continuation_init(args), {
            "init_local_step": 24576,
            "init_global_step": 24576,
            "cursor_start": 24576,
        })
        self.assertEqual(real.expected_checkpoint_num_params(args), 12580096)
        self.assertEqual(real.expected_checkpoint_bytes(args), 50320464)
        with tempfile.TemporaryDirectory() as root:
            fixtures = []
            for name in ("wrong-init.bin", "checkpoint-best.bin", "checkpoint.bin"):
                path = Path(root) / name
                path.write_bytes(b"offline fixture")
                path.chmod(0o600)
                fixtures.append(path)
            for path in fixtures:
                with self.subTest(init_substitution=path.name):
                    drifted = copy.copy(args)
                    drifted.init_from = str(path)
                    with self.assertRaises(ValueError):
                        real.validate_run_profile(drifted)
                    with self.assertRaises(ValueError):
                        real.validate_continuation_init(drifted)

    def test_checkpoint_schedule_and_existing_parent_rejection(self):
        args = continuation_args()
        full = real.expected_checkpoint_steps(args)
        partial = real.expected_checkpoint_steps(args, 4096)
        self.assertEqual(full, {
            "checkpoint-best.bin": None,
            "checkpoint.bin": 8192,
        })
        self.assertEqual(partial, {
            "checkpoint-best.bin": None,
            "checkpoint.bin": 4096,
        })
        self.assertFalse(any(name.startswith("checkpoint-step") for name in full))
        self.assertFalse(any(name.startswith("checkpoint-step") for name in partial))
        with tempfile.TemporaryDirectory() as root:
            bounded = copy.copy(args)
            parent = Path(root) / "new-artifact"
            bounded.checkpoint_out = str(parent / "checkpoint.bin")
            targets = real.checkpoint_targets(bounded)
            self.assertEqual(set(targets), {"checkpoint-best.bin", "checkpoint.bin"})
            self.assertEqual(targets["checkpoint.bin"], str(parent / "checkpoint.bin"))
            self.assertEqual(targets["checkpoint-best.bin"], str(parent / "checkpoint-best.bin"))
            real.validate_checkpoint_targets(bounded)
            self.assertFalse(os.path.lexists(parent))

            existing = Path(root) / "existing-artifact"
            existing.mkdir()
            bounded.checkpoint_out = str(existing / "checkpoint.bin")
            with self.assertRaisesRegex(ValueError, "checkpoint parent already exists"):
                real.validate_checkpoint_targets(bounded)

            wrong_save = copy.copy(bounded)
            wrong_save.save_every = 2048
            wrong_schedule = real.expected_checkpoint_steps(wrong_save)
            self.assertEqual(len(wrong_schedule), 6)
            self.assertTrue(any(name.startswith("checkpoint-step")
                                for name in wrong_schedule))
            with self.assertRaises(ValueError):
                real.validate_run_profile(wrong_save)

    def test_exact_remote_command(self):
        args = continuation_args()
        command = real.build_run_command(args)
        self.assertEqual(command, EXPECTED_COMMAND)
        self.assertIn("--lr 3e-05", command)
        self.assertNotIn("--lr 1e-05", command)
        self.assertIn("--save-every 0", command)
        self.assertNotIn("--save-every 2048", command)
        self.assertTrue(command.startswith(
            "python3 rawlm_verify_inputs.py --manifest rawlm_input_manifest.json "
            "--require-gpu T4 && "))
        self.assertIn("ctest --test-dir build-rawlm --output-on-failure", command)
        self.assertIn("--init-from init.bin", command)
        self.assertTrue(command.endswith(
            "python3 rawlm_checkpoint_manifest.py --directory . --require-best"))
        payload = command.encode()
        print(f"PIN_REMOTE_COMMAND bytes={len(payload)} "
              f"sha256={hashlib.sha256(payload).hexdigest()}", flush=True)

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
        self.assertEqual((train_positions, val_positions), (7969842, 1955207))
        self.assertEqual(volume.expected_run_positions(args),
                         (train_positions, val_positions))
        partial_steps = 4096
        partial_lengths = train_lengths[:partial_steps * args.batch_size]
        partial_positions = positions(partial_lengths)
        self.assertEqual(partial_positions, 3983216)
        self.assertEqual(volume.expected_run_positions(args, partial_steps),
                         (partial_positions, val_positions))
        self.assertEqual(args.start_row + partial_steps * args.batch_size, 28672)
        print(f"PIN_POSITIONS train_rows={args.start_row}:{args.max_rows} "
              f"train_positions={train_positions} val_rows=0:{args.val_rows} "
              f"val_positions={val_positions} partial_steps={partial_steps} "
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
                         "ca46d24f7a95d469c9cb53d1e6e0118f2a6c8cd28334a65dc978d0a4ec7208e0")
        print(f"PIN_INPUT_MANIFEST files={len(entries)} "
              f"bytes={sum(entry['bytes'] for entry in entries)} json_bytes={len(payload)} "
              f"sha256={hashlib.sha256(payload).hexdigest()}", flush=True)

    def test_best_only_payload_substitution_rejection(self):
        args = continuation_args()
        final = str(Path(INIT).with_name("checkpoint.bin"))
        drifted = copy.copy(args)
        drifted.init_from = final
        with self.assertRaisesRegex(ValueError, "checkpoint-best.bin"):
            real.validate_run_profile(drifted)
        with tempfile.TemporaryDirectory() as root:
            substituted = Path(root) / "checkpoint-best.bin"
            payload = bytearray(Path(INIT).read_bytes())
            payload[-1] ^= 1
            substituted.write_bytes(payload)
            substituted.chmod(0o600)
            drifted.init_from = str(substituted)
            with patch.object(real, "D256_L8_BEST24576_LR3E5_INIT_FROM", str(substituted)):
                with self.assertRaisesRegex(ValueError, "SHA-256/size mismatch"):
                    real.validate_continuation_init(drifted)

    def test_old_best36864_profile_unchanged(self):
        old = profile_args(continuation_args(), OLD_PROFILE, OLD_TAG, OLD_CHECKPOINT)
        real.validate_run_profile(old)
        self.assertEqual(old.lr, 3e-5)
        self.assertEqual(old.save_every, 2048)
        self.assertEqual(real.RUN_PROFILES[OLD_PROFILE]["lr"], 3e-5)
        self.assertEqual(real.RUN_PROFILES[OLD_PROFILE]["save_every"], 2048)
        self.assertEqual(real.expected_checkpoint_steps(old), {
            "checkpoint-step00002048.bin": 2048,
            "checkpoint-step00004096.bin": 4096,
            "checkpoint-step00006144.bin": 6144,
            "checkpoint-step00008192.bin": 8192,
            "checkpoint-best.bin": None,
            "checkpoint.bin": 8192,
        })
        self.assertEqual(len(real.expected_checkpoint_steps(old)), 6)
        command = real.build_run_command(old)
        self.assertIn("--lr 3e-05", command)
        self.assertIn("--save-every 2048", command)
        self.assertEqual(hashlib.sha256(command.encode()).hexdigest(),
                         "83851bdbadd51912563b1f4353135eee0030271048d0a75196bac39aa465db5b")


if __name__ == "__main__":
    unittest.main()
