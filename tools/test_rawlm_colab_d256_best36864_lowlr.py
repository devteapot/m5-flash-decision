import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rawlm_colab_run as real

PROFILE = "d256-best36864-lowlr8192"
TAG = "d256-best36864-lowlr8192-20261224T2210Z"
PACK = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
VOCAB = ("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/"
         "candidate-amend2048-20261223/vocab.json")
INIT = ("/home/carlid/dev/m5-rig/artifacts/"
        "pod-oov-stage1-d256-best28672-lowlr8192-20261224T2138Z/checkpoint-best.bin")
CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
              "pod-oov-stage1-d256-best36864-lowlr8192-20261224T2210Z/checkpoint.bin")
PREVIOUS_PROFILE = "d256-best28672-lowlr8192"
PREVIOUS_TAG = "d256-best28672-lowlr8192-20261224T2138Z"
PREVIOUS_INIT = ("/home/carlid/dev/m5-rig/artifacts/"
                 "pod-oov-stage1-d256-best20480-lowlr8192-20261224T2115Z/checkpoint-best.bin")
PREVIOUS_CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
                       "pod-oov-stage1-d256-best28672-lowlr8192-20261224T2138Z/checkpoint.bin")
OLD_PROFILE = "d256-best20480-lowlr8192"
OLD_TAG = "d256-best20480-lowlr8192-20261224T2115Z"
OLD_INIT = ("/home/carlid/dev/m5-rig/artifacts/"
            "pod-oov-stage1-scale-d256-l4-32768-20261224T2010Z/checkpoint-best.bin")
OLD_CHECKPOINT = ("/home/carlid/dev/m5-rig/artifacts/"
                  "pod-oov-stage1-d256-best20480-lowlr8192-20261224T2115Z/checkpoint.bin")
EXTRA = (
    "--rawlm --exec-timeout 5400 --upload-chunk-mib 32 --run-profile d256-best36864-lowlr8192 "
    "--run-tag d256-best36864-lowlr8192-20261224T2210Z "
    "--rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 "
    "--rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json "
    "--init-from /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d256-best28672-lowlr8192-20261224T2138Z/checkpoint-best.bin "
    "--checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d256-best36864-lowlr8192-20261224T2210Z/checkpoint.bin "
    "--self-test --measure-vram --validate-pack --rawlm-skip-test "
    "--batch-size 1 --seq-len 1024 --d-model 256 --n-heads 8 --n-layers 4 --d-ff 1024 "
    "--lr 0.00003 --lr-final -1.0 --seed 44 --max-steps 8192 --max-rows 45056 "
    "--start-row 36864 --init-global-step 36864 "
    "--val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 "
    "--save-every 2048 --unique-checkpoints --early-stop-patience 2 "
    "--init-best-val-nll 4.607869035 --vram-cap-mb 14000"
)
EXPECTED_COMMAND = (
    "python3 rawlm_verify_inputs.py --manifest rawlm_input_manifest.json --require-gpu T4 && "
    "cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 && "
    "cmake --build build-rawlm -j$(nproc) && "
    "ctest --test-dir build-rawlm --output-on-failure && "
    "./build-rawlm/rawlm_train --data rawlm_pack --vocab rawlm_vocab.json "
    "--output checkpoint.bin --time-budget 3600.0 --batch-size 1 --seq-len 1024 "
    "--d-model 256 --n-heads 8 --n-layers 4 --d-ff 1024 --lr 3e-05 --seed 44 "
    "--max-steps 8192 --max-rows 45056 --val-rows 2048 --eval-every 2048 "
    "--eval-batches 2048 --log-every 512 --save-every 2048 --lr-final -1.0 "
    "--start-row 36864 --init-global-step 36864 --init-from init.bin "
    "--validate-pack --self-test --measure-vram --vram-cap-mb 14000.0 "
    "--unique-checkpoints --early-stop-patience 2 --init-best-val-nll 4.607869035 && "
    "python3 rawlm_checkpoint_manifest.py --directory . --require-best"
)


def lowlr_args():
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


class RawLMColabD256Best36864LowLRTest(unittest.TestCase):
    def test_profile_init_argv_and_checkpoint_schedule(self):
        args = lowlr_args()
        expected = {
            "gpu": "T4", "time_budget": 3600.0, "exec_timeout": 5400.0,
            "upload_chunk_mib": 32, "batch_size": 1, "seq_len": 1024,
            "d_model": 256, "n_heads": 8, "n_layers": 4, "d_ff": 1024,
            "lr": 3e-5, "lr_final": -1.0, "seed": 44,
            "max_steps": 8192, "max_rows": 45056,
            "start_row": 36864, "init_global_step": 36864, "init_from": INIT,
            "val_rows": 2048, "eval_every": 2048, "eval_batches": 2048,
            "log_every": 512, "save_every": 2048, "unique_checkpoints": True,
            "early_stop_patience": 2, "init_best_val_nll": 4.607869035,
            "allow_truncate": False, "validate_pack": True, "self_test": True,
            "rawlm_skip_test": True, "measure_vram": True, "vram_cap_mb": 14000.0,
        }
        self.assertEqual(real.RUN_PROFILES[PROFILE], expected)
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
        spec = real.continuation_init_spec(args)
        self.assertEqual(spec, {
            "init_from": INIT,
            "sha256": "df6504dfd5fc78d8236d8c94a63b77b66e9e51fd82449ef9a96712d64d1cbce9",
            "bytes": 50320464, "local_step": 8192, "global_step": 36864,
            "seed": 44, "num_params": 12580096, "best_val_nll": 4.607869035,
        })
        self.assertNotEqual(spec["local_step"], spec["global_step"])
        self.assertEqual(real.validate_continuation_init(args), {
            "init_local_step": 8192, "init_global_step": 36864, "cursor_start": 36864,
        })
        periodic = Path(INIT).with_name("checkpoint-step00008192.bin")
        self.assertEqual(file_identity(periodic), (spec["bytes"], spec["sha256"]))
        self.assertEqual(file_identity(INIT), file_identity(periodic))
        self.assertEqual(periodic.stat().st_mode & 0o777, 0o600)
        self.assertEqual(args.start_row, spec["global_step"] * args.batch_size)
        self.assertEqual(args.max_rows, args.start_row + args.max_steps * args.batch_size)
        self.assertEqual(real.expected_checkpoint_num_params(args), 12580096)
        self.assertEqual(real.expected_checkpoint_bytes(args), 50320464)
        legacy = SimpleNamespace(run_profile="scale65536")
        self.assertEqual(real.expected_checkpoint_num_params(legacy),
                         real.CHECKPOINT_NUM_PARAMS)
        self.assertEqual(real.expected_checkpoint_steps(args), {
            "checkpoint-step00002048.bin": 2048,
            "checkpoint-step00004096.bin": 4096,
            "checkpoint-step00006144.bin": 6144,
            "checkpoint-step00008192.bin": 8192,
            "checkpoint-best.bin": None,
            "checkpoint.bin": 8192,
        })
        self.assertEqual(real.expected_checkpoint_steps(args, 4096), {
            "checkpoint-step00002048.bin": 2048,
            "checkpoint-step00004096.bin": 4096,
            "checkpoint-best.bin": None,
            "checkpoint.bin": 4096,
        })
        with tempfile.TemporaryDirectory() as root:
            bounded = copy.copy(args)
            bounded.checkpoint_out = str(Path(root) / "unique" / "checkpoint.bin")
            real.validate_inputs(bounded)
            self.assertFalse(os.path.lexists(Path(root) / "unique"))

    def test_exact_command_input_manifest_and_positions(self):
        import rawlm_modal_volume as volume
        args = lowlr_args()
        command = real.build_run_command(args)
        self.assertEqual(command, EXPECTED_COMMAND)
        command_payload = command.encode()
        command_sha = hashlib.sha256(command_payload).hexdigest()
        self.assertEqual(command_sha,
                         hashlib.sha256(EXPECTED_COMMAND.encode()).hexdigest())
        print(f"PIN_REMOTE_COMMAND bytes={len(command_payload)} sha256={command_sha}", flush=True)

        entries, _, _ = volume.build_input_manifest(args)
        actual_manifest = {}
        for entry in entries:
            local = os.path.abspath(entry["local"])
            is_init = local == os.path.abspath(args.init_from)
            relative = ("rawlm_vocab.json" if local == os.path.abspath(args.rawlm_vocab)
                        else real.CONTINUATION_REMOTE_INIT if is_init
                        else f"rawlm_pack/{os.path.basename(local)}")
            actual_manifest[relative] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}

        meta_path = os.path.join(args.rawlm_pack, "meta.json")
        meta_bytes, meta_sha = file_identity(meta_path)
        expected_manifest = {
            "rawlm_pack/meta.json": {"bytes": meta_bytes, "sha256": meta_sha},
        }
        with open(meta_path, encoding="utf-8") as handle:
            meta = json.load(handle)
        for split in ("train", "val"):
            for suffix in real.PACK_SUFFIXES:
                record = meta["splits"][split]["files"][suffix]
                name = f"rawlm_pack/{split}_{suffix}.bin"
                expected_manifest[name] = {
                    "bytes": int(record["bytes"]), "sha256": record["sha256"],
                }
        for relative, path in (("rawlm_vocab.json", args.rawlm_vocab),
                               ("init.bin", args.init_from)):
            size, sha = file_identity(path)
            expected_manifest[relative] = {"bytes": size, "sha256": sha}
        self.assertEqual(actual_manifest, expected_manifest)
        self.assertEqual(len(entries), 11)
        self.assertEqual(len(actual_manifest), 11)
        input_bytes = sum(record["bytes"] for record in expected_manifest.values())
        self.assertEqual(input_bytes, 816358612)
        self.assertEqual(sum(entry["bytes"] for entry in entries), input_bytes)
        spec = real.continuation_init_spec(args)
        self.assertEqual(expected_manifest["init.bin"], {
            "bytes": spec["bytes"], "sha256": spec["sha256"],
        })
        payload = json.dumps(expected_manifest, sort_keys=True,
                             separators=(",", ":")).encode()
        manifest_sha = hashlib.sha256(payload).hexdigest()
        actual_payload = json.dumps(actual_manifest, sort_keys=True,
                                    separators=(",", ":")).encode()
        self.assertEqual(actual_payload, payload)
        print(f"PIN_INPUT_MANIFEST files={len(entries)} bytes={input_bytes} "
              f"json_bytes={len(payload)} sha256={manifest_sha}", flush=True)

        train_lengths = read_lengths(args.rawlm_pack, "train", args.start_row,
                                     args.max_steps * args.batch_size)
        val_lengths = read_lengths(args.rawlm_pack, "val", 0, args.val_rows)
        train_positions = positions(train_lengths)
        val_positions = positions(val_lengths)
        self.assertEqual(len(train_lengths), args.max_steps * args.batch_size)
        self.assertEqual(args.start_row + len(train_lengths), args.max_rows)
        self.assertEqual(volume.expected_run_positions(args),
                         (train_positions, val_positions))
        self.assertEqual((train_positions, val_positions), (8003713, 1955207))
        partial_steps = 2 * args.eval_every
        partial_lengths = train_lengths[:partial_steps * args.batch_size]
        partial_positions = positions(partial_lengths)
        self.assertEqual(volume.expected_run_positions(args, partial_steps),
                         (partial_positions, val_positions))
        self.assertEqual(partial_positions, 4006202)
        print(f"PIN_POSITIONS train_rows={args.start_row}:{args.max_rows} "
              f"train_positions={train_positions} val_rows=0:{args.val_rows} "
              f"val_positions={val_positions} partial_steps={partial_steps} "
              f"partial_train_positions={partial_positions}", flush=True)

    def test_profile_drift_and_cursor_rejection(self):
        args = lowlr_args()
        for name, value in (
            ("time_budget", 7200.0), ("exec_timeout", 2400.0),
            ("lr", 3e-4), ("lr_final", 3e-5), ("max_steps", 16384),
            ("max_rows", 36864), ("max_rows", 28672),
            ("start_row", 8192), ("start_row", 20480), ("start_row", 28672),
            ("init_global_step", 8192), ("init_global_step", 20480),
            ("init_global_step", 28672),
            ("init_best_val_nll", 4.658967375),
            ("init_best_val_nll", 4.818081474), ("early_stop_patience", 1),
            ("early_stop_patience", 0), ("d_model", 128), ("seed", 45),
            ("save_every", 4096), ("eval_every", 4096),
            ("init_from", PREVIOUS_INIT), ("init_from", OLD_INIT),
            ("run_tag", "../bad"),
        ):
            with self.subTest(name=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaises(ValueError):
                    real.validate_run_profile(drifted)
        for name, value in (("start_row", 8192), ("start_row", 20480),
                            ("start_row", 28672), ("init_global_step", 8192),
                            ("init_global_step", 20480), ("init_global_step", 28672)):
            with self.subTest(cursor=name, value=value):
                drifted = copy.copy(args)
                setattr(drifted, name, value)
                with self.assertRaisesRegex(ValueError, "cursor"):
                    real.validate_continuation_init(drifted)

    def test_old_profile_regressions(self):
        cases = (
            {
                "profile": PREVIOUS_PROFILE, "tag": PREVIOUS_TAG,
                "checkpoint": PREVIOUS_CHECKPOINT, "init": PREVIOUS_INIT,
                "sha256": "88c289e07f0719c16a687c0d3b9e019e3119bd7e3f94acd0140db4eafaa456e8",
                "local_step": 8192, "global_step": 28672, "max_rows": 36864,
                "nll": 4.658967375,
                "command_sha256": "ee2554ee88aaa8dec4adbc92d0de424419039280160a4911efe05373b307a541",
            },
            {
                "profile": OLD_PROFILE, "tag": OLD_TAG,
                "checkpoint": OLD_CHECKPOINT, "init": OLD_INIT,
                "sha256": "c9e2a68e34b45dc0e5cfca2977b38e75c7326ca6b40ce0257edc8e5742ac3663",
                "local_step": 20480, "global_step": 20480, "max_rows": 28672,
                "nll": 4.818081474,
                "command_sha256": "8e027ff3ebece77d0adfc6cf01554f16c27767dbb1a49a00b722188f3a31696a",
            },
        )
        for case in cases:
            with self.subTest(profile=case["profile"]):
                old = profile_args(lowlr_args(), case["profile"], case["tag"],
                                   case["checkpoint"])
                real.validate_run_profile(old)
                self.assertEqual(old.max_rows, case["max_rows"])
                self.assertEqual(real.continuation_init_spec(old), {
                    "init_from": case["init"], "sha256": case["sha256"],
                    "bytes": 50320464, "local_step": case["local_step"],
                    "global_step": case["global_step"], "seed": 44,
                    "num_params": 12580096, "best_val_nll": case["nll"],
                })
                command = real.build_run_command(old)
                self.assertEqual(len(command.encode()), 898)
                self.assertEqual(hashlib.sha256(command.encode()).hexdigest(),
                                 case["command_sha256"])
                self.assertIn(f"--max-steps 8192 --max-rows {case['max_rows']}", command)
                self.assertIn(f"--start-row {case['global_step']} "
                              f"--init-global-step {case['global_step']}", command)
                self.assertIn(f"--init-best-val-nll {case['nll']}", command)
                self.assertNotEqual(command, EXPECTED_COMMAND)
        self.assertEqual(real.RUN_PROFILES["scale-d256-l4-32768"]["lr"], 3e-4)
        self.assertEqual(real.RUN_PROFILES["scale-d256-l4-32768"]["max_steps"], 32768)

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

    def add_checkpoint_records(self, lines, args):
        details = real.early_stop_log_details(lines, args)
        expected = real.expected_checkpoint_steps(args, details["actual_steps"])
        size = real.expected_checkpoint_bytes(args)
        records = {}
        for name in sorted(expected):
            digest = hashlib.sha256(name.encode()).hexdigest()
            records[name] = (size, digest)
            lines.append(f"RAWLM_CHECKPOINT_REMOTE name={name} "
                         f"bytes={size} sha256={digest}")
        lines.append(f"RAWLM_CHECKPOINT_MANIFEST_PASS files={len(records)} "
                     f"bytes={sum(value[0] for value in records.values())}")
        parsed_records, parsed_expected = real.validate_checkpoint_manifest(lines, args)
        expected["checkpoint-best.bin"] = details["best"]["header_step"]
        self.assertEqual(parsed_records, records)
        self.assertEqual(parsed_expected, expected)
        return details, parsed_expected

    def test_early_stop_local_global_and_best_origin(self):
        args = lowlr_args()
        spec = real.continuation_init_spec(args)
        init_lines = make_early_log(args, [4.7, 4.8])
        init_details, init_schedule = self.add_checkpoint_records(init_lines, args)
        self.assertEqual(init_details["stop_reason"], "patience")
        self.assertEqual(init_details["actual_steps"], 2 * args.eval_every)
        self.assertEqual(init_details["stop_global_step"],
                         args.init_global_step + init_details["actual_steps"])
        self.assertEqual(init_details["cursor_end"],
                         args.start_row + init_details["actual_steps"] * args.batch_size)
        self.assertEqual(init_details["best"]["origin"], "init")
        self.assertEqual(init_details["best"]["new_local_step"], 0)
        self.assertEqual(init_details["best"]["header_step"], spec["local_step"])
        self.assertEqual(init_details["best"]["global_step"], spec["global_step"])
        self.assertNotEqual(init_details["best"]["header_step"],
                            init_details["best"]["global_step"])
        self.assertEqual(init_schedule["checkpoint-best.bin"], spec["local_step"])
        self.assertEqual(init_schedule["checkpoint.bin"], init_details["actual_steps"])
        self.assertEqual(len(init_schedule), 4)

        run_lines = make_early_log(args, [4.5, 4.6, 4.7])
        run_details, run_schedule = self.add_checkpoint_records(run_lines, args)
        self.assertEqual(run_details["stop_reason"], "patience")
        self.assertEqual(run_details["actual_steps"], 3 * args.eval_every)
        self.assertEqual(run_details["best"]["origin"], "run")
        self.assertEqual(run_details["best"]["header_step"], args.eval_every)
        self.assertEqual(run_details["best"]["global_step"],
                         args.init_global_step + run_details["best"]["header_step"])
        self.assertEqual(run_details["stop_global_step"],
                         args.init_global_step + run_details["actual_steps"])
        self.assertEqual(run_schedule["checkpoint-best.bin"], args.eval_every)
        self.assertEqual(run_schedule["checkpoint.bin"], run_details["actual_steps"])
        self.assertEqual(len(run_schedule), 5)

        expected_end = args.init_global_step + run_details["actual_steps"]
        wrong_cursor = [
            line.replace(f"global_step_end: {expected_end}",
                         f"global_step_end: {run_details['actual_steps']}")
            for line in run_lines
        ]
        with self.assertRaisesRegex(RuntimeError, "cursor marker"):
            real.early_stop_log_details(wrong_cursor, args)


if __name__ == "__main__":
    unittest.main()
