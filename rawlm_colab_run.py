#!/usr/bin/env python3
"""Run the wrapper-free Raw-LM CUDA trainer on Colab through the shared pool."""

import argparse
import json
import os
import shlex
import stat
import subprocess
import sys
import tarfile
import tempfile

import colab_run as base

SOURCE_FILES = [
    "rawlm/CMakeLists.txt",
    "rawlm/rawlm_common.h",
    "rawlm/rawlm_data.h",
    "rawlm/rawlm_data.cpp",
    "rawlm/rawlm_reference.h",
    "rawlm/rawlm_reference.cpp",
    "rawlm/rawlm_model.h",
    "rawlm/rawlm_vram.h",
    "rawlm/rawlm_model.cu",
    "rawlm/rawlm_train.cpp",
    "rawlm/rawlm_cpu_tests.cpp",
]
PACK_SUFFIXES = ("tokens", "offsets", "lengths", "flags")
SPLITS = ("train", "val", "test")
DATASET_ROOT = "/mnt/ssd/m5-datasets"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rawlm", action="store_true", help="delegate marker")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--session", default="m5-rawlm")
    parser.add_argument("--auth", default="adc")
    parser.add_argument("--exec-timeout", type=float, default=3600.0)
    parser.add_argument("--time-budget", type=float, default=None)
    parser.add_argument("--rawlm-pack", default=None)
    parser.add_argument("--rawlm-vocab", default=None)
    parser.add_argument("--rawlm-skip-test", action="store_true")
    parser.add_argument("--init-from", default=None)
    parser.add_argument("--output", default="checkpoint.bin")
    parser.add_argument("--checkpoint-out", default=None)
    parser.add_argument("--keep-session", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--val-rows", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--allow-truncate", action="store_true")
    parser.add_argument("--validate-pack", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-only", action="store_true")
    parser.add_argument("--shape-probe-only", action="store_true")
    parser.add_argument("--measure-vram", action="store_true")
    parser.add_argument("--vram-cap-mb", type=float, default=14000.0)
    return parser


def _mode(path):
    return stat.S_IMODE(os.lstat(path).st_mode)


def check_dataset_permissions(path, is_dir):
    """Enforce the dataset invariant without writing to the dataset."""
    absolute = os.path.abspath(path)
    if absolute != DATASET_ROOT and not absolute.startswith(DATASET_ROOT + os.sep):
        return
    if os.path.islink(absolute):
        raise ValueError(f"dataset path must not be a symlink: {absolute}")
    expected = 0o700 if is_dir else 0o600
    if _mode(absolute) != expected:
        raise ValueError(f"dataset mode mismatch: {absolute} has {oct(_mode(absolute))}, want {oct(expected)}")
    parent = os.path.dirname(absolute) if not is_dir else absolute
    while parent == DATASET_ROOT or parent.startswith(DATASET_ROOT + os.sep):
        if os.path.islink(parent) or _mode(parent) != 0o700:
            raise ValueError(f"dataset directory mode mismatch: {parent}")
        if parent == DATASET_ROOT:
            break
        parent = os.path.dirname(parent)


def validate_inputs(args):
    no_pack = args.self_test_only or args.shape_probe_only
    if args.self_test_only and args.shape_probe_only:
        raise ValueError("--self-test-only and --shape-probe-only are mutually exclusive")
    if not no_pack:
        if not args.rawlm_pack or not args.rawlm_vocab:
            raise ValueError("--rawlm-pack and --rawlm-vocab are required for a real run")
        if args.time_budget is None or args.time_budget <= 0:
            raise ValueError("--time-budget must be positive for a real run")
    if args.gpu.strip().lower() in ("cpu", "none", ""):
        raise ValueError("Raw-LM training requires a GPU")
    if args.batch_size <= 0 or args.seq_len <= 0 or args.max_steps < 0:
        raise ValueError("invalid batch, sequence, or step argument")
    if args.eval_batches <= 0:
        raise ValueError("--eval-batches must be positive; zero means unbounded final eval")
    if no_pack and (args.rawlm_pack or args.rawlm_vocab or args.init_from or args.checkpoint_out):
        raise ValueError("no-pack probe modes take no data or checkpoint paths")
    if args.vram_cap_mb <= 0:
        raise ValueError("--vram-cap-mb must be positive")
    if args.output != "checkpoint.bin":
        raise ValueError("the Colab delegate requires --output checkpoint.bin")
    if not no_pack:
        pack = os.path.abspath(args.rawlm_pack)
        vocab = os.path.abspath(args.rawlm_vocab)
        meta_path = os.path.join(pack, "meta.json")
        if os.path.islink(pack) or os.path.islink(vocab) or os.path.islink(meta_path):
            raise ValueError("pack, meta, and vocab paths must not be symlinks")
        if not os.path.isdir(pack) or not os.path.isfile(vocab) or not os.path.isfile(meta_path):
            raise ValueError("pack directory, meta file, or vocab file is missing")
        check_dataset_permissions(pack, True)
        check_dataset_permissions(vocab, False)
        check_dataset_permissions(meta_path, False)
        with open(meta_path, encoding="utf-8") as handle:
            meta = json.load(handle)
        with open(vocab, encoding="utf-8") as handle:
            vocab_object = json.load(handle)
        if meta.get("schema") != "pod-oov-stage1-rawlm-pack-v1":
            raise ValueError("unexpected Raw-LM pack schema")
        if meta.get("model_interface") != "MODEL_INTERFACE_RAWLM_V1":
            raise ValueError("unexpected Raw-LM model interface")
        if meta.get("data_class") != "pmc-derived":
            raise ValueError("real training requires the accepted pmc-derived pack")
        if len(vocab_object) != int(meta["vocab_size"]):
            raise ValueError("vocab size does not match pack metadata")
        special = meta["special_ids"]
        for token, key in (("[PAD]", "pad_id"), ("[UNK]", "unk_id"),
                           ("[CLS]", "bos_id"), ("[SEP]", "eos_id"),
                           ("[DECIDE]", "rejected_decide_id")):
            if vocab_object.get(token) != int(special[key]):
                raise ValueError(f"vocab special-token mismatch for {token}")
        splits = SPLITS[:-1] if args.rawlm_skip_test else SPLITS
        for split in splits:
            for suffix in PACK_SUFFIXES:
                filename = f"{split}_{suffix}.bin"
                path = os.path.join(pack, filename)
                if not os.path.isfile(path) or os.path.islink(path):
                    raise ValueError(f"missing or symlinked pack file: {path}")
                check_dataset_permissions(path, False)
                expected_bytes = int(meta["splits"][split]["files"][suffix]["bytes"])
                if os.path.getsize(path) != expected_bytes:
                    raise ValueError(f"pack file size mismatch: {path}")
        if args.init_from and not os.path.isfile(args.init_from):
            raise ValueError("init checkpoint is missing")


def make_tarball(dest, args):
    count = 0
    with tarfile.open(dest, "w:gz") as tar:
        for rel in SOURCE_FILES:
            full = os.path.join(base.REPO_ROOT, rel)
            if not os.path.isfile(full):
                raise ValueError(f"missing Raw-LM source: {full}")
            tar.add(full, arcname=rel, recursive=False)
            count += 1
        if not (args.self_test_only or args.shape_probe_only):
            pack = os.path.abspath(args.rawlm_pack)
            tar.add(os.path.join(pack, "meta.json"), arcname="rawlm_pack/meta.json",
                    recursive=False)
            count += 1
            splits = SPLITS[:-1] if args.rawlm_skip_test else SPLITS
            for split in splits:
                for suffix in PACK_SUFFIXES:
                    filename = f"{split}_{suffix}.bin"
                    tar.add(os.path.join(pack, filename),
                            arcname=f"rawlm_pack/{filename}", recursive=False)
                    count += 1
            tar.add(os.path.abspath(args.rawlm_vocab), arcname="rawlm_vocab.json",
                    recursive=False)
            count += 1
            if args.init_from:
                tar.add(os.path.abspath(args.init_from), arcname="init.bin", recursive=False)
                count += 1
    return count


def build_run_command(args, data_path="rawlm_pack", vocab_path="rawlm_vocab.json"):
    arch = {"T4": "75", "L4": "89", "A100": "80", "H100": "90"}.get(args.gpu.upper())
    arch_arg = f" -DCMAKE_CUDA_ARCHITECTURES={arch}" if arch else ""
    command = (
        f"cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release{arch_arg} && "
        "cmake --build build-rawlm -j$(nproc) && "
        f"./build-rawlm/rawlm_train --data {shlex.quote(data_path)} "
        f"--vocab {shlex.quote(vocab_path)} --output checkpoint.bin "
        f"--time-budget {args.time_budget} --batch-size {args.batch_size} "
        f"--seq-len {args.seq_len} --d-model {args.d_model} "
        f"--n-heads {args.n_heads} --n-layers {args.n_layers} "
        f"--d-ff {args.d_ff} --lr {args.lr} --seed {args.seed} "
        f"--max-steps {args.max_steps} --max-rows {args.max_rows} "
        f"--val-rows {args.val_rows} --eval-every {args.eval_every} "
        f"--eval-batches {args.eval_batches} --log-every {args.log_every} "
        f"--save-every {args.save_every}"
    )
    if args.self_test_only:
        command = (
            f"cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release{arch_arg} && "
            "cmake --build build-rawlm -j$(nproc) && "
            "./build-rawlm/rawlm_train --self-test-only"
        )
    elif args.shape_probe_only:
        command = (
            f"cmake -S rawlm -B build-rawlm -DCMAKE_BUILD_TYPE=Release{arch_arg} && "
            "cmake --build build-rawlm -j$(nproc) && "
            "./build-rawlm/rawlm_train --shape-probe-only "
            f"--batch-size {args.batch_size} --seq-len {args.seq_len} "
            f"--d-model {args.d_model} --n-heads {args.n_heads} "
            f"--n-layers {args.n_layers} --d-ff {args.d_ff} "
            f"--lr {args.lr} --seed {args.seed} --vram-cap-mb {args.vram_cap_mb}"
        )
        if args.self_test:
            command += " --self-test"
    else:
        if args.init_from:
            command += " --init-from init.bin"
        if args.allow_truncate:
            command += " --allow-truncate"
        if args.validate_pack:
            command += " --validate-pack"
        if args.self_test:
            command += " --self-test"
        if args.measure_vram:
            command += f" --measure-vram --vram-cap-mb {args.vram_cap_mb}"
    return command


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_inputs(args)
    except ValueError as error:
        parser.error(str(error))

    run_cmd = build_run_command(args)
    tmpdir = tempfile.mkdtemp(prefix="rawlm_colab_")
    tarball_path = os.path.join(tmpdir, "rawlm.tar.gz")
    runner_path = os.path.join(tmpdir, "runner.py")
    rc = 1
    try:
        count = make_tarball(tarball_path, args)
        print(f"packed {count} Raw-LM files ({os.path.getsize(tarball_path) / 1024:.0f} KB)", flush=True)
        base.ensure_session(args.auth, args.session, args.gpu)
        base.upload_tarball(args.auth, args.session, tarball_path)
        runner_src = base.RUNNER_TEMPLATE.format(
            workdir=base.REMOTE_WORKDIR,
            tarball=base.REMOTE_TARBALL,
            run_cmd=run_cmd,
        ).replace("__WANT_CHECKPOINT__", repr(bool(args.checkpoint_out)))
        with open(runner_path, "w", encoding="utf-8") as handle:
            handle.write(runner_src)
        print(f"running Raw-LM on Colab session {args.session!r}", flush=True)
        result = base.run_colab(
            args.auth,
            ["exec", "-s", args.session, "-f", runner_path, "--timeout", "0"],
            timeout=args.exec_timeout,
        )
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        rc = result.returncode
        if rc == 0 and args.checkpoint_out:
            size, sha = base.parse_remote_checkpoint(result.stdout)
            if size is None or sha is None:
                print("remote checkpoint markers are missing", file=sys.stderr)
                rc = 1
            else:
                out_dir = os.path.dirname(os.path.abspath(args.checkpoint_out))
                os.makedirs(out_dir, mode=0o700, exist_ok=True)
                base.download_checkpoint(args.auth, args.session, args.checkpoint_out)
                if not base.verify_checkpoint(args.checkpoint_out, size, sha):
                    rc = 1
                else:
                    os.chmod(args.checkpoint_out, 0o600)
    finally:
        if not args.keep_session:
            print(f"stopping session {args.session!r}", flush=True)
            base.run_colab(args.auth, ["stop", "-s", args.session], timeout=60)
        subprocess.run(["rm", "-rf", tmpdir], check=False)
    return rc


if __name__ == "__main__":
    sys.exit(main())
