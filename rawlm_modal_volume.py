"""Run bounded real-pack Raw-LM training on Modal with verified I/O."""

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import uuid

import rawlm_colab_run as common

DEFAULT_VOLUME = "m5-rawlm-stage1"
VOLUME_MOUNT = "/mnt/rawlm"
ACCEPTED_PACK_NAME = "pod-oov-rawlm-pack-real-final-20261223"
ACCEPTED_PACK_META_SHA256 = "e4ec9733b42d7fbdd6da86db1db48374e3d1bf904bc3e027766083ae92014cd5"
ACCEPTED_VOCAB_SHA256 = "fb4e0399e85d833d01b53d5d59fb107fedb8e49a6b1b33704929082e6557c565"
COMMON_RUN_ARGS = {
    "batch_size": 1,
    "seq_len": 1024,
    "d_model": 128,
    "n_heads": 4,
    "n_layers": 4,
    "d_ff": 512,
    "lr": 3e-4,
    "seed": 44,
    "log_every": 1,
    "save_every": 0,
    "allow_truncate": False,
    "validate_pack": True,
    "self_test": True,
    "rawlm_skip_test": True,
    "measure_vram": True,
    "time_budget": 1800.0,
}
RUN_PROFILES = {
    "smoke1": {
        **COMMON_RUN_ARGS,
        "max_steps": 1,
        "max_rows": 2,
        "val_rows": 1,
        "eval_every": 0,
        "eval_batches": 1,
    },
    "scale64": {
        **COMMON_RUN_ARGS,
        "max_steps": 64,
        "max_rows": 64,
        "val_rows": 16,
        "eval_every": 16,
        "eval_batches": 16,
    },
    "scale4096": {
        **COMMON_RUN_ARGS,
        "max_steps": 4096,
        "max_rows": 4096,
        "val_rows": 256,
        "eval_every": 512,
        "eval_batches": 256,
        "log_every": 64,
    },
    "scale16384": {
        **COMMON_RUN_ARGS,
        "max_steps": 16384,
        "max_rows": 16384,
        "val_rows": 1024,
        "eval_every": 2048,
        "eval_batches": 1024,
        "log_every": 256,
    },
    "scale32768": {
        **COMMON_RUN_ARGS,
        "max_steps": 32768,
        "max_rows": 32768,
        "val_rows": 2048,
        "eval_every": 4096,
        "eval_batches": 2048,
        "log_every": 512,
    },
}
REUSE_VOLUME_PROFILES = frozenset(("scale64", "scale4096", "scale16384", "scale32768"))
REFERENCE_COMPARISONS = {
    "scale32768": {
        "job": "32bf9032",
        "log_path": "/home/carlid/dev/m5-flash-decision/pool/logs/32bf9032.log",
        "profile": "scale16384",
        "steps": 16384,
        "reference_log_every": 256,
        "shared_multiple": 512,
        "max_abs_nll_delta": 0.002,
    },
}

REAL_APP_TEMPLATE = r'''
import hashlib
import os
import subprocess
import sys

import modal

app = modal.App(__APP_NAME__)
cuda_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "cmake")
)
volume = modal.Volume.from_name(__VOLUME_NAME__, create_if_missing=False)
VOLUME_MOUNT = __VOLUME_MOUNT__
RUN_TAG = __RUN_TAG__
INPUT_MANIFEST = __INPUT_MANIFEST__


def file_identity(path):
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


@app.function(image=cuda_image, gpu=__GPU__, timeout=__TIMEOUT__, cpu=4.0, memory=16384,
              volumes={VOLUME_MOUNT: volume})
def run_experiment(command: str, files_blob: bytes) -> int:
    import gzip
    import json
    import pickle
    import shutil
    import time

    if not RUN_TAG or os.path.basename(RUN_TAG) != RUN_TAG or RUN_TAG in (".", ".."):
        raise RuntimeError("unsafe run tag")
    files = pickle.loads(gzip.decompress(files_blob))
    workdir = "/root/work"
    os.makedirs(workdir, exist_ok=True)
    for path, content in files.items():
        full = os.path.join(workdir, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as handle:
            handle.write(content)

    total_bytes = 0
    mount_root = os.path.realpath(VOLUME_MOUNT)
    for rel, expected in INPUT_MANIFEST.items():
        full = os.path.realpath(os.path.join(mount_root, rel))
        if not full.startswith(mount_root + os.sep) or not os.path.isfile(full):
            raise RuntimeError(f"missing or unsafe Raw-LM input: {rel}")
        size, sha = file_identity(full)
        if size != expected["bytes"] or sha != expected["sha256"]:
            raise RuntimeError(f"Raw-LM input identity mismatch: {rel}")
        total_bytes += size
    print(f"INPUT_VERIFY_PASS files={len(INPUT_MANIFEST)} bytes={total_bytes}", flush=True)
    print(f"[modal] workdir: {workdir}", flush=True)
    print(f"[modal] command: {command}", flush=True)
    subprocess.run(["nvidia-smi"], check=False)
    result = subprocess.run(["bash", "-c", command], cwd=workdir)
    print(f"[modal] remote exit code: {result.returncode}", flush=True)
    if result.returncode != 0:
        return result.returncode

    checkpoint = os.path.join(workdir, "checkpoint.bin")
    if not os.path.isfile(checkpoint):
        print("CHECKPOINT_VOLUME_ERROR=checkpoint.bin not found", flush=True)
        return 1
    size, sha = file_identity(checkpoint)
    remote_dir = os.path.join(VOLUME_MOUNT, "runs", RUN_TAG)
    os.makedirs(remote_dir, exist_ok=True)
    shutil.copyfile(checkpoint, os.path.join(remote_dir, "checkpoint.bin"))
    meta = {
        "run_tag": RUN_TAG,
        "size": size,
        "sha256": sha,
        "command": command,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(remote_dir, "meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    volume.commit()
    remote_path = f"runs/{RUN_TAG}/checkpoint.bin"
    print(f"CHECKPOINT_VOLUME_PATH={remote_path}", flush=True)
    print(f"CHECKPOINT_VOLUME_SIZE={size}", flush=True)
    print(f"CHECKPOINT_VOLUME_SHA256={sha}", flush=True)
    return 0


@app.local_entrypoint()
def main():
    import gzip
    import pickle

    files = {}
    for rel in __SEND_FILES__:
        full = os.path.join(__REPO_ROOT__, rel)
        with open(full, "rb") as handle:
            files[rel] = handle.read()
    print(f"[modal] shipping {len(files)} Raw-LM source files", flush=True)
    blob = gzip.compress(pickle.dumps(files))
    code = run_experiment.remote(__COMMAND__, blob)
    print(f"REMOTE_EXIT_CODE={code}", flush=True)
    if isinstance(code, int) and code != 0:
        sys.exit(code)
'''


def build_parser():
    parser = common.build_parser()
    parser.add_argument("--volume", default=DEFAULT_VOLUME)
    parser.add_argument("--upload-pack", action="store_true")
    parser.set_defaults(run_profile="smoke1")
    return parser


def validate_smoke_args(args):
    """Fail locally on any drift from an allowlisted bounded run profile."""
    profile = args.run_profile
    if profile not in RUN_PROFILES:
        raise ValueError(f"unsupported Modal Raw-LM profile: {profile}")
    if getattr(args, "unique_checkpoints", False):
        raise ValueError("legacy Modal profiles do not support --unique-checkpoints")
    if common.has_early_stop_options(args):
        raise ValueError("legacy Modal profiles do not support early-stopping options")
    if (getattr(args, "lr_final", -1.0) != -1.0 or getattr(args, "start_row", 0) != 0
            or getattr(args, "init_global_step", 0) != 0):
        raise ValueError("legacy Modal profiles do not support continuation options")
    if profile in REUSE_VOLUME_PROFILES:
        if args.upload_pack:
            raise ValueError(f"{profile} reuses the existing volume; --upload-pack is forbidden")
        if args.volume != DEFAULT_VOLUME:
            raise ValueError(f"{profile} requires volume {DEFAULT_VOLUME!r}")
    for name, expected in RUN_PROFILES[profile].items():
        actual = getattr(args, name)
        if actual != expected:
            flag = "--" + name.replace("_", "-")
            raise ValueError(f"{profile} requires {flag} {expected!r}; got {actual!r}")


def file_identity(path):
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _remote_path(path):
    if (not path or path.startswith("/") or
            any(part in ("", ".", "..") for part in path.split("/"))):
        raise ValueError(f"unsafe Modal volume path: {path!r}")
    return path


def build_input_manifest(args):
    """Hash local inputs and bind them to the accepted pack metadata."""
    pack = os.path.abspath(args.rawlm_pack)
    vocab = os.path.abspath(args.rawlm_vocab)
    meta_path = os.path.join(pack, "meta.json")
    pack_name = os.path.basename(pack)
    if pack_name != ACCEPTED_PACK_NAME:
        raise ValueError(f"accepted pack basename mismatch: {pack_name}")
    meta_size, meta_sha = file_identity(meta_path)
    if meta_sha != ACCEPTED_PACK_META_SHA256:
        raise ValueError("accepted pack meta.json SHA-256 mismatch")
    with open(meta_path, encoding="utf-8") as handle:
        meta = json.load(handle)
    vocab_name = (os.path.basename(os.path.dirname(vocab)) + "-" +
                  os.path.basename(vocab))
    pack_remote = _remote_path(f"packs/{pack_name}")
    vocab_remote = _remote_path(f"vocab/{vocab_name}")
    entries = []

    def add(local, remote, expected_bytes=None, expected_sha=None):
        size, sha = file_identity(local)
        if expected_bytes is not None and size != int(expected_bytes):
            raise ValueError(f"local input size mismatch: {local}")
        if expected_sha is not None and sha != expected_sha:
            raise ValueError(f"local input SHA-256 mismatch: {local}")
        entries.append({"local": local, "remote": _remote_path(remote),
                        "bytes": size, "sha256": sha})

    add(meta_path, f"{pack_remote}/meta.json", meta_size, meta_sha)
    splits = common.SPLITS[:-1] if args.rawlm_skip_test else common.SPLITS
    for split in splits:
        for suffix in common.PACK_SUFFIXES:
            filename = f"{split}_{suffix}.bin"
            expected = meta["splits"][split]["files"][suffix]
            add(os.path.join(pack, filename), f"{pack_remote}/{filename}",
                expected["bytes"], expected["sha256"])
    if meta["tokenizer_identity"]["vocab_sha256"] != ACCEPTED_VOCAB_SHA256:
        raise ValueError("accepted vocab identity mismatch in pack metadata")
    add(vocab, vocab_remote, expected_sha=ACCEPTED_VOCAB_SHA256)
    if common.is_continuation_profile(args):
        common.validate_continuation_init(args)
        init_spec = common.continuation_init_spec(args)
        add(args.init_from, common.CONTINUATION_REMOTE_INIT,
            init_spec["bytes"], init_spec["sha256"])
    elif common.is_eval_only_profile(args):
        init_spec = common.eval_only_init_spec(args)
        add(args.init_from, common.CONTINUATION_REMOTE_INIT,
            init_spec["bytes"], init_spec["sha256"])
    return entries, pack_remote, vocab_remote


def render_app_source(args, command, app_name, run_tag, entries):
    timeout = max(900, min(9000, int(args.time_budget + 300)))
    remote_manifest = {
        entry["remote"]: {"bytes": entry["bytes"], "sha256": entry["sha256"]}
        for entry in entries
    }
    replacements = {
        "__APP_NAME__": repr(app_name),
        "__GPU__": repr(args.gpu),
        "__TIMEOUT__": repr(timeout),
        "__VOLUME_NAME__": repr(args.volume),
        "__VOLUME_MOUNT__": repr(VOLUME_MOUNT),
        "__RUN_TAG__": repr(run_tag),
        "__INPUT_MANIFEST__": repr(remote_manifest),
        "__COMMAND__": repr(command),
        "__REPO_ROOT__": repr(common.base.REPO_ROOT),
        "__SEND_FILES__": repr(common.SOURCE_FILES),
    }
    for value in replacements.values():
        if any(marker in value for marker in replacements):
            raise ValueError("Modal template placeholder collision")
    source = REAL_APP_TEMPLATE
    for marker, value in replacements.items():
        source = source.replace(marker, value)
    return source


def run_checked(argv, **kwargs):
    print("+ " + shlex.join(argv), flush=True)
    proc = subprocess.run(argv, **kwargs)
    if proc.returncode != 0:
        output = ""
        if kwargs.get("capture_output"):
            output = f"\n{proc.stdout}{proc.stderr}"
        raise RuntimeError(f"command failed ({proc.returncode}): {shlex.join(argv)}{output}")
    return proc


def ensure_volume(name, create):
    proc = run_checked(["modal", "volume", "list", "--json"],
                       capture_output=True, text=True)
    volumes = json.loads(proc.stdout)
    if (not isinstance(volumes, list) or
            any(not isinstance(item, dict) for item in volumes)):
        raise RuntimeError("unexpected modal volume list JSON shape")
    if any(item.get("name") == name for item in volumes):
        return
    if not create:
        raise RuntimeError(f"Modal volume {name!r} is missing; use --upload-pack first")
    run_checked(["modal", "volume", "create", name])


def upload_inputs(args, entries):
    for entry in entries:
        run_checked(["modal", "volume", "put", "--force", args.volume,
                     entry["local"], entry["remote"]])
    total = sum(entry["bytes"] for entry in entries)
    print(f"PACK_UPLOAD_PASS files={len(entries)} bytes={total}", flush=True)


def _marker(lines, name):
    prefix = name + "="
    values = [line[len(prefix):].strip() for line in lines if line.startswith(prefix)]
    return values[-1] if values else None


def _colon_marker(lines, name):
    prefix = name + ":"
    values = [line[len(prefix):].strip() for line in lines if line.startswith(prefix)]
    return values[-1] if values else None


def _read_lengths(pack, split, rows):
    path = os.path.join(pack, f"{split}_lengths.bin")
    with open(path, "rb") as handle:
        data = handle.read(rows * 4)
    if len(data) != rows * 4:
        raise RuntimeError(f"short lengths file for {split}: {path}")
    return struct.unpack(f"<{rows}i", data)


def expected_run_positions(args, actual_steps=None):
    """Compute coverage independently from lengths and the explicit cursor."""
    steps = args.max_steps if actual_steps is None else actual_steps
    if isinstance(steps, bool) or not isinstance(steps, int) \
            or steps < 0 or steps > args.max_steps:
        raise ValueError(f"invalid actual step count: {steps!r}")
    if actual_steps is not None and not common.is_early_stop(args) \
            and steps != args.max_steps:
        raise ValueError("partial actual-step override requires early stopping")
    train = _read_lengths(args.rawlm_pack, "train", args.max_rows)
    val = _read_lengths(args.rawlm_pack, "val", args.val_rows)
    row_count = len(train)
    start_row = getattr(args, "start_row", 0)
    if start_row < 0 or start_row >= row_count:
        raise ValueError("start-row is outside the row-limited train split")
    train_positions = 0
    if start_row > 0:
        if args.max_steps <= 0:
            raise ValueError("start-row continuation requires max-steps > 0")
        end_row = start_row + steps * args.batch_size
        if end_row > row_count:
            raise ValueError("start-row continuation would wrap the row-limited train split")
        if common.is_continuation_profile(args) and actual_steps is None \
                and end_row != row_count:
            raise ValueError("continuation must consume the remaining rows exactly once")
        cursor = start_row
        for _step in range(steps):
            for offset in range(args.batch_size):
                length = train[cursor + offset]
                if length >= 2:
                    train_positions += length - 1
            cursor += args.batch_size
    else:
        # Incumbent from-scratch profiles retain their original wrap semantics.
        cursor = 0
        for _step in range(steps):
            for offset in range(args.batch_size):
                length = train[(cursor + offset) % row_count]
                if length >= 2:
                    train_positions += length - 1
            cursor = (cursor + args.batch_size) % row_count
    val_positions = sum(length - 1 for length in val if length >= 2)
    return train_positions, val_positions


def _float32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def expected_continuation_lr_markers(args, actual_steps=None):
    """Independently render the pinned trainer's float32 LR audit markers."""
    steps = args.max_steps if actual_steps is None else actual_steps
    if isinstance(steps, bool) or not isinstance(steps, int) \
            or steps < 0 or steps > args.max_steps:
        raise ValueError(f"invalid actual step count: {steps!r}")
    if actual_steps is not None and not common.is_early_stop(args) \
            and steps != args.max_steps:
        raise ValueError("partial actual-step override requires early stopping")
    initial = _float32(args.lr)
    final = _float32(args.lr_final)
    log_steps = sorted(set([1] + list(range(
        args.log_every, steps + 1, args.log_every))))
    markers = []
    for logged_step in log_steps:
        step = logged_step - 1
        if final < 0.0 or step == 0:
            value = initial
        elif step == args.max_steps - 1:
            value = final
        else:
            decay_steps = args.max_steps
            progress = (1.0 if decay_steps <= 1 else
                        float(step) / float(decay_steps - 1))
            final_ratio = final / initial
            envelope = 0.5 * (1.0 + math.cos(3.14159265358979323846 * progress))
            factor = final_ratio + (1.0 - final_ratio) * envelope
            value = _float32(initial * factor)
        markers.append(f"lr_step {logged_step}: lr={format(value, '.9g')}")
    schedule = (f"lr_schedule: lr={format(initial, '.9g')} "
                f"lr_final={format(final, '.9g')} warmup=0 "
                f"max_steps={args.max_steps}")
    return schedule, markers


def validate_run_log(lines, args, expected_train_positions, expected_val_positions,
                     early_details=None):
    """Reject partial, wrong-coverage, or otherwise invalid success logs."""
    def integer(name):
        text = _colon_marker(lines, name)
        try:
            return int(text)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"missing or invalid integer marker {name}") from error

    def finite(name):
        text = _colon_marker(lines, name)
        try:
            value = float(text)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"missing or invalid float marker {name}") from error
        if not math.isfinite(value):
            raise RuntimeError(f"nonfinite marker {name}")
        return value

    if common.is_early_stop(args):
        if early_details is None:
            early_details = common.early_stop_log_details(lines, args)
        actual_steps = early_details["actual_steps"]
    else:
        if early_details is not None:
            raise RuntimeError("legacy run received early-stop details")
        actual_steps = args.max_steps

    if common.is_continuation_profile(args):
        init_spec = common.continuation_init_spec(args)
        expected_init = (f"init: warm-start checkpoint={common.CONTINUATION_REMOTE_INIT} "
                         f"saved_step={init_spec['local_step']}")
        init_markers = [line for line in lines if line.startswith("init:")]
        if init_markers != [expected_init]:
            raise RuntimeError("run did not report the exact pinned warm-start initialization")
        if getattr(args, "init_global_step", 0) > 0:
            expected_markers = (
                ("init_global_step:", f"init_global_step: {init_spec['global_step']}"),
                ("init_local_step:", f"init_local_step: {init_spec['local_step']}"),
                ("cursor_end:", f"cursor_end: {args.start_row + actual_steps * args.batch_size}"),
                ("global_step_end:", f"global_step_end: {init_spec['global_step'] + actual_steps}"),
            )
            for prefix, expected in expected_markers:
                markers = [line for line in lines if line.startswith(prefix)]
                if markers != [expected]:
                    raise RuntimeError(f"run global/local cursor marker mismatch: {prefix}")
        elif any(line.startswith(("init_global_step:", "init_local_step:",
                                  "cursor_end:", "global_step_end:")) for line in lines):
            raise RuntimeError("legacy continuation reported unexpected global cursor markers")
    elif _colon_marker(lines, "init") != f"from-scratch seed={args.seed}":
        raise RuntimeError("run did not report the required from-scratch initialization")
    data = _colon_marker(lines, "data") or ""
    match = re.fullmatch(r"train_rows=(\d+) val_rows=(\d+) train_tokens=(\d+)", data)
    if not match or int(match[1]) != args.max_rows or int(match[2]) != args.val_rows:
        raise RuntimeError(f"run data rows do not match {args.run_profile}: {data!r}")
    if integer("num_steps") != actual_steps:
        raise RuntimeError(f"incomplete run: expected {actual_steps} steps")

    expected_log_steps = sorted(set([1] + list(range(
        args.log_every, actual_steps + 1, args.log_every))))
    if common.is_continuation_profile(args):
        cursor_markers = [line for line in lines if line.startswith("cursor_start:")]
        if cursor_markers != [f"cursor_start: {args.start_row}"]:
            raise RuntimeError("run did not report the exact pinned continuation cursor")
        schedule, expected_lr_markers = expected_continuation_lr_markers(args, actual_steps)
        schedule_markers = [line for line in lines if line.startswith("lr_schedule:")]
        if schedule_markers != [schedule]:
            raise RuntimeError("run LR schedule header does not match the pinned profile")
        actual_lr_markers = [line for line in lines if line.startswith("lr_step ")]
        if actual_lr_markers != expected_lr_markers:
            raise RuntimeError("run LR step markers do not match the pinned float32 schedule")
    actual_log_steps = []
    elapsed_values = []
    for line in lines:
        match = re.match(
            r"step: (\d+) train_lm_nll: (\S+) predicted_positions: (\d+) elapsed_sec: (\S+)",
            line)
        if not match:
            continue
        step = int(match[1])
        nll = float(match[2])
        positions = int(match[3])
        elapsed = float(match[4])
        if not math.isfinite(nll) or not math.isfinite(elapsed) or positions <= 0 or elapsed <= 0:
            raise RuntimeError(f"invalid step log at {step}")
        actual_log_steps.append(step)
        elapsed_values.append(elapsed)
    if actual_log_steps != expected_log_steps:
        raise RuntimeError("step log sequence does not match the profile log-every schedule")
    if any(later <= earlier for earlier, later in zip(elapsed_values, elapsed_values[1:])):
        raise RuntimeError("step elapsed_sec is not strictly increasing")

    expected_evals = list(range(args.eval_every, actual_steps + 1, args.eval_every)) \
        if args.eval_every > 0 else []
    actual_evals = []
    for line in lines:
        match = re.match(r"eval_step: (\d+) val_lm_nll: (\S+)", line)
        if match:
            if not math.isfinite(float(match[2])):
                raise RuntimeError(f"nonfinite eval at {match[1]}")
            actual_evals.append(int(match[1]))
    if actual_evals != expected_evals:
        raise RuntimeError(f"eval schedule mismatch: expected {expected_evals}, got {actual_evals}")

    if integer("train_predicted_positions") != expected_train_positions:
        raise RuntimeError("train predicted-position coverage mismatch")
    if integer("val_predicted_positions") != expected_val_positions:
        raise RuntimeError("val predicted-position coverage mismatch")
    finite("train_lm_nll")
    finite("val_lm_nll")
    peak = finite("peak_vram_mb")
    if peak <= 0 or peak > args.vram_cap_mb or integer("vram_samples") <= 0:
        raise RuntimeError("invalid VRAM evidence")
    if _marker(lines, "REMOTE_EXIT_CODE") != "0":
        raise RuntimeError("remote exit marker is not zero")
    marker = (f"RUN_LOG_VERIFY_PASS profile={args.run_profile} steps={actual_steps} "
              f"train_positions={expected_train_positions} val_positions={expected_val_positions} "
              f"evals={len(actual_evals)}")
    if early_details is not None:
        marker += (f" max_steps={args.max_steps} "
                   f"stop_reason={early_details['stop_reason']}")
    print(marker, flush=True)


def _training_step_records(lines):
    records = {}
    pattern = re.compile(
        r"step: (\d+) train_lm_nll: (\S+) predicted_positions: (\d+) elapsed_sec: (\S+)")
    for line in lines:
        match = pattern.fullmatch(line)
        if not match:
            continue
        step = int(match[1])
        if step in records:
            raise RuntimeError(f"duplicate training log at step {step}")
        nll = float(match[2])
        positions = int(match[3])
        elapsed = float(match[4])
        if not math.isfinite(nll) or not math.isfinite(elapsed) or positions <= 0 or elapsed <= 0:
            raise RuntimeError(f"invalid reference training log at step {step}")
        records[step] = (nll, positions)
    return records


def validate_reference_comparison(lines, reference_lines, args):
    """Enforce the predeclared shared-step drift bound before checkpoint PASS."""
    spec = REFERENCE_COMPARISONS.get(args.run_profile)
    if spec is None:
        return None
    if _colon_marker(reference_lines, "num_steps") != str(spec["steps"]):
        raise RuntimeError("reference comparison log is incomplete")
    if _marker(reference_lines, "REMOTE_EXIT_CODE") != "0":
        raise RuntimeError("reference comparison log did not exit zero")
    pass_prefix = f"RUN_LOG_VERIFY_PASS profile={spec['profile']} "
    if not any(line.startswith(pass_prefix) for line in reference_lines):
        raise RuntimeError("reference comparison log lacks its verified-run marker")

    current = _training_step_records(lines)
    reference = _training_step_records(reference_lines)
    expected_reference_steps = sorted(set([1] + list(range(
        spec["reference_log_every"], spec["steps"] + 1, spec["reference_log_every"]))))
    if sorted(reference) != expected_reference_steps:
        raise RuntimeError("reference comparison log schedule mismatch")
    shared_steps = sorted(set([1] + list(range(
        spec["shared_multiple"], spec["steps"] + 1, spec["shared_multiple"]))))
    deltas = {}
    for step in shared_steps:
        if step not in current or step not in reference:
            raise RuntimeError(f"reference comparison missing shared step {step}")
        current_nll, current_positions = current[step]
        reference_nll, reference_positions = reference[step]
        if current_positions != reference_positions:
            raise RuntimeError(
                f"REFERENCE_COMPARE_ISSUES step={step} position mismatch "
                f"current={current_positions} reference={reference_positions}")
        delta = current_nll - reference_nll
        if abs(delta) > spec["max_abs_nll_delta"]:
            raise RuntimeError(
                f"REFERENCE_COMPARE_ISSUES step={step} abs_dnll={abs(delta):.9g} "
                f"limit={spec['max_abs_nll_delta']}")
        deltas[step] = delta
    max_step = max(deltas, key=lambda step: abs(deltas[step]))
    print(f"REFERENCE_COMPARE_PASS job={spec['job']} shared_steps={len(deltas)} "
          f"max_abs_dnll={abs(deltas[max_step]):.9g} max_step={max_step}", flush=True)
    return deltas


def download_checkpoint(args, remote_path, expected_size, expected_sha):
    if os.path.exists(args.checkpoint_out) or os.path.islink(args.checkpoint_out):
        raise RuntimeError(f"checkpoint target already exists: {args.checkpoint_out}")
    with tempfile.TemporaryDirectory(prefix="rawlm-modal-checkpoint-") as tmpdir:
        run_checked(["modal", "volume", "get", args.volume, remote_path, tmpdir],
                    capture_output=True, text=True)
        matches = []
        for root, _dirs, files in os.walk(tmpdir):
            for filename in files:
                if filename == "checkpoint.bin":
                    matches.append(os.path.join(root, filename))
        if len(matches) != 1:
            raise RuntimeError(f"checkpoint download produced {len(matches)} files")
        size, sha = file_identity(matches[0])
        if size != expected_size or sha != expected_sha:
            raise RuntimeError("downloaded checkpoint identity mismatch")
        out_dir = os.path.dirname(os.path.abspath(args.checkpoint_out))
        os.makedirs(out_dir, mode=0o700, exist_ok=True)
        descriptor = os.open(args.checkpoint_out,
                             os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with open(matches[0], "rb") as source, os.fdopen(descriptor, "wb") as target:
            shutil.copyfileobj(source, target)
        os.chmod(args.checkpoint_out, 0o600)
    final_size, final_sha = file_identity(args.checkpoint_out)
    final_mode = stat.S_IMODE(os.lstat(args.checkpoint_out).st_mode)
    if final_size != expected_size or final_sha != expected_sha or final_mode != 0o600:
        raise RuntimeError("local checkpoint verification failed")
    print(f"CHECKPOINT_DOWNLOAD_PASS path={args.checkpoint_out} "
          f"bytes={final_size} sha256={final_sha}", flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test_only or args.shape_probe_only:
        parser.error("the Modal volume runner requires real-pack mode")
    try:
        common.validate_inputs(args)
        validate_smoke_args(args)
    except ValueError as error:
        parser.error(str(error))
    if args.gpu.upper() != "L4":
        parser.error("the real-pack Modal smoke requires --gpu L4")
    if not args.checkpoint_out:
        parser.error("real-pack Modal mode requires --checkpoint-out")
    if args.init_from:
        parser.error("the real-pack Modal smoke does not support --init-from")
    if args.init_global_step:
        parser.error("the real-pack Modal smoke does not support --init-global-step")
    if ((args.run_tag and not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_tag)) or
            args.run_tag in (".", "..")):
        parser.error("unsafe --run-tag; use letters, digits, dot, underscore, or dash")
    if os.path.exists(args.checkpoint_out) or os.path.islink(args.checkpoint_out):
        parser.error(f"checkpoint target already exists: {args.checkpoint_out}")

    app_file = None
    try:
        entries, pack_remote, vocab_remote = build_input_manifest(args)
        run_tag = args.run_tag or uuid.uuid4().hex[:12]
        app_name = "m5-rawlm-real-" + uuid.uuid4().hex[:8]
        command = common.build_run_command(
            args,
            data_path=f"{VOLUME_MOUNT}/{pack_remote}",
            vocab_path=f"{VOLUME_MOUNT}/{vocab_remote}",
        )
        app_source = render_app_source(args, command, app_name, run_tag, entries)
        compile(app_source, "<rawlm-modal-real>", "exec")
        ensure_volume(args.volume, create=args.upload_pack)
        if args.upload_pack:
            upload_inputs(args, entries)
        remote_path = f"runs/{run_tag}/checkpoint.bin"
        print(f"RAWLM_MODAL_VOLUME={args.volume}", flush=True)
        print(f"RAWLM_MODAL_RUN_TAG={run_tag}", flush=True)
        print(f"RAWLM_MODAL_CHECKPOINT_PATH={remote_path}", flush=True)
        print(f"GPU: {args.gpu}", flush=True)
        print(f"command: {command}", flush=True)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as handle:
            handle.write(app_source)
            app_file = handle.name
        proc = subprocess.Popen(["modal", "run", app_file],
                                cwd=common.base.REPO_ROOT,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                text=True)
        assert proc.stdout is not None
        lines = []
        for line in proc.stdout:
            lines.append(line.rstrip("\n"))
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()
        if rc != 0:
            return rc
        expected_train, expected_val = expected_run_positions(args)
        validate_run_log(lines, args, expected_train, expected_val)
        reference_spec = REFERENCE_COMPARISONS.get(args.run_profile)
        if reference_spec is not None:
            with open(reference_spec["log_path"], encoding="utf-8") as handle:
                reference_lines = [line.rstrip("\n") for line in handle]
            validate_reference_comparison(lines, reference_lines, args)
        if _marker(lines, "CHECKPOINT_VOLUME_PATH") != remote_path:
            raise RuntimeError("checkpoint volume path marker is missing or unexpected")
        size_text = _marker(lines, "CHECKPOINT_VOLUME_SIZE")
        sha = _marker(lines, "CHECKPOINT_VOLUME_SHA256")
        if size_text is None or sha is None or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise RuntimeError("checkpoint size/SHA markers are missing or invalid")
        download_checkpoint(args, remote_path, int(size_text), sha)
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"RAWLM_MODAL_ERROR: {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        if app_file is not None:
            os.unlink(app_file)


if __name__ == "__main__":
    sys.exit(main())
