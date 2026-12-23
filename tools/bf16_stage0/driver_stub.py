#!/usr/bin/env python3
"""Test-only build/train/nvidia-smi stub. Never used for real training evidence."""

import fcntl
import json
import os
from pathlib import Path
import re
import stat
import sys
import time

IDENTITY = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874"
METRICS = {
    "fp32": {"val_nll": "0.500000", "val_brier": "0.250000", "val_kl": "0.125000",
             "val_acc": "0.750000", "val_ece": "0.050000"},
    "bf16": {"val_nll": "0.600000", "val_brier": "0.260000", "val_kl": "0.135000",
             "val_acc": "0.700000", "val_ece": "0.060000"},
}


def behavior():
    return json.loads(os.environ.get("STUB_BEHAVIOR", "{}"))


def log(event, **fields):
    path = Path(os.environ["STUB_LOG"])
    with open(path, "a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps({"event": event, **fields}, sort_keys=True) + "\n")
        handle.flush()
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def arg(argv, name):
    return argv[argv.index(name) + 1]


def build(role):
    precision = role.split("-", 1)[1]
    log("build_start", precision=precision, pid=os.getpid())
    config = behavior()
    if config.get("build_fail") in {precision, "all"}:
        log("build_end", precision=precision, returncode=9)
        return 9
    if config.get("build_sleep"):
        time.sleep(float(config["build_sleep"]))
    if config.get("mutate_fp32_during_bf16_build") and precision == "bf16":
        with open(os.environ["STUB_TRAIN_FP32"], "ab") as handle:
            handle.write(b"mutated by second build\n")
    log("build_end", precision=precision, returncode=0)
    return 0


def nvidia_smi():
    config = behavior()
    log("uuid_call", pid=os.getpid())
    if config.get("uuid_fail"):
        return 1
    if config.get("uuid_malformed"):
        print("GPU-A\nGPU-B")
        return 0
    uuid_path = Path(os.environ["STUB_UUID_FILE"])
    uuid = uuid_path.read_text().strip() if uuid_path.exists() else "GPU-A"
    change_file = Path(os.environ["STUB_UUID_CHANGE_FILE"])
    if change_file.exists():
        uuid = "GPU-B"
    print(uuid)
    return 0


def write_checkpoint(path, precision, repeat, config):
    size = 12071516
    if config.get("bad_checkpoint_size"):
        size -= 1
    value = 70 if precision == "fp32" else 66
    if config.get("checkpoint_mismatch") == precision and repeat >= 2:
        value += 1
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(bytes([value]))
        handle.truncate(size)
    if config.get("bad_checkpoint_mode"):
        os.chmod(path, 0o644)
    if config.get("extra_output"):
        (path.parent / "unknown.bin").write_bytes(b"unknown")


def train(role, argv):
    config = behavior()
    has_dtype_flag = "--compute-dtype" in argv
    precision = arg(argv, "--compute-dtype") if has_dtype_flag else "fp32"
    expected_precision = role.split("-", 1)[1]
    if precision != expected_precision:
        return 90
    output = Path(arg(argv, "--output"))
    match = re.fullmatch(r"repeat-(\d+)-(fp32|bf16)\.bin", output.name)
    if not match or match.group(2) != precision:
        return 91
    repeat = int(match.group(1))
    lock_path = Path(os.environ["STUB_LOCK"])
    lock_handle = open(lock_path, "w")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("overlap", repeat=repeat, precision=precision, pid=os.getpid())
        return 92
    log("train_start", repeat=repeat, precision=precision, pid=os.getpid(),
        ppid=os.getppid(), argv=argv)
    records = Path(os.environ["STUB_RECORDS_DIR"])
    for previous in range(repeat):
        record = records / f"repeat-{previous}.json"
        if not record.is_file() or stat.S_IMODE(record.stat().st_mode) != 0o600:
            log("incremental_violation", repeat=repeat, missing=str(record))
            return 93
    if config.get("train_sleep"):
        time.sleep(float(config["train_sleep"]))
    if config.get("oom"):
        print("CUDA out of memory")
        return 10
    if config.get("preempt"):
        print("preempted by scheduler")
        return 11
    if config.get("nonzero"):
        return 12
    if not config.get("missing_checkpoint"):
        write_checkpoint(output, precision, repeat, config)
    if config.get("uuid_change_after_repeat") == repeat:
        Path(os.environ["STUB_UUID_CHANGE_FILE"]).write_text("change")
    if config.get("data_change_after_repeat") == repeat:
        changed = Path(arg(argv, "--data")) / "train_tokens.bin"
        changed.write_bytes(b"changed during stub process")
        os.chmod(changed, 0o600)

    metrics = dict(METRICS[precision])
    if config.get("metric_mismatch") == precision and repeat >= 2:
        metrics["val_nll"] = "0.501000" if precision == "fp32" else "0.601000"
    if config.get("nonfinite_metric"):
        metrics["val_nll"] = "nan"
    steps = 199 if config.get("bad_steps") else 200
    val_examples = 2512 if config.get("bad_val") else 2513
    params = 3017856
    if config.get("bad_params"):
        params = 3017855
    if config.get("bad_params_trailing"):
        params = 30178567
    identity = "0" * 64 if config.get("init_identity_change") == precision else IDENTITY
    print("role_image_sha256: " + "1" * 64)
    print("vocab_sha256: " + "2" * 64)
    if has_dtype_flag or config.get("force_dtype_marker"):
        marker_precision = precision
        if config.get("dtype_marker_mismatch"):
            marker_precision = "bf16" if precision == "fp32" else "fp32"
        print(f"compute_dtype: {marker_precision}")
    print(f"model: d_model=128 params={params} device=stub")
    print(f"init_from: {arg(argv, '--init-from')}")
    print(f"init_from_identity: {identity}")
    saved = output if not config.get("wrong_output_marker") else output.with_name("wrong.bin")
    if not config.get("missing_output_marker"):
        print(f"saved checkpoint to {saved}")
    print("---")
    for name, value in metrics.items():
        if config.get("missing_marker") != name:
            print(f"{name}: {value}")
    print("latency_ms: 1.000")
    print("training_seconds: 0.1")
    print("total_seconds: 0.1")
    if config.get("missing_marker") != "num_steps":
        print(f"num_steps: {steps}")
    if config.get("duplicate_marker"):
        print(f"num_steps: {steps}")
    print(f"val_examples: {val_examples}")
    print("device: stub")
    log("train_end", repeat=repeat, precision=precision, pid=os.getpid(), returncode=0)
    return 0


def main():
    role = Path(sys.argv[0]).name
    if role.startswith("build-"):
        return build(role)
    if role == "nvidia-smi":
        return nvidia_smi()
    if role.startswith("train-"):
        return train(role, sys.argv[1:])
    return 99


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
