"""Independent actual-coverage and checkpoint gates for B-best early stop."""

import array
import hashlib
import math
import os
from pathlib import Path
import re
import stat
import sys

import rawlm_colab_run as runner
import rawlm_modal_volume as volume


def sha_file(path):
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def mode(path):
    return stat.S_IMODE(Path(path).lstat().st_mode)


def _one(lines, prefix, pattern, label):
    found = []
    for line in lines:
        if not line.startswith(prefix):
            continue
        match = pattern.fullmatch(line)
        if not match:
            raise RuntimeError(f"malformed {label}: {line!r}")
        found.append(match)
    if len(found) != 1:
        raise RuntimeError(f"expected one {label}, got {len(found)}")
    return found[0]


def _positions(lengths):
    return sum(length - 1 for length in lengths if length >= 2)


def validate_actual_coverage(lines, args, train_lengths, val_lengths,
                             expected_train, expected_val, *, checkpoint_count=None):
    """Recompute contiguous actual coverage and every logged position."""
    details = runner.early_stop_log_details(lines, args)
    actual = details["actual_steps"]
    if actual <= 0 or actual % args.eval_every != 0:
        raise RuntimeError("strict early-stop coverage requires a positive eval-aligned stop")
    if len(train_lengths) != args.max_rows or len(val_lengths) != args.val_rows:
        raise RuntimeError("length fixture does not match the pinned row limits")
    start = args.start_row
    end = start + actual * args.batch_size
    if end > len(train_lengths) or end > args.max_rows:
        raise RuntimeError("actual early-stop coverage wraps or exceeds the train split")
    independent_train = _positions(train_lengths[start:end])
    independent_val = _positions(val_lengths)
    if independent_train != expected_train or independent_val != expected_val:
        raise RuntimeError("independent actual train/val position mismatch")
    calculated = volume.expected_run_positions(args, actual)
    if calculated != (expected_train, expected_val):
        raise RuntimeError("runner actual-position calculation mismatch")

    train_marker = _one(lines, "train_predicted_positions: ",
                        re.compile(r"train_predicted_positions: (\d+)"), "train positions")
    val_marker = _one(lines, "val_predicted_positions: ",
                      re.compile(r"val_predicted_positions: (\d+)"), "val positions")
    if int(train_marker.group(1)) != independent_train \
            or int(val_marker.group(1)) != independent_val:
        raise RuntimeError("logged actual train/val position mismatch")

    step_re = re.compile(
        r"step: (\d+) train_lm_nll: (\S+) predicted_positions: (\d+) elapsed_sec: (\S+)")
    step_rows = []
    for line in lines:
        if not line.startswith("step: "):
            continue
        match = step_re.fullmatch(line)
        if not match:
            raise RuntimeError(f"malformed training step marker: {line!r}")
        step_rows.append(match.groups())
    expected_log_steps = sorted(set([1] + list(range(
        args.log_every, actual + 1, args.log_every))))
    if [int(row[0]) for row in step_rows] != expected_log_steps:
        raise RuntimeError("actual training log schedule has a gap")
    previous_elapsed = 0.0
    for step_text, nll_text, positions_text, elapsed_text in step_rows:
        step = int(step_text)
        row_start = start + (step - 1) * args.batch_size
        row_end = row_start + args.batch_size
        if row_end > end:
            raise RuntimeError(f"logged step {step} exceeds actual contiguous coverage")
        expected_positions = _positions(train_lengths[row_start:row_end])
        nll = float(nll_text)
        elapsed = float(elapsed_text)
        if int(positions_text) != expected_positions \
                or not math.isfinite(nll) or not math.isfinite(elapsed) \
                or elapsed <= previous_elapsed:
            raise RuntimeError(f"wrong logged train position/timing at step {step}")
        previous_elapsed = elapsed

    schedule, expected_lr = volume.expected_continuation_lr_markers(args, actual)
    if [line for line in lines if line.startswith("lr_schedule:")] != [schedule] \
            or [line for line in lines if line.startswith("lr_step ")] != expected_lr:
        raise RuntimeError("actual LR schedule marker mismatch")
    if args.run_profile == runner.B_BEST_PROFILE:
        constant = format(volume._float32(args.lr), ".9g")
        if args.lr != 3e-5 or args.lr_final != -1.0 \
                or any(not line.endswith("lr=" + constant) for line in expected_lr):
            raise RuntimeError("B-best constant LR gate mismatch")

    evals = details["evals"]
    trends = []
    for line in lines:
        if not line.startswith("EVAL_TREND "):
            continue
        match = re.fullmatch(r"EVAL_TREND step=(\d+) val_lm_nll=(\S+)", line)
        if not match:
            raise RuntimeError(f"malformed eval trend: {line!r}")
        trends.append((int(match.group(1)), float(match.group(2))))
    if trends != evals:
        raise RuntimeError("eval trend identity mismatch")
    uptick_re = re.compile(
        r"EVAL_UPTICK step=(\d+) previous_step=(\d+) previous_nll=(\S+) "
        r"current_nll=(\S+) delta_nll=(\S+)")
    actual_upticks = []
    for line in lines:
        if not line.startswith("EVAL_UPTICK "):
            continue
        match = uptick_re.fullmatch(line)
        if not match:
            raise RuntimeError(f"malformed eval uptick: {line!r}")
        actual_upticks.append(match.groups())
    expected_upticks = [
        (step, previous_step, previous, current, current - previous)
        for (previous_step, previous), (step, current) in zip(evals, evals[1:])
        if current > previous
    ]
    if len(actual_upticks) != len(expected_upticks):
        raise RuntimeError("eval uptick count mismatch")
    for uptick_actual, uptick_expected in zip(actual_upticks, expected_upticks):
        if (int(uptick_actual[0]), int(uptick_actual[1])) != uptick_expected[:2] \
                or tuple(float(value) for value in uptick_actual[2:]) != uptick_expected[2:]:
            raise RuntimeError("eval uptick identity mismatch")

    run_marker = (
        f"RUN_LOG_VERIFY_PASS profile={args.run_profile} steps={actual} "
        f"train_positions={expected_train} val_positions={expected_val} "
        f"evals={len(evals)} max_steps={args.max_steps} "
        f"stop_reason={details['stop_reason']}")
    if _one(lines, "RUN_LOG_VERIFY_PASS ",
            re.compile(r"RUN_LOG_VERIFY_PASS .+"), "run-log PASS").group(0) != run_marker:
        raise RuntimeError("strict actual RUN_LOG_VERIFY_PASS marker mismatch")
    repeat_marker = (f"REPEAT_COMPARE_SKIP profile={args.run_profile} "
                     "reason=warm-start-init-and-row-cursor local_steps_restart_at=0")
    if _one(lines, "REPEAT_COMPARE_SKIP ",
            re.compile(r"REPEAT_COMPARE_SKIP .+"), "repeat skip").group(0) != repeat_marker:
        raise RuntimeError("strict repeat-skip marker mismatch")
    if checkpoint_count is not None:
        strict_marker = (
            f"RAWLM_STRICT_RUN_VERIFY_PASS profile={args.run_profile} run_tag={args.run_tag} "
            f"steps={actual} train_positions={expected_train} val_positions={expected_val} "
            f"checkpoints={checkpoint_count} reference_jobs=0 max_steps={args.max_steps} "
            f"stop_reason={details['stop_reason']}")
        if _one(lines, "RAWLM_STRICT_RUN_VERIFY_PASS ",
                re.compile(r"RAWLM_STRICT_RUN_VERIFY_PASS .+"), "strict run PASS").group(0) \
                != strict_marker:
            raise RuntimeError("strict actual run PASS marker mismatch")

    return {
        "actual_steps": actual,
        "stop_reason": details["stop_reason"],
        "stop_global_step": details["stop_global_step"],
        "train_positions": independent_train,
        "val_positions": independent_val,
        "rows": [start, end - 1],
        "global_step_start": args.init_global_step,
        "global_step_end": details["stop_global_step"],
        "cursor_start": details["cursor_start"],
        "cursor_end": details["cursor_end"],
        "evals": evals,
        "upticks": len(actual_upticks),
        "best_val_nll": details["best"]["val_lm_nll"],
        "final_val_nll": details["final_val_nll"],
        "early_stop": details,
        "lr_schedule": schedule,
        "lr_markers": expected_lr,
        "per_logged_step_exact": True,
    }


def validate_checkpoint_artifacts(lines, args, details, records, expected_steps,
                                  artifact, init_path):
    """Verify actual CKPT identity/mode/header and derive future-init eligibility."""
    artifact = Path(artifact)
    if not artifact.is_dir() or artifact.is_symlink() or mode(artifact) != 0o700:
        raise RuntimeError("artifact root mode/identity mismatch")
    if set(os.listdir(artifact)) != set(records) or set(records) != set(expected_steps):
        raise RuntimeError("actual early-stop artifact file set mismatch")

    download_re = re.compile(
        r"CHECKPOINT_DOWNLOAD_PASS name=(\S+) path=(\S+) bytes=(\d+) "
        r"sha256=([0-9a-f]{64}) step=(\d+) mode=([0-9]{4})")
    downloads = {}
    for line in lines:
        if not line.startswith("CHECKPOINT_DOWNLOAD_PASS "):
            continue
        match = download_re.fullmatch(line)
        if not match:
            raise RuntimeError(f"malformed checkpoint download marker: {line!r}")
        name = match.group(1)
        if name in downloads:
            raise RuntimeError(f"duplicate checkpoint download marker: {name}")
        downloads[name] = match.groups()
    if set(downloads) != set(records):
        raise RuntimeError("checkpoint download marker set mismatch")

    checkpoint_report = []
    for name, (remote_size, remote_sha) in sorted(records.items()):
        path = artifact / name
        if not path.is_file() or path.is_symlink() or mode(path) != 0o600:
            raise RuntimeError(f"checkpoint regular/mode gate failed: {name}")
        size, digest = sha_file(path)
        if size != remote_size or size != runner.CHECKPOINT_BYTES or digest != remote_sha:
            raise RuntimeError(f"checkpoint remote/local identity gate failed: {name}")
        expected_step = expected_steps[name]
        runner.verify_checkpoint_header(path, args, expected_step)
        marker = downloads[name]
        if marker[1] != str(path) or int(marker[2]) != size or marker[3] != digest \
                or int(marker[4]) != expected_step or marker[5] != "0600":
            raise RuntimeError(f"checkpoint download identity gate failed: {name}")
        payload = path.read_bytes()[runner.CHECKPOINT_HEADER.size:]
        values = array.array("f")
        values.frombytes(payload)
        if sys.byteorder != "little":
            values.byteswap()
        if len(values) != runner.CHECKPOINT_NUM_PARAMS \
                or any(not math.isfinite(value) for value in values):
            raise RuntimeError(f"checkpoint finite FP32 gate failed: {name}")
        if name == "checkpoint-best.bin":
            global_step = details["best"]["global_step"]
            new_local_step = details["best"]["new_local_step"]
        else:
            global_step = args.init_global_step + expected_step
            new_local_step = expected_step
        checkpoint_report.append({
            "name": name, "path": str(path), "bytes": size, "sha256": digest,
            "mode": "0600", "local_step": expected_step,
            "new_local_step": new_local_step, "global_step": global_step,
            "finite_fp32": len(values),
        })

    verify_marker = (f"CHECKPOINTS_VERIFY_PASS files={len(records)} "
                     f"bytes={sum(size for size, _sha in records.values())}")
    if _one(lines, "CHECKPOINTS_VERIFY_PASS ",
            re.compile(r"CHECKPOINTS_VERIFY_PASS .+"), "checkpoint verify").group(0) \
            != verify_marker:
        raise RuntimeError("checkpoint verify marker mismatch")
    by_name = {record["name"]: record for record in checkpoint_report}
    best = by_name["checkpoint-best.bin"]
    final = by_name["checkpoint.bin"]
    actual = details["actual_steps"]
    if final["local_step"] != actual \
            or final["global_step"] != details["stop_global_step"]:
        raise RuntimeError("final checkpoint stop header/global mismatch")
    if details["best"]["val_lm_nll"] > details["final_val_nll"]:
        raise RuntimeError("best checkpoint is worse than final/stop NLL")

    if details["best"]["origin"] == "init":
        init_size, init_sha = sha_file(init_path)
        if mode(init_path) != 0o600 or best["sha256"] != init_sha \
                or best["local_step"] != details["init_local_step"] \
                or best["global_step"] != details["init_global_step"] \
                or best["new_local_step"] != 0 or init_size != best["bytes"]:
            raise RuntimeError("init-origin best checkpoint identity mismatch")
    else:
        step = details["best"]["new_local_step"]
        if best["local_step"] != step or details["best"]["header_step"] != step:
            raise RuntimeError("run-origin best header mismatch")
        if best["global_step"] != args.init_global_step + step:
            raise RuntimeError("run-origin best global step mismatch")
        periodic = f"checkpoint-step{step:08d}.bin"
        if periodic in by_name and best["sha256"] != by_name[periodic]["sha256"]:
            raise RuntimeError("improving best does not match its periodic checkpoint")

    periodic_final = f"checkpoint-step{actual:08d}.bin"
    if periodic_final in by_name and final["sha256"] != by_name[periodic_final]["sha256"]:
        raise RuntimeError("final/stop checkpoint does not match its periodic checkpoint")
    expected_identity = (details["best"]["origin"] == "run"
                         and details["best"]["new_local_step"] == actual)
    actual_identity = best["sha256"] == final["sha256"]
    if expected_identity and not actual_identity:
        raise RuntimeError("same-step best/final byte identity mismatch")

    return {
        "checkpoints": checkpoint_report,
        "best_final_byte_identity": actual_identity,
        "expected_best_final_byte_identity": expected_identity,
        "future_init": {
            "eligible_path": best["path"],
            "eligible_sha256": best["sha256"],
            "final_checkpoint_eligible": False,
            "rule": "Only checkpoint-best.bin is eligible; never substitute checkpoint.bin.",
        },
    }
