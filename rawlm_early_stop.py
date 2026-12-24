"""Fail-closed validation for Raw-LM early-stop logs and cursor markers."""

import math
import re

UINT64_MAX = (1 << 64) - 1

EVAL_RE = re.compile(r"eval_step: (\d+) val_lm_nll: (\S+)")
STATE_RE = re.compile(
    r"early_stop_eval: step: (\d+) global_step: (\d+) val_lm_nll: (\S+) "
    r"previous_best_val_lm_nll: (\S+) best_val_lm_nll: (\S+) "
    r"consecutive_non_improving: (\d+) improved: ([01])")
STOP_RE = re.compile(
    r"early_stop: reason=([A-Za-z0-9_]+) step: (\d+) global_step: (\d+) "
    r"consecutive_non_improving: (\d+) best_origin: (init|run) "
    r"best_new_local_step: (\d+) best_header_step: (\d+) "
    r"best_global_step: (\d+) best_val_lm_nll: (\S+)")
FINAL_RE = re.compile(
    r"final_checkpoint: (\S+) header_step: (\d+) global_step: (\d+) "
    r"val_lm_nll: (\S+)")
BEST_RES = {
    "update": re.compile(
        r"best_checkpoint: (\S+) origin: (init|run) new_local_step: (\d+) "
        r"header_step: (\d+) global_step: (\d+) val_lm_nll: (\S+)"),
    "init": re.compile(
        r"best_checkpoint_init: (\S+) origin: (init|run) new_local_step: (\d+) "
        r"header_step: (\d+) global_step: (\d+) val_lm_nll: (\S+)"),
    "final": re.compile(
        r"best_checkpoint_final: (\S+) origin: (init|run) new_local_step: (\d+) "
        r"header_step: (\d+) global_step: (\d+) val_lm_nll: (\S+)"),
}
BEST_PREFIXES = {
    "update": "best_checkpoint: ",
    "init": "best_checkpoint_init: ",
    "final": "best_checkpoint_final: ",
}


def _number(text, label, *, allow_infinity=False):
    try:
        value = float(text)
    except ValueError as error:
        raise RuntimeError(f"invalid {label}: {text!r}") from error
    if not math.isfinite(value) and not (allow_infinity and math.isinf(value)):
        raise RuntimeError(f"nonfinite {label}: {text!r}")
    return value


def _one(lines, prefix, pattern, label):
    records = []
    for line in lines:
        if not line.startswith(prefix):
            continue
        match = pattern.fullmatch(line)
        if not match:
            raise RuntimeError(f"malformed {label} marker: {line!r}")
        records.append(match)
    if len(records) != 1:
        raise RuntimeError(f"expected one {label} marker, got {len(records)}")
    return records[0]


def _many(lines, prefix, pattern, label):
    records = []
    for line in lines:
        if not line.startswith(prefix):
            continue
        match = pattern.fullmatch(line)
        if not match:
            raise RuntimeError(f"malformed {label} marker: {line!r}")
        records.append(match)
    return records


def _best_record(match):
    path, origin, new_local, header, global_step, nll = match.groups()
    return {
        "path": path,
        "origin": origin,
        "new_local_step": int(new_local),
        "header_step": int(header),
        "global_step": int(global_step),
        "val_lm_nll": _number(nll, "best checkpoint NLL"),
    }


def _check_best(actual, expected, label):
    if actual != expected:
        raise RuntimeError(f"{label} mismatch: expected {expected}, got {actual}")


def validate_early_stop_log(lines, args, *, init_local_step=None):
    """Validate actual coverage, strict-best selection, and the stop marker.

    Only patience and max_steps are successful stop reasons. A time-budget exit
    is parsed far enough to diagnose it, then rejected as incomplete evidence.
    """
    patience = getattr(args, "early_stop_patience", 0)
    if patience <= 0:
        raise RuntimeError("early-stop log validation requires positive patience")
    eval_every = getattr(args, "eval_every", 0)
    max_steps = getattr(args, "max_steps", 0)
    batch_size = getattr(args, "batch_size", 0)
    if eval_every <= 0 or max_steps <= 0 or max_steps % eval_every != 0 \
            or patience > max_steps // eval_every or batch_size <= 0:
        raise RuntimeError("invalid early-stop patience/eval/max combination")

    num_match = _one(lines, "num_steps:", re.compile(r"num_steps: (\d+)"), "num_steps")
    actual_steps = int(num_match.group(1))
    if actual_steps < 0 or actual_steps > max_steps:
        raise RuntimeError(f"actual step count outside declared bound: {actual_steps}")
    init_global = getattr(args, "init_global_step", 0)
    start_row = getattr(args, "start_row", 0)
    if init_global < 0 or start_row < 0 or init_global > UINT64_MAX - actual_steps \
            or start_row > UINT64_MAX - actual_steps * batch_size:
        raise RuntimeError("early-stop global/step cursor overflow")

    continuation = bool(getattr(args, "init_from", None))
    if continuation:
        if init_local_step is None or init_global <= 0:
            raise RuntimeError("early-stop continuation lacks local/global init pins")
        if init_global < init_local_step or start_row != init_global * batch_size:
            raise RuntimeError("early-stop init local/global/start-row mismatch")
        expected_markers = (
            ("init_global_step: ", re.compile(r"init_global_step: (\d+)"),
             f"init_global_step: {init_global}"),
            ("init_local_step: ", re.compile(r"init_local_step: (\d+)"),
             f"init_local_step: {init_local_step}"),
            ("cursor_start: ", re.compile(r"cursor_start: (\d+)"),
             f"cursor_start: {start_row}"),
            ("cursor_end: ", re.compile(r"cursor_end: (\d+)"),
             f"cursor_end: {start_row + actual_steps * batch_size}"),
            ("global_step_end: ", re.compile(r"global_step_end: (\d+)"),
             f"global_step_end: {init_global + actual_steps}"),
        )
        for prefix, pattern, expected in expected_markers:
            match = _one(lines, prefix, pattern, prefix.strip())
            if match.group(0) != expected:
                raise RuntimeError(f"early-stop cursor marker mismatch: {match.group(0)!r}")
    else:
        if init_global != 0 or start_row != 0 or init_local_step is not None:
            raise RuntimeError("from-scratch early stop has continuation markers")
        for prefix in ("init_global_step: ", "init_local_step: ", "cursor_start: ",
                       "cursor_end: ", "global_step_end: "):
            if any(line.startswith(prefix) for line in lines):
                raise RuntimeError(f"unexpected from-scratch cursor marker: {prefix}")

    def global_for(local_step):
        if local_step < 0 or init_global > UINT64_MAX - local_step:
            raise RuntimeError("early-stop global step overflow")
        return init_global + local_step

    evals = []
    for match in _many(lines, "eval_step: ", EVAL_RE, "eval"):
        step = int(match.group(1))
        nll = _number(match.group(2), f"eval NLL at {step}")
        evals.append((step, nll))
    expected_eval_steps = list(range(eval_every, actual_steps + 1, eval_every))
    if [step for step, _nll in evals] != expected_eval_steps:
        raise RuntimeError(
            f"early-stop eval gap: expected {expected_eval_steps}, got {[s for s, _ in evals]}")

    init_best = getattr(args, "init_best_val_nll", -1.0)
    has_init_best = init_best != -1.0
    if continuation and not has_init_best:
        raise RuntimeError("early-stop continuation requires an init-best NLL baseline")
    if has_init_best:
        if not continuation or not math.isfinite(init_best) or init_best <= 0:
            raise RuntimeError("invalid init-best NLL baseline")
        marker = _one(lines, "init_best_val_nll: ",
                      re.compile(r"init_best_val_nll: (\S+)"), "init-best NLL")
        if _number(marker.group(1), "init-best NLL") != init_best:
            raise RuntimeError("init-best NLL marker mismatch")
    elif any(line.startswith("init_best_val_nll: ") for line in lines):
        raise RuntimeError("unexpected init-best NLL marker")

    best = {
        "path": "checkpoint-best.bin",
        "origin": "init" if has_init_best else "run",
        "new_local_step": 0,
        "header_step": init_local_step if has_init_best else 0,
        "global_step": init_global if has_init_best else 0,
        "val_lm_nll": float(init_best) if has_init_best else float("inf"),
    }
    initial_best = dict(best)
    init_markers = _many(lines, BEST_PREFIXES["init"], BEST_RES["init"], "best init")
    if has_init_best:
        if len(init_markers) != 1:
            raise RuntimeError("missing or repeated best-init checkpoint marker")
        _check_best(_best_record(init_markers[0]), initial_best, "best-init checkpoint")
    elif init_markers:
        raise RuntimeError("unexpected best-init checkpoint marker")

    states = _many(lines, "early_stop_eval: ", STATE_RE, "early-stop eval")
    if len(states) != len(evals):
        raise RuntimeError("early-stop eval state count does not match eval markers")
    updates = [_best_record(match) for match in _many(
        lines, BEST_PREFIXES["update"], BEST_RES["update"], "best update")]
    expected_updates = []
    consecutive = 0
    trigger_index = None
    for index, ((step, nll), state) in enumerate(zip(evals, states)):
        previous = best["val_lm_nll"]
        improved = nll < previous
        if improved:
            best = {
                "path": "checkpoint-best.bin",
                "origin": "run",
                "new_local_step": step,
                "header_step": step,
                "global_step": global_for(step),
                "val_lm_nll": nll,
            }
            expected_updates.append(dict(best))
            consecutive = 0
        else:
            consecutive += 1
        expected_state = (
            step, global_for(step), nll, previous, best["val_lm_nll"],
            consecutive, 1 if improved else 0,
        )
        actual_state = (
            int(state.group(1)), int(state.group(2)),
            _number(state.group(3), "eval-state NLL"),
            _number(state.group(4), "previous-best NLL", allow_infinity=True),
            _number(state.group(5), "best NLL"),
            int(state.group(6)), int(state.group(7)),
        )
        if actual_state != expected_state:
            raise RuntimeError(
                f"early-stop state mismatch at {step}: expected {expected_state}, got {actual_state}")
        if consecutive >= patience and trigger_index is None:
            trigger_index = index
    if len(updates) != len(expected_updates):
        raise RuntimeError(f"best update count mismatch: {len(updates)} != {len(expected_updates)}")
    for index, (actual, expected) in enumerate(zip(updates, expected_updates)):
        _check_best(actual, expected, f"best update {index}")
    if trigger_index is not None and trigger_index != len(evals) - 1:
        raise RuntimeError("eval or optimizer coverage continues after the patience trigger")

    stop = _one(lines, "early_stop: ", STOP_RE, "early-stop")
    reason = stop.group(1)
    stop_step = int(stop.group(2))
    if trigger_index is not None:
        expected_reason = "patience"
        expected_stop_step = evals[-1][0]
    elif actual_steps == max_steps:
        if not evals or evals[-1][0] != max_steps:
            raise RuntimeError("max-step stop lacks its scheduled final eval")
        expected_reason = "max_steps"
        expected_stop_step = max_steps
    else:
        expected_reason = "time_budget"
        expected_stop_step = actual_steps
    if reason != expected_reason or stop_step != expected_stop_step \
            or stop_step != actual_steps:
        raise RuntimeError(
            f"wrong early-stop reason/step: expected {expected_reason}@{expected_stop_step}, "
            f"got {reason}@{stop_step}")
    if reason not in ("patience", "max_steps"):
        raise RuntimeError(f"wrong early-stop reason for strict success: {reason}")
    expected_stop = (
        global_for(actual_steps), consecutive, best["origin"], best["new_local_step"],
        best["header_step"], best["global_step"], best["val_lm_nll"],
    )
    actual_stop = (
        int(stop.group(3)), int(stop.group(4)), stop.group(5), int(stop.group(6)),
        int(stop.group(7)), int(stop.group(8)),
        _number(stop.group(9), "stop best NLL"),
    )
    if actual_stop != expected_stop:
        raise RuntimeError(f"early-stop best/cursor mismatch: expected {expected_stop}, got {actual_stop}")

    final_best_matches = _many(lines, BEST_PREFIXES["final"], BEST_RES["final"], "best final")
    if len(final_best_matches) != 1:
        raise RuntimeError("missing or repeated best-final checkpoint marker")
    _check_best(_best_record(final_best_matches[0]), best, "best-final checkpoint")

    final = _one(lines, "final_checkpoint: ", FINAL_RE, "final checkpoint")
    final_nll = _number(final.group(4), "final NLL")
    if final.group(1) != "checkpoint.bin" or int(final.group(2)) != actual_steps \
            or int(final.group(3)) != global_for(actual_steps):
        raise RuntimeError("final checkpoint path/header/global marker mismatch")
    for prefix, pattern, label in (
            ("val_lm_nll: ", re.compile(r"val_lm_nll: (\S+)"), "final val_lm_nll"),
            ("val_nll: ", re.compile(r"val_nll: (\S+)"), "final val_nll")):
        marker = _one(lines, prefix, pattern, label)
        if _number(marker.group(1), label) != final_nll:
            raise RuntimeError(f"{label} does not match final checkpoint")
    if evals and reason in ("patience", "max_steps") and final_nll != evals[-1][1]:
        raise RuntimeError("declared stop performed an extra or different final eval")
    checkpoint = _one(lines, "checkpoint: ", re.compile(r"checkpoint: (\S+)"), "checkpoint")
    if checkpoint.group(1) != "checkpoint.bin":
        raise RuntimeError("unexpected final checkpoint path")

    return {
        "actual_steps": actual_steps,
        "stop_reason": reason,
        "stop_global_step": global_for(actual_steps),
        "consecutive_non_improving": consecutive,
        "evals": evals,
        "best": best,
        "best_updates": expected_updates,
        "final_val_nll": final_nll,
        "init_local_step": init_local_step,
        "init_global_step": init_global,
        "cursor_start": start_row,
        "cursor_end": start_row + actual_steps * batch_size,
    }
