"""Pure fail-closed accounting for the amended one-job Modal BF16 probe.

No provider SDK, subprocess, network, or training code lives here.  Both runners
import this exact file; its SHA-256 is pinned in evidence and review records.
"""
from __future__ import annotations

import math
import re

ACCOUNTING_RULING_SHA = "4f0ab7619c1f62eb81a32b55cd32914a33ca6012c20a4a2f09565b9ce6d60971"
FORMULA = "B_all + D_all + O_all + C <= 240 seconds"
ADMISSION_CEILING_SECONDS = 240
MARGIN_RULE = "measured + max(1.0, 0.25*measured)"
COMBINED_REMOTE_SAFETY_MARGIN_SECONDS = 5.0
EXTERNAL_POST_ACCOUNTING = (
    "OUTER_EXEC_TAIL_ONCE_O__CONSERVATIVE_MAY_INCLUDE_SDK_WAIT__NEVER_C__NO_FIXED_CLAMP")
SIDECAR_SCHEMA = "bf16-modal-accounting-sidecar-v1"
ACCOUNTING_SCHEMA = "bf16-modal-accounting-v1"
BOUND_SCHEMA = "bf16-modal-accounting-bound-v1"
SHA_RE = re.compile(r"[0-9a-f]{64}")


class AccountingError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def require(condition, code, message):
    if not condition:
        raise AccountingError(code, message)


def number(value, code, label):
    require(isinstance(value, (int, float)) and not isinstance(value, bool) and
            math.isfinite(float(value)) and float(value) >= 0, code, label)
    return float(value)


def deterministic_sum(values):
    """Accurate, runtime-independent aggregation for active float accounting."""
    return math.fsum(values)


def conservative_bound(measured):
    value = number(measured, "ADMISSION_UNMEASURED", "bound basis")
    return value + max(1.0, 0.25 * value)


def combined_sha(value):
    import hashlib
    import json
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


BOUND_DIAGNOSTIC_SIDE_KEYS = {
    "B_all", "D_all", "O_all", "C_seconds",
    "bound_sha256", "component_graph_sha256",
}


def _diagnostic_float(value):
    if (isinstance(value, (int, float)) and not isinstance(value, bool) and
            math.isfinite(float(value))):
        return float(value)
    return None


def _diagnostic_c(value):
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _diagnostic_sha(value):
    return value if isinstance(value, str) and SHA_RE.fullmatch(value) else None


def _safe_diagnostic_sha(value):
    try:
        return combined_sha(value)
    except (TypeError, ValueError, OverflowError):
        return None


def bound_side_diagnostics(bound, c_seconds, fallback=None):
    """Return only aggregate bound values; malformed inputs become explicit nulls."""
    valid_bound = isinstance(bound, dict)
    fallback = fallback if isinstance(fallback, dict) else {}
    source = bound if valid_bound else fallback
    graph = source.get("expected_train_components") if valid_bound else None
    bound_sha = _safe_diagnostic_sha(bound) if valid_bound else None
    graph_sha = _safe_diagnostic_sha(graph) if graph is not None else None
    c_value = c_seconds if c_seconds is not None else source.get("C_seconds")
    return {
        "B_all": _diagnostic_float(source.get("B_all")),
        "D_all": _diagnostic_float(source.get("D_all")),
        "O_all": _diagnostic_float(source.get("O_all")),
        "C_seconds": _diagnostic_c(c_value),
        "bound_sha256": (_diagnostic_sha(bound_sha) or
                         _diagnostic_sha(source.get("accounting_bound_sha256"))),
        "component_graph_sha256": (
            _diagnostic_sha(graph_sha) or
            _diagnostic_sha(source.get("expected_train_components_sha256"))),
    }


def bound_mismatch_diagnostics(local_bound, local_c, remote_bound, remote_c,
                               local_fallback=None, recorded=None):
    recorded = recorded if isinstance(recorded, dict) else {}
    return {
        "local": bound_side_diagnostics(local_bound, local_c, local_fallback),
        "remote": bound_side_diagnostics(remote_bound, remote_c),
        "recorded": {
            "bound_sha256": _diagnostic_sha(recorded.get("accounting_bound_sha256")),
            "component_graph_sha256": _diagnostic_sha(
                recorded.get("expected_train_components_sha256")),
        },
    }


def validate_bound_mismatch_diagnostics(value):
    """Fail closed on anything beyond the aggregate-only diagnostic schema."""
    require(isinstance(value, dict) and set(value) == {"local", "remote", "recorded"},
            "ADMISSION_DIAGNOSTICS_SCOPE", "exact local/remote/recorded aggregates required")
    for side in ("local", "remote"):
        row = value[side]
        require(isinstance(row, dict) and set(row) == BOUND_DIAGNOSTIC_SIDE_KEYS,
                "ADMISSION_DIAGNOSTICS_SCOPE", side + " aggregate keys")
        for key in ("B_all", "D_all", "O_all"):
            item = row[key]
            require(item is None or (isinstance(item, (int, float)) and
                                    not isinstance(item, bool) and math.isfinite(float(item))),
                    "ADMISSION_DIAGNOSTICS_SCOPE", side + "." + key)
        c_value = row["C_seconds"]
        require(c_value is None or (isinstance(c_value, int) and
                                   not isinstance(c_value, bool) and c_value >= 0),
                "ADMISSION_DIAGNOSTICS_SCOPE", side + ".C_seconds")
        for key in ("bound_sha256", "component_graph_sha256"):
            require(row[key] is None or _diagnostic_sha(row[key]) is not None,
                    "ADMISSION_DIAGNOSTICS_SCOPE", side + "." + key)
    recorded = value["recorded"]
    require(isinstance(recorded, dict) and
            set(recorded) == {"bound_sha256", "component_graph_sha256"},
            "ADMISSION_DIAGNOSTICS_SCOPE", "recorded aggregate keys")
    for key, item in recorded.items():
        require(item is None or _diagnostic_sha(item) is not None,
                "ADMISSION_DIAGNOSTICS_SCOPE", "recorded." + key)
    return value


def _match(component, selector):
    name = component["name"]
    return name == selector or (selector.endswith("*") and name.startswith(selector[:-1]))


def _select(components, selector):
    return [row for row in components if _match(row, selector)]


def _one(components, selector):
    rows = _select(components, selector)
    require(len(rows) == 1, "ACCOUNTING_COMPONENT_COUNT",
            f"{selector}: expected one, got {len(rows)}")
    return rows[0]


def _sum(components, field="seconds"):
    return deterministic_sum(number(row.get(field), "ACCOUNTING_COMPONENT_SECONDS", row["name"])
                     for row in components)


def validate_sidecar(sidecar, phase):
    require(isinstance(sidecar, dict) and sidecar.get("schema") == SIDECAR_SCHEMA and
            sidecar.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
            isinstance(sidecar.get("result_sha256"), str) and SHA_RE.fullmatch(sidecar["result_sha256"]) and
            isinstance(sidecar.get("bundle_sha256"), str) and SHA_RE.fullmatch(sidecar["bundle_sha256"]),
            "ACCOUNTING_SIDECAR_SCOPE", "sidecar schema/ruling/result/bundle pins required")
    accounting = sidecar.get("accounting")
    require(isinstance(accounting, dict) and accounting.get("schema") == ACCOUNTING_SCHEMA and
            accounting.get("phase") == phase and accounting.get("valid") is True and
            accounting.get("negative_exclusive") == [],
            "ACCOUNTING_INVALID", "remote hierarchical accounting is invalid")
    wall = number(accounting.get("phase_wall_seconds"), "ACCOUNTING_WALL", "phase wall")
    accounted = number(accounting.get("accounted_seconds"), "ACCOUNTING_WALL", "accounted")
    residual = accounting.get("timer_residual_seconds")
    require(isinstance(residual, (int, float)) and not isinstance(residual, bool) and
            math.isfinite(float(residual)) and 0.0 <= float(residual) <= 0.05,
            "ACCOUNTING_RESIDUAL", "timer residual is negative or exceeds 0.05s")
    components = accounting.get("components")
    require(isinstance(components, list) and components, "ACCOUNTING_COMPONENTS", "nonempty components")
    names = set()
    for row in components:
        require(isinstance(row, dict) and isinstance(row.get("name"), str) and row["name"] and
                row.get("class") in {"B", "D", "O", "T"},
                "ACCOUNTING_COMPONENT_SCHEMA", "invalid component")
        name = row["name"]
        require(name not in names or name.startswith(("driver:", "command:")),
                "ACCOUNTING_DUPLICATE", f"unexpected duplicate component {name}")
        names.add(name)
        exclusive = number(row.get("seconds"), "ACCOUNTING_COMPONENT_SECONDS", name)
        inclusive = number(row.get("inclusive_seconds"), "ACCOUNTING_COMPONENT_SECONDS", name)
        require(inclusive + 0.001 >= exclusive, "ACCOUNTING_COMPONENT_NESTING", name)
        if "argv" in row:
            require(isinstance(row["argv"], list) and
                    all(isinstance(part, str) and part for part in row["argv"]),
                    "ACCOUNTING_ARGV", name)
    require(math.isclose(_sum(components), accounted, rel_tol=0, abs_tol=1e-6) and
            math.isclose(wall - accounted, float(residual), rel_tol=0, abs_tol=1e-6),
            "ACCOUNTING_SUM", "component sum/wall/residual do not reconcile")
    return accounting


def phase_components(sidecar, phase, write_seconds):
    accounting = validate_sidecar(sidecar, phase)
    write = number(write_seconds, "ACCOUNTING_WRITE_UNMEASURED", "sidecar write")
    components = [dict(row) for row in accounting["components"]]
    components.append({"name": "accounting:sidecar_write", "class": "O",
                       "seconds": write, "inclusive_seconds": write})
    return components, accounting, write


def phase_totals(sidecar, phase, write_seconds):
    components, accounting, write = phase_components(sidecar, phase, write_seconds)
    totals = {kind: _sum([row for row in components if row["class"] == kind])
              for kind in ("B", "D", "O", "T")}
    totals["remote_inclusive_seconds"] = deterministic_sum((float(accounting["phase_wall_seconds"]), write))
    totals["timer_residual_seconds"] = abs(float(accounting["timer_residual_seconds"]))
    totals["components"] = components
    return totals


def _external_post(exec_seconds, remote_inclusive_seconds):
    """Return all work outside the remote sidecar boundary, measured externally.

    Sandbox.exec wall is measured by the local wrapper and includes process
    startup, final markers/flushes, process exit, and SDK wait.  Lead ruling
    4f0ab761 explicitly charges that complete residual once to conservative O,
    never C, without partitioning causes or applying an arbitrary fixed clamp.
    """
    external = number(exec_seconds, "EXTERNAL_EXEC_UNMEASURED", "Sandbox.exec wall")
    remote = number(remote_inclusive_seconds, "ACCOUNTING_WALL",
                    "remote sidecar-inclusive wall")
    require(external >= remote, "EXTERNAL_EXEC_BINDING",
            "Sandbox.exec wall is shorter than the remote sidecar-inclusive wall")
    return external - remote


def external_post_sidecar(exec_seconds, sidecar, phase, write_seconds):
    """Validate a sidecar and derive its external post-boundary actual."""
    totals = phase_totals(sidecar, phase, write_seconds)
    return _external_post(exec_seconds, totals["remote_inclusive_seconds"])


def _basis(components, selectors, field, scale):
    rows = []
    for selector in selectors:
        selected = _select(components, selector)
        require(selected, "ACCOUNTING_BOUND_BASIS", f"missing basis {selector}")
        rows.extend(selected)
    # A basis component may be used by several future bindings, but not twice in one basis.
    require(len({id(row) for row in rows}) == len(rows), "ACCOUNTING_BOUND_BASIS", "duplicate basis row")
    return _sum(rows, field) * scale


def _byte_scale(evidence, preflight_bundle_bytes):
    bundle_bytes = number(preflight_bundle_bytes,
                          "ACCOUNTING_BUNDLE_BYTES", "preflight bundle bytes")
    require(bundle_bytes > 0, "ACCOUNTING_BUNDLE_BYTES", "positive preflight bundle bytes")
    checkpoint_bytes = number(evidence.get("expected_checkpoint_bytes"),
                              "ACCOUNTING_CHECKPOINT_BYTES", "checkpoint bytes")
    # Four outputs plus a 1 MiB aggregate-record/result allowance.  This is a
    # known size upper bound, not a timing residual and not covered by C.
    final_upper_bytes = deterministic_sum((bundle_bytes, 4.0 * checkpoint_bytes, 1024.0 * 1024.0))
    return max(1.0, final_upper_bytes / bundle_bytes)


def _o_bindings(scale, hardware_command_count):
    # count is the exact expected number of exclusive components in a passing
    # train phase.  Every actual O component must match exactly one binding.
    rows = [
        ("train:load_preflight", 1, ["preflight:staging"], "inclusive_seconds", 1.0),
        ("train:verify_preconditions", 1, ["preflight:identity_hardware"], "seconds", 1.0),
        ("command:train-hardware/*", hardware_command_count,
         ["command:hardware/*"], "inclusive_seconds", 1.0),
        ("driver:init", 1, ["preflight:go_preparation"], "seconds", 1.0),
        ("driver:validate_go", 1, ["preflight:go_preparation"], "seconds", 1.0),
        ("driver:verify_model_pin:*", 4, ["preflight:staging"], "inclusive_seconds", 1.0),
        ("driver:build:*", 2, ["preflight:build_sass"], "seconds", 1.0),
        ("driver:gpu_uuid:*", 10, ["command:hardware/gpu"], "inclusive_seconds", 1.0),
        ("driver:execute:uuid", 10, ["command:hardware/gpu"], "inclusive_seconds", 1.0),
        ("driver:run", 1, ["preflight_orchestration", "preflight:data_orchestration"], "seconds", 1.0),
        ("driver:run_call", 1, ["preflight_orchestration", "preflight:data_orchestration"], "seconds", 1.0),
        ("train_orchestration", 1, ["preflight_orchestration", "preflight:data_orchestration"], "seconds", 1.0),
        ("train:driver_and_result", 1, ["preflight:go_preparation", "preflight_orchestration"], "seconds", 1.0),
        ("driver:parse_train:*", 4, ["preflight:go_preparation"], "seconds", 1.0),
        ("driver:train:*", 4, ["bundle:manifest_hash", "bundle:result_write"], "inclusive_seconds", 1.0),
        ("driver:result", 1, ["preflight:go_preparation"], "seconds", 1.0),
        ("driver:result_write", 1, ["bundle:result_write"], "inclusive_seconds", scale),
        ("train:bundle", 1, ["preflight:bundle"], "seconds", scale),
        ("bundle:manifest_hash", 1, ["bundle:manifest_hash"], "inclusive_seconds", scale),
        ("bundle:result_write", 1, ["bundle:result_write"], "inclusive_seconds", scale),
        ("bundle:tar_create", 1, ["bundle:tar_create"], "inclusive_seconds", scale),
        ("train:result_rehash", 1, ["preflight:result_rehash"], "inclusive_seconds", scale),
        ("accounting:sidecar_write", 1, ["accounting:sidecar_write"], "inclusive_seconds", 1.0),
    ]
    bindings = [{"pattern": pattern, "count": count, "basis_selectors": basis,
                 "basis_field": field, "scale": multiplier,
                 # count is the exact number of actual components.  The train
                 # hardware commands are one complete identity pass, so their
                 # already-summed basis must be bounded once, not once per command.
                 "bound_multiplier": (1 if pattern == "command:train-hardware/*" else count)}
                for pattern, count, basis, field, multiplier in rows]
    return bindings


def _validate_preflight_components(components):
    expected_b = {f"command:{precision}/{stage}" for precision in ("fp32", "bf16")
                  for stage in ("configure", "build", "warm-rebuild")}
    expected_d = {f"data:outer:{index}" for index in (1, 2, 3)} | {
        "data:driver-preflight:1"}
    allowed_o_exact = {
        "preflight_orchestration", "preflight:staging", "preflight:identity_hardware",
        "preflight:data_orchestration", "preflight:build_sass", "preflight:go_preparation",
        "preflight:bundle", "bundle:manifest_hash", "bundle:result_write",
        "bundle:tar_create", "preflight:result_rehash", "accounting:sidecar_write",
    }
    for row in components:
        name, kind = row["name"], row["class"]
        if kind == "B":
            require(name in expected_b, "ACCOUNTING_B_SET", f"unexpected preflight B {name}")
        elif kind == "D":
            require(name in expected_d, "ACCOUNTING_D_SET", f"unexpected preflight D {name}")
        elif kind == "T":
            raise AccountingError("ACCOUNTING_PREFLIGHT_TRAIN", "preflight executed training")
        else:
            require(name in allowed_o_exact or name.startswith("command:"),
                    "ACCOUNTING_O_UNCLASSIFIED", f"unclassified preflight O {name}")
    require({row["name"] for row in components if row["class"] == "B"} == expected_b,
            "ACCOUNTING_B_SET", "six configure/build/warm-measurement components required")
    require({row["name"] for row in components if row["class"] == "D"} == expected_d,
            "ACCOUNTING_D_SET", "three outer passes plus one driver-path calibration pass required")


def derive_bound(preflight_sidecar, preflight_write_seconds, record, go, evidence,
                 preflight_bundle_bytes, preflight_exec_seconds):
    """Derive every pre-train known-work term from actual preflight measurements."""
    totals = phase_totals(preflight_sidecar, "preflight", preflight_write_seconds)
    post_sidecar = _external_post(preflight_exec_seconds,
                                  totals["remote_inclusive_seconds"])
    components = totals["components"]
    _validate_preflight_components(components)
    require(isinstance(record, dict) and isinstance(go, dict) and isinstance(evidence, dict),
            "ACCOUNTING_INPUTS", "record/GO/evidence required")
    require(record.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
            go.get("ruling_sha256") == evidence.get("ruling_sha256"),
            "ACCOUNTING_AUTHORITY", "record/GO authority pins differ")
    warm_bounds = {}
    for precision in ("fp32", "bf16"):
        pin = go["model_pins"][precision]
        warm = _one(components, f"command:{precision}/warm-rebuild")
        warm_pin = record.get("warm_rebuild_pins", {}).get(precision)
        require(isinstance(warm_pin, dict) and warm.get("argv") == pin.get("build_command") ==
                warm_pin.get("argv"), "WARM_BOUND_ARGV", precision)
        require(warm_pin.get("binary_sha256") == pin.get("train_bin_sha256") ==
                record.get("binaries", {}).get(precision, {}).get("sha256") and
                warm_pin.get("source_files_sha256") == combined_sha(pin.get("files")) and
                warm_pin.get("source_dir") == pin.get("source_dir") and
                warm_pin.get("build_dir") == str(__import__("pathlib").Path(pin["train_bin"]).parent) and
                warm_pin.get("state") == "same build tree; no source/config change after initial build",
                "WARM_BOUND_STATE", f"{precision} warm-bound identity/state mismatch")
        for stage in ("configure", "build", "warm-rebuild"):
            command = _one(components, f"command:{precision}/{stage}")
            raw = record.get("B_components", {}).get(f"{precision}/{stage}")
            require(isinstance(raw, dict) and command.get("argv") == raw.get("argv") and
                    number(raw.get("seconds"), "ACCOUNTING_B_RAW", stage) <=
                    number(command.get("inclusive_seconds"), "ACCOUNTING_B_RAW", stage) + 0.001,
                    "ACCOUNTING_B_BINDING", f"{precision}/{stage}")
        warm_bounds[precision] = conservative_bound(warm["inclusive_seconds"])
    outer = [_one(components, f"data:outer:{index}") for index in (1, 2, 3)]
    outer_actual = _sum(outer, "inclusive_seconds")
    driver_calibration = _one(components, "data:driver-preflight:1")
    require(driver_calibration.get("class") == "D",
            "ACCOUNTING_D_CLASS", "driver-path calibration")
    driver_actual = number(driver_calibration.get("inclusive_seconds"),
                           "ACCOUNTING_D_ACTUAL", "driver-path calibration")
    calibration_record = record.get("driver_data_verification")
    require(isinstance(calibration_record, dict) and
            calibration_record.get("passes") == 1 and
            calibration_record.get("method") == "bf16_matched_driver.Driver.verify_data" and
            calibration_record.get("driver_sha256") == evidence.get("driver_sha256") and
            calibration_record.get("go_sha256") == record.get("go_sha256") and
            math.isclose(number(calibration_record.get("seconds"),
                                "ACCOUNTING_D_RAW", "driver calibration seconds"),
                         driver_actual, rel_tol=0, abs_tol=0.05),
            "ACCOUNTING_D_BINDING", "driver-path calibration identity/measurement mismatch")
    # Future train passes use the measured preserved-driver path, not the
    # outer probe's similar but distinct implementation.  The calibration
    # itself is additional known work and remains an explicit actual term.
    data_bound = conservative_bound(driver_actual)
    preflight_b = totals["B"]
    preflight_d = totals["D"]
    preflight_o = deterministic_sum((totals["O"], post_sidecar))
    require(math.isclose(preflight_d, deterministic_sum((outer_actual, driver_actual)),
                         rel_tol=0, abs_tol=0.001),
            "ACCOUNTING_D_BINDING", "preflight D components differ from inclusive passes")
    scale = _byte_scale(evidence, preflight_bundle_bytes)
    hardware_command_count = len(_select(components, "command:hardware/*"))
    require(hardware_command_count >= 3, "ACCOUNTING_BOUND_BASIS", "hardware fingerprint commands")
    bindings = _o_bindings(scale, hardware_command_count)
    for binding in bindings:
        basis = _basis(components, binding["basis_selectors"], binding["basis_field"],
                       binding["scale"])
        binding["basis_seconds"] = basis
        binding["bound_seconds"] = (binding["bound_multiplier"] *
                                    conservative_bound(basis))
    b_all = deterministic_sum((preflight_b, *warm_bounds.values()))
    d_all = deterministic_sum((outer_actual, driver_actual, 11.0 * data_bound))
    # The local Sandbox.exec wall externally measures everything outside the
    # remote sidecar boundary, including final flushes, process exit, and any
    # SDK-wait portion.  Both phases emit the same reconciliation marker, so
    # train's exact same-path bound is conservative_bound(preflight_post), with
    # no arbitrary ceiling.  This known-work bound is O, never C.
    post_sidecar_bound = conservative_bound(post_sidecar)
    o_all = deterministic_sum((preflight_o, *(binding["bound_seconds"] for binding in bindings),
                           post_sidecar_bound))
    expected_train_components = {
        "B": [f"driver:execute:build:{precision}" for precision in ("fp32", "bf16")],
        "D": [f"driver:data:{index}" for index in range(1, 12)],
        "T": [f"driver:execute:train:{index}" for index in range(4)],
        "O": [{"pattern": binding["pattern"], "count": binding["count"]}
              for binding in bindings],
    }
    preflight_remote = deterministic_sum((totals["remote_inclusive_seconds"], post_sidecar))
    require(math.isclose(preflight_remote, float(preflight_exec_seconds),
                         rel_tol=0, abs_tol=1e-9),
            "EXTERNAL_EXEC_BINDING", "reconciled preflight wall differs from Sandbox.exec wall")
    return {
        "schema": BOUND_SCHEMA, "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
        "expected_train_components": expected_train_components,
        "formula": FORMULA, "margin_rule": MARGIN_RULE,
        "preflight_B_actual": preflight_b, "preflight_D_actual": preflight_d,
        "preflight_O_actual": preflight_o,
        "preflight_remote_inclusive_seconds": preflight_remote,
        "preflight_exec_seconds": float(preflight_exec_seconds),
        "preflight_post_sidecar_seconds": post_sidecar,
        "post_sidecar_bound": post_sidecar_bound,
        "post_sidecar_accounting": EXTERNAL_POST_ACCOUNTING,
        "preflight_timer_residual_seconds": totals["timer_residual_seconds"],
        "warm_rebuild_bounds": warm_bounds, "driver_data_pass_bound": data_bound,
        "outer_data_actual_seconds": outer_actual,
        "driver_preflight_data_actual_seconds": driver_actual,
        "data_accounting": "3 outer actual + 1 driver-path calibration actual + 11 driver-path bounds",
        "byte_scale": scale, "O_bindings": bindings,
        "B_all": b_all, "D_all": d_all, "O_all": o_all,
        "C_timer_residual_bound": deterministic_sum((totals["timer_residual_seconds"], 0.05)),
    }


def c_reserve(timer_residual_bound):
    require(isinstance(timer_residual_bound, (int, float)) and
            not isinstance(timer_residual_bound, bool) and
            math.isfinite(float(timer_residual_bound)) and
            0.0 <= float(timer_residual_bound) <= 0.1,
            "ADMISSION_C_ACCOUNTING", "remote timer residual bound is negative, nonfinite, or exceeds 0.1s")
    timer = float(timer_residual_bound)
    return 30 + int(math.ceil(timer)), timer


def admission_total(bound, c_seconds):
    require(isinstance(bound, dict) and bound.get("schema") == BOUND_SCHEMA and
            bound.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA and
            bound.get("formula") == FORMULA, "ADMISSION_BOUND_SCOPE", "invalid bound")
    b = number(bound.get("B_all"), "ADMISSION_UNMEASURED", "B_all")
    d = number(bound.get("D_all"), "ADMISSION_UNMEASURED", "D_all")
    o = number(bound.get("O_all"), "ADMISSION_UNMEASURED", "O_all")
    require(isinstance(c_seconds, int) and not isinstance(c_seconds, bool) and c_seconds >= 30,
            "ADMISSION_C_FLOOR", "C must be an integer residual reserve >=30")
    total = deterministic_sum((b, d, o, float(c_seconds)))
    require(math.isfinite(total) and total <= ADMISSION_CEILING_SECONDS,
            "ADMISSION_GATE_FAILED",
            f"B_all+D_all+O_all+C={total:.6f} >{ADMISSION_CEILING_SECONDS}")
    return total


def combined_remote_remaining(bound, local_known_seconds, caps):
    """Derive train's remaining budget from the hash-bound preflight actuals.

    The five-second margin is the existing launcher safety margin, not known
    work and not C.  The caller's argv value is only a transport hint; both
    runners must reproduce this value from the admitted bound before training.
    """
    require(isinstance(bound, dict) and bound.get("schema") == BOUND_SCHEMA and
            bound.get("accounting_ruling_sha256") == ACCOUNTING_RULING_SHA,
            "TRAIN_BUDGET", "hash-bound accounting bound required")
    require(isinstance(caps, dict) and caps.get("per_process_seconds") == 90 and
            caps.get("internal_seconds") == 540 and
            caps.get("function_seconds") == 600 and
            caps.get("local_seconds") == 900,
            "TRAIN_BUDGET", "exact combined caps required")
    preflight = number(bound.get("preflight_exec_seconds"),
                       "TRAIN_BUDGET", "preflight outer exec actual")
    local_known = number(local_known_seconds, "LOCAL_COMBINED_CAP",
                         "local known work")
    remaining = deterministic_sum((min(float(caps["internal_seconds"]), float(caps["function_seconds"])),
                                  -preflight, -COMBINED_REMOTE_SAFETY_MARGIN_SECONDS))
    require(math.isfinite(remaining) and remaining > 0,
            "TRAIN_BUDGET_INSUFFICIENT", f"remaining_seconds={remaining:.6f}")
    combined = deterministic_sum((preflight, remaining))
    require(combined <= float(caps["internal_seconds"]) + 1e-9 and
            combined <= float(caps["function_seconds"]) + 1e-9,
            "TRAIN_BUDGET", "preflight plus train exceeds combined remote caps")
    require(deterministic_sum((local_known, combined)) <= float(caps["local_seconds"]) + 1e-9,
            "LOCAL_COMBINED_CAP", "local known work plus combined remote exceeds 900s")
    return remaining


def _actual_o_groups(components, bindings):
    actual = [row for row in components if row["class"] == "O"]
    claimed = set()
    groups = []
    for binding in bindings:
        matched = [row for row in actual if _match(row, binding["pattern"])]
        require(len(matched) == binding["count"], "ACCOUNTING_O_COUNT",
                f"{binding['pattern']}: expected {binding['count']}, got {len(matched)}")
        ids = {id(row) for row in matched}
        require(not (claimed & ids), "ACCOUNTING_O_OVERLAP", binding["pattern"])
        claimed.update(ids)
        groups.append({"pattern": binding["pattern"], "actual_seconds": _sum(matched),
                       "bound_seconds": binding["bound_seconds"], "components": matched})
    unclaimed = [row for row in actual if id(row) not in claimed]
    require(not unclaimed, "ACCOUNTING_O_UNCLASSIFIED",
            "unclassified train O: " + ",".join(row["name"] for row in unclaimed))
    return groups


def reconcile_actual(bound, final_sidecar, final_write_seconds, expected_training_argv,
                     final_exec_seconds):
    """Reconcile every actual train component against its pre-train bound."""
    require(isinstance(bound, dict) and bound.get("schema") == BOUND_SCHEMA,
            "ACCOUNTING_BOUND_SCOPE", "bound required")
    require(bound.get("post_sidecar_accounting") == EXTERNAL_POST_ACCOUNTING,
            "ACCOUNTING_BOUND_SCOPE", "external post-sidecar accounting is not bound")
    totals = phase_totals(final_sidecar, "train", final_write_seconds)
    post_sidecar = _external_post(final_exec_seconds,
                                  totals["remote_inclusive_seconds"])
    post_bound = number(bound.get("post_sidecar_bound"),
                        "ACCOUNTING_BOUND_SCOPE", "post-sidecar bound")
    preflight_post = number(bound.get("preflight_post_sidecar_seconds"),
                            "ACCOUNTING_BOUND_SCOPE", "preflight post-sidecar actual")
    require(post_bound > 0.0 and
            math.isclose(post_bound, conservative_bound(preflight_post),
                         rel_tol=0, abs_tol=1e-9),
            "ACCOUNTING_BOUND_SCOPE", "post-sidecar bound is not exact conservative_bound(preflight_post)")
    require(post_sidecar <= post_bound + 1e-9,
            "ACCOUNTING_POST_SIDECAR_OVER_BOUND", "train post-sidecar work exceeds derived bound")
    graph = bound.get("expected_train_components")
    require(isinstance(graph, dict) and
            graph.get("B") == [f"driver:execute:build:{p}" for p in ("fp32", "bf16")] and
            graph.get("D") == [f"driver:data:{i}" for i in range(1, 12)] and
            graph.get("T") == [f"driver:execute:train:{i}" for i in range(4)] and
            graph.get("O") == [{"pattern": row["pattern"], "count": row["count"]}
                               for row in bound.get("O_bindings", [])],
            "ACCOUNTING_GRAPH", "pre-train component graph is missing or inconsistent")
    components = totals["components"]
    require(totals["T"] > 0, "ACCOUNTING_TRAIN_MISSING", "no training command components")
    build_actual = {}
    for name in graph["B"]:
        precision = name.rsplit(":", 1)[1]
        row = _one(components, name)
        require(row["class"] == "B", "ACCOUNTING_B_CLASS", precision)
        actual = number(row["inclusive_seconds"], "ACCOUNTING_B_ACTUAL", precision)
        require(actual <= bound["warm_rebuild_bounds"][precision] + 1e-9,
                "ACCOUNTING_B_OVER_BOUND", f"{precision} actual rebuild exceeds warm bound")
        build_actual[precision] = actual
    require(not [row for row in components if row["class"] == "B" and
                 row["name"] not in set(graph["B"])],
            "ACCOUNTING_B_SET", "unexpected train build component")
    data_rows = [_one(components, name) for name in graph["D"]]
    require(all(row["class"] == "D" for row in data_rows), "ACCOUNTING_D_CLASS", "driver data")
    require(not [row for row in components if row["class"] == "D" and row not in data_rows],
            "ACCOUNTING_D_SET", "expected exactly 11 driver data passes")
    data_actual = _sum(data_rows, "inclusive_seconds")
    require(all(row["inclusive_seconds"] <= bound["driver_data_pass_bound"] + 1e-9
                for row in data_rows), "ACCOUNTING_D_OVER_BOUND", "driver data pass exceeds H bound")
    train_rows = [_one(components, name) for name in graph["T"]]
    require(all(row["class"] == "T" for row in train_rows), "ACCOUNTING_T_CLASS", "training")
    require(not [row for row in components if row["class"] == "T" and row not in train_rows],
            "ACCOUNTING_T_SET", "expected exactly four training commands")
    require(isinstance(expected_training_argv, list) and len(expected_training_argv) == 4 and
            [row.get("argv") for row in train_rows] == expected_training_argv,
            "ACCOUNTING_T_ARGV", "actual training argv differs from pinned argv")
    training_actual = _sum(train_rows, "inclusive_seconds")
    require(all(row["inclusive_seconds"] <= 90.0 + 1e-9 for row in train_rows) and
            training_actual <= 360.0 + 1e-9, "ACCOUNTING_T_CAP", "training process cap exceeded")
    groups = _actual_o_groups(components, bound["O_bindings"])
    for group in groups:
        require(group["actual_seconds"] <= group["bound_seconds"] + 1e-9,
                "ACCOUNTING_O_OVER_BOUND", f"{group['pattern']} actual exceeds bound")
    train_o = deterministic_sum((totals["O"], post_sidecar))
    require(math.isclose(deterministic_sum(group["actual_seconds"] for group in groups), totals["O"],
                         rel_tol=0, abs_tol=1e-6),
            "ACCOUNTING_O_SUM", "classified train O groups do not sum to component O")
    b_all_actual = deterministic_sum((bound["preflight_B_actual"], *build_actual.values()))
    d_all_actual = deterministic_sum((bound["outer_data_actual_seconds"],
                                  bound["driver_preflight_data_actual_seconds"], data_actual))
    o_all_actual = deterministic_sum((bound["preflight_O_actual"], train_o))
    require(b_all_actual <= bound["B_all"] + 1e-9 and
            d_all_actual <= bound["D_all"] + 1e-9 and
            o_all_actual <= bound["O_all"] + 1e-9,
            "ACCOUNTING_ACTUAL_OVER_ADMISSION", "actual B/D/O exceeds admitted bound")
    timer_residual = deterministic_sum((bound["preflight_timer_residual_seconds"],
                                     totals["timer_residual_seconds"]))
    require(timer_residual <= bound["C_timer_residual_bound"] + 1e-9,
            "ACCOUNTING_RESIDUAL_OVER_RESERVE", "timer residual exceeds explicit residual bound")
    train_remote = deterministic_sum((totals["remote_inclusive_seconds"], post_sidecar))
    require(math.isclose(train_remote, float(final_exec_seconds), rel_tol=0, abs_tol=1e-9),
            "EXTERNAL_EXEC_BINDING", "reconciled train wall differs from Sandbox.exec wall")
    return {
        "schema": "bf16-modal-accounting-actual-v1",
        "accounting_ruling_sha256": ACCOUNTING_RULING_SHA,
        "B_all_actual": b_all_actual, "D_all_actual": d_all_actual,
        "O_all_actual": o_all_actual, "training_actual_seconds": training_actual,
        "train_remote_inclusive_seconds": train_remote,
        "final_exec_seconds": float(final_exec_seconds),
        "post_sidecar_seconds": post_sidecar, "post_sidecar_bound": post_bound,
        "post_sidecar_accounting": EXTERNAL_POST_ACCOUNTING,
        "timer_residual_seconds": timer_residual,
        "build_actual": build_actual, "driver_data_actual_seconds": data_actual,
        "O_groups": [{key: value for key, value in group.items() if key != "components"}
                     for group in groups],
        "complete": True,
    }
