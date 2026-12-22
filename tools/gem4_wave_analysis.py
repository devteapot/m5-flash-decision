#!/usr/bin/env python3
"""Gem4 GO-wave result analysis (descriptive, not a promotion claim).

Usage:
    python3 tools/gem4_wave_analysis.py [LANE:ARM=JOBID ...]
    python3 tools/gem4_wave_analysis.py --discover

LANE is P1, P2, or V162; ARM is main, port, or repeat. Defaults include the
P1/P2 determinism repeats. --discover retains defaults and adds only valid,
successful done jobs whose descriptions contain gem4-wave. Explicit specs take
precedence; successful discovered resubmissions may replace default specs.

Exit status: 0 = requested comparisons complete without a failure, 1 = missing,
failed, ambiguous, or invalid evidence/a determinism mismatch, 2 = requested
evidence is still incomplete or the CLI is invalid. Determinism requires the
same repeat-defining identity and compares log-parsed quality fields and
num_steps only; latency, VRAM, and elapsed time are descriptive.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

DEFAULT_POOL = Path("/home/carlid/dev/m5-flash-decision/pool")
LANES = ("P1", "P2", "V162")
DEFAULT_SPECS = [
    "P1:main=178a5a6c",
    "P1:port=ea91d7b0",
    "P1:repeat=307369a4",
    "P2:main=8ded622d",
    "P2:port=4dd40e97",
    "P2:repeat=1057b1bb",
    "V162:main=4a089f26",
    "V162:port=e86b9bb4",
    "V162:repeat=84df915d",
]
METRICS = ["val_nll", "val_brier", "val_kl", "val_ece", "val_acc"]
REQUIRED = METRICS + ["num_steps"]
DESCRIPTIVE = ["latency_ms", "peak_vram_mb", "elapsed_sec"]
IDENTITY_FIELDS = ("commit", "worktree", "provider", "gpu", "extra", "time_budget")
JOB_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
SEED_RE = re.compile(r"(?:^|\s)--seed\s+\d+(?:\s|$)")


class EvidenceError(Exception):
    """Invalid, ambiguous, or inconsistent evidence."""


def valid_job_id(job_id: str) -> bool:
    return isinstance(job_id, str) and JOB_ID_RE.fullmatch(job_id) is not None


def read_candidate(path: Path, job_id: str, exact: bool = False) -> dict | None:
    relevant = exact or path.stem == job_id or path.stem.endswith(f"-{job_id}")
    try:
        data = json.loads(path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        if relevant:
            raise EvidenceError(f"unreadable record {path}") from error
        return None
    if not isinstance(data, dict):
        if relevant:
            raise EvidenceError(f"non-object record {path}")
        return None
    return data


def find_job(pool: Path, job_id: str) -> tuple[str, dict] | None:
    if not valid_job_id(job_id):
        raise EvidenceError(f"invalid literal job ID {job_id!r}")
    matches: list[tuple[str, dict]] = []
    done_path = pool / "done" / f"{job_id}.json"
    if done_path.exists():
        data = read_candidate(done_path, job_id, exact=True)
        if data.get("id") != job_id:
            raise EvidenceError(f"done record ID mismatch in {done_path}")
        matches.append(("done", data))
    for state in ("queue", "claimed"):
        paths = (sorted((pool / state).glob("*.json")) if state == "queue"
                 else sorted(pool.glob("claimed/*/*.json")))
        for path in paths:
            data = read_candidate(path, job_id)
            if data is not None and data.get("id") == job_id:
                matches.append((state, data))
    if not matches:
        return None
    if len(matches) != 1:
        states = ", ".join(state for state, _ in matches)
        raise EvidenceError(f"ambiguous job {job_id}: {states}")
    return matches[0]


def discover(pool: Path) -> list[str]:
    ids = []
    for path in sorted((pool / "done").glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or data.get("id") != path.stem:
            continue
        if "gem4-wave" in str(data.get("desc", "")):
            ids.append(path.stem)
    return ids


def parse_specs(specs: list[str]) -> dict[tuple[str, str], str]:
    jobs: dict[tuple[str, str], str] = {}
    for spec in specs:
        lane_arm, separator, job_id = spec.partition("=")
        lane, arm_separator, arm = lane_arm.partition(":")
        if not separator or not arm_separator or not valid_job_id(job_id):
            raise ValueError(f"invalid spec {spec!r}; expected LANE:ARM=JOBID")
        if lane not in LANES or arm not in ("main", "port", "repeat"):
            raise ValueError(f"invalid lane/arm in {spec!r}")
        key = (lane, arm)
        if key in jobs:
            raise ValueError(f"duplicate spec for {lane}:{arm}")
        jobs[key] = job_id
    return jobs


def metrics_of(data: dict) -> dict:
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        raise EvidenceError("metrics must be an object")
    return metrics


def require_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvidenceError(f"{label} must be an integer")
    return value


def done_status(data: dict) -> str:
    local = require_int(data.get("local_exit"), "local_exit")
    parsed = require_int(metrics_of(data).get("exit_code"), "metrics.exit_code")
    if local != parsed:
        raise EvidenceError(f"exit-field conflict local_exit={local} metrics.exit_code={parsed}")
    return "ok" if local == 0 else "failed"


def require_finite_number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError(f"{label} must be numeric")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise EvidenceError(f"{label} must be finite") from error
    if not math.isfinite(result):
        raise EvidenceError(f"{label} must be finite")
    return result


def validate_metrics(data: dict) -> dict:
    metrics = metrics_of(data)
    for key in REQUIRED:
        if key not in metrics:
            raise EvidenceError(f"missing required metric {key}")
        value = require_finite_number(metrics[key], key)
        if key == "num_steps" and (value <= 0 or not value.is_integer()):
            raise EvidenceError("num_steps must be a positive integer")
    for key in DESCRIPTIVE:
        if key in metrics:
            require_finite_number(metrics[key], key)
    # pool.py writes elapsed_sec at the done-record top level, not in metrics.
    if "elapsed_sec" in data:
        elapsed = require_finite_number(data["elapsed_sec"], "elapsed_sec")
        if elapsed < 0:
            raise EvidenceError("elapsed_sec must be nonnegative")
    return metrics


def validate_identity(data: dict) -> dict:
    identity = {}
    for field in IDENTITY_FIELDS:
        if field not in data:
            raise EvidenceError(f"missing repeat identity field {field}")
        identity[field] = data[field]
    for field in ("commit", "worktree", "provider", "gpu", "extra"):
        if not isinstance(identity[field], str) or not identity[field]:
            raise EvidenceError(f"repeat identity {field} must be a non-empty string")
    if not SEED_RE.search(identity["extra"]):
        raise EvidenceError("repeat identity extra must contain an explicit numeric --seed")
    budget = require_finite_number(identity["time_budget"], "time_budget")
    if budget <= 0:
        raise EvidenceError("time_budget must be positive")
    return identity


def exit_display(data: dict) -> str:
    metrics = data.get("metrics")
    parsed = metrics.get("exit_code") if isinstance(metrics, dict) else None
    return f"local={data.get('local_exit')} parsed={parsed}"


def finished_time(data: dict) -> float:
    finished = require_finite_number(data.get("finished"), "finished")
    if finished <= 0:
        raise EvidenceError("finished must be positive")
    return finished


def run(args: argparse.Namespace) -> int:
    pool = Path(args.pool)
    try:
        explicit = parse_specs(args.specs)
    except ValueError as error:
        print(f"CLI ERROR: {error}")
        return 2
    jobs = dict(explicit)
    if not args.specs:
        jobs = parse_specs(DEFAULT_SPECS)

    if args.discover:
        # Explicit specs are immutable. Defaults yield only to valid successful
        # done resubmissions; failed/invalid discovered arms are ignored.
        best: dict[tuple[str, str], tuple[int, float, str]] = {
            key: ((2, float("inf"), job_id) if key in explicit
                  else (1, float("-inf"), job_id))
            for key, job_id in jobs.items()
        }
        for job_id in discover(pool):
            try:
                found = find_job(pool, job_id)
                if not found or found[0] != "done":
                    continue
                data = found[1]
                if done_status(data) != "ok":
                    print(f"[discover] ignored unsuccessful {job_id}")
                    continue
                validate_metrics(data)
                finished = finished_time(data)
            except EvidenceError as error:
                print(f"[discover] ignored invalid {job_id}: {error}")
                continue
            desc = str(data.get("desc", ""))
            lane = next((item for item in LANES if f" {item} " in desc), None)
            arm = ("repeat" if "repeat" in desc else
                   "main" if " MAIN " in desc else
                   "port" if "PORTED" in desc else None)
            if lane is None or arm is None:
                continue
            rank = (1, finished, job_id)
            key = (lane, arm)
            if key not in best or rank > best[key]:
                best[key] = rank
                jobs[key] = job_id
        for (lane, arm), job_id in sorted(jobs.items()):
            if (lane, arm) not in explicit and best.get((lane, arm), (0,))[0] < 2:
                print(f"[discover] {lane}:{arm}={job_id}")

    failures: set[tuple] = set()
    incomplete: set[tuple] = set()

    def fail(label: tuple, message: str) -> None:
        failures.add(label)
        print(message)

    def wait(label: tuple, message: str) -> None:
        incomplete.add(label)
        print(message)

    print("=== gem4 wave job states ===")
    state_of: dict[tuple[str, str], tuple[str, dict]] = {}
    status_of: dict[tuple[str, str], str] = {}
    for (lane, arm), job_id in sorted(jobs.items()):
        key = (lane, arm)
        try:
            found = find_job(pool, job_id)
        except EvidenceError as error:
            fail(key + ("lookup",), f"{lane:4s} {arm:6s} {job_id}: INVALID {error}")
            continue
        if not found:
            fail(key + ("lookup",), f"{lane:4s} {arm:6s} {job_id}: NOT FOUND")
            continue
        state, data = found
        print(f"{lane:4s} {arm:6s} {job_id}: {state:7s} {exit_display(data)} "
              f"desc={str(data.get('desc'))[:70]}")
        if state != "done":
            state_of[key] = (state, data)
            status_of[key] = "waiting"
            continue
        try:
            status = done_status(data)
            validate_metrics(data)
            finished_time(data)
        except EvidenceError as error:
            fail(key + ("evidence",), f"{lane:4s} {arm:6s} {job_id}: INVALID {error}")
            continue
        state_of[key] = (state, data)
        status_of[key] = status
        if status != "ok":
            fail(key + ("exit",), f"{lane:4s} {arm:6s} {job_id}: FAILED subprocess/log exit")

    active_lanes = [lane for lane in LANES if any(key[0] == lane for key in jobs)]
    print("\n=== lane comparisons (port - main; descriptive only) ===")
    for lane in active_lanes:
        main_key, port_key = (lane, "main"), (lane, "port")
        if main_key not in jobs or port_key not in jobs:
            wait((lane, "comparison"), f"{lane}: incomplete (main/port not both requested)")
            continue
        main, port = state_of.get(main_key), state_of.get(port_key)
        if not main or not port:
            wait((lane, "comparison"), f"{lane}: incomplete (job lookup failed)")
            continue
        if main[0] != "done" or port[0] != "done":
            wait((lane, "comparison"), f"{lane}: waiting (main={main[0]} port={port[0]})")
            continue
        if status_of.get(main_key) != "ok" or status_of.get(port_key) != "ok":
            fail((lane, "comparison"), f"{lane}: FAILED arm(s)")
            continue
        mm, pm = metrics_of(main[1]), metrics_of(port[1])
        print(f"{lane}: main={jobs[main_key]} port={jobs[port_key]}")
        for key in METRICS:
            delta = require_finite_number(pm[key] - mm[key], f"delta {key}")
            print(f"  {key:10s} main={mm[key]:<12g} port={pm[key]:<12g} "
                  f"delta={delta:+.6g}")
        for key in DESCRIPTIVE:
            if key in mm and key in pm:
                print(f"  {key:10s} main={mm[key]:<12g} port={pm[key]:<12g} "
                      "(descriptive)")

    print("\n=== determinism (identity + log-parsed quality fields) ===")
    for lane in active_lanes:
        port_key, repeat_key = (lane, "port"), (lane, "repeat")
        if repeat_key not in jobs:
            print(f"{lane}: repeat not requested")
            continue
        if port_key not in jobs:
            wait((lane, "determinism"), f"{lane}: incomplete (port not requested)")
            continue
        port, repeat = state_of.get(port_key), state_of.get(repeat_key)
        if not port or not repeat:
            wait((lane, "determinism"), f"{lane}: incomplete (job lookup failed)")
            continue
        if port[0] != "done" or repeat[0] != "done":
            wait((lane, "determinism"), f"{lane}: waiting (port={port[0]} repeat={repeat[0]})")
            continue
        if status_of.get(port_key) != "ok" or status_of.get(repeat_key) != "ok":
            fail((lane, "determinism"), f"{lane}: FAILED arm(s)")
            continue
        try:
            port_identity = validate_identity(port[1])
            repeat_identity = validate_identity(repeat[1])
        except EvidenceError as error:
            fail((lane, "determinism"), f"{lane}: DETERMINISM FAIL: invalid identity: {error}")
            continue
        identity_diffs = [key for key in IDENTITY_FIELDS
                          if port_identity[key] != repeat_identity[key]]
        if identity_diffs:
            fail((lane, "determinism"),
                 f"{lane}: DETERMINISM FAIL: repeat identity mismatch {identity_diffs}")
            continue
        pm, rm = metrics_of(port[1]), metrics_of(repeat[1])
        diffs = [key for key in REQUIRED if pm[key] != rm[key]]
        if diffs:
            fail((lane, "determinism"),
                 f"{lane}: DETERMINISM FAIL: differing quality/validity fields {diffs}")
            for key in diffs:
                print(f"  {key}: port={pm[key]} repeat={rm[key]}")
        else:
            print(f"{lane}: DETERMINISM PASS: repeat identity matched; "
                  f"{len(REQUIRED)} log-parsed quality/validity fields identical; "
                  "latency/VRAM/elapsed excluded (not a float bit-identity claim)")

    if failures:
        print(f"\nVERDICT: FAIL ({len(failures)} failure group(s); descriptive only)")
        return 1
    if incomplete:
        print(f"\nVERDICT: INCOMPLETE ({len(incomplete)} waiting/missing comparison group(s))")
        return 2
    print("\nVERDICT: COMPLETE; descriptive only, no quality/promotion claim "
          "without reviewer ruling.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("specs", nargs="*", help="LANE:ARM=JOBID")
    parser.add_argument("--pool", default=str(DEFAULT_POOL))
    parser.add_argument("--discover", action="store_true",
                        help="retain defaults and add valid successful done gem4-wave jobs")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (EvidenceError, OSError, UnicodeError, json.JSONDecodeError, ValueError,
            TypeError, OverflowError) as error:
        print(f"VERDICT: FAIL (invalid input/evidence: {type(error).__name__}: {error})")
        return 1


if __name__ == "__main__":
    sys.exit(main())
