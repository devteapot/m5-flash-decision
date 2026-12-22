#!/usr/bin/env python3
"""Gem4 GO-wave result analysis (descriptive, not a promotion claim).

Usage:
    python3 tools/gem4_wave_analysis.py [LANE:ARM=JOBID ...]
    python3 tools/gem4_wave_analysis.py --discover

LANE is P1, P2, or V162; ARM is main, port, or repeat. Defaults include the
P1/P2 determinism repeats. --discover retains those defaults and adds done
jobs whose descriptions contain gem4-wave. Explicit specs take precedence;
discovered successful resubmissions may replace default specs.

Exit status: 0 = requested comparisons complete without a failure, 1 = missing
or failed evidence/a determinism mismatch, 2 = requested evidence is still
incomplete or the CLI is invalid. Determinism compares log-parsed quality
fields and num_steps only; latency, VRAM, and elapsed time are descriptive.
"""

from __future__ import annotations

import argparse
import json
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


def find_job(pool: Path, job_id: str) -> tuple[str, dict] | None:
    path = pool / "done" / f"{job_id}.json"
    if path.exists():
        return "done", json.loads(path.read_text())
    queue = pool / "queue"
    path = queue / f"{job_id}.json"
    if not path.exists():
        matches = sorted(queue.glob(f"*-{job_id}.json"))
        path = matches[0] if matches else path
    if path.exists():
        return "queue", json.loads(path.read_text())
    for path in sorted(pool.glob(f"claimed/*/{job_id}.json")):
        return "claimed", json.loads(path.read_text())
    return None


def discover(pool: Path) -> list[str]:
    ids = []
    for path in sorted((pool / "done").glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if "gem4-wave" in str(data.get("desc", "")):
            ids.append(path.stem)
    return ids


def parse_specs(specs: list[str]) -> dict[tuple[str, str], str]:
    jobs: dict[tuple[str, str], str] = {}
    for spec in specs:
        lane_arm, separator, job_id = spec.partition("=")
        lane, arm_separator, arm = lane_arm.partition(":")
        if not separator or not arm_separator or not job_id:
            raise ValueError(f"invalid spec {spec!r}; expected LANE:ARM=JOBID")
        if lane not in LANES or arm not in ("main", "port", "repeat"):
            raise ValueError(f"invalid lane/arm in {spec!r}")
        jobs[(lane, arm)] = job_id
    return jobs


def exit_code(data: dict) -> int | None:
    metrics = data.get("metrics") or {}
    return metrics.get("exit_code", data.get("local_exit"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("specs", nargs="*", help="LANE:ARM=JOBID")
    parser.add_argument("--pool", default=str(DEFAULT_POOL))
    parser.add_argument("--discover", action="store_true",
                        help="retain defaults and add done gem4-wave jobs")
    args = parser.parse_args(argv)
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
        # Explicit specs are immutable. Defaults yield to a successful done
        # resubmission, but never to a failed discovered arm.
        best: dict[tuple[str, str], tuple[int, float, str]] = {
            key: ((2, float("inf"), job_id) if key in explicit
                  else (1, float("-inf"), job_id))
            for key, job_id in jobs.items()
        }
        for job_id in discover(pool):
            found = find_job(pool, job_id)
            if not found or found[0] != "done":
                continue
            data = found[1]
            desc = str(data.get("desc", ""))
            lane = next((item for item in LANES if f" {item} " in desc), None)
            arm = ("repeat" if "repeat" in desc else
                   "main" if " MAIN " in desc else
                   "port" if "PORTED" in desc else None)
            if lane is None or arm is None:
                continue
            rank = (1 if exit_code(data) == 0 else 0,
                    float(data.get("finished") or 0), job_id)
            key = (lane, arm)
            if key not in best or rank > best[key]:
                best[key] = rank
                jobs[key] = job_id
        for (lane, arm), job_id in sorted(jobs.items()):
            if (lane, arm) not in explicit and best.get((lane, arm), (0,))[0] < 2:
                print(f"[discover] {lane}:{arm}={job_id}")

    failures = 0
    incomplete = 0
    print("=== gem4 wave job states ===")
    state_of: dict[tuple[str, str], tuple[str, dict]] = {}
    for (lane, arm), job_id in sorted(jobs.items()):
        found = find_job(pool, job_id)
        if not found:
            print(f"{lane:4s} {arm:6s} {job_id}: NOT FOUND")
            failures += 1
            continue
        state, data = found
        state_of[(lane, arm)] = (state, data)
        print(f"{lane:4s} {arm:6s} {job_id}: {state:7s} exit={exit_code(data)} "
              f"desc={str(data.get('desc'))[:70]}")

    active_lanes = [lane for lane in LANES if any(key[0] == lane for key in jobs)]
    print("\n=== lane comparisons (port - main; descriptive only) ===")
    for lane in active_lanes:
        if (lane, "main") not in jobs or (lane, "port") not in jobs:
            print(f"{lane}: incomplete (main/port not both requested)")
            incomplete += 1
            continue
        main = state_of.get((lane, "main"))
        port = state_of.get((lane, "port"))
        if not main or not port:
            print(f"{lane}: incomplete (job lookup failed)")
            incomplete += 1
            continue
        if main[0] != "done" or port[0] != "done":
            print(f"{lane}: waiting (main={main[0]} port={port[0]})")
            incomplete += 1
            continue
        mm, pm = main[1].get("metrics") or {}, port[1].get("metrics") or {}
        if exit_code(main[1]) != 0 or exit_code(port[1]) != 0:
            print(f"{lane}: FAILED arm(s) main_exit={exit_code(main[1])} "
                  f"port_exit={exit_code(port[1])}")
            failures += 1
            continue
        missing = [key for key in REQUIRED if key not in mm or key not in pm]
        if missing:
            print(f"{lane}: FAILED missing required metric fields {missing}")
            failures += 1
        print(f"{lane}: main={jobs[(lane, 'main')]} port={jobs[(lane, 'port')]}")
        for key in METRICS:
            if key in mm and key in pm:
                print(f"  {key:10s} main={mm[key]:<12g} port={pm[key]:<12g} "
                      f"delta={pm[key]-mm[key]:+.6g}")
        for key in DESCRIPTIVE:
            if key in mm and key in pm:
                print(f"  {key:10s} main={mm[key]:<12g} port={pm[key]:<12g} "
                      "(descriptive)")

    print("\n=== determinism (port vs repeat; log-parsed fields) ===")
    for lane in active_lanes:
        if (lane, "repeat") not in jobs:
            print(f"{lane}: repeat not requested")
            continue
        if (lane, "port") not in jobs:
            print(f"{lane}: incomplete (port not requested)")
            incomplete += 1
            continue
        port = state_of.get((lane, "port"))
        repeat = state_of.get((lane, "repeat"))
        if not port or not repeat:
            print(f"{lane}: incomplete (job lookup failed)")
            incomplete += 1
            continue
        if port[0] != "done" or repeat[0] != "done":
            print(f"{lane}: waiting (port={port[0]} repeat={repeat[0]})")
            incomplete += 1
            continue
        pm, rm = port[1].get("metrics") or {}, repeat[1].get("metrics") or {}
        if exit_code(port[1]) != 0 or exit_code(repeat[1]) != 0:
            print(f"{lane}: FAILED arm(s) port_exit={exit_code(port[1])} "
                  f"repeat_exit={exit_code(repeat[1])}")
            failures += 1
            continue
        missing = [key for key in REQUIRED if key not in pm or key not in rm]
        if missing:
            print(f"{lane}: DETERMINISM FAIL: missing required fields {missing}")
            failures += 1
            continue
        diffs = [key for key in REQUIRED if pm.get(key) != rm.get(key)]
        if diffs:
            print(f"{lane}: DETERMINISM FAIL: differing quality/validity fields {diffs}")
            for key in diffs:
                print(f"  {key}: port={pm.get(key)} repeat={rm.get(key)}")
            failures += 1
        else:
            print(f"{lane}: DETERMINISM PASS: {len(REQUIRED)} log-parsed "
                  "quality/validity fields identical; latency/VRAM/elapsed "
                  "excluded (not a float bit-identity claim)")

    if failures:
        print(f"\nVERDICT: FAIL ({failures} failure(s); descriptive only)")
        return 1
    if incomplete:
        print(f"\nVERDICT: INCOMPLETE ({incomplete} waiting/missing comparison(s))")
        return 2
    print("\nVERDICT: COMPLETE; descriptive only, no quality/promotion claim "
          "without reviewer ruling.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
