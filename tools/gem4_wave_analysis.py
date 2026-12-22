#!/usr/bin/env python3
"""Gem4 GO-wave result analysis (gem4-port seat).

Compares done-JSON metrics across the wave arms and prints a concrete
verdict table. Descriptive only: no quality/promotion claim without a
reviewer ruling.

Usage:
    python3 tools/gem4_wave_analysis.py [LANE:ARM=JOBID ...]
    python3 tools/gem4_wave_analysis.py --discover   # auto-add done jobs
                                                     # whose desc has gem4-wave:

Specs default to the current wave. LANE in {P1,P2,V162}; ARM in
{main,port,repeat}. Job state is read from the shared pool dir
(--pool, default /home/carlid/dev/m5-flash-decision/pool): queue/, claimed/,
done/. A lane comparison is printed only when both arms are done with
exit_code 0; the V162 determinism check compares port vs repeat field-by-field.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_POOL = Path("/home/carlid/dev/m5-flash-decision/pool")

DEFAULT_SPECS = [
    "P1:main=178a5a6c",     # lead's rig/main 49c7ed2 P1 confirmation run
    "P1:port=ea91d7b0",     # fresh fixed-HEAD wave (gem4-wave-fix:)
    "P2:main=8ded622d",
    "P2:port=4dd40e97",
    "V162:main=4a089f26",
    "V162:port=e86b9bb4",
    "V162:repeat=84df915d",
]

METRICS = ["val_nll", "val_brier", "val_kl", "val_ece", "val_acc"]
DESCRIPTIVE = ["latency_ms", "peak_vram_mb", "num_steps", "elapsed_sec"]


def find_job(pool: Path, job_id: str) -> tuple[str, dict] | None:
    for state in ("done", "queue"):
        p = pool / state / f"{job_id}.json"
        if p.exists():
            return state, json.loads(p.read_text())
    for p in sorted(pool.glob(f"claimed/*/{job_id}.json")):
        return "claimed", json.loads(p.read_text())
    return None


def discover(pool: Path) -> list[str]:
    ids = []
    for p in sorted((pool / "done").glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        # Matches both "gem4-wave:" and "gem4-wave-fix:" desc prefixes.
        if "gem4-wave" in str(d.get("desc", "")):
            ids.append(p.stem)
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="*", help="LANE:ARM=JOBID")
    ap.add_argument("--pool", default=str(DEFAULT_POOL))
    ap.add_argument("--discover", action="store_true",
                    help="auto-add done gem4-wave jobs (port/resubmit arms)")
    args = ap.parse_args()
    pool = Path(args.pool)

    specs = list(args.specs)
    jobs: dict[tuple[str, str], str] = {}
    if not specs and not args.discover:
        specs = list(DEFAULT_SPECS)
    for spec in specs:
        lane_arm, job_id = spec.split("=", 1)
        lane, arm = lane_arm.split(":", 1)
        jobs[(lane, arm)] = job_id
    if args.discover:
        # Collect every done gem4-wave job; per (lane, arm) prefer explicit
        # specs, then exit 0, then the latest finished timestamp (resubmitted
        # arms supersede failed ones).
        best: dict[tuple[str, str], tuple[int, float, str]] = {
            key: (2, float("inf"), job_id) for key, job_id in jobs.items()
        }
        for job_id in discover(pool):
            found = find_job(pool, job_id)
            if not found or found[0] != "done":
                continue
            d = found[1]
            desc = str(d.get("desc", ""))
            lane = next((l for l in ("P1", "P2", "V162") if f" {l} " in desc), None)
            if lane is None:
                continue
            arm = ("repeat" if "repeat" in desc else
                   "main" if " MAIN " in desc else
                   "port" if "PORTED" in desc else None)
            if arm is None:
                continue
            m = d.get("metrics") or {}
            rank = (1 if m.get("exit_code") == 0 else 0,
                    float(d.get("finished") or 0), job_id)
            key = (lane, arm)
            if key not in best or rank > best[key]:
                best[key] = rank
                jobs[key] = job_id
        for (lane, arm), job_id in sorted(jobs.items()):
            if best.get((lane, arm), (0,))[0] < 2:
                print(f"[discover] {lane}:{arm}={job_id}")

    print("=== gem4 wave job states ===")
    state_of: dict[tuple[str, str], tuple[str, dict]] = {}
    for (lane, arm), job_id in sorted(jobs.items()):
        found = find_job(pool, job_id)
        if not found:
            print(f"{lane:4s} {arm:6s} {job_id}: NOT FOUND")
            continue
        state, d = found
        state_of[(lane, arm)] = (state, d)
        m = d.get("metrics") or {}
        exit_code = m.get("exit_code", d.get("local_exit"))
        print(f"{lane:4s} {arm:6s} {job_id}: {state:7s} exit={exit_code} "
              f"desc={str(d.get('desc'))[:70]}")

    print("\n=== lane comparisons (port - main; descriptive only) ===")
    for lane in ("P1", "P2", "V162"):
        main = state_of.get((lane, "main"))
        port = state_of.get((lane, "port"))
        if not main or not port:
            print(f"{lane}: incomplete (main={bool(main)} port={bool(port)})")
            continue
        if main[0] != "done" or port[0] != "done":
            print(f"{lane}: waiting (main={main[0]} port={port[0]})")
            continue
        mm, pm = main[1].get("metrics") or {}, port[1].get("metrics") or {}
        if mm.get("exit_code") != 0 or pm.get("exit_code") != 0:
            print(f"{lane}: FAILED arm(s) main_exit={mm.get('exit_code')} "
                  f"port_exit={pm.get('exit_code')}")
            continue
        print(f"{lane}: main={jobs[(lane,'main')]} port={jobs[(lane,'port')]}")
        for k in METRICS:
            if k in mm and k in pm:
                print(f"  {k:10s} main={mm[k]:<12g} port={pm[k]:<12g} "
                      f"delta={pm[k]-mm[k]:+.6g}")
        for k in DESCRIPTIVE:
            if k in mm and k in pm:
                print(f"  {k:10s} main={mm[k]:<12g} port={pm[k]:<12g} (descriptive)")

    print("\n=== V162 determinism (port vs repeat, must be bit-identical) ===")
    port = state_of.get(("V162", "port"))
    repeat = state_of.get(("V162", "repeat"))
    if not port or not repeat:
        print("incomplete")
    elif port[0] != "done" or repeat[0] != "done":
        print(f"waiting (port={port[0]} repeat={repeat[0]})")
    else:
        pm, rm = port[1].get("metrics") or {}, repeat[1].get("metrics") or {}
        if pm.get("exit_code") != 0 or rm.get("exit_code") != 0:
            print(f"FAILED arm(s) port_exit={pm.get('exit_code')} "
                  f"repeat_exit={rm.get('exit_code')}")
        else:
            keys = sorted(set(pm) | set(rm))
            diffs = [k for k in keys if pm.get(k) != rm.get(k)]
            if diffs:
                print(f"DETERMINISM FAIL: differing fields {diffs}")
                for k in diffs:
                    print(f"  {k}: port={pm.get(k)} repeat={rm.get(k)}")
            else:
                print(f"DETERMINISM PASS: all {len(keys)} metric fields "
                      f"bit-identical")

    print("\nVERDICT: descriptive only; no quality/promotion claim without "
          "reviewer ruling.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
