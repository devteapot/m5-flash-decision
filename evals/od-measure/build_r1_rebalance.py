#!/usr/bin/env python3
"""Build the od-data R1 rebalance arm on the real approved 25,100 rows.

Runs the producer plan (deterministic, salt=21, same as baseline), then
builds rebalanced TRAIN binaries with qtype ratio matching toward OD
reference ratios. Val/test remain byte-identical.

Usage (from wt/od-data):
    python3 evals/od-measure/build_r1_rebalance.py

Output:
    data/r1-rebalanced/          (ignored binaries)
    data/r1-rebalance-manifest.json  (aggregate manifest)
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import od_data_rebalance as rb
import realnl_training_producer as prod

SRC_DATA_DIR = "/home/carlid/dev/m5-rig/wt/lead-realnl-run/data"
ROWS_JSONL = str(WT_ROOT / "private" / "licensed-rows.jsonl")
OD_JSONL = "/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl"
SOURCE_SHA256 = "44aa2a8d96f8eb68a61f7e52a2acaecb77669295ad6d62a83e447dc1c7e4e5a7"
OUT_DIR = str(WT_ROOT / "data" / "r1-rebalanced")
MANIFEST_OUT = str(WT_ROOT / "data" / "r1-rebalance-manifest.json")

# R1: conservative rebalance — only score doubled (max_multiplier=2.0)
MAX_MULTIPLIER = 2.0
CURRICULUM = None  # R1 is rebalance-only; curriculum is R2


def main():
    print("=== od-data R1 rebalance build ===", file=sys.stderr)
    print(f"Source rows: {ROWS_JSONL}", file=sys.stderr)
    print(f"Source SHA256: {SOURCE_SHA256}", file=sys.stderr)
    print(f"Src binaries: {SRC_DATA_DIR}", file=sys.stderr)
    print(f"Out dir: {OUT_DIR}", file=sys.stderr)
    print(f"Max multiplier: {MAX_MULTIPLIER}", file=sys.stderr)
    print(f"Curriculum: {CURRICULUM}", file=sys.stderr)

    # Step 1: Run producer plan (deterministic, ~5 min)
    print("Step 1: Running producer plan...", file=sys.stderr)
    rows, actual_sha = prod._read_jsonl_single_buffer(ROWS_JSONL)
    if actual_sha != SOURCE_SHA256:
        raise ValueError(f"source_sha256 mismatch: {actual_sha}")
    print(f"  Loaded {len(rows)} rows, SHA verified", file=sys.stderr)

    od_rows, od_sha = prod._read_jsonl_single_buffer(OD_JSONL)
    if od_sha != rb.db.OD_JSONL_SHA256:
        raise ValueError(f"OD sha mismatch: {od_sha}")
    print(f"  Loaded {len(od_rows)} OD reference rows, SHA verified", file=sys.stderr)

    plan = prod.plan_training_set(rows, od_rows, source_sha256=SOURCE_SHA256)
    print(f"  Plan: {len(plan['members'])} members, salt={plan['split']['salt']}", file=sys.stderr)

    # Verify plan matches baseline
    if len(plan["members"]) != 25100:
        raise ValueError(f"expected 25100 members, got {len(plan['members'])}")
    if plan["split"]["salt"] != 21:
        raise ValueError(f"expected salt=21, got {plan['split']['salt']}")
    split_counts = plan["split"]["counts"]
    print(f"  Split: train={split_counts['train']} val={split_counts['val']} test={split_counts['test']}", file=sys.stderr)
    if split_counts != {"train": 19580, "val": 2513, "test": 3007}:
        raise ValueError(f"split mismatch: {split_counts}")

    # Step 2: Build rebalanced binaries
    print("Step 2: Building rebalanced binaries...", file=sys.stderr)
    manifest = rb.produce_rebalance(
        src_data_dir=SRC_DATA_DIR,
        out_dir=OUT_DIR,
        plan=plan,
        max_multiplier=MAX_MULTIPLIER,
        curriculum=CURRICULUM,
        require_ignored=True,
    )

    # Step 3: Save manifest
    with open(MANIFEST_OUT, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    print(f"Step 3: Manifest saved to {MANIFEST_OUT}", file=sys.stderr)

    # Step 4: Print summary
    print("=== SUMMARY ===", file=sys.stderr)
    print(f"Status: {manifest['status']}", file=sys.stderr)
    if manifest["status"] == "PASS":
        r = manifest["rebalance"]
        print(f"Multipliers: {r['multipliers']}", file=sys.stderr)
        print(f"Projected train rows: {r['projected_train_rows']}", file=sys.stderr)
        print(f"Projected ratios: {r['projected_train_ratios']}", file=sys.stderr)
        print(f"OD target ratios: {r['od_target_ratios']}", file=sys.stderr)
        bw = manifest["binaries_written"]
        for s in ("train", "val", "test"):
            print(f"  {s}: {bw[s]['src_rows']} -> {bw[s]['out_rows']} rows", file=sys.stderr)
        print(f"Val/test byte-identical: {manifest['constraints']['val_test_byte_identical_verified']}", file=sys.stderr)
    else:
        print(f"Blocking reasons: {manifest.get('blocking_reasons')}", file=sys.stderr)

    return 0 if manifest["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
