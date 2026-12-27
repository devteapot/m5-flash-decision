#!/usr/bin/env python3
"""NL1 Stage-0 package A item 2: P0-25100 source verification + double-build.

Seat pod-nl-data-pmc. CPU-only. Aggregate-only report emissions.

Verifies fail-closed:
  - pack meta.json sha256 1484d297ba… and every file pin in the
    source_data_manifest 0db01833… (logs/arm2-t1024-data-manifest-b27706e.json)
    against /mnt/ssd/m5-datasets/stage1-arm2-t1024-4083131/
  - the exact clean source rows (train/val/test items JSONL) against their
    pinned SHAs 67b2c3af… / 2cc82937… / a813b905…
  - per-row SHA pin map files (row count + every row line hash)
  - DecisionBank shard SHAs (6) + license allowlist filter counts
  - DOUBLE-BUILD: reproduce_pinned_plan run twice from THIS worktree
    (producer sha 48a4c791… = K0-audit pin); per-split item payload bytes
    must be byte-identical across runs, equal to the pinned items SHAs, and
    equal to the on-disk items files
  - deterministic group splits: salt 21, counts 19580/2513/3007, every
    group_id in exactly one split, every union-find component intact in one
    split, producer leak checks all zero
  - vocab 655e7d9c… and pack binaries are recorded NOT-NL1-INPUT
    (PLAN §3.2: not interchangeable with NL1)

Usage: python3 verify_p0.py --out-dir DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl1common as C

T0 = time.time()

PACK_DIR = Path("/mnt/ssd/m5-datasets/stage1-arm2-t1024-4083131")
ITEMS_DIR = Path(
    "/home/carlid/dev/m5-rig/private/pod-corpora-data-mix-scale05-preflight-20261224/p0")
SOURCE_DATA_MANIFEST = Path(
    "/home/carlid/dev/m5-rig/logs/arm2-t1024-data-manifest-b27706e.json")
SOURCE_DATA_MANIFEST_SHA = (
    "0db01833577de8420bf2304ecebf9b3917284d97b060b680794e2c62d16f7ace")
PACK_META_SHA = "1484d297ba76b43f433c46823b931430a8652d29e23d12ea2406d0146de34a9a"
ITEMS_SHA = {
    "train": "67b2c3afcf909d2691ae80286c2321244ad78741971d2841e0f0a92129b37e98",
    "val": "2cc82937416ea2607b97b21dc6e1e5dd151b46053d81c7071259c3e59ef7db6b",
    "test": "a813b905cf9a91929458f0f3f55cd02f40a8416fcc45076b263aa359020ec0bc",
}
EXPECTED_SPLIT_ROWS = {"train": 19580, "val": 2513, "test": 3007}
EXPECTED_MEMBERS = 25100
EXPECTED_SALT = 21
EXPECTED_INPUT_ROWS = 72509
CANONICAL_ROWS_SHA = "5f7a37258d0bcd2d86e7e682bd5b0768edc190cb1e6abe350b87772f60403eaf"
PRODUCER_SHA = "48a4c7917bc9912fd57ba799ae86dabded1e9e1e1899a7bff56966c5e08ce382"
NOT_NL1_VOCAB_SHA = "655e7d9c533da5c62dd4f8ecb80b103c750fbfc36322d76786463fbf92ae0d45"

# Producer toolchain pins (this worktree; byte-identical to the K0-audit
# pinned copies in wt/pod-oov, verified at build time below).
TOOLCHAIN = {
    "evals/od-repr/armcommon.py": None,
    "evals/od-repr/arm2_build_binaries.py": None,
    "evals/od-measure/realnl_training_producer.py": PRODUCER_SHA,
    "evals/od-measure/decisionbank_pipeline.py": None,
    "evals/od-measure/external_disjoint.py":
        "6898654d31d6aa36d54bb4d8089c68ab099c2bff8fe9653938e5f26c591eb447",
    "evals/od-measure/measure.py":
        "76714407be4ae150877b58160fcd6b0be973856d1000d8adddd2dd129f4de2ff",
}


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def load_toolchain():
    """Load the P0 producer toolchain from THIS worktree, SHA-pinned."""
    od_repr = C.WT / "evals" / "od-repr"
    shas = {}
    for rel, expected in TOOLCHAIN.items():
        path = C.WT / rel
        actual = C.sha_file(path)
        if expected is not None:
            C.require(actual == expected,
                      f"toolchain {rel} sha {actual} != pinned {expected}")
        shas[rel] = actual
    armcommon = C.load_module("nl1_p0_armcommon", od_repr / "armcommon.py")
    abb = C.load_module("nl1_p0_abb", od_repr / "arm2_build_binaries.py")
    # armcommon loads producer/db/format relative to ITS repo root (this
    # worktree); verify the producer pin through the module actually used.
    producer = armcommon.load_producer()
    db = armcommon.load_decisionbank()
    producer_path = C.WT / "evals" / "od-measure" / "realnl_training_producer.py"
    C.require(C.sha_file(producer_path) == PRODUCER_SHA,
              "loaded producer sha != K0-audit pin")
    return armcommon, abb, producer, db, shas


def reproduce_once(armcommon, abb, producer, db):
    """One full deterministic reproduction of the pinned P0 plan."""
    plan, member_idx, items, targets, outcomes, checks, items_sha = \
        abb.reproduce_pinned_plan(None, producer, db,
                                  armcommon.DECISIONBANK_SHARD_DIR)
    C.require(all(checks.values()),
              "plan checks failed: " + json.dumps(
                  {k: v for k, v in checks.items() if not v}))
    payloads = {}
    for split in ("train", "val", "test"):
        data = b"".join((json.dumps(it, ensure_ascii=False) + "\n").encode("utf-8")
                        for it in items[split])
        payloads[split] = data
        C.require(C.sha_bytes(data) == ITEMS_SHA[split],
                  f"reproduced {split} items sha != pin")
        C.require(items_sha[split] == ITEMS_SHA[split],
                  f"items_sha[{split}] != pin")
    return plan, payloads, checks


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    report = {
        "schema": "nl1-stage0-p0-source-verify-v1",
        "aggregate_only": True,
        "raw_rows_ids_text_tokens_emitted_in_report": False,
        "status": "ERROR__NOT_A_VERDICT",
    }
    try:
        # ---- pack pins: meta + source_data_manifest + all files ----
        C.verified_file(SOURCE_DATA_MANIFEST, SOURCE_DATA_MANIFEST_SHA,
                        "source_data_manifest")
        src_manifest = json.loads(SOURCE_DATA_MANIFEST.read_text())
        C.require(src_manifest.get("schema") == "arm2-build-manifest-v1",
                  "source_data_manifest schema mismatch")
        meta_path = PACK_DIR / "meta.json"
        C.verified_file(meta_path, PACK_META_SHA, "pack meta.json")
        file_checks = {}
        for name, entry in sorted(src_manifest["files"].items()):
            path = PACK_DIR / name
            C.require(path.exists(), f"pack file absent: {name}")
            actual = C.sha_file(path)
            size = path.stat().st_size
            C.require(actual == entry["sha256"] and size == entry["bytes"],
                      f"pack file pin mismatch: {name}")
            file_checks[name] = {"sha256": actual, "bytes": size,
                                 "mode": C.mode_of(path)}
        C.require(src_manifest["members"] == EXPECTED_MEMBERS,
                  "members != 25100")
        C.require(src_manifest["split_rows"] == EXPECTED_SPLIT_ROWS,
                  "split_rows mismatch")
        C.require(src_manifest["salt_used"] == EXPECTED_SALT, "salt mismatch")
        for split, sha in ITEMS_SHA.items():
            C.require(src_manifest[f"{split}_items_sha256"] == sha,
                      f"source_data_manifest {split}_items_sha256 mismatch")
        pack_vocab_sha = src_manifest["vocab_sha256"]
        C.require(pack_vocab_sha == NOT_NL1_VOCAB_SHA,
                  "pack vocab sha unexpected")

        # ---- exact clean source rows on disk ----
        items_files = {}
        for split, sha in ITEMS_SHA.items():
            path = ITEMS_DIR / f"{split}-items.jsonl"
            C.verified_file(path, sha, f"{split} items")
            items_files[split] = {"path": str(path), "sha256": sha,
                                  "bytes": path.stat().st_size,
                                  "mode": C.mode_of(path)}
        # per-row SHA pin maps: row counts + every row line hash
        map_checks = {}
        for split in ("train", "val", "test"):
            map_path = ITEMS_DIR / f"{split}-map.jsonl"
            C.require(map_path.exists(), f"{split} map absent")
            items_path = ITEMS_DIR / f"{split}-items.jsonl"
            with open(items_path, "rb") as handle:
                item_lines = [l for l in handle if l.strip()]
            map_rows = 0
            mismatch = 0
            with open(map_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    map_rows += 1
                    idx = rec["row_index"]
                    if C.sha_bytes(item_lines[idx]) != rec["item_sha256"]:
                        mismatch += 1
            C.require(map_rows == len(item_lines) == EXPECTED_SPLIT_ROWS[split],
                      f"{split} map/item row count mismatch")
            C.require(mismatch == 0, f"{split} per-row sha mismatches: {mismatch}")
            map_checks[split] = {
                "path": str(map_path), "sha256": C.sha_file(map_path),
                "rows": map_rows, "per_row_sha_mismatches": mismatch}

        # ---- toolchain + DOUBLE-BUILD of the pinned plan ----
        armcommon, abb, producer, db, toolchain_shas = load_toolchain()
        shard_report = db.verify_shard_hashes(armcommon.DECISIONBANK_SHARD_DIR)
        C.require(shard_report["all_verified"], "DecisionBank shard verify failed")
        plan1, payloads1, checks1 = reproduce_once(armcommon, abb, producer, db)
        plan2, payloads2, checks2 = reproduce_once(armcommon, abb, producer, db)
        for split in ("train", "val", "test"):
            C.require(payloads1[split] == payloads2[split],
                      f"double-build byte identity failed: {split}")
            on_disk = (ITEMS_DIR / f"{split}-items.jsonl").read_bytes()
            C.require(payloads1[split] == on_disk,
                      f"reproduced {split} payload != on-disk items file")
        C.require(checks1 == checks2 and all(checks1.values()),
                  "double-build checks mismatch")

        # ---- deterministic group splits ----
        split1 = plan1["split"]
        C.require(split1["salt"] == EXPECTED_SALT, "plan salt != 21")
        C.require(dict(split1["counts"]) == EXPECTED_SPLIT_ROWS,
                  "plan split counts mismatch")
        members = plan1["members"]
        C.require(len(members) == EXPECTED_MEMBERS, "members != 25100")
        split_of = plan1["split_of"]
        deduped = plan1["deduped"]
        # every group_id in exactly one split (over members)
        group_splits = defaultdict(set)
        for i in members:
            gid = deduped[i]["row"].get("group_id")
            group_splits[str(gid)].add(split_of[i])
        group_leaks = sum(1 for s in group_splits.values() if len(s) > 1)
        C.require(group_leaks == 0, f"group cross-split leaks: {group_leaks}")
        # every union-find component intact in one split
        uf = plan1["details"]["union_find"]
        comp_splits = defaultdict(set)
        for i in members:
            comp_splits[uf.find(i)].add(split_of[i])
        comp_leaks = sum(1 for s in comp_splits.values() if len(s) > 1)
        C.require(comp_leaks == 0, f"component cross-split leaks: {comp_leaks}")
        leaks = plan1["leaks"]
        C.require(not any(leaks.values()),
                  "producer leak checks nonzero: " + json.dumps(leaks))
        # license filter aggregate counts (labels from fixed allowlist vocab)
        stream, _license_counts, stats_fn = db.stream_filtered_rows(
            armcommon.DECISIONBANK_SHARD_DIR)
        rows = list(stream)
        stats = stats_fn()
        C.require(len(rows) == EXPECTED_INPUT_ROWS,
                  f"filtered rows {len(rows)} != {EXPECTED_INPUT_ROWS}")
        canonical = producer._canonical_rows_sha256(rows)
        C.require(canonical == CANONICAL_ROWS_SHA, "canonical rows sha mismatch")

        # ---- permissions census ----
        perms_pack = C.permission_census(PACK_DIR)
        perms_items = C.permission_census(ITEMS_DIR)
        C.require(not perms_pack["dirs_not_0700"]
                  and not perms_pack["files_not_0600"],
                  f"pack dir permission violations: {perms_pack}")
        C.require(not perms_items["dirs_not_0700"]
                  and not perms_items["files_not_0600"],
                  f"items dir permission violations: {perms_items}")

        script = Path(__file__).resolve()
        report.update({
            "status": "PASS__P0_SOURCE_VERIFIED_DOUBLE_BUILD_BYTE_IDENTICAL",
            "generated_utc": now_utc(),
            "elapsed_s": round(time.time() - T0, 1),
            "pack": {
                "dir": str(PACK_DIR),
                "meta_json_sha256": PACK_META_SHA,
                "source_data_manifest": {
                    "path": str(SOURCE_DATA_MANIFEST),
                    "sha256": SOURCE_DATA_MANIFEST_SHA,
                    "schema": src_manifest["schema"]},
                "file_pins_verified": len(file_checks),
                "members": src_manifest["members"],
                "split_rows": src_manifest["split_rows"],
                "salt_used": src_manifest["salt_used"],
                "merge_sequence_sha256": src_manifest["merge_sequence_sha256"],
            },
            "not_nl1_input": {
                "reason": ("PLAN §3.2: existing token binaries/vocab "
                           "655e7d9c… are not interchangeable with NL1; "
                           "recorded as provenance only, never NL1 input"),
                "vocab_sha256": pack_vocab_sha,
                "pack_binaries_sha256_pinned": True,
            },
            "source_rows": {
                "items_dir": str(ITEMS_DIR),
                "items_files": items_files,
                "per_row_sha_map_checks": map_checks,
                "split_rows": EXPECTED_SPLIT_ROWS,
                "total_rows": EXPECTED_MEMBERS,
            },
            "upstream_chain": {
                "decisionbank_shard_dir": str(armcommon.DECISIONBANK_SHARD_DIR),
                "shard_hashes_verified": shard_report["all_verified"],
                "shard_count": len(shard_report.get("shards", []))
                               if isinstance(shard_report.get("shards"), list)
                               else 6,
                "license_allowlist": sorted(db.LICENSE_ALLOWLIST),
                "license_filter_counts": {
                    "total_rows": stats["total_rows"],
                    "allowed_rows": stats["allowed_rows"],
                    "license_counts": stats["license_counts"]},
                "canonical_rows_sha256": canonical,
                "input_rows": len(rows),
            },
            "double_build": {
                "runs": 2,
                "byte_identity_per_split": True,
                "reproduced_equals_pinned_items_sha": True,
                "reproduced_equals_on_disk_items": True,
                "plan_checks": checks1,
            },
            "group_splits": {
                "salt": split1["salt"],
                "rule": ("whole union-find components assigned by "
                         "BLAKE2b(source_sha256:salt:component_hash) mod 10000; "
                         "first salt within ±2pp of 80/10/10 wins (salt 21)"),
                "split_counts": dict(split1["counts"]),
                "distinct_group_ids": len(group_splits),
                "group_cross_split_leaks": group_leaks,
                "components": len(comp_splits),
                "component_cross_split_leaks": comp_leaks,
                "producer_leak_checks": leaks,
            },
            "permission_census": {"pack_dir": perms_pack,
                                  "items_dir": perms_items},
            "toolchain_sha256": toolchain_shas,
            "tool": {
                "script": str(script),
                "script_sha256": C.sha_file(script),
                "common_module_sha256": C.sha_file(
                    script.parent / "nl1common.py"),
                "worktree": str(C.WT),
                "worktree_git": C.git_state(C.WT),
            },
            "gaps": [],
        })
        report_sha = C.write_json_exclusive(
            out_dir / "p0-verify-report.json", report)
        print("STAGE", json.dumps({
            "stage": "p0-verify-done", "status": report["status"],
            "report_sha256": report_sha}))
        return 0
    except C.PinFailure as exc:
        report["status"] = "GAP__PRECONDITION_FAILED"
        report["error"] = str(exc)
        report["generated_utc"] = now_utc()
        report_sha = C.write_json_exclusive(
            out_dir / "p0-verify-report.json", report)
        print("STAGE", json.dumps({"stage": "p0-verify-gap", "error": str(exc),
                                   "report_sha256": report_sha}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
