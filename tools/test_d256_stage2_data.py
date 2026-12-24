#!/usr/bin/env python3
"""CPU-only synthetic2357 identity and eval-only OD-disjointness test.

The report contains aggregate counts and input hashes only. OD rows are read
locally for screening and positive controls; no OD text, IDs, tokens, shingles,
or per-record hashes are emitted. This test grants no training authority.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys

REPO = Path(__file__).resolve().parent.parent
TASK = REPO / "tasks" / "stage2_scale03"
sys.path.insert(0, str(TASK))
import build_synthetic2357 as additive  # noqa: E402
import common  # noqa: E402

PACK = Path("/mnt/ssd/m5-datasets/synth-stage2-synthetic2357-20261224")
EXPECTED_COMPONENTS = {
    "scale03-existing-1809": 1809,
    "scale03-new246": 246,
    "scale04-302": 302,
}
EXPECTED_SPLITS = {"train": 1996, "val": 181, "test": 180}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require_private_file(path: Path) -> None:
    info = path.lstat()
    parent = path.parent.lstat()
    assert stat.S_ISREG(info.st_mode) and not path.is_symlink(), path
    assert stat.S_IMODE(info.st_mode) == 0o600, (path, oct(info.st_mode))
    assert stat.S_ISDIR(parent.st_mode) and not path.parent.is_symlink(), path.parent
    assert stat.S_IMODE(parent.st_mode) == 0o700, (path.parent, oct(parent.st_mode))


def write_new_json(path: Path, document: dict) -> None:
    payload = (json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
    os.chmod(path, 0o600)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert stat.S_IMODE(args.out.parent.lstat().st_mode) == 0o700, args.out.parent
    assert not args.out.exists(), args.out

    manifest_path = PACK / "manifest.json"
    require_private_file(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    additive.verify_manifest(PACK, manifest)
    assert manifest["status"] == "PASS"
    assert manifest["split_rows"] == EXPECTED_SPLITS
    assert manifest["component_rows"] == EXPECTED_COMPONENTS
    assert manifest["aggregate_only"] is True

    all_rows = []
    split_counts = {split: 0 for split in EXPECTED_SPLITS}
    source_hashes = {}
    for name, expected_rows in EXPECTED_COMPONENTS.items():
        component_doc = manifest["components"][name]
        source = component_doc["source"]
        rows_path = Path(source["path"])
        require_private_file(rows_path)
        assert rows_path.stat().st_size == source["bytes"]
        assert sha_file(rows_path) == source["sha256"]
        component = additive.Component(
            name=name,
            rows_path=rows_path,
            map_paths={split: Path(record["path"])
                       for split, record in component_doc["maps"].items()},
        )
        for path in component.map_paths.values():
            require_private_file(path)
        entries, source_indexes, source_sha = additive.component_entries(component)
        assert len(entries) == expected_rows, (name, len(entries))
        assert source_sha == source["sha256"]
        records = []
        for split in sorted(component.map_paths):
            mapped = additive.validate_map(
                component, split, entries, source_indexes, source_sha)
            records.extend(mapped)
            split_counts[split] += len(mapped)
        additive.require_coverage(records, entries, f"coverage:{name}")
        source_hashes[name] = source_sha
        all_rows.extend(entry["raw"] for entry in entries.values())

    assert len(all_rows) == 2357
    assert split_counts == EXPECTED_SPLITS, split_counts
    split_map_path = PACK / "split_map.jsonl"
    require_private_file(split_map_path)
    split_map = common.load_jsonl(split_map_path)
    assert len(split_map) == 2357

    measure = load_module("d256_stage2_od_measure", REPO / "evals" / "od-measure" / "od_external_measure_compat.py")
    od_path = Path(measure.JSONL)
    if not od_path.exists():
        od_path = Path("/home/carlid/dev/m5-flash-decision") / od_path.relative_to(REPO)
    require_private_file(od_path)
    assert sha_file(od_path) == measure.JSONL_SHA256
    od_rows = common.load_jsonl(od_path)
    assert len(od_rows) == 2352
    index = common.ODIndex(od_rows)
    assert index.positive_control(od_rows), "OD positive control did not fire every channel"

    channel_rows = {channel: 0 for channel in common.CHANNELS}
    blocking_rows = 0
    insufficient_rows = 0
    for row in all_rows:
        matches, alpha = index.match(common.row_fields(row))
        if matches:
            blocking_rows += 1
            for channel in matches:
                channel_rows[channel] += 1
        if alpha < common.INSUFFICIENT_ALPHA:
            insufficient_rows += 1
    status = "PASS" if not blocking_rows and not insufficient_rows else (
        "BLOCKED" if blocking_rows else "REVIEW_REQUIRED")
    document = {
        "schema": "pod-arch-d256-stage2-data-screen-v1",
        "status": status,
        "aggregate_only": True,
        "screen_only": True,
        "authority_granted": False,
        "pack": str(PACK),
        "pack_manifest_sha256": sha_file(manifest_path),
        "pack_split_map_sha256": sha_file(split_map_path),
        "component_rows": EXPECTED_COMPONENTS,
        "split_rows": split_counts,
        "source_sha256": source_hashes,
        "rows_screened": len(all_rows),
        "od_reference_rows": len(od_rows),
        "od_reference_sha256": measure.JSONL_SHA256,
        "positive_control_all_channels": True,
        "channels": list(common.CHANNELS),
        "channel_match_rows": channel_rows,
        "blocking_match_rows": blocking_rows,
        "insufficient_evidence_rows": insufficient_rows,
        "insufficient_alpha_threshold": common.INSUFFICIENT_ALPHA,
        "index_aggregate": index.aggregate(),
        "raw_rows_included": False,
        "example_text_included": False,
        "per_record_hashes_included": False,
    }
    serialized = json.dumps(document, sort_keys=True, ensure_ascii=False)
    output_audit = measure.aggregate_output_audit({"report": serialized}, rows=od_rows)
    assert output_audit["ok"], output_audit
    document["output_audit"] = {
        "ok": True,
        "raw_jsonl_row_matches": output_audit["raw_jsonl_row_matches"],
        "raw_item_id_matches": output_audit["raw_item_id_matches"],
        "raw_group_id_matches": output_audit["raw_group_id_matches"],
        "raw_long_text_matches": output_audit["raw_long_text_matches"],
        "verbatim_token_shingle_matches": output_audit["verbatim_token_shingle_matches"],
    }
    write_new_json(args.out, document)
    print(f"D256_STAGE2_DATA_SCREEN_{status} rows={len(all_rows)} "
          f"blocking={blocking_rows} insufficient={insufficient_rows} "
          f"sha256={sha_file(args.out)}")
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
