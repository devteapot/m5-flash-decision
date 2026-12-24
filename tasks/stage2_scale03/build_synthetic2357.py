#!/usr/bin/env python3
"""Build the additive synthetic2357 pack without re-splitting or dropping rows.

The existing train binaries remain an exact prefix, val/test binaries and the
vocab remain byte-identical, and new train rows follow their explicit maps.
Only owned synthetic JSONL inputs are accepted by the production entry point.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "evals" / "od-adapter"))
import build_data  # noqa: E402

common = build_data.common
fmt = build_data.fmt
SPLITS = ("train", "val", "test")
KINDS = ("tokens", "len", "k", "target", "outcome")
MAP_FIELDS = {"component", "split", "row_index", "row_id", "source_row", "row_sha256"}
RIG = Path("/home/carlid/dev/m5-rig")
DEFAULT_BASE_PACK = RIG / "private/pod-arch-scale03-1809-seed42-data"
DEFAULT_MAP_DIR = RIG / "private/pod-corpora-data-mix-scale05-preflight-20261224/mix-v3/components"
DEFAULT_EXISTING_ROWS = RIG / "private/pod-corpora-topup-b5c1e9e-preservation/accepted-1809.jsonl"
DEFAULT_NEW246_ROWS = RIG / "private/pod-corpora-scale03-new246-suffix.jsonl"
DEFAULT_SCALE04_ROWS = Path("/mnt/ssd/m5-datasets/synth-stage2-scale04-20261224/accepted.jsonl")
DEFAULT_NEW246_PACK = RIG / "wt/pod-corpora-new246-eval-6d00d2d/data"
EXPECTED_VOCAB_SHA256 = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac"
EXPECTED_SPLIT_COUNTS = {"train": 1996, "val": 181, "test": 180}
EXPECTED_EXISTING_COUNTS = {"train": 1448, "val": 181, "test": 180}
EXPECTED_COMPONENT_ROWS = {
    "scale03-existing-1809": 1809,
    "scale03-new246": 246,
    "scale04-302": 302,
}
PRODUCTION_SHA256 = {
    "existing_rows": "bd207e4e9b23292553efb4c6c94031ec396dd238e16f45679276862f9b9a9b35",
    "new246_rows": "8b9cd3df9a771fbc224573584fe7aea50eaa5ed4227446517e014c5450c92fcd",
    "scale04_rows": "20e912f309d9e98caf27e3ab2695334043fd3e82e73897e77144b0548ce37746",
    "existing_train_map": "495b38590bd91ee1157ad9b431ac8bee9935a4420fb984514ceef7ae6c8b27b1",
    "existing_val_map": "3daee90963aaa366bbcfd572d019d3d1b384b9d587583516c2128006452aee69",
    "existing_test_map": "c1b9fe759a8f65165abbabbb37daf7f7313b1aadc9a3be73e9ccbfe5eeaef1ef",
    "new246_map": "018941f520232423fdaf54716ddf436fc1e402d38897713a4cc60156914d7e1d",
    "scale04_map": "19d657129992446b4e93e2cc77d59fb5d7588d63927d41d36bf2f4b9383b7bf2",
    "base_meta": "b8e9df065ba56655579f4e7cc3bd392b0d1fcbea651c8aef3d87cbaf5191e748",
    "base_format_report": "6aad2a4f67caa99432481986d0d65cc4d01db3b2f31a87dd1e4f9247c5042404",
    "vocab": EXPECTED_VOCAB_SHA256,
}


@dataclass(frozen=True)
class Component:
    name: str
    rows_path: Path
    map_paths: dict[str, Path]


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError(code)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def require_file_sha(path: Path, expected: str) -> None:
    require(path.is_file() and not path.is_symlink(), f"missing_or_symlink:{path}")
    require(sha_file(path) == expected, f"sha_mismatch:{path}")


def file_record(path: Path) -> dict:
    data = path.read_bytes()
    return {
        "path": str(path), "bytes": len(data), "sha256": sha_bytes(data),
        "mode": oct(path.stat().st_mode & 0o777),
    }


def pack_file_record(path: Path) -> dict:
    record = file_record(path)
    return {"file": path.name, **{key: value for key, value in record.items() if key != "path"}}


def canonical_row_sha(row: dict) -> str:
    data = (json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode()
    return sha_bytes(data)


def write_bytes(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def write_json(path: Path, value: dict) -> None:
    data = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    write_bytes(path, data)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    data = b"".join(
        (json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n").encode()
        for row in rows
    )
    write_bytes(path, data)


def secure_tree(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            require(not (Path(dirpath) / name).is_symlink(), f"symlink:{dirpath}/{name}")
        os.chmod(dirpath, 0o700)
        for name in filenames:
            os.chmod(Path(dirpath) / name, 0o600)


def row_width(kind: str, max_seq_len: int) -> int:
    return {
        "tokens": max_seq_len * 2,
        "len": 4,
        "k": 4,
        "target": fmt.K_MAX * 4,
        "outcome": 4,
    }[kind]


def component_entries(component: Component) -> tuple[dict[str, dict], dict[str, int], str]:
    rows = common.load_jsonl(component.rows_path)
    entries = {}
    source_indexes = {}
    for index, row in enumerate(rows):
        entry = build_data.convert_row(row, index)
        row_id = entry["item"]["id"]
        require(isinstance(row_id, str) and bool(row_id), f"row_id:{component.name}:{index}")
        require(row_id not in entries, f"duplicate_row_id:{component.name}:{row_id}")
        entries[row_id] = entry
        source_indexes[row_id] = index
    return entries, source_indexes, sha_file(component.rows_path)


def validate_map(component: Component, split: str, entries: dict[str, dict],
                 source_indexes: dict[str, int], source_sha: str) -> list[dict]:
    path = component.map_paths[split]
    records = common.load_jsonl(path)
    seen = set()
    for index, record in enumerate(records):
        require(set(record) == MAP_FIELDS, f"map_fields:{component.name}:{split}:{index}")
        require(record["component"] == component.name, f"map_component:{component.name}:{index}")
        require(record["split"] == split, f"map_split:{component.name}:{index}")
        require(record["row_index"] == index, f"map_index:{component.name}:{split}:{index}")
        row_id = record["row_id"]
        require(row_id in entries and row_id not in seen, f"map_row_id:{component.name}:{row_id}")
        entry = entries[row_id]
        require(record["row_sha256"] == canonical_row_sha(entry["raw"]),
                f"map_row_sha:{component.name}:{row_id}")
        expected_source = f"{source_sha}:{source_indexes[row_id]}"
        require(record["source_row"] == expected_source,
                f"map_source_row:{component.name}:{row_id}")
        seen.add(row_id)
    return records


def require_coverage(records: list[dict], entries: dict[str, dict], code: str) -> None:
    ids = [record["row_id"] for record in records]
    require(len(ids) == len(entries) and len(set(ids)) == len(ids) and set(ids) == set(entries), code)


def encode_split(entries: list[dict], split: str, vocab: dict[str, int],
                 max_seq_len: int, directory: Path) -> dict:
    meta = fmt.build_split(
        [entry["item"] for entry in entries], vocab, max_seq_len, split, directory,
        targets=[entry["target"] for entry in entries],
        outcomes=[entry["outcome"] for entry in entries],
        validate_k_bounds=True, p1_truncation=False,
        validate_verbatim=True, emit_format_report=True,
    )
    report = meta.pop("format_report")
    require(report["rows"] == len(entries), f"format_rows:{split}")
    require(report["rows_truncated"] == 0 and report["state_tokens_dropped"] == 0,
            f"truncation:{split}")
    require(report["infeasible_rows"] == 0, f"infeasible:{split}")
    require(report["verbatim_rows_validated"] == len(entries), f"verbatim_rows:{split}")
    binaries = {
        kind: (directory / f"{split}_{kind}.bin").read_bytes()
        for kind in KINDS
    }
    for kind, data in binaries.items():
        require(len(data) == len(entries) * row_width(kind, max_seq_len),
                f"binary_width:{split}:{kind}")
    return {"meta": meta, "report": report, "binaries": binaries}


def encode_splits(splits: dict[str, list[dict]], label: str, vocab: dict[str, int],
                  max_seq_len: int, work: Path) -> dict[str, dict]:
    return {
        split: encode_split(entries, split, vocab, max_seq_len, work / f"{label}-{split}")
        for split, entries in splits.items()
    }


def check_prior_train_pack(pack: Path, rows: int, vocab_bytes: bytes,
                           new_binaries: dict[str, bytes], max_seq_len: int) -> None:
    meta = json.loads((pack / "meta.json").read_text())
    require(meta["num_examples"] == rows and meta["num_train"] == rows,
            "prior_pack_train_count")
    require(meta["num_val"] == 0 and meta["num_test"] == 0, "prior_pack_holdout_nonempty")
    require((pack / "vocab.json").read_bytes() == vocab_bytes, "prior_pack_vocab")
    for kind in KINDS:
        prior = (pack / f"train_{kind}.bin").read_bytes()
        require(len(prior) == rows * row_width(kind, max_seq_len), f"prior_pack_width:{kind}")
        require(new_binaries[kind][:len(prior)] == prior, f"prior_pack_prefix:{kind}")


def verify_manifest(root: Path, manifest: dict) -> None:
    require(root.stat().st_mode & 0o777 == 0o700, "pack_root_mode")
    actual = {path.name for path in root.iterdir()}
    require(actual == set(manifest["files"]) | {"manifest.json"}, "pack_file_set")
    for name, record in manifest["files"].items():
        path = root / name
        require(not path.is_symlink() and path.stat().st_mode & 0o777 == 0o600,
                f"pack_file_mode:{name}")
        require(path.stat().st_size == record["bytes"] and sha_file(path) == record["sha256"],
                f"pack_file_sha:{name}")


def build_additive_pack(*, base_pack: Path, existing: Component,
                        new_components: list[Component], out: Path,
                        prior_train_pack: tuple[Path, int] | None = None,
                        max_seq_len: int = 1024, seed: int = 42,
                        dataset_name: str = "synthetic2357",
                        expected_split_counts: dict[str, int] | None = None,
                        expected_existing_counts: dict[str, int] | None = None,
                        expected_component_rows: dict[str, int] | None = None) -> dict:
    require(not out.exists() and out.parent.is_dir(), f"output_unavailable:{out}")
    existing_entries, existing_indexes, existing_source_sha = component_entries(existing)
    require(set(existing.map_paths) == set(SPLITS), "existing_map_splits")
    assignments = build_data.assign_splits(list(existing_entries.values()), seed, False)
    existing_ordered = {}
    existing_maps = {}
    for split in SPLITS:
        records = validate_map(existing, split, existing_entries, existing_indexes,
                               existing_source_sha)
        assigned_ids = [entry["item"]["id"] for entry in assignments[split]]
        require([record["row_id"] for record in records] == assigned_ids,
                f"existing_resplit:{split}")
        existing_maps[split] = records
        existing_ordered[split] = [existing_entries[row_id] for row_id in assigned_ids]
    existing_records = [record for split in SPLITS for record in existing_maps[split]]
    require_coverage(existing_records, existing_entries, "existing_row_coverage")
    existing_counts = {split: len(existing_ordered[split]) for split in SPLITS}
    if expected_existing_counts is not None:
        require(existing_counts == expected_existing_counts, "existing_split_counts")

    new_entries = []
    new_maps = []
    component_rows = {existing.name: len(existing_entries)}
    component_records = {
        existing.name: {
            "rows": len(existing_entries), "source": file_record(existing.rows_path),
            "maps": {split: file_record(existing.map_paths[split]) for split in SPLITS},
        }
    }
    for component in new_components:
        require(set(component.map_paths) == {"train"}, f"new_map_splits:{component.name}")
        require(component.name not in component_rows, f"duplicate_component:{component.name}")
        entries, indexes, source_sha = component_entries(component)
        records = validate_map(component, "train", entries, indexes, source_sha)
        require_coverage(records, entries, f"new_row_coverage:{component.name}")
        new_entries.extend(entries[record["row_id"]] for record in records)
        new_maps.extend(records)
        component_rows[component.name] = len(entries)
        component_records[component.name] = {
            "rows": len(entries), "source": file_record(component.rows_path),
            "maps": {"train": file_record(component.map_paths["train"])},
        }
    if expected_component_rows is not None:
        require(component_rows == expected_component_rows, "component_row_counts")

    final_splits = {
        "train": existing_ordered["train"] + new_entries,
        "val": existing_ordered["val"],
        "test": existing_ordered["test"],
    }
    split_counts = {split: len(entries) for split, entries in final_splits.items()}
    if expected_split_counts is not None:
        require(split_counts == expected_split_counts, "final_split_counts")
    all_ids = [entry["item"]["id"] for entries in final_splits.values() for entry in entries]
    require(len(all_ids) == len(set(all_ids)), "cross_component_row_id")

    final_map = []
    maps_by_split = {
        "train": existing_maps["train"] + new_maps,
        "val": existing_maps["val"],
        "test": existing_maps["test"],
    }
    for split in SPLITS:
        for final_index, record in enumerate(maps_by_split[split]):
            mapped = dict(record)
            mapped["component_row_index"] = record["row_index"]
            mapped["row_index"] = final_index
            final_map.append(mapped)
    require(len(final_map) == sum(split_counts.values()), "final_map_count")

    base_meta = json.loads((base_pack / "meta.json").read_text())
    require(base_meta["max_seq_len"] == max_seq_len, "base_max_seq_len")
    require({split: base_meta[f"num_{split}"] for split in SPLITS} == existing_counts,
            "base_meta_existing_counts")
    require(base_meta["num_examples"] == sum(existing_counts.values()), "base_meta_total")
    vocab_bytes = (base_pack / "vocab.json").read_bytes()
    vocab = fmt.load_vocab_json(base_pack / "vocab.json")
    vocab_sha = sha_bytes(vocab_bytes)
    roles = fmt.build_option_roles(vocab, fmt.K_MAX)
    role_sha = roles["role_image_sha256"]
    require(base_meta["vocab_sha256"] == vocab_sha, "base_vocab_sha")
    require(base_meta["role_image_sha256"] == role_sha and base_meta["option_roles"] == roles,
            "base_roles")
    identity = build_data.checkpoint_identity(role_sha, vocab_sha)
    require(base_meta["checkpoint_identity_sha256"] == identity, "base_checkpoint_identity")
    base_binaries = {
        (split, kind): (base_pack / f"{split}_{kind}.bin").read_bytes()
        for split in SPLITS for kind in KINDS
    }

    work = Path(tempfile.mkdtemp(prefix=f".{out.name}.work-", dir=out.parent))
    os.chmod(work, 0o700)
    staging = work / "staging"
    try:
        base_encoded = encode_splits(existing_ordered, "base", vocab, max_seq_len, work)
        for split in SPLITS:
            for kind in KINDS:
                require(base_encoded[split]["binaries"][kind] == base_binaries[split, kind],
                        f"base_rebuild:{split}:{kind}")
        new_encoded = encode_split(new_entries, "train", vocab, max_seq_len, work / "new-train")
        if prior_train_pack is not None:
            check_prior_train_pack(prior_train_pack[0], prior_train_pack[1], vocab_bytes,
                                   new_encoded["binaries"], max_seq_len)
        combined = encode_splits(final_splits, "combined", vocab, max_seq_len, work)
        final_binaries = {}
        for split in SPLITS:
            for kind in KINDS:
                base = base_binaries[split, kind]
                suffix = new_encoded["binaries"][kind] if split == "train" else b""
                additive = base + suffix
                require(combined[split]["binaries"][kind] == additive,
                        f"combined_rebuild:{split}:{kind}")
                final_binaries[split, kind] = additive

        staging.mkdir(mode=0o700)
        os.chmod(staging, 0o700)
        for (split, kind), data in final_binaries.items():
            write_bytes(staging / f"{split}_{kind}.bin", data)
        write_bytes(staging / "vocab.json", vocab_bytes)
        write_jsonl(staging / "split_map.jsonl", final_map)
        verification = {
            split: build_data.verify_split(staging, split, len(vocab), max_seq_len)
            for split in SPLITS
        }
        require({split: verification[split]["rows"] for split in SPLITS} == split_counts,
                "verified_split_counts")

        nonempty = [combined[split]["meta"] for split in SPLITS if split_counts[split]]
        meta = copy.deepcopy(base_meta)
        meta.update({
            "split": "all",
            "num_examples": sum(split_counts.values()),
            "max_observed_len": max(item["max_observed_len"] for item in nonempty),
            "min_observed_len": min(item["min_observed_len"] for item in nonempty),
            "k_values": sorted({k for item in nonempty for k in item["k_values"]}),
            "dataset": {
                "name": dataset_name,
                "owned_synthetic_only": True,
                "od_strictly_eval_only": True,
                "source_rows": component_rows,
            },
        })
        for split in SPLITS:
            meta[f"num_{split}"] = split_counts[split]
        fmt.validate_metadata(meta, vocab, fmt.K_MAX)
        write_json(staging / "meta.json", meta)

        preservation_files = {}
        for split in SPLITS:
            for kind in KINDS:
                name = f"{split}_{kind}.bin"
                base = base_binaries[split, kind]
                final = final_binaries[split, kind]
                record = {
                    "base_sha256": sha_bytes(base), "pack_sha256": sha_bytes(final),
                    "base_bytes": len(base), "pack_bytes": len(final),
                }
                if split == "train":
                    record.update({
                        "prefix_byte_identical": final[:len(base)] == base,
                        "appended_rows": len(new_entries),
                    })
                    require(record["prefix_byte_identical"], f"train_prefix:{kind}")
                else:
                    record["byte_identical"] = final == base
                    require(record["byte_identical"], f"holdout_bytes:{split}:{kind}")
                preservation_files[name] = record
        report = {
            "schema": "synthetic2357-additive-binary-build-v1",
            "status": "PASS",
            "aggregate_only": True,
            "dataset": dataset_name,
            "split_rows": split_counts,
            "component_rows": component_rows,
            "split_assignments": {
                split: dict(Counter(record["component"] for record in maps_by_split[split]))
                for split in SPLITS
            },
            "components": component_records,
            "max_seq_len": max_seq_len,
            "seed": seed,
            "vocab_sha256": vocab_sha,
            "role_image_sha256": role_sha,
            "checkpoint_identity_sha256": identity,
            "format_reports": {split: combined[split]["report"] for split in SPLITS},
            "verification": verification,
            "preservation": {
                "existing_pack_rebuild_byte_identical": True,
                "existing_train_prefix_byte_identical": True,
                "existing_val_test_byte_identical": True,
                "combined_rebuild_byte_identical": True,
                "prior_train_pack_prefix_byte_identical": prior_train_pack is not None or None,
                "no_resplit": True,
                "no_drop": True,
                "no_truncation": True,
                "files": preservation_files,
            },
            "split_map": pack_file_record(staging / "split_map.jsonl"),
            "meta": pack_file_record(staging / "meta.json"),
        }
        write_json(staging / "format_report.json", report)
        secure_tree(staging)
        manifest = {
            "schema": "synthetic2357-data-manifest-v1",
            "status": "PASS",
            "aggregate_only": True,
            "dataset": dataset_name,
            "split_rows": split_counts,
            "component_rows": component_rows,
            "components": component_records,
            "max_seq_len": max_seq_len,
            "vocab_sha256": vocab_sha,
            "role_image_sha256": role_sha,
            "checkpoint_identity_sha256": identity,
            "split_map": pack_file_record(staging / "split_map.jsonl"),
            "preservation": {
                key: value for key, value in report["preservation"].items() if key != "files"
            },
            "files": {
                path.name: pack_file_record(path)
                for path in sorted(staging.iterdir()) if path.is_file()
            },
        }
        write_json(staging / "manifest.json", manifest)
        secure_tree(staging)
        verify_manifest(staging, manifest)
        require(not out.exists(), f"output_appeared:{out}")
        os.rename(staging, out)
        verify_manifest(out, manifest)
        files = {name: record["sha256"] for name, record in manifest["files"].items()}
        files["manifest.json"] = sha_file(out / "manifest.json")
        return {
            "status": "PASS",
            "aggregate_only": True,
            "out": str(out),
            "dataset": dataset_name,
            "split_rows": split_counts,
            "component_rows": component_rows,
            "vocab_sha256": vocab_sha,
            "manifest_sha256": files["manifest.json"],
            "format_report_sha256": files["format_report.json"],
            "split_map_sha256": files["split_map.jsonl"],
            "verification": verification,
            "files": files,
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def production_components(args) -> tuple[Component, list[Component]]:
    existing = Component(
        "scale03-existing-1809", args.existing_rows,
        {split: args.map_dir / f"scale03-existing-1809-{split}-map.jsonl" for split in SPLITS},
    )
    new246 = Component(
        "scale03-new246", args.new246_rows,
        {"train": args.map_dir / "scale03-new246-train-map.jsonl"},
    )
    scale04 = Component(
        "scale04-302", args.scale04_rows,
        {"train": args.map_dir / "scale04-302-train-map.jsonl"},
    )
    return existing, [new246, scale04]


def validate_production_inputs(args, existing: Component, new_components: list[Component]) -> None:
    require(args.max_seq_len == 1024 and args.seed == 42, "production_format_params")
    paths = {
        "existing_rows": existing.rows_path,
        "new246_rows": new_components[0].rows_path,
        "scale04_rows": new_components[1].rows_path,
        "existing_train_map": existing.map_paths["train"],
        "existing_val_map": existing.map_paths["val"],
        "existing_test_map": existing.map_paths["test"],
        "new246_map": new_components[0].map_paths["train"],
        "scale04_map": new_components[1].map_paths["train"],
        "base_meta": args.base_pack / "meta.json",
        "base_format_report": args.base_pack / "format_report.json",
        "vocab": args.base_pack / "vocab.json",
    }
    for role, path in paths.items():
        require_file_sha(path, PRODUCTION_SHA256[role])
    for component in [existing, *new_components]:
        require(len(common.load_jsonl(component.rows_path)) == EXPECTED_COMPONENT_ROWS[component.name],
                f"production_component_rows:{component.name}")
        for split, path in component.map_paths.items():
            expected = (EXPECTED_EXISTING_COUNTS[split] if component is existing
                        else EXPECTED_COMPONENT_ROWS[component.name])
            require(len(common.load_jsonl(path)) == expected,
                    f"production_map_rows:{component.name}:{split}")
    expected_base_files = {"meta.json", "format_report.json", "vocab.json"} | {
        f"{split}_{kind}.bin" for split in SPLITS for kind in KINDS
    }
    require({path.name for path in args.base_pack.iterdir()} == expected_base_files,
            "production_base_file_set")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-pack", type=Path, default=DEFAULT_BASE_PACK)
    parser.add_argument("--map-dir", type=Path, default=DEFAULT_MAP_DIR)
    parser.add_argument("--existing-rows", type=Path, default=DEFAULT_EXISTING_ROWS)
    parser.add_argument("--new246-rows", type=Path, default=DEFAULT_NEW246_ROWS)
    parser.add_argument("--scale04-rows", type=Path, default=DEFAULT_SCALE04_ROWS)
    parser.add_argument("--new246-pack", type=Path, default=DEFAULT_NEW246_PACK)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    os.umask(0o077)
    existing, new_components = production_components(args)
    try:
        validate_production_inputs(args, existing, new_components)
        result = build_additive_pack(
            base_pack=args.base_pack, existing=existing, new_components=new_components,
            out=args.out, prior_train_pack=(args.new246_pack, 246),
            max_seq_len=args.max_seq_len, seed=args.seed,
            expected_split_counts=EXPECTED_SPLIT_COUNTS,
            expected_existing_counts=EXPECTED_EXISTING_COUNTS,
            expected_component_rows=EXPECTED_COMPONENT_ROWS,
        )
    except Exception as exc:
        print(f"BUILD_FAILED {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
