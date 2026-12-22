#!/usr/bin/env python3
"""Reproducible aggregate real-NL eligible-mask/cap/split feasibility evidence.

No binaries, row IDs, prose, token strings, denial keys, or row-level artifacts
are emitted. The full audit verdict is reported separately from the masked
feasibility verdict; a masked PASS is not a full-audit PASS or a training GO.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


db = _load("cap_split_db", HERE / "decisionbank_pipeline.py")
external = db.external
measure = db.measure
expanded = db.expanded
format_mod = _load("cap_split_format", HERE.parent / "od-adapter" / "format.py")

MASK_ORDER = [
    "1_verify_six_shards_and_pinned_OD_then_exact_license_allowlist",
    "2_strict_converter_and_exact_target_label_validation",
    "3_OD_audit_quarantine_of_every_direct_match_and_insufficient_component",
    "4_exclude_full_audited_components_over_frozen_5pct_cap",
    "5_exact_np_dedup_first_in_pinned_order",
    "6_K_le_8_and_T_le_1024_feasibility_exclusions",
    "7_blocking_serialization_proof_then_option_role_state_guard",
    "8_actual_member_component_salt_split_and_all_channel_leak_checks",
]
SPLITS = ("train", "val", "test")
TARGETS = (("train", 80.0), ("val", 10.0), ("test", 10.0))


def _git_head():
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
    if dirty:
        raise RuntimeError("evidence requires a clean exact HEAD worktree")
    return head


def _source_sha256(shard_dir):
    verification = db.verify_shard_hashes(shard_dir)
    if not verification["all_verified"]:
        raise RuntimeError("shard hash verification failed")
    digest = hashlib.sha256()
    for filename in sorted(db.SHARD_SHA256):
        digest.update(filename.encode("utf-8") + b"\0")
        digest.update(db.SHARD_SHA256[filename].encode("ascii") + b"\n")
    return digest.hexdigest(), verification


def _format_side_length(item):
    total = 1 + len(format_mod.tokenize(format_mod.state_text(item["state"]))) + 1
    total += len(format_mod.tokenize(str(item["question"]["instructions"]))) + 1
    for option in format_mod.options(item["question"]):
        total += len(format_mod.tokenize(option["description"])) + 1
    return total + 1


def _prove_serialization(row):
    converted = db.convert_row(row)
    item = db.to_model_item(converted)
    options = format_mod.options(item["question"])
    if [option["id"] for option in options] != converted["option_ids"]:
        raise RuntimeError("serialization proof failed: option ID order")
    if [option["description"] for option in options] != converted["option_lines"]:
        raise RuntimeError("serialization proof failed: option lines")
    if format_mod.state_text(item["state"]) != converted["state_text"]:
        raise RuntimeError("serialization proof failed: state")
    if _format_side_length(item) != db.sequence_length(converted):
        raise RuntimeError("serialization proof failed: sequence length")
    return converted, item


def _assign_splits(details, members, source_sha256, max_salts):
    union_find = details["union_find"]
    roots = sorted({union_find.find(index) for index in members})
    if not roots:
        raise RuntimeError("no feasible eligible members")
    members_by_root = {
        root: [index for index in members if union_find.find(index) == root]
        for root in roots
    }
    representatives = {root: min(members_by_root[root]) for root in roots}
    n = len(members)
    best = None
    for salt in range(max_salts + 1):
        assignment = {}
        for root in roots:
            digest = hashlib.blake2b(
                f"{source_sha256}:{salt}:{representatives[root]}".encode("utf-8"),
                digest_size=32,
            ).hexdigest()
            value = int(digest, 16) % 10000
            assignment[root] = "train" if value < 8000 else ("val" if value < 9000 else "test")
        counts = Counter(assignment[union_find.find(index)] for index in members)
        score = max(abs(counts.get(split, 0) / n * 100.0 - target)
                    for split, target in TARGETS)
        record = {
            "salt": salt,
            "score_pp": score,
            "counts": {split: counts.get(split, 0) for split in SPLITS},
        }
        if best is None or score < best["score_pp"]:
            best = record
        if score <= 2.0:
            split_of = {index: assignment[union_find.find(index)] for index in members}
            return assignment, split_of, record, roots, best
    return None, None, None, roots, best


def _leak_checks(details, members, split_of, rows):
    keys = details["keys"]
    leaks = {}
    informational = {}

    def scalar_channel(channel, generic_reference=None):
        seen = defaultdict(set)
        generic_seen = defaultdict(set)
        for index in members:
            value = keys[index][channel]
            if value is None:
                continue
            target = seen
            if generic_reference is not None and value in generic_reference:
                target = generic_seen
            target[value].add(split_of[index])
        crossing = sum(len(values) > 1 for values in seen.values())
        generic_crossing = sum(len(values) > 1 for values in generic_seen.values())
        leaks[f"{channel}_cross_split"] = crossing
        if generic_reference is not None:
            informational[f"{channel}_generic_cross_split"] = generic_crossing
        return crossing

    group_splits = defaultdict(set)
    for index in members:
        group = rows[index].get("group_id")
        if group is not None:
            group_splits[str(group)].add(split_of[index])
    leaks["raw_group_id_cross_split"] = sum(
        len(values) > 1 for values in group_splits.values())
    for channel in ("exact", "group", "template", "exact_np", "group_np", "template_np"):
        scalar_channel(channel)
    scalar_channel("optionset", details["generic_sets"])
    scalar_channel("optionset_np", details["generic_sets_np"])
    for channel in ("shingles", "stream_shingles", "short_shingles"):
        seen = defaultdict(set)
        for index in members:
            for shingle in keys[index][channel]:
                seen[shingle].add(split_of[index])
        leaks[f"{channel}_cross_split"] = sum(
            len(values) > 1 for values in seen.values())
    return leaks, informational


def run_dryrun(shard_dir, od_path, *, max_salts=100):
    code_head = _git_head()
    source_sha256, shard_verification = _source_sha256(shard_dir)
    od_verification = db.verify_od_hash(od_path)
    if od_verification["status"] != "VERIFIED":
        raise RuntimeError("pinned OD hash verification failed")

    generator, _license_counts, get_counts = db.stream_filtered_rows(shard_dir)
    allowlisted = list(generator)
    license_counts = get_counts()
    strict_rows = []
    invalid_reasons = Counter()
    for row in allowlisted:
        converted = db.convert_row(row)
        if not converted["valid"]:
            invalid_reasons[converted["invalid_reason"] or "unknown"] += 1
            continue
        _targets, _label, error = db.validated_targets_and_label(row, converted["k"])
        if error is not None:
            invalid_reasons[error] += 1
            continue
        strict_rows.append(row)
    if not strict_rows:
        raise RuntimeError("no strict-valid allowlisted rows")

    with open(od_path, encoding="utf-8") as handle:
        od_rows = [json.loads(line) for line in handle if line.strip()]
    audit, details = external._audit_details(
        strict_rows, od_rows, component_cap=external.COMPONENT_CAP,
        external_key_fn=db.decisionbank_key_fn)
    if audit["od_insufficient_evidence_rows"]:
        raise RuntimeError("pinned OD reference has under-evidenced rows")

    union_find = details["union_find"]
    cap_roots = {
        root for root, members in details["components"].items()
        if len(members) > audit["component_cap_rows"]
    }
    cap_eligible = [
        index for index in details["eligible"]
        if union_find.find(index) not in cap_roots
    ]

    seen = set()
    deduped = []
    duplicates = 0
    for index in cap_eligible:
        key = details["keys"][index]["exact_np"]
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        deduped.append(index)

    members = []
    feasibility = Counter()
    for index in deduped:
        row = strict_rows[index]
        converted = db.convert_row(row)
        if converted["k"] > db.K_MAX:
            feasibility["k_over_max"] += 1
            continue
        if db.sequence_length(converted) > db.T1024:
            feasibility["over_t"] += 1
            continue
        _converted, item = _prove_serialization(row)
        try:
            format_mod.validate_a1_state_for_option_roles(item)
        except ValueError:
            feasibility["role_guard_reject"] += 1
            continue
        members.append(index)

    if any(details["direct_matches"][index] or
           details["keys"][index]["insufficient_evidence"] for index in members):
        raise RuntimeError("internal eligible-mask violation")

    assignment, split_of, selected, roots, best = _assign_splits(
        details, members, source_sha256, max_salts)
    leaks = {}
    informational = {}
    if split_of is not None:
        leaks, informational = _leak_checks(details, members, split_of, strict_rows)
    feasible = (selected is not None and not any(leaks.values())
                and license_counts["malformed_rows"] == 0)
    full_status = audit["status"]
    status = "BLOCKED" if not feasible else ("PASS" if full_status == "PASS" else "PASS_WITH_EXCLUSIONS")
    split_counts = selected["counts"] if selected else {split: 0 for split in SPLITS}
    n = len(members)
    report = {
        "schema": "realnl-cap-split-dryrun-v1",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "training_authorized": False,
        "scope": "feasibility evidence only; not a full-audit PASS or training GO",
        "status": status,
        "code_head": code_head,
        "code_sha256": {
            "realnl_cap_split_dryrun.py": expanded.sha256_file(__file__),
            "decisionbank_pipeline.py": expanded.sha256_file(HERE / "decisionbank_pipeline.py"),
            "external_disjoint.py": expanded.sha256_file(HERE / "external_disjoint.py"),
            "od-adapter/format.py": expanded.sha256_file(HERE.parent / "od-adapter" / "format.py"),
        },
        "source_sha256": source_sha256,
        "source_method": "SHA256 over sorted shard filename+NUL+verified shard SHA256+newline",
        "decisionbank_pin": db.DECISIONBANK_PIN,
        "od_pin": db.OD_PIN,
        "od_jsonl_sha256": db.OD_JSONL_SHA256,
        "shard_verification": shard_verification,
        "od_verification": od_verification,
        "mask_order": MASK_ORDER,
        "counts_are_overlapping_not_a_partition": True,
        "license_filter": {
            "total_rows_scanned": license_counts["total_rows"],
            "allowlisted_rows": license_counts["allowed_rows"],
            "malformed_rows": license_counts["malformed_rows"],
        },
        "strict_validation": {
            "input_rows": len(allowlisted),
            "strict_valid_rows": len(strict_rows),
            "invalid_reasons": dict(sorted(invalid_reasons.items())),
        },
        "full_audit": audit,
        "cap_mask": {
            "component_cap": external.COMPONENT_CAP,
            "component_cap_rows": audit["component_cap_rows"],
            "oversized_components": len(cap_roots),
            "oversized_audited_rows_including_other_exclusions": sum(
                len(details["components"][root]) for root in cap_roots),
            "otherwise_eligible_rows_excluded": len(details["eligible"]) - len(cap_eligible),
            "eligible_rows_after_cap": len(cap_eligible),
        },
        "dedup": {"duplicates_removed": duplicates, "rows": len(deduped)},
        "feasibility_exclusions": dict(sorted(feasibility.items())),
        "members": n,
        "member_index_space": "strict-valid allowlisted rows in pinned shard order",
        "member_components": len(roots),
        "largest_member_component_rows": max(
            Counter(union_find.find(index) for index in members).values(), default=0),
        "member_direct_match_rows": sum(
            bool(details["direct_matches"][index]) for index in members),
        "member_insufficient_evidence_rows": sum(
            bool(details["keys"][index]["insufficient_evidence"]) for index in members),
        "split_method": {
            "hash": "BLAKE2b-256(source_sha256:salt:min_member_index) mod 10000",
            "assignment": "whole actual-member union_find roots; <8000 train, <9000 val, else test",
            "salts_searched": max_salts + 1,
            "tolerance_pp": 2.0,
        },
        "salt_feasibility": {
            "selected": selected,
            "best": best,
            "split_rows": split_counts,
            "split_row_ratios_pct": {
                split: round(split_counts[split] / n * 100.0, 3) if n else None
                for split in SPLITS
            },
        },
        "leak_checks": leaks,
        "generic_optionset_cross_split_informational": informational,
        "leak_method": (
            "raw group_id plus exact/group/template/optionset and NP channels; "
            "per-text, stream, and diacritic-insensitive short shingles; "
            "generic optionsets informational; every component assigned whole"
        ),
    }
    return report


def main(argv=None, *, cache_root=expanded.CACHE_ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", type=Path, default=db.DEFAULT_SHARD_DIR)
    parser.add_argument("--od-jsonl", type=Path, default=db.DEFAULT_OD_JSONL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-salts", type=int, default=100)
    args = parser.parse_args(argv)
    try:
        destination = expanded.require_new_path(
            expanded.ensure_cache_path(args.out, cache_root))
        audit_destination = expanded.require_new_path(
            destination.with_name(destination.name + ".audit.json"))
        expanded.reject_input_aliases(
            [destination, audit_destination], [args.shard_dir, args.od_jsonl])
        report = run_dryrun(args.shard_dir, args.od_jsonl, max_salts=args.max_salts)
        report_bytes = expanded.canonical_json_bytes(report) + b"\n"
        audit = measure.aggregate_output_audit(
            {str(destination): report_bytes.decode("utf-8")},
            source_path=args.od_jsonl, source_sha256=db.OD_JSONL_SHA256)
        if not audit["ok"]:
            raise RuntimeError("aggregate output audit failed")
        record = {
            "schema": "realnl-cap-split-dryrun-audit-v1",
            "aggregate_only": True,
            "report_file": destination.name,
            "report_sha256": expanded.sha256_bytes(report_bytes),
            "audit": audit,
        }
        audit_bytes = expanded.canonical_json_bytes(record) + b"\n"
        audit_check = measure.aggregate_output_audit(
            {str(audit_destination): audit_bytes.decode("utf-8")},
            source_path=args.od_jsonl, source_sha256=db.OD_JSONL_SHA256)
        if not audit_check["ok"]:
            raise RuntimeError("detached aggregate output audit failed")
        expanded.write_bytes_atomic(destination, report_bytes)
        expanded.write_bytes_atomic(audit_destination, audit_bytes)
        print(json.dumps({
            "status": report["status"],
            "code_head": report["code_head"],
            "out": str(destination),
            "out_sha256": expanded.sha256_bytes(report_bytes),
            "audit_sha256": expanded.sha256_bytes(audit_bytes),
            "members": report["members"],
            "salt_feasibility": report["salt_feasibility"],
        }, indent=2))
        return 0 if report["status"] in ("PASS", "PASS_WITH_EXCLUSIONS") else 2
    except (ValueError, KeyError, TypeError, RuntimeError, OSError,
            json.JSONDecodeError, subprocess.CalledProcessError) as exc:
        print(f"cap/split dry-run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
