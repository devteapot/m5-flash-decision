#!/usr/bin/env python3
"""od_data_stratified_split.py — R2 arm: qtype-stratified component-intact split.

Addresses OD-DATA-001 (val/test qtype skew: score nearly absent from val/test).
The baseline split (salt=21) assigns whole union-find components by
BLAKE2b(source_sha256:salt:stable_component_hash) mod 10000 without regard to
qtype composition, causing score rows to cluster in train (val: 44 score rows,
test: 58 score rows vs ~322 each expected at 10% of 3,223).

R2 method:
1. Run the same producer plan (same 25,100 members, same dedup/quarantine).
2. Compute each component's majority qtype from its member rows.
3. Group components by majority qtype.
4. Within each qtype group, assign components to train/val/test by
   BLAKE2b(source_sha256:salt:qtype:stable_component_hash) mod 10000.
5. Search salts 0..max_salts for one where EVERY qtype group achieves
   80/10/10 row ratios within tolerance (per-group, not just global).
6. Verify zero cross-split leaks (same channels as baseline producer).
7. Build new binaries for all three splits with the SAME train-only vocab
   procedure as baseline (vocab from new train split).

Constraints:
- Same 25,100 approved member rows (no quarantined rows, no OD rows).
- Component-intact: no union-find root crosses splits.
- Zero cross-split leaks on all nongeneric channels.
- Aggregate manifest only; no raw text/IDs/tokens emitted.
- training_authorized remains False.

Status: PASS = stratified split found + binaries built; BLOCKED = no salt
satisfies per-group tolerance within max_salts.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
FORMAT_PATH = HERE.parent / "od-adapter" / "format.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


db = _load("od_stratified_db", HERE / "decisionbank_pipeline.py")
measure = db.measure
expanded = db.expanded
format_mod = _load("od_stratified_format", FORMAT_PATH)
prod = _load("od_stratified_prod", HERE / "realnl_training_producer.py")

SPLITS = ("train", "val", "test")
SPLIT_TARGETS = (("train", 80.0), ("val", 10.0), ("test", 10.0))
VALID_QTYPES = ("choice", "noul", "score")
K_MAX = 8


class StratifiedBlocked(RuntimeError):
    """A blocking condition; no output may be published."""

    def __init__(self, reason, **details):
        super().__init__(reason)
        self.reason = reason
        self.details = details


# ---------------------------------------------------------------------------
# Qtype-stratified split assignment
# ---------------------------------------------------------------------------
def compute_component_qtypes(details, members, deduped):
    """Compute majority qtype per component root from member rows.

    Returns {root: {"majority_qtype": str, "qtype_counts": dict,
                     "member_rows": int}}.
    """
    union_find = details["union_find"]
    root_members = defaultdict(list)
    for i in members:
        root_members[union_find.find(i)].append(i)

    result = {}
    for root, indices in root_members.items():
        qtype_counts = Counter(deduped[i]["external_qtype"] for i in indices)
        majority = max(qtype_counts.items(), key=lambda x: (x[1], x[0]))[0]
        result[root] = {
            "majority_qtype": majority,
            "qtype_counts": dict(qtype_counts),
            "member_rows": len(indices),
        }
    return result


def assign_splits_stratified(details, members, deduped, source_sha256,
                             tol_pp=measure.SPLIT_TOL_PP,
                             max_salts=measure.MAX_SALTS):
    """Qtype-stratified component-intact split.

    Groups components by majority qtype, then assigns each group
    independently by BLAKE2b(source_sha256:salt:qtype:stable_component_hash)
    mod 10000. Searches salts 0..max_salts for one where EVERY qtype group
    achieves 80/10/10 within tol_pp (per-group row ratios).

    Returns (split_dict, component_qtypes). Raises StratifiedBlocked if no
    salt satisfies per-group tolerance.
    """
    union_find = details["union_find"]
    roots = sorted({union_find.find(i) for i in members})
    if not roots:
        raise StratifiedBlocked("no_feasible_eligible_rows")

    n = len(members)
    component_hashes = {
        root: prod.stable_component_hash(details, root) for root in roots
    }
    component_qtypes = compute_component_qtypes(details, members, deduped)

    # Group roots by majority qtype
    qtype_groups = defaultdict(list)
    for root in roots:
        qtype_groups[component_qtypes[root]["majority_qtype"]].append(root)

    # Pre-compute component sizes (member rows per root)
    component_sizes = {
        root: component_qtypes[root]["member_rows"] for root in roots
    }

    best_salt = None
    best_max_delta = float("inf")
    best_assignment = None
    best_group_ratios = None

    for salt in range(max_salts + 1):
        assignment = {}
        group_ratios = {}
        max_delta = 0.0
        all_within = True

        for qtype in sorted(qtype_groups.keys()):
            group_roots = qtype_groups[qtype]
            group_counts = Counter()
            for root in group_roots:
                digest = hashlib.blake2b(
                    f"{source_sha256}:{salt}:{qtype}:{component_hashes[root]}".encode("utf-8"),
                    digest_size=32).hexdigest()
                value = int(digest, 16) % 10000
                split = ("train" if value < 8000
                         else ("val" if value < 9000 else "test"))
                assignment[root] = split
                group_counts[split] += component_sizes[root]

            group_total = sum(group_counts.values())
            if group_total == 0:
                continue
            ratios = {}
            for split, target in SPLIT_TARGETS:
                actual = group_counts.get(split, 0) / group_total * 100.0
                ratios[split] = round(actual, 3)
                delta = abs(actual - target)
                if delta > max_delta:
                    max_delta = delta
                if delta > tol_pp:
                    all_within = False
            group_ratios[qtype] = {
                "rows": group_total,
                "ratios_pct": ratios,
                "components": len(group_roots),
            }

        if all_within:
            split_of = {i: assignment[union_find.find(i)] for i in members}
            counts = Counter(split_of[i] for i in members)
            return {
                "assignment": assignment,
                "salt": salt,
                "split_of": split_of,
                "counts": {s: counts.get(s, 0) for s in SPLITS},
                "n": n,
                "roots": roots,
                "qtype_groups": group_ratios,
                "method": "qtype-stratified",
            }, component_qtypes

        # Track best effort for diagnostics
        if max_delta < best_max_delta:
            best_max_delta = max_delta
            best_salt = salt
            best_assignment = dict(assignment)
            best_group_ratios = group_ratios

    raise StratifiedBlocked(
        "no_stratified_salt_within_tolerance",
        max_salts=max_salts,
        tol_pp=tol_pp,
        members=n,
        best_salt=best_salt,
        best_max_delta_pp=round(best_max_delta, 3),
        best_group_ratios=best_group_ratios,
        qtype_group_counts={
            q: len(roots_list) for q, roots_list in qtype_groups.items()
        },
    )


# ---------------------------------------------------------------------------
# R2 producer: stratified split + new binaries
# ---------------------------------------------------------------------------
def produce_stratified_split(*, rows, od_rows, source_sha256, out_dir,
                             vocab_target=16384, max_seq_len=1024, k_max=8,
                             split_tol_pp=measure.SPLIT_TOL_PP,
                             max_salts=measure.MAX_SALTS,
                             require_ignored=True):
    """Full R2 producer: plan -> stratified split -> leak check -> binaries.

    Returns aggregate manifest dict. On BLOCKED nothing is published.
    """
    out_dir = Path(out_dir)
    if require_ignored:
        prod._require_git_ignored(out_dir)
    expanded.require_new_path(out_dir)

    manifest = {
        "schema": "od-data-stratified-split-v1",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "training_authorized": False,
        "status": "BLOCKED",
        "blocking_reasons": [],
        "source": {
            "source_sha256": source_sha256,
            "input_rows": len(rows),
            "od_reference_rows": len(od_rows),
        },
        "method": ("qtype-stratified component-intact split: components "
                   "grouped by majority qtype, each group assigned "
                   "independently by BLAKE2b(source_sha256:salt:qtype:"
                   "stable_component_hash) mod 10000; salt searched for "
                   "per-group 80/10/10 within tolerance"),
        "constraints": {
            "within_approved_25100_rows": True,
            "quarantined_rows_used": False,
            "od_rows_used_for_training": False,
            "component_intact": True,
        },
    }

    try:
        # Step 1: Run the same producer plan (same members, same dedup)
        plan = prod.plan_training_set(
            rows, od_rows, source_sha256=source_sha256,
            max_seq_len=max_seq_len, k_max=k_max,
            split_tol_pp=split_tol_pp, max_salts=max_salts)

        deduped = plan["deduped"]
        members = plan["members"]
        details = plan["details"]

        manifest["plan"] = {
            "members": len(members),
            "baseline_salt": plan["split"]["salt"],
            "baseline_split_rows": plan["split"]["counts"],
        }

        # Step 2: Compute baseline qtype distribution per split (for comparison)
        baseline_split_of = plan["split_of"]
        baseline_qtype = {}
        for s in SPLITS:
            counts = Counter(
                deduped[i]["external_qtype"] for i in members
                if baseline_split_of[i] == s)
            total = sum(counts.values())
            baseline_qtype[s] = {
                "counts": dict(counts),
                "ratios": {q: round(counts.get(q, 0) / total, 6) for q in VALID_QTYPES} if total else {},
                "rows": total,
            }
        manifest["baseline_qtype_per_split"] = baseline_qtype

        # Step 3: Stratified split assignment
        split_result, component_qtypes = assign_splits_stratified(
            details, members, deduped, source_sha256,
            tol_pp=split_tol_pp, max_salts=max_salts)

        manifest["stratified_split"] = {
            "salt_used": split_result["salt"],
            "method": split_result["method"],
            "split_rows": split_result["counts"],
            "split_row_ratios_pct": {
                s: round(split_result["counts"][s] / split_result["n"] * 100.0, 3)
                for s in SPLITS
            },
            "qtype_groups": split_result["qtype_groups"],
            "tolerance_pp": split_tol_pp,
        }

        # Step 4: Compute new qtype distribution per split
        new_split_of = split_result["split_of"]
        new_qtype = {}
        for s in SPLITS:
            counts = Counter(
                deduped[i]["external_qtype"] for i in members
                if new_split_of[i] == s)
            total = sum(counts.values())
            new_qtype[s] = {
                "counts": dict(counts),
                "ratios": {q: round(counts.get(q, 0) / total, 6) for q in VALID_QTYPES} if total else {},
                "rows": total,
            }
        manifest["stratified_qtype_per_split"] = new_qtype

        # Step 5: Verify zero cross-split leaks
        deduped_rows = [entry["row"] for entry in deduped]
        leaks, informational = prod.verify_split_leaks(
            details, members, new_split_of, deduped_rows)
        if any(leaks.values()):
            raise StratifiedBlocked("cross_split_leak", leaks=leaks)
        manifest["leak_checks"] = leaks
        manifest["generic_optionset_cross_split_informational"] = informational
        manifest["constraints"]["zero_cross_split_leaks_verified"] = True

        # Step 6: Build binaries with same vocab procedure as baseline
        split_member_idx = {
            s: [i for i in members if new_split_of[i] == s] for s in SPLITS
        }
        split_items = {
            s: [deduped[i]["model_item"] for i in split_member_idx[s]]
            for s in SPLITS
        }

        vocab, roles, base_vocab = prod.build_train_vocab(
            split_items["train"], vocab_target)
        vocab_bytes = json.dumps(vocab, ensure_ascii=False).encode("utf-8")

        coverage = {}
        for s in SPLITS:
            counts = format_mod._counts_from_items(split_items[s])
            coverage[s] = format_mod.vocab_coverage_report(counts, vocab)
        manifest["vocab"] = {
            "source": "TRAIN items only (same procedure as baseline)",
            "target_size": vocab_target,
            "final_size": len(vocab),
            "vocab_sha256": hashlib.sha256(vocab_bytes).hexdigest(),
            "coverage_no_token_strings": coverage,
        }

        # Step 7: Write binaries to staging
        import tempfile
        import shutil
        import os
        out_parent = out_dir.parent
        out_parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(
            prefix=".stratified-staging-", dir=str(out_parent)))
        published = False
        try:
            format_reports = {}
            split_metas = {}
            for s in SPLITS:
                idxs = split_member_idx[s]
                items = split_items[s]
                targets = [deduped[i]["row"]["target_distribution"] for i in idxs]
                outcomes = [deduped[i]["row"]["label"] for i in idxs]
                meta = format_mod.build_split(
                    items, vocab, max_seq_len, s, staging,
                    targets=targets, outcomes=outcomes,
                    validate_k_bounds=True, p1_truncation=False,
                    validate_verbatim=True, emit_format_report=True)
                format_reports[s] = meta.pop("format_report")
                split_metas[s] = meta

            (staging / "vocab.json").write_bytes(vocab_bytes)
            nonempty_metas = [m for m in split_metas.values() if m["num_examples"]]
            agg_meta = {
                "split": "all",
                "num_examples": len(members),
                "max_seq_len": max_seq_len,
                "max_observed_len": max(m["max_observed_len"] for m in nonempty_metas),
                "min_observed_len": min(m["min_observed_len"] for m in nonempty_metas),
                "k_values": sorted({k for m in split_metas.values() for k in m["k_values"]}),
            }
            meta = format_mod.build_metadata(agg_meta, vocab, roles=roles)
            (staging / "meta.json").write_bytes(
                json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")

            output_files = {}
            for path in sorted(staging.iterdir()):
                data = path.read_bytes()
                output_files[path.name] = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data),
                }
            manifest["output_files"] = output_files
            manifest["binaries"] = {
                "max_seq_len": max_seq_len,
                "format_reports": format_reports,
                "split_meta": {
                    s: {
                        "num_examples": split_metas[s]["num_examples"],
                        "max_observed_len": split_metas[s]["max_observed_len"],
                        "min_observed_len": split_metas[s]["min_observed_len"],
                        "k_values": split_metas[s]["k_values"],
                    } for s in SPLITS
                },
            }

            expanded.require_new_path(out_dir)
            os.rename(staging, out_dir)
            published = True
        finally:
            if not published:
                shutil.rmtree(staging, ignore_errors=True)

        manifest["status"] = "PASS"
        manifest["output_dir"] = str(out_dir)
        manifest["manifest_sha256"] = hashlib.sha256(
            expanded.canonical_json_bytes(manifest)).hexdigest()
        return manifest

    except (StratifiedBlocked, prod.ProducerBlocked) as blocked:
        manifest["status"] = "BLOCKED"
        manifest["blocking_reasons"] = [blocked.reason]
        manifest["blocking_details"] = blocked.details
        return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-jsonl", required=True)
    parser.add_argument("--od-jsonl", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--vocab-target", type=int, default=16384)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-salts", type=int, default=measure.MAX_SALTS)
    parser.add_argument("--no-require-ignored", action="store_true")
    args = parser.parse_args(argv)

    rows, actual_sha = prod._read_jsonl_single_buffer(args.rows_jsonl)
    if actual_sha != args.source_sha256:
        raise ValueError(f"source_sha256 mismatch: {actual_sha}")
    od_rows, od_sha = prod._read_jsonl_single_buffer(args.od_jsonl)
    if od_sha != db.OD_JSONL_SHA256:
        raise ValueError(f"OD sha mismatch: {od_sha}")

    manifest = produce_stratified_split(
        rows=rows, od_rows=od_rows,
        source_sha256=args.source_sha256,
        out_dir=args.out_dir,
        vocab_target=args.vocab_target,
        max_seq_len=args.max_seq_len,
        max_salts=args.max_salts,
        require_ignored=not args.no_require_ignored,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if manifest.get("status") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
