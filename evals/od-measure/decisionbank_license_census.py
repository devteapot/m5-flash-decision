#!/usr/bin/env python3
"""Aggregate-only DecisionBank license census (all source_license labels).

Streams the six pinned DecisionBank-260k shards (SHA-256 verified
independently, reusing decisionbank_pipeline constants), and counts — for
EVERY source_license label, including labels outside the direct-GO allowlist
— aggregate row counts and shape statistics: qtype distribution, K buckets,
state_is_json flags, strict-validation outcomes (realnl_training_producer.
strict_validate_row), and hashed source_dataset provenance.

Emission policy (fail-closed, MED-7 analog):
- License labels matching ^[a-z0-9][a-z0-9._+-]{0,63}$ (controlled
  vocabulary) are emitted raw with counts — consistent with the reviewed
  decisionbank_pipeline license_label_counts behavior.
- Any other label value (free text) is emitted only as a blake2b-128 hash,
  and only when its row count >= measure.SMALL_CELL; below that it is
  suppressed entirely (suppressed totals recorded).
- source_dataset values are always emitted as blake2b-128 hashes with
  small-cell suppression (free text, never raw dict keys).
- qtype values outside {choice, noul, score} are hashed/suppressed the
  same way.

No row IDs, text, targets, or denial keys are emitted. The manifest is
gated through measure.aggregate_output_audit against the pinned OD
reference before it is written. CPU-only; no GPU; no training.

Usage:
  python3 decisionbank_license_census.py --out <path> [--workers 6]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prod = _load("census_producer", HERE / "realnl_training_producer.py")
db = prod.db                      # decisionbank_pipeline module instance
measure = prod.measure            # od_external_measure_compat module instance

LABEL_RE = re.compile(r"[a-z0-9][a-z0-9._+-]{0,63}")
VALID_QTYPES = frozenset({"choice", "noul", "score"})
K_BUCKETS = [str(k) for k in range(2, 17)] + ["gt16", "invalid"]


def _emit_value(value, count, small_cell):
    """Fail-closed emission of a controlled-vocabulary-ish string value."""
    if isinstance(value, str) and LABEL_RE.fullmatch(value):
        return {"value": value, "count": count, "emitted": "raw"}
    if count >= small_cell:
        return {"value_sha128": measure.h128(str(value)), "count": count,
                "emitted": "hashed"}
    return {"emitted": "suppressed"}


def _k_bucket(row):
    options = row.get("options")
    if not isinstance(options, list) or not options:
        return "invalid"
    k = len(options)
    if k < 2:
        return "invalid"
    return str(k) if k <= 16 else "gt16"


def stream_shard(args):
    """Worker: stream one shard, return per-label aggregate counters."""
    shard_path, filename = args
    per_label = {}

    def label_entry(label):
        entry = per_label.get(label)
        if entry is None:
            entry = per_label[label] = {
                "rows": 0,
                "qtype": Counter(),
                "k_buckets": Counter(),
                "k_buckets_strict_valid": Counter(),
                "state_is_json": Counter(),
                "strict_valid": Counter(),
                "invalid_reasons": Counter(),
                "source_datasets": Counter(),
            }
        return entry

    with open(shard_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            label = row.get("source_license", "")
            entry = label_entry(label if isinstance(label, str) else "<nonstr>")
            entry["rows"] += 1
            qtype = row.get("qtype")
            entry["qtype"][qtype if isinstance(qtype, str) else "<nonstr>"] += 1
            entry["k_buckets"][_k_bucket(row)] += 1
            flag = row.get("state_is_json")
            entry["state_is_json"][
                "true" if flag is True else ("false" if flag is False else "missing")
            ] += 1
            ok, reason = prod.strict_validate_row(row)
            if ok:
                entry["strict_valid"]["valid"] += 1
                entry["k_buckets_strict_valid"][_k_bucket(row)] += 1
            else:
                entry["strict_valid"]["invalid"] += 1
                entry["invalid_reasons"][reason or "unknown"] += 1
            source_dataset = row.get("source_dataset")
            if isinstance(source_dataset, str) and source_dataset:
                entry["source_datasets"][measure.h128(source_dataset)] += 1
    # Counters are picklable; convert to plain dicts for the merge step.
    return filename, {
        label: {
            "rows": e["rows"],
            "qtype": dict(e["qtype"]),
            "k_buckets": dict(e["k_buckets"]),
            "k_buckets_strict_valid": dict(e["k_buckets_strict_valid"]),
            "state_is_json": dict(e["state_is_json"]),
            "strict_valid": dict(e["strict_valid"]),
            "invalid_reasons": dict(e["invalid_reasons"]),
            "source_datasets": dict(e["source_datasets"]),
        }
        for label, e in per_label.items()
    }


def _merge_counters(dest, src):
    for key, value in src.items():
        dest[key] = dest.get(key, 0) + value


def build_census(shard_dir: Path, od_rows, *, workers: int = 6) -> dict:
    """Run the full census and return the aggregate manifest dict."""
    shard_verification = db.verify_shard_hashes(shard_dir)
    if not shard_verification["all_verified"]:
        raise RuntimeError("shard hash verification failed; census refused")

    jobs = [(str(shard_dir / filename), filename) for filename in sorted(db.SHARD_SHA256)]
    if workers > 1:
        with multiprocessing.Pool(min(workers, len(jobs))) as pool:
            results = pool.map(stream_shard, jobs)
    else:
        results = [stream_shard(job) for job in jobs]

    merged = {}
    for _filename, per_label in results:
        for label, entry in per_label.items():
            dest = merged.setdefault(label, {
                "rows": 0, "qtype": {}, "k_buckets": {},
                "k_buckets_strict_valid": {}, "state_is_json": {},
                "strict_valid": {}, "invalid_reasons": {}, "source_datasets": {},
            })
            dest["rows"] += entry["rows"]
            for field in ("qtype", "k_buckets", "k_buckets_strict_valid",
                          "state_is_json", "strict_valid",
                          "invalid_reasons", "source_datasets"):
                _merge_counters(dest[field], entry[field])

    small_cell = measure.SMALL_CELL
    allowlist = db.LICENSE_ALLOWLIST
    labels_out = []
    suppressed_labels = 0
    suppressed_rows = 0
    total_rows = 0
    allowlist_rows = 0
    for label, entry in sorted(merged.items(), key=lambda kv: -kv[1]["rows"]):
        total_rows += entry["rows"]
        emitted = _emit_value(label, entry["rows"], small_cell)
        if emitted["emitted"] == "suppressed":
            suppressed_labels += 1
            suppressed_rows += entry["rows"]
        is_allowlisted = label in allowlist
        if is_allowlisted:
            allowlist_rows += entry["rows"]
        qtype_out = {}
        for qtype, count in sorted(entry["qtype"].items(), key=lambda kv: -kv[1]):
            if qtype in VALID_QTYPES:
                qtype_out[qtype] = count
            else:
                emitted_q = _emit_value(qtype, count, small_cell)
                key = emitted_q.get("value") or emitted_q.get("value_sha128") \
                    or "suppressed"
                qtype_out[key] = emitted_q.get("count", 0) if emitted_q["emitted"] != "suppressed" else 0
        source_datasets = entry["source_datasets"]
        hashed_top = {h: c for h, c in sorted(source_datasets.items(),
                                              key=lambda kv: -kv[1]) if c >= small_cell}
        labels_out.append({
            "label": emitted,
            "allowlisted": is_allowlisted,
            "rows": entry["rows"],
            "qtype_counts": qtype_out,
            "k_buckets": {b: entry["k_buckets"].get(b, 0) for b in K_BUCKETS
                          if entry["k_buckets"].get(b, 0)},
            "k_buckets_strict_valid": {
                b: entry["k_buckets_strict_valid"].get(b, 0) for b in K_BUCKETS
                if entry["k_buckets_strict_valid"].get(b, 0)},
            "state_is_json": entry["state_is_json"],
            "strict_validation": entry["strict_valid"],
            "invalid_reasons": dict(sorted(entry["invalid_reasons"].items(),
                                           key=lambda kv: -kv[1])),
            "source_datasets": {
                "distinct_hashed": len(source_datasets),
                "top_hashed_counts": hashed_top,
                "small_cell_suppressed_values": sum(
                    1 for c in source_datasets.values() if c < small_cell),
            },
        })

    manifest = {
        "schema": "decisionbank-license-census-v1",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "training_authorized": False,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "decisionbank_pin": db.DECISIONBANK_PIN,
        "shard_verification": shard_verification,
        "od_reference": {
            "pin": db.OD_PIN,
            "jsonl_sha256": db.OD_JSONL_SHA256,
            "rows": len(od_rows),
        },
        "license_allowlist": sorted(allowlist),
        "label_emission_policy": (
            "labels matching ^[a-z0-9][a-z0-9._+-]{0,63}$ emitted raw with counts; "
            "other label values emitted as blake2b-128 hashes only when count >= "
            "SMALL_CELL=%d, else suppressed; source_dataset always hashed with "
            "small-cell suppression; non-{choice,noul,score} qtype values hashed/"
            "suppressed the same way" % small_cell),
        "totals": {
            "rows": total_rows,
            "distinct_labels": len(merged),
            "allowlist_rows": allowlist_rows,
            "unconsumed_rows": total_rows - allowlist_rows,
            "suppressed_labels": suppressed_labels,
            "suppressed_label_rows": suppressed_rows,
        },
        "labels": labels_out,
    }

    # Gate the manifest through the pinned OD aggregate output audit.
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True,
                                ensure_ascii=False).encode("utf-8") + b"\n"
    audit = measure.aggregate_output_audit(
        {"manifest.json": manifest_bytes.decode("utf-8")}, rows=od_rows)
    if not audit["ok"]:
        raise RuntimeError("aggregate output audit failed; census not written")
    manifest["aggregate_output_audit"] = audit
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", type=Path, default=db.DEFAULT_SHARD_DIR)
    parser.add_argument("--od-jsonl", type=Path, default=db.DEFAULT_OD_JSONL)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    od_rows, od_sha = prod._read_jsonl_single_buffer(args.od_jsonl)
    if od_sha != db.OD_JSONL_SHA256:
        raise ValueError("OD jsonl sha256 mismatch: got %s, pinned %s"
                         % (od_sha, db.OD_JSONL_SHA256))
    manifest = build_census(args.shard_dir, od_rows, workers=args.workers)
    out_bytes = json.dumps(manifest, indent=2, sort_keys=True,
                           ensure_ascii=False).encode("utf-8") + b"\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(out_bytes)
    print(json.dumps({
        "out": str(args.out),
        "out_sha256": hashlib.sha256(out_bytes).hexdigest(),
        "totals": manifest["totals"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
