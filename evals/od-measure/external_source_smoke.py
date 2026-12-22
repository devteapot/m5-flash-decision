#!/usr/bin/env python3
"""CPU smoke packs for permissive external sources through the reviewed
producer/validator/disjoint path.

Subcommands:
  fetch — download small raw samples (HF datasets-server /rows paging, or
          the pinned SIQA zip) into a git-ignored cache dir, recording
          dataset revision, request URLs, byte SHA-256, and license
          evidence. Raw data never leaves the ignored cache.
  run   — adapt samples via external_source_adapters, then drive
          realnl_training_producer.plan_training_set (evidence capture)
          and produce_training_set (full path: strict validation,
          blocking serialization proofs, dedup, OD-disjointness audit vs
          the pinned OD reference, frozen 0.05 cap quarantine, MED-10
          supplementary guard, component-intact split, cross-split leak
          checks, train-only vocab, strict binaries, aggregate output
          audit, atomic publication into the ignored work dir).

The combined report is aggregate-only (counts, hashes, license evidence,
statuses) and is gated through measure.aggregate_output_audit against the
pinned OD reference before it is written. No GPU, no queue submit, no
training; training_authorized remains false.

Usage:
  python3 external_source_smoke.py fetch --cache-dir <ignored> [--rows 1000]
  python3 external_source_smoke.py run --cache-dir <ignored> --work-dir <ignored> --out <report.json>
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prod = _load("smoke_producer", HERE / "realnl_training_producer.py")
db = prod.db
measure = prod.measure
adapters = _load("smoke_adapters", HERE / "external_source_adapters.py")

DS_SERVER = "https://datasets-server.huggingface.co"
HF_API = "https://huggingface.co/api/datasets"

# source key -> (hf dataset id, config, split) for datasets-server sources
HF_SOURCES = {
    "hellaswag": ("Rowan/hellaswag", "default", "train"),
    "arena55k": ("lmarena-ai/arena-human-preference-55k", "default", "train"),
    "civil_comments": ("google/civil_comments", "default", "train"),
    "goemotions": ("google-research-datasets/go_emotions", "simplified", "train"),
    "banking77": ("PolyAI/banking77", "default", "train"),
}
SIQA_ZIP_URL = ("https://storage.googleapis.com/ai2-mosaic/public/"
                "socialiqa/socialiqa-train-dev.zip")

# (report name, adapter key, variant, default raw rows to fetch)
SOURCE_SPECS = [
    ("hellaswag", "hellaswag", None, 1000),
    ("siqa", "siqa", None, 1000),
    ("arena55k", "arena55k", None, 1000),
    ("civil_comments_primary", "civil_comments", "primary", 150),
    ("civil_comments_content_in_instructions", "civil_comments",
     "content_in_instructions", 150),
    ("goemotions", "goemotions", None, 40),
    ("banking77", "banking77", None, 1000),
]


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------
def _http_get_json(url, *, params=None, retries=3):
    import requests
    last = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=60)
            if resp.status_code == 200:
                return resp.json()
            last = RuntimeError("HTTP %d from %s" % (resp.status_code, url))
        except Exception as exc:  # network retry
            last = exc
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("fetch failed: %s (%s)" % (url, last))


def _dataset_revision(dataset):
    info = _http_get_json("%s/%s" % (HF_API, dataset))
    return info.get("sha")


def _write_jsonl(path, rows):
    data = b""
    for row in rows:
        data += json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(rows)


def fetch_source(name, cache_dir, rows_wanted):
    """Fetch one raw sample; returns the fetch record (aggregate metadata)."""
    out_dir = cache_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"
    record = {"source": name, "accessed_utc": datetime.now(timezone.utc).isoformat()}

    if name == "siqa":
        import requests
        zip_path = out_dir / "socialiqa-train-dev.zip"
        resp = requests.get(SIQA_ZIP_URL, timeout=120)
        resp.raise_for_status()
        zip_bytes = resp.content
        zip_path.write_bytes(zip_bytes)
        zip_sha = hashlib.sha256(zip_bytes).hexdigest()
        with zipfile.ZipFile(out_dir / "socialiqa-train-dev.zip") as zf:
            member_name = next(
                (n for n in zf.namelist()
                 if n == "train.jsonl" or n.endswith("/train.jsonl")), None)
            labels_name = next(
                (n for n in zf.namelist()
                 if n == "train-labels.lst" or n.endswith("/train-labels.lst")), None)
            if member_name is None or labels_name is None:
                raise RuntimeError("train.jsonl/train-labels.lst not found in SIQA zip")
            member = zf.read(member_name)
            labels_member = zf.read(labels_name)
        member_sha = hashlib.sha256(member).hexdigest()
        labels_sha = hashlib.sha256(labels_member).hexdigest()
        lines = [ln for ln in member.decode("utf-8").splitlines() if ln.strip()]
        label_lines = [ln.strip() for ln in labels_member.decode("utf-8").splitlines()
                       if ln.strip()]
        parsed = [json.loads(ln) for ln in lines[:rows_wanted]]
        # Canonical SIQA format: labels are positional (train-labels.lst line i
        # belongs to train.jsonl row i). Join deterministically; rows whose
        # positional label is outside {"1","2","3"} are dropped and counted.
        joined = []
        bad_labels = 0
        for i, row in enumerate(parsed):
            label = label_lines[i] if i < len(label_lines) else None
            if label not in ("1", "2", "3"):
                bad_labels += 1
                continue
            row = dict(row)
            row["label"] = label
            joined.append(row)
        raw_sha, n = _write_jsonl(raw_path, joined)
        record.update({
            "kind": "zip-member",
            "url": SIQA_ZIP_URL,
            "zip_sha256": zip_sha,
            "zip_bytes": len(zip_bytes),
            "member": member_name,
            "member_sha256": member_sha,
            "member_rows_total": len(lines),
            "labels_member": labels_name,
            "labels_member_sha256": labels_sha,
            "label_join": ("positional: raw row i takes train-labels.lst line i; "
                           "labels outside {1,2,3} dropped (counted)"),
            "label_join_dropped": bad_labels,
            "sample_rows": n,
            "sample": "first %d non-empty lines of train.jsonl" % n,
            "raw_jsonl_sha256": raw_sha,
            "row_keys": sorted(joined[0].keys()) if joined else [],
        })
        return record

    dataset, config, split = HF_SOURCES[name]
    revision = _dataset_revision(dataset)
    rows = []
    offset = 0
    page = 100
    urls = []
    while len(rows) < rows_wanted:
        length = min(page, rows_wanted - len(rows))
        params = {"dataset": dataset, "config": config, "split": split,
                  "offset": offset, "length": length}
        payload = _http_get_json("%s/rows" % DS_SERVER, params=params)
        batch = [entry["row"] for entry in payload.get("rows", [])]
        if not batch:
            break
        urls.append(resp_url(params))
        rows.extend(batch)
        offset += len(batch)
        time.sleep(0.3)
    raw_sha, n = _write_jsonl(raw_path, rows)
    record.update({
        "kind": "datasets-server-rows",
        "dataset": dataset,
        "dataset_revision_sha": revision,
        "config": config,
        "split": split,
        "offset_range": [0, n],
        "request_urls": urls,
        "sample_rows": n,
        "raw_jsonl_sha256": raw_sha,
        "row_keys": sorted(rows[0].keys()) if rows else [],
    })
    return record


def resp_url(params):
    from urllib.parse import urlencode
    return "%s/rows?%s" % (DS_SERVER, urlencode(params))


def cmd_fetch(args):
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    wanted = {adapter_key: n for _name, adapter_key, _v, n in SOURCE_SPECS}
    if args.rows:
        for item in args.rows.split(","):
            key, _, value = item.partition("=")
            wanted[key] = int(value)
    records = []
    fetched = set()
    for _name, adapter_key, _variant, _n in SOURCE_SPECS:
        if adapter_key in fetched:
            continue  # one shared raw sample per adapter key
        fetched.add(adapter_key)
        count = wanted.get(adapter_key, 100)
        print("fetching %s (%d rows)..." % (adapter_key, count), flush=True)
        try:
            record = fetch_source(adapter_key, cache_dir, count)
        except Exception as exc:
            record = {"source": adapter_key, "error": "%s: %s"
                      % (type(exc).__name__, exc)}
        record["license_evidence"] = adapters.LICENSE_EVIDENCE[adapter_key]
        records.append(record)
    manifest = {
        "schema": "external-source-fetch-v1",
        "aggregate_only": True,
        "raw_data_location": "git-ignored cache only; never committed",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sources": records,
    }
    out = cache_dir / "fetch-manifest.json"
    out.write_bytes(json.dumps(manifest, indent=2, sort_keys=True,
                               ensure_ascii=False).encode("utf-8") + b"\n")
    print(json.dumps({"fetch_manifest": str(out),
                      "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                      "sources": [r["source"] for r in records]}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def _load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _canonical_jsonl_sha(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _plan_summary(plan):
    audit = plan["audit_report"]
    split = plan["split"]
    return {
        "status": "ok",
        "audit": {
            "status": audit["status"],
            "blocking_match_rows": audit["blocking_match_rows"],
            "direct_match_rows": audit["direct_match_rows"],
            "generic_optionset_match_rows": audit["generic_optionset_match_rows"],
            "insufficient_evidence_rows": audit["insufficient_evidence_rows"],
            "quarantined_rows": audit["quarantined_rows"],
            "biggest_component_rows": audit["biggest_component_rows"],
            "component_cap_exceeded": audit["component_cap_exceeded"],
            "components": audit["components"],
        },
        "cap_quarantine": plan["cap_quarantine"],
        "supplementary_guard": plan["supplementary_guard"],
        "invalid_reasons": plan["invalid_reasons"],
        "duplicates_removed": plan["duplicates_removed"],
        "feasibility_reasons": plan["feasibility_reasons"],
        "eligible_count": plan["eligible_count"],
        "feasible_count": plan["feasible_count"],
        "members": len(plan["members"]),
        "split": {
            "salt_used": split["salt"],
            "split_rows": split["counts"],
            "split_row_ratios_pct": {
                s: round(split["counts"][s] / split["n"] * 100.0, 3)
                for s in ("train", "val", "test")},
            "components": len(split["roots"]),
        },
        "leak_checks": plan["leaks"],
        "generic_optionset_cross_split_informational": plan["informational"],
        "component_stats": plan["component_stats"],
    }


def _produce_summary(manifest, out_dir):
    if manifest.get("status") == "BLOCKED":
        return {
            "status": "BLOCKED",
            "blocking_reasons": manifest.get("blocking_reasons"),
            "blocking_details": manifest.get("blocking_details"),
        }
    return {
        "status": manifest.get("status"),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "output_dir": str(out_dir),
        "split_rows": manifest.get("split", {}).get("split_rows"),
        "split_row_ratios_pct": manifest.get("split", {}).get("split_row_ratios_pct"),
        "leak_checks": manifest.get("split", {}).get("leak_checks"),
        "blocking_match_rows": manifest.get("disjointness_audit", {}).get("blocking_match_rows"),
        "serialization_proof": {
            "rows_proven": manifest.get("serialization_proof", {}).get("rows_proven"),
            "proof_mismatches": manifest.get("serialization_proof", {}).get("proof_mismatches"),
            "blocking_on_mismatch": True,
        },
        "validation": manifest.get("validation"),
        "dedup": manifest.get("dedup"),
        "exclusions": manifest.get("exclusions"),
        "vocab": {
            "final_size": manifest.get("vocab", {}).get("final_size"),
            "vocab_sha256": manifest.get("vocab", {}).get("vocab_sha256"),
            "source": manifest.get("vocab", {}).get("source"),
        },
        "output_files": manifest.get("output_files"),
        "aggregate_output_audit_ok": manifest.get("aggregate_output_audit", {}).get("ok"),
        "od_reference_pin_verified": manifest.get("source", {}).get("od_reference_pin_verified"),
    }


def _normalize_adapt_result(result):
    """Adapters return one row dict, a list of row dicts, or None; normalize
    to a flat list of row dicts (regression guard: a list result must not be
    wrapped in another list — that once turned 40x28 goemotions rows into 40
    non-dict entries and BLOCKED the run with row_not_dict)."""
    if result is None:
        return []
    if isinstance(result, list):
        return [r for r in result if r is not None]
    return [result]


def run_source(name, adapter_key, variant, cache_dir, work_dir, od_rows,
               od_source_path):
    raw_path = cache_dir / adapter_key / "raw.jsonl"
    raw_rows = _load_jsonl(raw_path)
    raw_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()

    adapt_fn = adapters.ADAPTERS[adapter_key]
    adapted = []
    skip_reasons = {}
    for row in raw_rows:
        if variant is None:
            result, reason = adapt_fn(row)
        else:
            result, reason = adapt_fn(row, variant=variant)
        if reason is not None:
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
        adapted.extend(_normalize_adapt_result(result))

    entry = {
        "source": name,
        "adapter": adapter_key,
        "variant": variant or "default",
        "license_evidence": adapters.LICENSE_EVIDENCE[adapter_key],
        "mapping_note": adapters.MAPPING_NOTES[adapter_key],
        "raw_sample": {"path": str(raw_path), "sha256": raw_sha,
                       "rows": len(raw_rows)},
        "adaptation": {
            "input_rows": len(raw_rows),
            "adapted_rows": len(adapted),
            "skip_reasons": dict(sorted(skip_reasons.items())),
        },
    }
    if not adapted:
        entry["plan"] = {"status": "blocked", "reason": "no_adapted_rows"}
        entry["produce"] = None
        return entry

    source_sha = _canonical_jsonl_sha(adapted)
    entry["source_sha256"] = source_sha

    # Level 1: in-memory plan (evidence capture, including BLOCKED details).
    try:
        plan = prod.plan_training_set(adapted, od_rows, source_sha256=source_sha)
        entry["plan"] = _plan_summary(plan)
    except prod.ProducerBlocked as blocked:
        entry["plan"] = {"status": "blocked", "reason": blocked.reason,
                         "details": blocked.details}
        entry["produce"] = None
        return entry

    # Level 2: full producer (binaries + manifest into ignored work dir).
    out_dir = work_dir / ("%s-out" % name)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    manifest = prod.produce_training_set(
        adapted, od_rows, source_sha256=source_sha, out_dir=out_dir,
        require_ignored=True,
        od_source_path=str(od_source_path), od_source_sha256=db.OD_JSONL_SHA256)
    entry["produce"] = _produce_summary(manifest, out_dir)
    return entry


def cmd_run(args):
    cache_dir = Path(args.cache_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    od_rows, od_sha = prod._read_jsonl_single_buffer(db.DEFAULT_OD_JSONL)
    if od_sha != db.OD_JSONL_SHA256:
        raise ValueError("OD jsonl sha256 mismatch: got %s, pinned %s"
                         % (od_sha, db.OD_JSONL_SHA256))

    only = set(args.sources.split(",")) if args.sources else None
    entries = []
    for name, adapter_key, variant, _n in SOURCE_SPECS:
        if only and name not in only:
            continue
        print("running %s ..." % name, flush=True)
        entries.append(run_source(name, adapter_key, variant, cache_dir,
                                  work_dir, od_rows, db.DEFAULT_OD_JSONL))

    code_hashes = {
        "external_source_adapters.py": hashlib.sha256(
            (HERE / "external_source_adapters.py").read_bytes()).hexdigest(),
        "external_source_smoke.py": hashlib.sha256(
            (HERE / "external_source_smoke.py").read_bytes()).hexdigest(),
        "realnl_training_producer.py": hashlib.sha256(
            (HERE / "realnl_training_producer.py").read_bytes()).hexdigest(),
        "decisionbank_pipeline.py": hashlib.sha256(
            (HERE / "decisionbank_pipeline.py").read_bytes()).hexdigest(),
        "external_disjoint.py": hashlib.sha256(
            (HERE / "external_disjoint.py").read_bytes()).hexdigest(),
    }

    observations = []
    for entry in entries:
        plan = entry.get("plan") or {}
        produce = entry.get("produce")
        lic = entry["license_evidence"]
        if lic["status"] != "verified-primary":
            observations.append(
                "%s: license %s" % (entry["source"], lic["status"]))
        if plan.get("status") == "blocked":
            observations.append(
                "%s: plan BLOCKED (%s)" % (entry["source"], plan.get("reason")))
        elif plan.get("audit", {}).get("blocking_match_rows"):
            observations.append(
                "%s: blocking_match_rows=%d" % (
                    entry["source"], plan["audit"]["blocking_match_rows"]))
        if produce and produce.get("status") == "BLOCKED":
            observations.append(
                "%s: produce BLOCKED (%s)" % (
                    entry["source"], produce.get("blocking_reasons")))

    report = {
        "schema": "external-source-smoke-v1",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "training_authorized": False,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "od_reference": {
            "pin": db.OD_PIN,
            "jsonl_sha256": db.OD_JSONL_SHA256,
            "rows": len(od_rows),
            "pin_verified": True,
        },
        "component_cap": measure.COMPONENT_CAP,
        "component_cap_frozen": True,
        "code_hashes": code_hashes,
        "sources": entries,
        "observations": observations,
    }
    report_bytes = json.dumps(report, indent=2, sort_keys=True,
                              ensure_ascii=False).encode("utf-8") + b"\n"
    audit = measure.aggregate_output_audit(
        {"report.json": report_bytes.decode("utf-8")}, rows=od_rows)
    if not audit["ok"]:
        raise RuntimeError("aggregate output audit failed; report not written")
    report["aggregate_output_audit"] = audit
    out_bytes = json.dumps(report, indent=2, sort_keys=True,
                           ensure_ascii=False).encode("utf-8") + b"\n"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(out_bytes)
    print(json.dumps({
        "out": str(out_path),
        "out_sha256": hashlib.sha256(out_bytes).hexdigest(),
        "observations": observations,
    }, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_fetch = sub.add_parser("fetch")
    p_fetch.add_argument("--cache-dir", required=True)
    p_fetch.add_argument("--rows", default=None,
                         help="comma list name=count overrides")
    p_run = sub.add_parser("run")
    p_run.add_argument("--cache-dir", required=True)
    p_run.add_argument("--work-dir", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--sources", default=None,
                       help="comma list of report names to run")
    args = parser.parse_args(argv)
    if args.command == "fetch":
        return cmd_fetch(args)
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
