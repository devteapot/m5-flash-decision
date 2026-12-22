#!/usr/bin/env python3
"""Full-scale SIQA evidence probe (lead directive 2026-12-22: "Scale full
SIQA with disjoint+split proofs and K9..16 counts").

Loads the FULL SIQA train split (33,410 rows) from the pinned zip already
in the git-ignored fetch cache — the zip SHA-256 and both member SHA-256s
are verified against the fetch manifest pins before any parsing (fail-closed;
no network). Rows are adapted via external_source_adapters.adapt_siqa
(positional label join from train-labels.lst, as pinned at fetch time), then
driven through the reviewed producer path at full scale:

- plan_training_set (k_max=8): strict validation, blocking serialization
  proofs, dedup, OD-disjointness audit vs the pinned OD reference, frozen
  0.05 cap quarantine, MED-10 supplementary guard, component-intact
  80/10/10 split, cross-split leak checks — in memory.
- produce_training_set: train-only vocab, strict T=1024 binaries, aggregate
  manifest, pinned-OD output audit, atomic publication into the git-ignored
  cache (binaries never committed).

The manifest also carries the K histogram of the adapted rows and a
verified citation of the DecisionBank K9..16 plan evidence artifact
(results/kmax16-plan-evidence-v1.json, SHA-256 recomputed at runtime).

Aggregate-only output, gated through measure.aggregate_output_audit against
the pinned OD reference. No raw rows, IDs, or text emitted. CPU-only; no
GPU; no training; training_authorized remains false.

Usage:
  python3 siqa_full_scale_probe.py --out <path> [--skip-produce]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache" / "external-sources"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prod = _load("siqa_scale_producer", HERE / "realnl_training_producer.py")
db = prod.db
measure = prod.measure
adapters = _load("siqa_scale_adapters", HERE / "external_source_adapters.py")
smoke = _load("siqa_scale_smoke", HERE / "external_source_smoke.py")

K_BUCKETS = [str(k) for k in range(2, 17)] + ["gt16", "invalid"]


def load_fetch_pins(cache_dir: Path) -> dict:
    """Read the SIQA pins recorded by the fetch step (fail-closed)."""
    manifest_path = cache_dir / "fetch-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in manifest["sources"]:
        if record["source"] == "siqa":
            return record
    raise RuntimeError("SIQA fetch record not found in fetch manifest")


def load_full_siqa(zip_path: Path, pins: dict):
    """Verify pins, then extract and positionally join the FULL train split.

    Returns (rows, record). Raises on any pin mismatch (fail-closed).
    """
    zip_bytes = zip_path.read_bytes()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()
    if zip_sha != pins["zip_sha256"]:
        raise RuntimeError("SIQA zip sha256 mismatch: got %s, pinned %s"
                           % (zip_sha, pins["zip_sha256"]))
    with zipfile.ZipFile(zip_path) as zf:
        member = zf.read(pins["member"])
        labels_member = zf.read(pins["labels_member"])
    member_sha = hashlib.sha256(member).hexdigest()
    labels_sha = hashlib.sha256(labels_member).hexdigest()
    if member_sha != pins["member_sha256"]:
        raise RuntimeError("train.jsonl member sha256 mismatch")
    if labels_sha != pins["labels_member_sha256"]:
        raise RuntimeError("train-labels.lst member sha256 mismatch")
    lines = [ln for ln in member.decode("utf-8").splitlines() if ln.strip()]
    label_lines = [ln.strip() for ln in labels_member.decode("utf-8").splitlines()
                   if ln.strip()]
    if len(label_lines) < len(lines):
        raise RuntimeError("label file shorter than row file")
    rows = []
    bad_labels = 0
    for i, ln in enumerate(lines):
        row = json.loads(ln)
        label = label_lines[i]
        if label not in ("1", "2", "3"):
            bad_labels += 1
            continue
        row = dict(row)
        row["label"] = label
        rows.append(row)
    record = {
        "zip_path": str(zip_path),
        "zip_sha256": zip_sha,
        "zip_sha256_pin_verified": True,
        "member": pins["member"],
        "member_sha256": member_sha,
        "member_sha256_pin_verified": True,
        "labels_member": pins["labels_member"],
        "labels_member_sha256": labels_sha,
        "labels_member_sha256_pin_verified": True,
        "member_rows_total": len(lines),
        "label_join": "positional: row i takes train-labels.lst line i",
        "label_join_dropped": bad_labels,
        "rows_loaded": len(rows),
    }
    return rows, record


def k_histogram(rows) -> dict:
    """Aggregate K-bucket histogram over adapted rows (2..16, gt16, invalid)."""
    counts = {b: 0 for b in K_BUCKETS}
    for row in rows:
        options = row.get("options")
        if not isinstance(options, list) or not options:
            counts["invalid"] += 1
            continue
        k = len(options)
        counts[str(k) if 2 <= k <= 16 else ("gt16" if k > 16 else "invalid")] += 1
    return {b: c for b, c in counts.items() if c}


def kmax16_reference(results_dir: Path) -> dict:
    """Verified citation of the committed DecisionBank K9..16 evidence."""
    path = results_dir / "kmax16-plan-evidence-v1.json"
    if not path.exists():
        return {"artifact": str(path), "status": "missing"}
    data = path.read_bytes()
    manifest = json.loads(data)
    treatment = manifest.get("treatment_kmax16", {})
    return {
        "artifact": str(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "schema": manifest.get("schema"),
        "population_counts": manifest.get("population", {}).get("counts"),
        "census_crosscheck": manifest.get("population", {}).get("census_crosscheck"),
        "control_kmax8": {k: v for k, v in manifest.get("control_kmax8", {}).items()
                          if k != "details"},
        "treatment_kmax16_headline": {
            "status": treatment.get("status"),
            "members": treatment.get("members"),
            "blocking_match_rows": treatment.get("audit", {}).get("blocking_match_rows"),
            "leaks_all_zero": all(v == 0 for v in treatment.get("leak_checks", {}).values())
            if treatment.get("leak_checks") else None,
            "split_rows": treatment.get("split", {}).get("split_rows"),
            "cap_quarantine": treatment.get("cap_quarantine"),
        },
    }


def build_manifest(cache_dir: Path, work_dir: Path, results_dir: Path,
                   skip_produce: bool) -> dict:
    pins = load_fetch_pins(cache_dir)
    zip_path = cache_dir / "siqa" / "socialiqa-train-dev.zip"
    raw_rows, load_record = load_full_siqa(zip_path, pins)

    adapted = []
    skip_reasons = {}
    for row in raw_rows:
        result, reason = adapters.adapt_siqa(row)
        if reason is not None:
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
        adapted.extend(smoke._normalize_adapt_result(result))

    source_sha = smoke._canonical_jsonl_sha(adapted)
    od_rows, od_sha = prod._read_jsonl_single_buffer(db.DEFAULT_OD_JSONL)
    if od_sha != db.OD_JSONL_SHA256:
        raise RuntimeError("OD jsonl sha256 mismatch; probe refused")

    manifest = {
        "schema": "external-source-scale-evidence-v1",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "training_authorized": False,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "directive_ref": ("lead 2026-12-22: scale full SIQA with disjoint+split "
                          "proofs and K9..16 counts; hold HellaSwag license; "
                          "Arena/GoEmotions blocked; Civil needs review; no GPU"),
        "source": "siqa",
        "license_evidence": adapters.LICENSE_EVIDENCE["siqa"],
        "mapping_note": adapters.MAPPING_NOTES["siqa"],
        "raw_full_split": load_record,
        "adaptation": {
            "input_rows": len(raw_rows),
            "adapted_rows": len(adapted),
            "skip_reasons": dict(sorted(skip_reasons.items())),
        },
        "k_histogram_adapted_rows": k_histogram(adapted),
        "source_sha256": source_sha,
        "od_reference": {"pin": db.OD_PIN, "jsonl_sha256": db.OD_JSONL_SHA256,
                         "rows": len(od_rows), "pin_verified": True},
        "component_cap": measure.COMPONENT_CAP,
        "component_cap_frozen": True,
        "decisionbank_k9_16_reference": kmax16_reference(results_dir),
        "code_hashes": {
            "siqa_full_scale_probe.py": hashlib.sha256(
                (HERE / "siqa_full_scale_probe.py").read_bytes()).hexdigest(),
            "external_source_adapters.py": hashlib.sha256(
                (HERE / "external_source_adapters.py").read_bytes()).hexdigest(),
            "realnl_training_producer.py": hashlib.sha256(
                (HERE / "realnl_training_producer.py").read_bytes()).hexdigest(),
            "external_disjoint.py": hashlib.sha256(
                (HERE / "external_disjoint.py").read_bytes()).hexdigest(),
        },
    }

    # Plan level: disjoint + split proofs at full scale (in memory).
    try:
        plan = prod.plan_training_set(adapted, od_rows, source_sha256=source_sha)
        manifest["plan"] = smoke._plan_summary(plan)
    except prod.ProducerBlocked as blocked:
        manifest["plan"] = {"status": "blocked", "reason": blocked.reason,
                            "details": blocked.details}
        manifest["produce"] = None
        return manifest

    # Produce level: full producer (binaries into ignored cache only).
    if skip_produce:
        manifest["produce"] = None
        return manifest
    out_dir = work_dir / "siqa-full-out"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    produce_manifest = prod.produce_training_set(
        adapted, od_rows, source_sha256=source_sha, out_dir=out_dir,
        require_ignored=True,
        od_source_path=str(db.DEFAULT_OD_JSONL), od_source_sha256=db.OD_JSONL_SHA256)
    manifest["produce"] = smoke._produce_summary(produce_manifest, out_dir)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--work-dir", type=Path,
                        default=HERE / ".cache" / "scale")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-produce", action="store_true")
    args = parser.parse_args(argv)

    manifest = build_manifest(args.cache_dir, args.work_dir, args.results_dir,
                              args.skip_produce)
    od_rows, _ = prod._read_jsonl_single_buffer(db.DEFAULT_OD_JSONL)
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True,
                                ensure_ascii=False).encode("utf-8") + b"\n"
    audit = measure.aggregate_output_audit(
        {"manifest.json": manifest_bytes.decode("utf-8")}, rows=od_rows)
    if not audit["ok"]:
        raise RuntimeError("aggregate output audit failed; manifest not written")
    manifest["aggregate_output_audit"] = audit
    out_bytes = json.dumps(manifest, indent=2, sort_keys=True,
                           ensure_ascii=False).encode("utf-8") + b"\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(out_bytes)
    plan = manifest.get("plan", {})
    produce = manifest.get("produce") or {}
    print(json.dumps({
        "out": str(args.out),
        "out_sha256": hashlib.sha256(out_bytes).hexdigest(),
        "adapted_rows": manifest["adaptation"]["adapted_rows"],
        "k_histogram": manifest["k_histogram_adapted_rows"],
        "plan_status": plan.get("status"),
        "plan_members": plan.get("members"),
        "plan_blocking": plan.get("audit", {}).get("blocking_match_rows"),
        "produce_status": produce.get("status"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
