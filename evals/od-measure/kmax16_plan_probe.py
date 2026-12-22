#!/usr/bin/env python3
"""Plan-level k_max=16 evidence for the DecisionBank K9..16 population.

Implements the data-side half of the pod-arch k_max16 contract
(docs/research/pod-arch-arm-prereg-20261222.md section 3) that is producible
on this base:

- Population: pinned DecisionBank-260k shards (SHA-256 verified), rows whose
  source_license is in the direct-GO allowlist and whose option count K is in
  9..16 (the k8_excluded population; gt16 allowlist rows: 0 per census).
- Control: realnl_training_producer.plan_training_set at k_max=8 over the
  same rows — every row is a k_over_max feasibility exclusion, so the plan
  BLOCKs with feasible_count=0 (non-vacuous control proving the k_max
  parameter is what unlocks the population).
- Treatment: plan_training_set at k_max=16 — strict validation, canonical
  serialization proofs, dedup, OD-disjointness audit vs the pinned OD
  reference, frozen 0.05 cap quarantine, MED-10 supplementary guard,
  component-intact 80/10/10 split, cross-split leak checks. In memory only.

BINARY PACKS (meta k_max=16, target row width 16) are NOT produced here:
this base's evals/od-adapter/format.py hardcodes k_max = K_MAX = 8 inside
build_split (format.py:409) and build_option_roles defaults, so width-16
binaries require pod-arch's format.py k_max parameterization (@4e848fe)
landed on rig/main via lead, plus pod-oov's vocab role tokens "9".."16".
This probe records that blocker explicitly.

Aggregate-only output, gated through measure.aggregate_output_audit against
the pinned OD reference. No raw rows, IDs, text, or denial keys emitted.
CPU-only; no GPU; no training.

Usage:
  python3 kmax16_plan_probe.py --out <path>
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prod = _load("kmax16_probe_producer", HERE / "realnl_training_producer.py")
db = prod.db
measure = prod.measure
smoke = _load("kmax16_probe_smoke", HERE / "external_source_smoke.py")

K_MIN, K_MAX_POP = 9, 16


def collect_k9_16_rows(shard_dir: Path, allowlist=frozenset()):
    """Stream verified shards; collect allowlist rows with K in 9..16.

    Returns (rows, counts). Callers must verify shard hashes first (main
    does); this function only filters. Aggregate counts only in `counts`.
    """
    if not allowlist:
        allowlist = db.LICENSE_ALLOWLIST
    rows = []
    counts = {"scanned": 0, "allowlist_rows": 0, "collected_k9_16": 0,
              "allowlist_k_out_of_range": 0, "invalid_options_skipped": 0}
    for filename in sorted(db.SHARD_SHA256):
        path = shard_dir / filename
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                counts["scanned"] += 1
                if row.get("source_license") not in allowlist:
                    continue
                counts["allowlist_rows"] += 1
                options = row.get("options")
                if not isinstance(options, list) or not options:
                    counts["invalid_options_skipped"] += 1
                    continue
                k = len(options)
                if K_MIN <= k <= K_MAX_POP:
                    rows.append(row)
                    counts["collected_k9_16"] += 1
                else:
                    counts["allowlist_k_out_of_range"] += 1
    return rows, counts


def run_plan_probe(rows, od_rows, source_sha256):
    """Run the k_max=8 control and the k_max=16 treatment plan.

    Returns an aggregate dict; never raises on ProducerBlocked (recorded).
    """
    result = {"source_sha256": source_sha256, "input_rows": len(rows)}

    # Control: k_max=8 — every K9..16 row is a k_over_max exclusion.
    try:
        plan = prod.plan_training_set(rows, od_rows, source_sha256=source_sha256,
                                      k_max=8)
        result["control_kmax8"] = {"status": "ok", "members": len(plan["members"]),
                                   "feasible_count": plan["feasible_count"]}
    except prod.ProducerBlocked as blocked:
        result["control_kmax8"] = {"status": "blocked", "reason": blocked.reason,
                                   "details": blocked.details}

    # Treatment: k_max=16.
    try:
        plan = prod.plan_training_set(rows, od_rows, source_sha256=source_sha256,
                                      k_max=16)
        result["treatment_kmax16"] = smoke._plan_summary(plan)
        result["treatment_kmax16"]["k_max"] = 16
    except prod.ProducerBlocked as blocked:
        result["treatment_kmax16"] = {"status": "blocked", "reason": blocked.reason,
                                      "details": blocked.details, "k_max": 16}
    return result


def build_manifest(shard_dir: Path, od_rows, od_sha: str) -> dict:
    shard_verification = db.verify_shard_hashes(shard_dir)
    if not shard_verification["all_verified"]:
        raise RuntimeError("shard hash verification failed; probe refused")
    if od_sha != db.OD_JSONL_SHA256:
        raise RuntimeError("OD jsonl sha256 mismatch; probe refused")

    rows, counts = collect_k9_16_rows(shard_dir)
    if not rows:
        raise RuntimeError("no allowlist K9..16 rows collected; probe refused")
    source_sha = smoke._canonical_jsonl_sha(rows)
    probe = run_plan_probe(rows, od_rows, source_sha)

    treatment = probe["treatment_kmax16"]
    # Computed cross-check vs the committed census artifact: strict-valid
    # count implied by the plan's validation funnel.
    invalid_total = None
    if treatment.get("status") == "ok":
        invalid_total = sum(treatment.get("invalid_reasons", {}).values())
    elif isinstance(treatment.get("details"), dict):
        invalid_total = sum(treatment["details"].get("invalid_reasons", {}).values()) \
            if "invalid_reasons" in treatment["details"] else None
    strict_valid_implied = (len(rows) - invalid_total) if invalid_total is not None else None

    manifest = {
        "schema": "kmax16-plan-evidence-v1",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "training_authorized": False,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "contract_ref": ("docs/research/pod-arch-arm-prereg-20261222.md "
                         "section 3 (pod-arch k_max16 arm, data-side)"),
        "population": {
            "definition": ("pinned DecisionBank-260k shards, source_license in "
                           "direct-GO allowlist, option count K in 9..16"),
            "k_min": K_MIN, "k_max_population": K_MAX_POP,
            "decisionbank_pin": db.DECISIONBANK_PIN,
            "shard_verification": shard_verification,
            "counts": counts,
            "census_crosscheck": {
                "census_raw_k9_16_allowlist": 8963,
                "census_strict_valid_k9_16_allowlist": 8137,
                "plan_input_rows": len(rows),
                "plan_strict_valid_implied": strict_valid_implied,
                "matches_census": (strict_valid_implied == 8137
                                   if strict_valid_implied is not None else None),
                "note": ("cross-check vs results/decisionbank-license-census-v1.json "
                         "sha 4be1e338…"),
            },
        },
        "od_reference": {"pin": db.OD_PIN, "jsonl_sha256": db.OD_JSONL_SHA256,
                         "rows": len(od_rows), "pin_verified": True},
        "source_sha256": source_sha,
        "component_cap": measure.COMPONENT_CAP,
        "component_cap_frozen": True,
        "control_kmax8": probe["control_kmax8"],
        "treatment_kmax16": treatment,
        "binary_packs_blocker": (
            "binary packs (meta k_max=16, target row width 16) NOT produced: "
            "this base's evals/od-adapter/format.py hardcodes k_max = K_MAX = 8 "
            "inside build_split (format.py:409) and build_option_roles defaults; "
            "width-16 binaries require pod-arch's format.py k_max "
            "parameterization (@4e848fe) landed on rig/main via lead, plus "
            "pod-oov vocab role tokens '9'..'16'. Plan-level evidence above is "
            "produced on this base and is the data-side half of the contract."),
        "code_hashes": {
            "kmax16_plan_probe.py": hashlib.sha256(
                (HERE / "kmax16_plan_probe.py").read_bytes()).hexdigest(),
            "realnl_training_producer.py": hashlib.sha256(
                (HERE / "realnl_training_producer.py").read_bytes()).hexdigest(),
            "decisionbank_pipeline.py": hashlib.sha256(
                (HERE / "decisionbank_pipeline.py").read_bytes()).hexdigest(),
            "external_disjoint.py": hashlib.sha256(
                (HERE / "external_disjoint.py").read_bytes()).hexdigest(),
            "od-adapter/format.py": hashlib.sha256(
                (HERE.parent / "od-adapter" / "format.py").read_bytes()).hexdigest(),
        },
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True,
                                ensure_ascii=False).encode("utf-8") + b"\n"
    audit = measure.aggregate_output_audit(
        {"manifest.json": manifest_bytes.decode("utf-8")}, rows=od_rows)
    if not audit["ok"]:
        raise RuntimeError("aggregate output audit failed; manifest not written")
    manifest["aggregate_output_audit"] = audit
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", type=Path, default=db.DEFAULT_SHARD_DIR)
    parser.add_argument("--od-jsonl", type=Path, default=db.DEFAULT_OD_JSONL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    od_rows, od_sha = prod._read_jsonl_single_buffer(args.od_jsonl)
    manifest = build_manifest(args.shard_dir, od_rows, od_sha)
    out_bytes = json.dumps(manifest, indent=2, sort_keys=True,
                           ensure_ascii=False).encode("utf-8") + b"\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(out_bytes)
    treatment = manifest["treatment_kmax16"]
    print(json.dumps({
        "out": str(args.out),
        "out_sha256": hashlib.sha256(out_bytes).hexdigest(),
        "collected": manifest["population"]["counts"]["collected_k9_16"],
        "control_kmax8": manifest["control_kmax8"].get("status"),
        "treatment_kmax16": treatment.get("status"),
        "treatment_members": (treatment.get("members") if treatment.get("status") == "ok"
                              else treatment.get("details", {}).get("eligible_count")),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
