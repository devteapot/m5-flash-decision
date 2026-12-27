#!/usr/bin/env python3
"""p0_control_build_vocab.py — build the rebuilt incumbent-control vocab.

P0-COMPARABILITY-RULING-2026-12-27.md items 3-4:
  - load the structured od-token-counts-v1 manifest (require_structured),
    verify source_data_sha256 = PMC manifest SHA and source_rows = 8561980;
  - fail-closed verify the preregistration (base SHA + target_size=16543)
    recorded BEFORE counting;
  - build with canonical fmt.expand_vocab (preserves supplied IDs; ranks by
    descending count, ascending BLAKE2b-128 hash, then spelling);
  - complete/validate option roles and the uint16 contract;
  - emit vocab.json (canonical producer form) + meta.json (same serialization
    as the released final meta.json) + an aggregate pins report with PMC
    coverage and per-split P0 OOV/coverage statistics (no raw token strings).

Usage: p0_control_build_vocab.py --counts MANIFEST --out-dir DIR --report JSON
Refuses to overwrite existing outputs; run twice in fresh processes for the
deterministic double-build byte-identity check.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p0_common as C  # noqa: E402
from p0_control_preregister import (PMC_MANIFEST_SHA256, RANKING_RULE,  # noqa: E402
                                    RULING_SHA256, TARGET_SIZE)

PREREG_PATH = C.EVIDENCE_ROOT / "reports" / "control-rebuild-preregistration.json"
EXPECTED_SOURCE_ROWS = 8561980
META_SERIALIZATION = ("json.dumps(meta, sort_keys=True, separators=(',',':'), "
                      "ensure_ascii=False) — byte-verified against released "
                      "final meta.json 79c74eee…")


def p0_split_token_stats(items: list[dict], vocab: dict, fmt) -> dict:
    """Aggregate per-split P0 token coverage vs vocab (no token strings)."""
    from collections import Counter
    counts = Counter()
    rows_with_oov = 0
    for item in items:
        row_oov = False
        for text in fmt._item_texts(item):
            for tok in fmt.tokenize(text):
                counts[tok] += 1
                if tok not in vocab:
                    row_oov = True
        if row_oov:
            rows_with_oov += 1
    total_occ = sum(counts.values())
    covered_occ = sum(c for t, c in counts.items() if t in vocab)
    unique = len(counts)
    covered_unique = sum(1 for t in counts if t in vocab)
    return {
        "rows": len(items),
        "token_occurrences": total_occ,
        "unique_tokens": unique,
        "covered_occurrences": covered_occ,
        "covered_unique_tokens": covered_unique,
        "oov_occurrences": total_occ - covered_occ,
        "oov_unique_tokens": unique - covered_unique,
        "occurrence_coverage": (covered_occ / total_occ) if total_occ else 0.0,
        "unique_coverage": (covered_unique / unique) if unique else 0.0,
        "rows_with_any_oov": rows_with_oov,
        "projected_valid_region_unk_occurrences": total_occ - covered_occ,
        "aggregate_only": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    counts_path = Path(args.counts)
    out_dir = Path(args.out_dir)
    report_path = Path(args.report)
    for p in (out_dir, report_path):
        if p.exists():
            raise SystemExit(f"refuse to overwrite existing path: {p}")

    fmt, _f1 = C.load_format_modules()

    # --- fail-closed inputs -------------------------------------------------
    counts, provenance = fmt.load_token_counts_json(counts_path,
                                                    require_structured=True)
    if provenance.get("source_data_sha256") != PMC_MANIFEST_SHA256:
        raise SystemExit("counts source_data_sha256 != PMC manifest SHA")
    if provenance.get("source_rows") != EXPECTED_SOURCE_ROWS:
        raise SystemExit("counts source_rows != 8561980")
    counts_sha = C.sha256_file(counts_path)

    prereg = json.loads(PREREG_PATH.read_bytes().decode("utf-8"))
    if prereg.get("ruling_sha256") != RULING_SHA256:
        raise SystemExit("preregistration ruling SHA mismatch")
    if prereg.get("target_size") != TARGET_SIZE:
        raise SystemExit("preregistration target_size mismatch")

    base = fmt.build_vocab([], include_option_roles=True, k_max=C.K_MAX)
    base_sha = C.sha256_bytes(C.canonical_vocab_bytes(base))
    if base_sha != prereg.get("base_vocab_sha256"):
        raise SystemExit("recomputed base vocab SHA != preregistered base SHA")
    if base != prereg.get("base_vocab"):
        raise SystemExit("recomputed base vocab != preregistered base vocab")

    # --- canonical build ----------------------------------------------------
    vocab = fmt.expand_vocab(base, counts, TARGET_SIZE)
    fmt._validate_od_vocab(vocab)                      # uint16 contract
    roles = fmt.build_option_roles(vocab, C.K_MAX)     # complete option roles
    fmt.validate_option_roles(roles, vocab, C.K_MAX)
    role_image_sha = roles["role_image_sha256"]

    vocab_bytes = C.canonical_vocab_bytes(vocab)
    vocab_sha = C.sha256_bytes(vocab_bytes)
    meta = fmt.build_metadata({"max_seq_len": C.MAX_SEQ_LEN}, vocab,
                              k_max=C.K_MAX)
    meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=False).encode("utf-8")
    meta_sha = C.sha256_bytes(meta_bytes)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.json").write_bytes(vocab_bytes)
    (out_dir / "meta.json").write_bytes(meta_bytes)
    # fail-closed reload of the written vocab through the production loader
    if fmt.load_vocab_json(out_dir / "vocab.json") != vocab:
        raise SystemExit("written vocab.json reload mismatch")

    # --- aggregate coverage statistics --------------------------------------
    pmc_coverage = fmt.vocab_coverage_report(counts, vocab)
    p0_stats = {}
    for split in C.SPLITS:
        rows = C.read_items_jsonl(split)
        items = [row for _raw, row in rows]
        p0_stats[split] = p0_split_token_stats(items, vocab, fmt)
        p0_stats[split]["input_sha256"] = C.INPUTS[split]["sha256"]

    report = {
        "schema": "p0-control-vocab-build-report-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seat_head_commit": C.git_head(C.REPO_ROOT),
        "ruling_sha256": RULING_SHA256,
        "preregistration_path": str(PREREG_PATH),
        "preregistration_sha256": C.sha256_file(PREREG_PATH),
        "base_vocab_sha256": base_sha,
        "base_vocab_size": len(base),
        "target_size": TARGET_SIZE,
        "ranking_rule": RANKING_RULE,
        "counts_manifest_path": str(counts_path),
        "counts_manifest_sha256": counts_sha,
        "counts_provenance": provenance,
        "vocab_path": str(out_dir / "vocab.json"),
        "vocab_sha256": vocab_sha,
        "vocab_size": len(vocab),
        "vocab_size_matches_target": len(vocab) == TARGET_SIZE,
        "vocab_size_matches_nl1": len(vocab) == 16543,
        "meta_path": str(out_dir / "meta.json"),
        "meta_sha256": meta_sha,
        "meta_serialization": META_SERIALIZATION,
        "role_image_sha256": role_image_sha,
        "k_max": C.K_MAX,
        "max_seq_len": C.MAX_SEQ_LEN,
        "pmc_coverage": pmc_coverage,
        "p0_split_oov_stats": p0_stats,
        "aggregate_only": True,
        "raw_token_strings_in_report": False,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "vocab_sha256": vocab_sha, "vocab_size": len(vocab),
        "meta_sha256": meta_sha, "role_image_sha256": role_image_sha,
        "counts_manifest_sha256": counts_sha,
        "report": str(report_path),
        "report_sha256": C.sha256_file(report_path),
        "pmc_occurrence_coverage": pmc_coverage["occurrence_coverage"],
        "pmc_unique_coverage": pmc_coverage["unique_coverage"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
