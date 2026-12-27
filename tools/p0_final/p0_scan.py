#!/usr/bin/env python3
"""p0_scan.py — dual-arm aggregate T4096 scan over the exact P0 rows.

Per arm x split:
  - guard-layer reject-yield at T=4096 via the production
    format_nl1.reject_yield scan (aggregate counts per layer; the scan
    writes no pack files and emits no raw text/IDs);
  - per-row inflated A1 length under the arm tokenizer (mirrors
    format_a1_row's length formula without the strict raise), aggregated to
    min/p50/p95/p99/p99.9/max/mean and counts strictly above 2,048 / 4,096;
  - final-nl1 vs incumbent-control per-row length ratio (inflation factor)
    statistics over rows measurable in both arms (row-aligned).

Also writes (private, 0600):
  - per-split item-SHA maps (item_sha256 = SHA-256 of the exact raw input
    line bytes excluding the trailing newline) + order-sensitive
    item_set_sha256 digest;
  - group cross-split leak check (aggregate counts only).

Aggregate-only reports; no raw row text, item IDs, or token strings.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p0_common as C  # noqa: E402


def measure_lengths(items, tok, fmt) -> list:
    """Row-aligned A1 lengths: list of int or None (encode failure)."""
    out = []
    for item in items:
        try:
            out.append(C.a1_row_length(item, tok, fmt))
        except Exception:
            out.append(None)
    return out


def main() -> int:
    fmt, f1 = C.load_format_modules()
    all_rows = {split: C.read_items_jsonl(split) for split in C.SPLITS}
    train_rows = [row for _raw, row in all_rows["train"]]
    arms = C.build_arms(train_rows, fmt, f1)

    reports_dir = C.EVIDENCE_ROOT / "reports"
    maps_dir = C.EVIDENCE_ROOT / "manifests"
    scan_index = {"schema": "p0-final-scan-index-v1", "arms": {}, "splits": {}}

    # --- per-split item-SHA maps + group leak check (arm-independent) ------
    group_splits = {}
    for split in C.SPLITS:
        rows = all_rows[split]
        map_path = maps_dir / f"items-{split}-map.jsonl"
        map_path.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        item_shas = []
        for index, (raw, row) in enumerate(rows):
            item_sha = C.sha256_bytes(raw)
            item_shas.append(item_sha)
            lines.append(json.dumps(
                {"row_index": index, "item_sha256": item_sha, "split": split},
                sort_keys=True, ensure_ascii=False))
            group = row.get("group")
            if isinstance(group, str):
                group_splits.setdefault(group, set()).add(split)
        payload = ("\n".join(lines) + "\n").encode("utf-8")
        map_path.write_bytes(payload)
        item_set_sha = C.sha256_bytes("".join(item_shas).encode("ascii"))
        scan_index["splits"][split] = {
            "items_map_path": str(map_path),
            "items_map_sha256": C.sha256_bytes(payload),
            "item_set_sha256": item_set_sha,
            "rows": len(rows),
            "item_sha_method": ("sha256 of the exact raw input line bytes "
                                "excluding the trailing newline"),
            "item_set_method": ("sha256 of the concatenated per-row item "
                                "sha256 hex strings in file order"),
        }
    leaks = {g: sorted(s) for g, s in group_splits.items() if len(s) > 1}
    scan_index["group_leak_check"] = {
        "distinct_groups": len(group_splits),
        "groups_in_multiple_splits": len(leaks),
        "cross_split_leaks": len(leaks),
        "aggregate_only": True,
    }
    if leaks:
        print("GROUP CROSS-SPLIT LEAKS DETECTED", file=sys.stderr)

    # --- dual-arm scans ------------------------------------------------------
    aligned = {}  # (arm, split) -> row-aligned lengths (int | None)
    for arm in C.ARMS:
        arm_info = arms[arm]
        tok = arm_info["tokenizer"]
        scan_index["arms"][arm] = {
            "vocab_sha256": arm_info["vocab_sha256"],
            "vocab_size": arm_info["vocab_size"],
            "role_image_sha256": arm_info["role_image_sha256"],
            "module_path": arm_info["module_path"],
            "module_sha256": arm_info["module_sha256"],
            "reports": {},
        }
        for split in C.SPLITS:
            items = [row for _raw, row in all_rows[split]]
            # production reject-yield scan (aggregate per-layer counts)
            ry = f1.reject_yield(items, tok, C.MAX_SEQ_LEN, k_max=C.K_MAX)
            # row-aligned inflated lengths
            lengths = measure_lengths(items, tok, fmt)
            aligned[(arm, split)] = lengths
            measured = [v for v in lengths if v is not None]
            report = {
                "schema": "p0-final-reject-yield-v1",
                "arm": arm,
                "split": split,
                "max_seq_len": C.MAX_SEQ_LEN,
                "k_max": C.K_MAX,
                "input_path": str(C.INPUT_DIR / C.INPUTS[split]["file"]),
                "input_sha256": C.INPUTS[split]["sha256"],
                "rows_total": len(items),
                "vocab_sha256": arm_info["vocab_sha256"],
                "vocab_size": arm_info["vocab_size"],
                "role_image_sha256": arm_info["role_image_sha256"],
                "tokenizer_module_path": arm_info["module_path"],
                "tokenizer_module_sha256": arm_info["module_sha256"],
                "reject_yield": ry,
                "inflated_length": C.length_stats(measured),
                "length_encode_failures": len(items) - len(measured),
                "length_method": ("A1 valid length per row under the arm "
                                  "tokenizer, mirroring format_nl1."
                                  "format_a1_row's length formula "
                                  "(1+state+1+instructions+1+sum(option+1)+1) "
                                  "without the strict max_seq_len raise or "
                                  "padding"),
                "percentile_method": ("linear interpolation at rank "
                                      "(n-1)*p/100 over the sorted per-row "
                                      "lengths (numpy 'linear')"),
                "threshold_semantics": ("count_above_N counts lengths "
                                        "strictly > N"),
                "aggregate_only": True,
                "raw_text_or_ids_emitted": False,
            }
            out = reports_dir / f"reject-yield-{arm}-{split}.json"
            sha = C.write_json_aggregate(out, report)
            scan_index["arms"][arm]["reports"][split] = {
                "path": str(out), "sha256": sha,
                "accepted": ry["accepted"],
                "rejection_yield": ry["rejection_yield"],
            }
            print(f"{arm}/{split}: accepted={ry['accepted']}/{len(items)} "
                  f"yield={ry['rejection_yield']:.6f} "
                  f"len_max={report['inflated_length'].get('max')} "
                  f"above4096={report['inflated_length'].get('count_above_4096')}",
                  file=sys.stderr)

    # --- inflation ratio: final-nl1 length / incumbent-control length -------
    ratio_report = {
        "schema": "p0-final-inflation-ratio-v1",
        "method": ("per-row ratio final-nl1 A1 length / incumbent-control A1 "
                   "length over rows measurable in both arms (row-aligned); "
                   "aggregate statistics only"),
        "percentile_method": ("linear interpolation at rank (n-1)*p/100 over "
                              "the sorted ratios (numpy 'linear')"),
        "splits": {},
        "aggregate_only": True,
    }
    for split in C.SPLITS:
        fin = aligned[("final-nl1", split)]
        inc = aligned[("incumbent-control", split)]
        ratios = sorted(f / i for f, i in zip(fin, inc)
                        if f is not None and i is not None and i > 0)
        stats = {
            "paired_rows": len(ratios),
            "rows_total": len(fin),
        }
        if ratios:
            stats.update({
                "min": ratios[0], "max": ratios[-1],
                "mean": sum(ratios) / len(ratios),
            })
            for p in C.PERCENTILES:
                stats[f"p{str(p).replace('.', '_')}"] = C.percentile(ratios, p)
        ratio_report["splits"][split] = stats
    out = reports_dir / "inflation-ratio-stats.json"
    sha = C.write_json_aggregate(out, ratio_report)
    scan_index["inflation_ratio_report"] = {"path": str(out), "sha256": sha}

    out = reports_dir / "scan-index.json"
    sha = C.write_json_aggregate(out, scan_index)
    print(json.dumps({"scan_index": str(out), "sha256": sha,
                      "group_leaks": scan_index["group_leak_check"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
