#!/usr/bin/env python3
"""p0_scan.py — dual-arm aggregate T4096 scan over the exact P0 rows.

Per arm x split:
  - guard-layer reject-yield at T=4096 via the production
    format_nl1.reject_yield scan (aggregate counts per layer; the scan
    writes no pack files and emits no raw text/IDs);
  - per-row inflated A1 length under the arm tokenizer (mirrors
    format_a1_row's length formula without the strict raise), aggregated to
    min/p50/p95/p99/p99.9/max/mean and counts strictly above 2,048 / 4,096;
  - valid-region [UNK] statistics (occurrences + rows affected);
  - final-nl1 vs incumbent-control per-row length ratio (inflation factor)
    statistics over rows measurable in both arms (row-aligned).

Also writes (private, 0600):
  - per-split item-SHA maps (item_sha256 = SHA-256 of the exact raw input
    line bytes excluding the trailing newline) + order-sensitive
    item_set_sha256 digest (v1 only; v2 reuses the verified v1 maps);
  - group cross-split leak check (aggregate counts only).

Modes:
  v1 (default): both arms, incumbent vocab built from train rows — the
    REJECTED historical control (preserved evidence).
  v2 (--tag v2 --incumbent-vocab PATH --incumbent-vocab-sha SHA
      [--only-arm incumbent-control] [--no-item-maps]):
    rebuilt control per P0-COMPARABILITY-RULING-2026-12-27.md; final-nl1
    lengths are re-measured only for the row-aligned ratio and
    cross-checked against the preserved v1 reports (must match exactly).

Aggregate-only reports; no raw row text, item IDs, or token strings.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p0_common as C  # noqa: E402


def measure_lengths(items, tok, fmt) -> list:
    """Row-aligned (A1 length, valid-region UNK count); None on encode failure."""
    out = []
    unk_id = fmt.UNK_ID
    for item in items:
        try:
            state_ids = tok.encode_text(fmt.state_text(item["state"]))
            instr_ids = tok.encode_text(str(item["question"]["instructions"]))
            opt_ids = [tok.encode_text(opt["description"])
                       for opt in fmt.options(item["question"])]
            length = (1 + len(state_ids) + 1 + len(instr_ids) + 1
                      + sum(len(ids) + 1 for ids in opt_ids) + 1)
            unk = (sum(1 for t in state_ids if t == unk_id)
                   + sum(1 for t in instr_ids if t == unk_id)
                   + sum(sum(1 for t in ids if t == unk_id)
                         for ids in opt_ids))
            out.append((length, unk))
        except Exception:
            out.append(None)
    return out


def suffix(tag: str) -> str:
    return "" if tag == "v1" else f"-{tag}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--only-arm", default=None,
                        help="write reports only for this arm (lengths of the "
                             "other arm are still measured for ratios)")
    parser.add_argument("--incumbent-vocab", default=None)
    parser.add_argument("--incumbent-vocab-sha", default=None)
    parser.add_argument("--no-item-maps", action="store_true",
                        help="reuse the verified v1 item maps instead of writing")
    args = parser.parse_args()
    tag = args.tag
    sfx = suffix(tag)

    fmt, f1 = C.load_format_modules()
    all_rows = {split: C.read_items_jsonl(split) for split in C.SPLITS}
    train_rows = [row for _raw, row in all_rows["train"]]
    arms = C.build_arms(train_rows, fmt, f1,
                        incumbent_vocab_path=(Path(args.incumbent_vocab)
                                             if args.incumbent_vocab else None),
                        incumbent_vocab_sha=args.incumbent_vocab_sha)

    reports_dir = C.EVIDENCE_ROOT / "reports"
    maps_dir = C.EVIDENCE_ROOT / "manifests"
    v1_index_path = reports_dir / "scan-index.json"
    v1_index = (json.loads(v1_index_path.read_bytes().decode("utf-8"))
                if v1_index_path.exists() else None)
    scan_index = {"schema": f"p0-final-scan-index-{tag}-v1", "tag": tag,
                  "arms": {}, "splits": {}}

    # --- per-split item-SHA maps + group leak check (arm-independent) ------
    group_splits = {}
    for split in C.SPLITS:
        rows = all_rows[split]
        if args.no_item_maps:
            if v1_index is None:
                raise SystemExit("--no-item-maps requires the v1 scan-index")
            entry = dict(v1_index["splits"][split])
            entry["reused_from_v1"] = True
            # fail-closed: re-verify the map bytes against the v1 pin
            map_path = Path(entry["items_map_path"])
            if C.sha256_file(map_path) != entry["items_map_sha256"]:
                raise SystemExit(f"item map {split} SHA mismatch vs v1 pin")
            scan_index["splits"][split] = entry
        else:
            map_path = maps_dir / f"items-{split}-map.jsonl"
            if map_path.exists():
                raise SystemExit(f"refuse to overwrite existing map: {map_path}")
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
        if args.no_item_maps:
            for _raw, row in rows:
                group = row.get("group")
                if isinstance(group, str):
                    group_splits.setdefault(group, set()).add(split)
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
    aligned = {}   # (arm, split) -> row-aligned [(length, unk) | None]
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
            ry = f1.reject_yield(items, tok, C.MAX_SEQ_LEN, k_max=C.K_MAX)
            measured = measure_lengths(items, tok, fmt)
            aligned[(arm, split)] = measured
            lengths = [m[0] for m in measured if m is not None]
            unk_occ = sum(m[1] for m in measured if m is not None)
            rows_with_unk = sum(1 for m in measured
                                if m is not None and m[1] > 0)
            report = {
                "schema": f"p0-final-reject-yield-{tag}-v1",
                "tag": tag,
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
                "inflated_length": C.length_stats(lengths),
                "unk_stats": {
                    "valid_region_unk_occurrences": unk_occ,
                    "rows_with_any_unk": rows_with_unk,
                    "method": ("count of [UNK] id within each row's A1 valid "
                               "region under the arm tokenizer"),
                },
                "length_encode_failures": len(items) - len(lengths),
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
            write_report = (args.only_arm is None or arm == args.only_arm)
            if write_report:
                out = reports_dir / f"reject-yield-{arm}{sfx}-{split}.json"
                if out.exists():
                    raise SystemExit(f"refuse to overwrite existing report: {out}")
                sha = C.write_json_aggregate(out, report)
                scan_index["arms"][arm]["reports"][split] = {
                    "path": str(out), "sha256": sha,
                    "accepted": ry["accepted"],
                    "rejection_yield": ry["rejection_yield"],
                }
            print(f"{arm}{sfx}/{split}: accepted={ry['accepted']}/{len(items)} "
                  f"yield={ry['rejection_yield']:.6f} "
                  f"len_max={report['inflated_length'].get('max')} "
                  f"unk={unk_occ} rows_unk={rows_with_unk}",
                  file=sys.stderr)

    # --- inflation ratio + v1 cross-check ------------------------------------
    ratio_report = {
        "schema": f"p0-final-inflation-ratio-{tag}-v1",
        "tag": tag,
        "method": ("per-row ratio final-nl1 A1 length / incumbent-control A1 "
                   "length over rows measurable in both arms (row-aligned); "
                   "aggregate statistics only"),
        "percentile_method": ("linear interpolation at rank (n-1)*p/100 over "
                              "the sorted ratios (numpy 'linear')"),
        "splits": {},
        "aggregate_only": True,
    }
    if tag != "v1" and v1_index is not None:
        # cross-check: re-measured final-nl1 stats must equal preserved v1
        crosscheck = {}
        for split in C.SPLITS:
            v1_report_path = reports_dir / f"reject-yield-final-nl1-{split}.json"
            v1 = json.loads(v1_report_path.read_bytes().decode("utf-8"))
            new_lengths = [m[0] for m in aligned[("final-nl1", split)]
                           if m is not None]
            new_stats = C.length_stats(new_lengths)
            same = all(new_stats.get(k) == v1["inflated_length"].get(k)
                       for k in ("min", "max", "mean", "p50", "p95", "p99",
                                 "p99_9", "count_above_2048", "count_above_4096",
                                 "measured"))
            crosscheck[split] = {
                "v1_report_sha256": C.sha256_file(v1_report_path),
                "length_stats_match_v1": same,
                "v1_max": v1["inflated_length"].get("max"),
                "remeasured_max": new_stats.get("max"),
            }
        ratio_report["final_nl1_v1_crosscheck"] = crosscheck
        ratio_report["final_nl1_v1_crosscheck_all_match"] = all(
            c["length_stats_match_v1"] for c in crosscheck.values())
    for split in C.SPLITS:
        fin = aligned[("final-nl1", split)]
        inc = aligned[("incumbent-control", split)]
        ratios = sorted(f / i for f, i in zip(
            (m[0] if m else None for m in fin),
            (m[0] if m else None for m in inc))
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
    out = reports_dir / f"inflation-ratio-stats{sfx}.json"
    if out.exists():
        raise SystemExit(f"refuse to overwrite existing report: {out}")
    sha = C.write_json_aggregate(out, ratio_report)
    scan_index["inflation_ratio_report"] = {"path": str(out), "sha256": sha}

    out = reports_dir / f"scan-index{sfx}.json"
    if out.exists():
        raise SystemExit(f"refuse to overwrite existing index: {out}")
    sha = C.write_json_aggregate(out, scan_index)
    print(json.dumps({"scan_index": str(out), "sha256": sha,
                      "tag": tag,
                      "group_leaks": scan_index["group_leak_check"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
