#!/usr/bin/env python3
"""Sharded CWA K=2 train pack builder — lead addendum enforcement.

Implements private/lead-newline-v1/RULETAKER-TRAIN-SHARDING-ADDENDUM-2026-12-27.md
SHA256 3595716f7823e640097057e8c0b0af6bdd86c2cc342aed734022dd963ad26a64
(verified on read): the CWA train split (159,714 rows) exceeds the PLAN§6
768 MiB pack target at T=4096 (1,308,377,088 token bytes = 1247.77 MiB per
arm/build), so train is built as two contiguous balanced shards in original
row order, per arm independently (final NL1 + matched incumbent control):

  train-shard-000: global train rows 1–79,857   (ordinals 0..79,856)
  train-shard-001: global train rows 79,858–159,714 (ordinals 79,857..159,713)

Each shard: 654,188,544 token bytes (623.84 MiB) < 768 MiB. Val/test remain
unsharded (built and verified separately). No row is reordered, dropped,
duplicated, or reassigned; split membership and quarantine exclusions are
unchanged. A fresh full-train reference build per arm is created for the
concat proof and remains EVIDENCE-ONLY (oversized; not an accepted pack; not
for training or upload).

All builds use the pinned producer (format_nl1.py @ 28a8ab1e) and pinned
arms exactly as final_build.py; strict T=4096/k_max=8; intersection guard;
no truncation. Aggregate-only evidence at 0700/0600.

Subcommands:
  build-shard --arm A --tag {a,b} --shard {000,001}
  build-fullref --arm A
  concat-proof --arm A --tag {a,b}
  shard-scan --arm A --shard {000,001}
  shard-scan-proof --arm A
  scan-reproof --arm A --split {val,test}
  group-leak-proof
  shard-manifest --arm A --tag {a,b}
  compare-sharded --arm A
  shard-crosscheck --arm A --shard {000,001} --tag {a,b}
  shard-spotcheck --arm A --shard {000,001} --tag {a,b}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import final_build as fb  # noqa: E402

ADDENDUM_PATH = fb.RIG / "private" / "lead-newline-v1" / "RULETAKER-TRAIN-SHARDING-ADDENDUM-2026-12-27.md"
ADDENDUM_SHA = "3595716f7823e640097057e8c0b0af6bdd86c2cc342aed734022dd963ad26a64"
TRAIN_ROWS = 159714
SHARD_ROWS = 79857
SHARD_DEFS = {"000": (0, SHARD_ROWS), "001": (SHARD_ROWS, TRAIN_ROWS)}
BIN_NAMES = ("tokens", "len", "k", "target", "outcome")
EVIDENCE_ONLY_MARKER = (
    "EVIDENCE-ONLY local reference build per lead addendum "
    "RULETAKER-TRAIN-SHARDING-ADDENDUM-2026-12-27.md "
    "(SHA256 3595716f7823e640097057e8c0b0af6bdd86c2cc342aed734022dd963ad26a64).\n"
    "Oversized vs PLAN§6 768 MiB pack target (train tokens.bin = 1,308,377,088 B\n"
    "= 1247.77 MiB). NOT an accepted pack. NOT for training. NOT for upload.\n"
    "Created solely as the canonical full-train reference for the shard\n"
    "concatenation proof required by the addendum.\n")

REPRO_ARGV: list[str] = []


def verify_addendum() -> None:
    fb.expect_sha(ADDENDUM_PATH, ADDENDUM_SHA, "sharding addendum")


def load_train_slice(shard_id: str) -> tuple[list[dict], str, int, int]:
    """SHA-verified contiguous slice of the canonical train item file."""
    if shard_id not in SHARD_DEFS:
        raise fb.PinError(f"unknown shard {shard_id!r}")
    items, sha = fb.load_items("train")
    if len(items) != TRAIN_ROWS:
        raise fb.PinError(f"train rows {len(items)} != {TRAIN_ROWS}")
    start, end = SHARD_DEFS[shard_id]
    return items[start:end], sha, start, end


def _validate_targets_outcomes(items: list[dict], fmt) -> tuple[list, list]:
    targets, outcomes = [], []
    for item in items:
        k = len(fmt.options(item["question"]))
        t = item["target"]
        o = item["outcome"]
        if len(t) != k or abs(sum(t) - 1.0) > 1e-9:
            raise fb.PinError(f"item {item.get('id')}: bad target {t}")
        if not isinstance(o, int) or not (0 <= o < k):
            raise fb.PinError(f"item {item.get('id')}: bad outcome {o}")
        if item["expected"] != item["labels"][o]:
            raise fb.PinError(f"item {item.get('id')}: expected/outcome mismatch")
        targets.append(list(t))
        outcomes.append(o)
    return targets, outcomes


def build_pack_dir(arm: str, tok, fmt, fnl, items: list[dict], items_sha: str,
                   split_name: str, out_dir: Path, row_start: int, row_end: int,
                   total_rows: int, shard_id: str | None,
                   evidence_only: bool = False,
                   expected_vocab_sha: str | None = None) -> dict:
    """Strict binary build of one row range into a fresh dir (shared core)."""
    if out_dir.exists():
        raise fb.PinError(f"output dir exists (fresh-dir rule): {out_dir}")
    if expected_vocab_sha is None:
        expected_vocab_sha = fb.ARM_VOCAB_SHA[arm]
    targets, outcomes = _validate_targets_outcomes(items, fmt)
    meta = fnl.build_split(items, tok, fb.T, split_name, out_dir,
                           targets=targets, outcomes=outcomes, k_max=fb.K_MAX)
    written_vocab_sha = fnl.write_vocab_json(tok, out_dir)
    if written_vocab_sha != expected_vocab_sha:
        raise fb.PinError(f"written vocab SHA {written_vocab_sha} != pinned {expected_vocab_sha}")
    with open(out_dir / "meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
    if evidence_only:
        fb.secure_write_text(out_dir / "EVIDENCE-ONLY.txt", EVIDENCE_ONLY_MARKER)
    files = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            files[p.name] = {"sha256": fb.sha256_file(p), "bytes": p.stat().st_size}
            os.chmod(p, 0o600)
    os.chmod(out_dir, 0o700)
    manifest = {
        "schema": "nl1-ruletaker-shard-pack-manifest-v1",
        "arm": arm, "split": split_name,
        "shard_id": shard_id,
        "row_range": {"start_ordinal": row_start, "end_ordinal_exclusive": row_end,
                      "rows": len(items),
                      "global_ordinals_first": row_start,
                      "global_ordinals_last": row_end - 1,
                      "total_split_rows": total_rows},
        "rows": meta["num_examples"], "max_seq_len": fb.T, "k_max": fb.K_MAX,
        "pins": {"native_commit": fb.NATIVE_COMMIT,
                 "format_nl1_sha256": fb.FMT_NL1_SHA, "format_sha256": fb.FMT_SHA,
                 "addendum_sha256": ADDENDUM_SHA,
                 "tokenizer": fb.arm_tokenizer_meta(
                     arm, fb.ARM_VOCAB_SHA[arm], fb.ARM_ROLE_IMAGE[arm])},
        "items": {"path": str(fb.PACK_A / fb.SPLIT_FILE["train" if split_name.startswith("train") else split_name]),
                  "sha256": items_sha},
        "targets_source": "item.target (one-hot over K, zero-padded to k_max)",
        "outcomes_source": "item.outcome (label index)",
        "guard_intersection": meta.get("guard_intersection"),
        "a1_pool_required": meta.get("a1_pool_required"),
        "evidence_only": evidence_only,
        "reproduction_argv": list(REPRO_ARGV),
        "meta_summary": {"min_observed_len": meta["min_observed_len"],
                         "max_observed_len": meta["max_observed_len"],
                         "k_values": meta["k_values"],
                         "nl1_span_count": meta.get("nl1_span_count"),
                         "nl1_spans_sha256": meta.get("nl1_spans_sha256")},
        "files": files,
    }
    fb.secure_write_text(out_dir / "manifest.json",
                         json.dumps(manifest, indent=1, sort_keys=True,
                                    ensure_ascii=False) + "\n")
    os.chmod(out_dir / "manifest.json", 0o600)
    return manifest


def cmd_build_shard(arm: str, tag: str, shard_id: str) -> int:
    verify_addendum()
    if tag not in ("a", "b"):
        raise fb.PinError("tag must be a or b")
    fmt, fnl, tok, vocab_sha, role_image = fb.load_arm(arm)
    items, items_sha, start, end = load_train_slice(shard_id)
    split_name = f"train-shard-{shard_id}"
    out_dir = fb.DATA / f"final-{arm}-build-{tag}" / split_name
    manifest = build_pack_dir(arm, tok, fmt, fnl, items, items_sha, split_name,
                              out_dir, start, end, TRAIN_ROWS, shard_id)
    print(json.dumps({"out_dir": str(out_dir), "arm": arm, "tag": tag,
                      "shard": shard_id, "rows": manifest["rows"],
                      "row_range": manifest["row_range"]}, indent=1))
    return 0


def cmd_build_fullref(arm: str) -> int:
    """Fresh full-train reference build — EVIDENCE-ONLY (oversized)."""
    verify_addendum()
    fmt, fnl, tok, vocab_sha, role_image = fb.load_arm(arm)
    items, items_sha = fb.load_items("train")
    out_dir = fb.DATA / f"final-{arm}-fullref-train"
    manifest = build_pack_dir(arm, tok, fmt, fnl, items, items_sha, "train",
                              out_dir, 0, len(items), len(items), None,
                              evidence_only=True)
    print(json.dumps({"out_dir": str(out_dir), "arm": arm,
                      "rows": manifest["rows"], "evidence_only": True,
                      "tokens_bin_bytes": manifest["files"]["train_tokens.bin"]["bytes"]},
                     indent=1))
    return 0


def _sha256_stream(paths: list[Path]) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    for p in paths:
        with open(p, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                h.update(chunk)
                total += len(chunk)
    return h.hexdigest(), total


def order_map_roots() -> dict:
    """Per-row item-line digest map of the canonical train file, in file order.

    Publishes root digests for the full map and each shard ordinal range plus
    counts and boundary ordinals, so an independent verifier can recompute the
    map. The order PROOF itself is (a) the binary concat proof (fixed-stride
    rows make byte equality imply exact row order/membership) and (b) the
    global-ordinal spotcheck (re-encode the canonical item at global ordinal g
    and compare to the shard binary row at local index g - start).
    Aggregate-only output (digests and counts, never row content).
    """
    path = fb.PACK_A / "cwa-train.jsonl"
    fb.expect_sha(path, fb.PACK_FILE_SHAS["cwa-train.jsonl"], "pack train")
    full_h = hashlib.sha256()
    shard_h = {sid: hashlib.sha256() for sid in SHARD_DEFS}
    counts = {sid: 0 for sid in SHARD_DEFS}
    n = 0
    with open(path, "rb") as handle:
        for line in handle:
            if not line.strip():
                continue
            d = hashlib.sha256(line).digest()
            full_h.update(d)
            for sid, (start, end) in SHARD_DEFS.items():
                if start <= n < end:
                    shard_h[sid].update(d)
                    counts[sid] += 1
            n += 1
    if n != TRAIN_ROWS:
        raise fb.PinError(f"train lines {n} != {TRAIN_ROWS}")
    return {
        "rows": n,
        "full_map_root_sha256": full_h.hexdigest(),
        "shard_map_roots_sha256": {sid: shard_h[sid].hexdigest() for sid in SHARD_DEFS},
        "shard_row_counts": counts,
        "boundary_ordinals": {"shard-000_first": SHARD_DEFS["000"][0],
                              "shard-000_last": SHARD_DEFS["000"][1] - 1,
                              "shard-001_first": SHARD_DEFS["001"][0],
                              "shard-001_last": SHARD_DEFS["001"][1] - 1},
        "method": "sha256 per canonical cwa-train.jsonl line (bytes incl. newline), "
                  "in file order; roots over concatenated per-row digests within "
                  "each ordinal range; published for independent verification",
    }


def cmd_concat_proof(arm: str, tag: str) -> int:
    verify_addendum()
    root = fb.DATA / f"final-{arm}-build-{tag}"
    fullref = fb.DATA / f"final-{arm}-fullref-train"
    shard_dirs = [root / "train-shard-000", root / "train-shard-001"]
    for d in shard_dirs + [fullref]:
        if not d.is_dir():
            raise fb.PinError(f"missing dir for concat proof: {d}")
    bins = {}
    all_equal = True
    for bin_name in BIN_NAMES:
        shard_files = [d / f"train-shard-{sid}_{bin_name}.bin"
                       for sid, d in zip(("000", "001"), shard_dirs)]
        full_file = fullref / f"train_{bin_name}.bin"
        for p in shard_files + [full_file]:
            if not p.exists():
                raise fb.PinError(f"missing bin file {p}")
        concat_sha, concat_bytes = _sha256_stream(shard_files)
        full_sha, full_bytes = _sha256_stream([full_file])
        size_ok = concat_bytes == full_bytes
        equal = concat_sha == full_sha and size_ok
        bins[bin_name] = {"concat_sha256": concat_sha, "fullref_sha256": full_sha,
                          "concat_bytes": concat_bytes, "fullref_bytes": full_bytes,
                          "size_match": size_ok, "byte_identical": equal}
        all_equal = all_equal and equal
    order = order_map_roots()
    # shard manifests must record the ruling row ranges
    ranges_ok = True
    for sid, d in zip(("000", "001"), shard_dirs):
        m = json.loads((d / "manifest.json").read_text())
        start, end = SHARD_DEFS[sid]
        rr = m.get("row_range", {})
        if not (m.get("shard_id") == sid and rr.get("start_ordinal") == start
                and rr.get("end_ordinal_exclusive") == end
                and rr.get("rows") == end - start):
            ranges_ok = False
    counts_ok = order["shard_row_counts"] == {"000": SHARD_ROWS, "001": SHARD_ROWS}
    ok = all_equal and ranges_ok and counts_ok
    out = {"schema": "nl1-ruletaker-shard-concat-proof-v1", "arm": arm, "tag": tag,
           "addendum_sha256": ADDENDUM_SHA,
           "bins": bins, "all_bins_byte_identical": all_equal,
           "order_map": order, "shard_manifest_ranges_ok": ranges_ok,
           "shard_row_counts_ok": counts_ok,
           "order_proof_note": "binary concat equality over fixed-stride rows implies "
                               "exact global row order and membership; the published "
                               "order map roots allow independent recomputation; the "
                               "global-ordinal spotcheck (shard-spotcheck) re-encodes "
                               "canonical items at global ordinals and compares to "
                               "shard binary rows",
           "ok": ok}
    path = fb.write_evidence(f"concat-proof-{arm}-{tag}.json", out)
    print(json.dumps({"evidence": str(path), "arm": arm, "tag": tag, "ok": ok,
                      "bins_equal": all_equal,
                      "ranges_ok": ranges_ok, "counts_ok": counts_ok}, indent=1))
    return 0 if ok else 2


def compute_scan_dict(arm: str, split_label: str, items: list[dict], items_sha: str,
                      row_start: int, row_end: int, total_rows: int) -> dict:
    """T4096 length stats + guard-layer reject-yield over a row range."""
    fmt, fnl, tok, vocab_sha, role_image = fb.load_arm(arm)
    lengths = [fb.row_inflated_len(it, tok, fmt) for it in items]
    stats = fb.length_stats(lengths)
    ry = fnl.reject_yield(items, tok, fb.T, k_max=fb.K_MAX)
    return {
        "schema": "nl1-ruletaker-shard-scan-v1",
        "arm": arm, "split": split_label,
        "row_range": {"start_ordinal": row_start, "end_ordinal_exclusive": row_end,
                      "rows": len(items), "total_split_rows": total_rows},
        "items_path": str(fb.PACK_A / fb.SPLIT_FILE["train" if split_label.startswith("train") else split_label]),
        "items_sha256": items_sha,
        "max_seq_len": fb.T, "k_max": fb.K_MAX,
        "tokenizer": fb.arm_tokenizer_meta(arm, vocab_sha, role_image),
        "producer": {"native_commit": fb.NATIVE_COMMIT,
                     "format_nl1_sha256": fb.FMT_NL1_SHA, "format_sha256": fb.FMT_SHA},
        "inflated_length": stats,
        "reject_yield": ry,
        "_lengths": lengths,  # stripped before writing evidence
    }


def _strip_lengths(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "_lengths"}


def cmd_shard_scan(arm: str, shard_id: str) -> int:
    verify_addendum()
    items, items_sha, start, end = load_train_slice(shard_id)
    d = compute_scan_dict(arm, f"train-shard-{shard_id}", items, items_sha,
                          start, end, TRAIN_ROWS)
    lengths = d.pop("_lengths")
    d["length_sequence_root_sha256"] = hashlib.sha256(
        struct.pack(f"<{len(lengths)}i", *lengths)).hexdigest()
    path = fb.write_evidence(f"scan-shard-{arm}-{shard_id}.json", _strip_lengths(d))
    print(json.dumps({"evidence": str(path), "arm": arm, "shard": shard_id,
                      "rows": len(items),
                      "max_len": d["inflated_length"]["max"],
                      "accepted": d["reject_yield"]["accepted"],
                      "rejection_yield": d["reject_yield"]["rejection_yield"]},
                     indent=1))
    return 0


def cmd_shard_scan_proof(arm: str) -> int:
    """Prove shard scans concatenate to the global train scan exactly."""
    verify_addendum()
    fmt, fnl, tok, vocab_sha, role_image = fb.load_arm(arm)
    items, items_sha = fb.load_items("train")
    global_lengths = [fb.row_inflated_len(it, tok, fmt) for it in items]
    shard_lengths = {}
    for sid in ("000", "001"):
        start, end = SHARD_DEFS[sid]
        shard_lengths[sid] = [fb.row_inflated_len(it, tok, fmt)
                              for it in items[start:end]]
    concat_lengths = shard_lengths["000"] + shard_lengths["001"]
    seq_equal = concat_lengths == global_lengths
    global_stats = fb.length_stats(global_lengths)
    stored = json.loads((fb.EVIDENCE / f"scan-{arm}-train.json").read_text())
    stored_stats = stored["inflated_length"]
    stat_keys = ("rows", "min", "p50", "p95", "p99", "p999", "max", "mean",
                 "gt2048", "gt4096")
    stats_match = all(global_stats[k] == stored_stats[k] for k in stat_keys)
    # reject-yield: shard counts must sum to the stored global counts
    shard_ry = {}
    for sid in ("000", "001"):
        p = fb.EVIDENCE / f"scan-shard-{arm}-{sid}.json"
        if not p.exists():
            raise fb.PinError(f"run shard-scan {arm} {sid} first")
        shard_ry[sid] = json.loads(p.read_text())["reject_yield"]
    stored_ry = stored["reject_yield"]
    ry_keys = ("rows_total", "accepted", "rejected_reference_domain",
               "rejected_reference_producer", "rejected_reference_runtime",
               "rejected_piece_guard", "rejected_seq_len", "rejected_k_bounds",
               "rejected_encode", "rejected_verbatim_span")
    ry_sums = {k: shard_ry["000"][k] + shard_ry["001"][k] for k in ry_keys}
    ry_match = all(ry_sums[k] == stored_ry[k] for k in ry_keys) and \
        abs((shard_ry["000"]["rejection_yield"] * shard_ry["000"]["rows_total"]
             + shard_ry["001"]["rejection_yield"] * shard_ry["001"]["rows_total"])
            / TRAIN_ROWS - stored_ry["rejection_yield"]) < 1e-12
    ok = seq_equal and stats_match and ry_match
    out = {"schema": "nl1-ruletaker-shard-scan-proof-v1", "arm": arm,
           "addendum_sha256": ADDENDUM_SHA,
           "length_sequence_concat_equals_global": seq_equal,
           "global_rows": len(global_lengths),
           "global_stats_recomputed": {k: global_stats[k] for k in stat_keys},
           "stored_global_scan_stats": {k: stored_stats[k] for k in stat_keys},
           "stats_match_stored_global_scan": stats_match,
           "reject_yield_shard_sums": ry_sums,
           "reject_yield_stored_global": {k: stored_ry[k] for k in ry_keys},
           "reject_yield_sums_match": ry_match,
           "ok": ok}
    path = fb.write_evidence(f"shard-scan-proof-{arm}.json", out)
    print(json.dumps({"evidence": str(path), "arm": arm, "ok": ok,
                      "seq_equal": seq_equal, "stats_match": stats_match,
                      "ry_match": ry_match}, indent=1))
    return 0 if ok else 2


def cmd_scan_reproof(arm: str, split: str) -> int:
    """Re-run a global (unsharded) scan and match the stored evidence exactly."""
    verify_addendum()
    if split not in ("val", "test"):
        raise fb.PinError("scan-reproof is for unsharded splits (val/test); "
                          "train is covered by shard-scan-proof")
    items, items_sha = fb.load_items(split)
    d = compute_scan_dict(arm, split, items, items_sha, 0, len(items), len(items))
    d.pop("_lengths")
    stored = json.loads((fb.EVIDENCE / f"scan-{arm}-{split}.json").read_text())
    keys = ("rows", "min", "p50", "p95", "p99", "p999", "max", "mean",
            "gt2048", "gt4096")
    stats_match = all(d["inflated_length"][k] == stored["inflated_length"][k]
                      for k in keys)
    ry_keys = ("rows_total", "accepted", "rejected_reference_domain",
               "rejected_reference_producer", "rejected_reference_runtime",
               "rejected_piece_guard", "rejected_seq_len", "rejected_k_bounds",
               "rejected_encode", "rejected_verbatim_span", "rejection_yield")
    ry_match = all(d["reject_yield"][k] == stored["reject_yield"][k]
                   for k in ry_keys)
    items_match = d["items_sha256"] == stored["items_sha256"]
    ok = stats_match and ry_match and items_match
    out = {"schema": "nl1-ruletaker-scan-reproof-v1", "arm": arm, "split": split,
           "addendum_sha256": ADDENDUM_SHA,
           "stats_match_stored": stats_match, "reject_yield_match_stored": ry_match,
           "items_sha_match": items_match,
           "recomputed_inflated_length": d["inflated_length"],
           "recomputed_reject_yield": d["reject_yield"], "ok": ok}
    path = fb.write_evidence(f"scan-reproof-{arm}-{split}.json", out)
    print(json.dumps({"evidence": str(path), "arm": arm, "split": split, "ok": ok},
                     indent=1))
    return 0 if ok else 2


def group_leak_check(split_items: dict[str, list[dict]]) -> dict:
    """Aggregate-only group/item disjointness across splits."""
    rb_sets = {s: {str(it["provenance"]["rulebase_id"]) for it in items}
               for s, items in split_items.items()}
    id_sets = {s: {str(it["id"]) for it in items} for s, items in split_items.items()}
    splits = sorted(split_items)
    rb_intersections = {}
    id_intersections = {}
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            rb_intersections[f"{a}|{b}"] = len(rb_sets[a] & rb_sets[b])
            id_intersections[f"{a}|{b}"] = len(id_sets[a] & id_sets[b])
    total_rb = len(set().union(*rb_sets.values()))
    total_ids = len(set().union(*id_sets.values()))
    per_split = {s: {"rows": len(split_items[s]), "distinct_rulebases": len(rb_sets[s]),
                     "distinct_item_ids": len(id_sets[s])} for s in splits}
    ok = (all(v == 0 for v in rb_intersections.values())
          and all(v == 0 for v in id_intersections.values()))
    return {"per_split": per_split, "rulebase_intersections": rb_intersections,
            "item_id_intersections": id_intersections,
            "total_distinct_rulebases": total_rb, "total_distinct_item_ids": total_ids,
            "no_group_leaks": ok}


def cmd_group_leak_proof() -> int:
    verify_addendum()
    split_items = {}
    for split in ("train", "val", "test"):
        items, _ = fb.load_items(split)
        split_items[split] = items
    res = group_leak_check(split_items)
    total_rows = sum(len(v) for v in split_items.values())
    ok = (res["no_group_leaks"] and total_rows == fb.EXPECTED_PACK_ROWS
          and res["total_distinct_rulebases"] == 39891
          and res["total_distinct_item_ids"] == fb.EXPECTED_PACK_ROWS)
    out = {"schema": "nl1-ruletaker-group-leak-proof-v1",
           "addendum_sha256": ADDENDUM_SHA, **res,
           "total_rows": total_rows,
           "expected_total_rows": fb.EXPECTED_PACK_ROWS,
           "expected_surviving_rulebases": 39891,
           "method": "rulebase_id and item-id set disjointness across "
                     "train/val/test from SHA-pinned pack items; combined with the "
                     "hash-link completeness proof (pack == source minus quarantine) "
                     "this proves zero train/val/test group leaks",
           "ok": ok}
    path = fb.write_evidence("group-leak-proof.json", out)
    print(json.dumps({"evidence": str(path), "ok": ok,
                      "total_distinct_rulebases": res["total_distinct_rulebases"],
                      "total_rows": total_rows}, indent=1))
    return 0 if ok else 2


def cmd_shard_manifest(arm: str, tag: str) -> int:
    """Shard-aware per-arm manifest in deterministic consumption order."""
    verify_addendum()
    root = fb.DATA / f"final-{arm}-build-{tag}"
    if not root.is_dir():
        raise fb.PinError(f"missing build dir {root}")
    order = ["train-shard-000", "train-shard-001", "val", "test"]
    entries = []
    for name in order:
        d = root / name
        if not d.is_dir():
            raise fb.PinError(f"missing entry dir {d}")
        m = json.loads((d / "manifest.json").read_text())
        files = {p.name: {"sha256": fb.sha256_file(p), "bytes": p.stat().st_size}
                 for p in sorted(d.iterdir()) if p.is_file()}
        entries.append({"entry": name, "dir": str(d), "rows": m["rows"],
                        "row_range": m.get("row_range"), "shard_id": m.get("shard_id"),
                        "reproduction_argv": m.get("reproduction_argv"),
                        "meta_summary": m.get("meta_summary"), "files": files})
    partial = root / "train"
    partial_state = None
    if partial.is_dir():
        partial_state = {"path": str(partial),
                         "state": "preserved partial from HOLD stop (no files written)"
                                  if not any(partial.iterdir()) else "preserved partial",
                         "files": sorted(p.name for p in partial.iterdir())}
    fmt, fnl, tok, vocab_sha, role_image = fb.load_arm(arm)
    out = {
        "schema": "nl1-ruletaker-shard-arm-manifest-v1",
        "arm": arm, "build_tag": tag, "build_dir": str(root),
        "addendum_sha256": ADDENDUM_SHA,
        "consumption_order": order,
        "consumption_note": "deterministic shard order: train-shard-000 then "
                            "train-shard-001 (contiguous global train ordinals), "
                            "then val, then test; no mixture/recipe/steps set",
        "entries": entries,
        "total_rows": sum(e["rows"] for e in entries),
        "preserved_partial_train_dir": partial_state,
        "pins": {"native_commit": fb.NATIVE_COMMIT,
                 "format_nl1_sha256": fb.FMT_NL1_SHA, "format_sha256": fb.FMT_SHA,
                 "tokenizer": fb.arm_tokenizer_meta(arm, vocab_sha, role_image)},
        "full_reference_evidence_only_dir": str(fb.DATA / f"final-{arm}-fullref-train"),
    }
    path = root / "manifest.json"
    if path.exists():
        raise fb.PinError(f"arm manifest exists (fresh-write rule): {path}")
    fb.secure_write_text(path, json.dumps(out, indent=1, sort_keys=True,
                                          ensure_ascii=False) + "\n")
    os.chmod(path, 0o600)
    print(json.dumps({"arm_manifest": str(path), "arm": arm, "tag": tag,
                      "total_rows": out["total_rows"],
                      "consumption_order": order}, indent=1))
    return 0


# Disclosed path/tag metadata allowed to differ between double-build
# manifests (lead ruling on commit 4772330). Everything else — row ranges,
# pins, recorded file SHAs, rows, meta_summary, items — must match
# field-for-field exactly.
MANIFEST_DIFF_ALLOWLIST = frozenset({
    # argv embeds --tag and the builder script path (seat worktree).
    "reproduction_argv",
    # Seat evidence-root path of the pinned incumbent vocab copy; differs only
    # when one side was built by the prior seat (pod-nl-rule-final evidence
    # root) and the other by this seat (pod-nl-rule-shards root) — disclosed
    # in commit 4772330 (EVIDENCE routed to the seat mission root). The vocab
    # content pin (pins.tokenizer.vocab_sha256) must still match exactly.
    "pins.tokenizer.vocab_source_copy",
})


def _manifest_diff_paths(ma: dict, mb: dict, prefix: str = "") -> list[str]:
    """Sorted dotted paths of every field-level difference between manifests."""
    diffs = []
    for k in sorted(set(ma) | set(mb)):
        path = f"{prefix}{k}"
        if k not in ma or k not in mb:
            diffs.append(path)
            continue
        va, vb = ma[k], mb[k]
        if isinstance(va, dict) and isinstance(vb, dict):
            diffs.extend(_manifest_diff_paths(va, vb, path + "."))
        elif va != vb:
            diffs.append(path)
    return diffs


def _get_dotted(obj: dict, dotted: str):
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def cmd_compare_sharded(arm: str) -> int:
    """Double-build byte identity over the sharded pack layout (lead ruling).

    Non-manifest files must be byte-identical between build-a and build-b.
    Per-entry manifest.json files are compared field-for-field and must match
    exactly except disclosed path/tag metadata (MANIFEST_DIFF_ALLOWLIST);
    row ranges, pins and recorded file SHAs must be exact, and each
    manifest's recorded file SHAs/bytes are verified against the independently
    rehashed artifacts. Both manifest SHAs and the full field diff (with
    per-side values) are recorded in the evidence.
    """
    verify_addendum()
    dir_a = fb.DATA / f"final-{arm}-build-a"
    dir_b = fb.DATA / f"final-{arm}-build-b"
    entries = ["train-shard-000", "train-shard-001", "val", "test"]
    per_file = {}
    manifest_diffs = {}
    artifacts_ok = True
    manifests_ok = True
    for name in entries:
        da, db = dir_a / name, dir_b / name
        if not da.is_dir() or not db.is_dir():
            raise fb.PinError(f"missing entry dir for {arm}/{name}")
        fa = sorted(p.name for p in da.iterdir() if p.is_file())
        fb_ = sorted(p.name for p in db.iterdir() if p.is_file())
        if fa != fb_:
            artifacts_ok = False
        actual_a = {}
        actual_b = {}
        for fn in sorted(set(fa) | set(fb_)):
            if fn == "manifest.json":
                continue  # compared field-for-field below
            pa, pb = da / fn, db / fn
            ha = fb.sha256_file(pa) if pa.exists() else None
            hb = fb.sha256_file(pb) if pb.exists() else None
            actual_a[fn] = {"sha256": ha,
                            "bytes": pa.stat().st_size if pa.exists() else None}
            actual_b[fn] = {"sha256": hb,
                            "bytes": pb.stat().st_size if pb.exists() else None}
            ident = ha is not None and ha == hb
            per_file[f"{name}/{fn}"] = {"sha256_a": ha, "sha256_b": hb,
                                        "identical": ident}
            artifacts_ok = artifacts_ok and ident
        pa, pb = da / "manifest.json", db / "manifest.json"
        ha = fb.sha256_file(pa) if pa.exists() else None
        hb = fb.sha256_file(pb) if pb.exists() else None
        if ha is None or hb is None:
            manifests_ok = False
            entry = {"sha256_a": ha, "sha256_b": hb, "identical": False,
                     "error": "manifest.json missing on one side"}
            per_file[f"{name}/manifest.json"] = entry
            manifest_diffs[name] = entry
            continue
        ma = json.loads(pa.read_text())
        mb = json.loads(pb.read_text())
        diffs = _manifest_diff_paths(ma, mb)
        disallowed = [d for d in diffs if d not in MANIFEST_DIFF_ALLOWLIST]
        rec_a = {k: {"sha256": v.get("sha256"), "bytes": v.get("bytes")}
                 for k, v in (ma.get("files") or {}).items()}
        rec_b = {k: {"sha256": v.get("sha256"), "bytes": v.get("bytes")}
                 for k, v in (mb.get("files") or {}).items()}
        recorded_match_actual = (rec_a == actual_a) and (rec_b == actual_b)
        entry = {
            "sha256_a": ha, "sha256_b": hb,
            "byte_identical": ha == hb,
            "diff_fields": diffs,
            "allowed_diff_fields": [d for d in diffs if d in MANIFEST_DIFF_ALLOWLIST],
            "disallowed_diff_fields": disallowed,
            "diff_values": {d: {"a": _get_dotted(ma, d), "b": _get_dotted(mb, d)}
                            for d in diffs},
            "recorded_file_shas_match_actual_bytes": recorded_match_actual,
            "match_except_disclosed": not disallowed and recorded_match_actual,
        }
        per_file[f"{name}/manifest.json"] = entry
        manifest_diffs[name] = entry
        if disallowed or not recorded_match_actual:
            manifests_ok = False
    all_identical = artifacts_ok and manifests_ok
    partials = {}
    for tag, root in (("a", dir_a), ("b", dir_b)):
        p = root / "train"
        partials[tag] = ({"path": str(p), "state": "preserved empty partial (HOLD stop)"}
                         if p.is_dir() and not any(p.iterdir())
                         else {"path": str(p), "state": "absent" if not p.exists() else "present"})
    out = {"schema": "nl1-ruletaker-shard-double-build-v1", "arm": arm,
           "addendum_sha256": ADDENDUM_SHA,
           "dir_a": str(dir_a), "dir_b": str(dir_b),
           "entries_compared": entries, "files_compared": len(per_file),
           "scope": "non-manifest files byte-identical; manifests equal "
                    "field-for-field except disclosed path/tag metadata "
                    "(manifest_diff_allowlist); row ranges, pins and recorded "
                    "file SHAs exact and verified against rehashed bytes; "
                    "manifest SHAs + full field diff recorded",
           "manifest_diff_allowlist": sorted(MANIFEST_DIFF_ALLOWLIST),
           "artifacts_byte_identical": artifacts_ok,
           "manifests_match_except_disclosed": manifests_ok,
           "manifest_diffs": manifest_diffs,
           "all_identical": all_identical,
           "preserved_partial_train_dirs": partials,
           "per_file": per_file}
    path = fb.write_evidence(f"double-build-sharded-{arm}.json", out)
    print(json.dumps({"evidence": str(path), "arm": arm,
                      "files_compared": len(per_file),
                      "artifacts_byte_identical": artifacts_ok,
                      "manifests_match_except_disclosed": manifests_ok,
                      "all_identical": all_identical}, indent=1))
    return 0 if all_identical else 2


def cmd_shard_crosscheck(arm: str, shard_id: str, tag: str) -> int:
    verify_addendum()
    fmt, fnl, tok, vocab_sha, role_image = fb.load_arm(arm)
    items, items_sha, start, end = load_train_slice(shard_id)
    split_name = f"train-shard-{shard_id}"
    scan_path = fb.EVIDENCE / f"scan-shard-{arm}-{shard_id}.json"
    if not scan_path.exists():
        raise fb.PinError(f"run shard-scan {arm} {shard_id} first")
    scan = json.loads(scan_path.read_text())
    out_dir = fb.DATA / f"final-{arm}-build-{tag}" / split_name
    raw = (out_dir / f"{split_name}_len.bin").read_bytes()
    n = len(raw) // 4
    lens = list(struct.unpack(f"<{n}i", raw[: n * 4]))
    scanned = [fb.row_inflated_len(it, tok, fmt) for it in items]
    meta = json.loads((out_dir / "meta.json").read_text())
    ok = (lens == scanned and meta["num_examples"] == len(items)
          and meta["max_observed_len"] == max(scanned)
          and meta["min_observed_len"] == min(scanned)
          and scan["inflated_length"]["max"] == max(scanned)
          and scan["inflated_length"]["min"] == min(scanned)
          and scan["reject_yield"]["accepted"] == len(items))
    out = {"schema": "nl1-ruletaker-shard-crosscheck-v1", "arm": arm,
           "shard": shard_id, "tag": tag, "split": split_name,
           "row_range": {"start_ordinal": start, "end_ordinal_exclusive": end},
           "len_bin_rows": n, "scan_rows": len(scanned),
           "len_bin_equals_scan": lens == scanned,
           "meta_max_observed_len": meta["max_observed_len"],
           "scan_max": max(scanned), "meta_min_observed_len": meta["min_observed_len"],
           "scan_min": min(scanned),
           "reject_yield_accepted": scan["reject_yield"]["accepted"],
           "all_rows_accepted": scan["reject_yield"]["accepted"] == len(items),
           "ok": ok}
    path = fb.write_evidence(f"crosscheck-shard-{arm}-{shard_id}-{tag}.json", out)
    print(json.dumps({"evidence": str(path), "ok": ok}, indent=1))
    return 0 if ok else 2


def global_ordinal_spotcheck(full_items: list[dict], start: int, end: int,
                             out_dir: Path, split_name: str, fmt, fnl, tok) -> dict:
    """Re-encode canonical items at sampled global ordinals and compare to the
    shard binary rows at local index (global - start). Aggregate-only."""
    n = end - start
    meta = json.loads((out_dir / "meta.json").read_text())
    t = meta["max_seq_len"]
    tokens_raw = (out_dir / f"{split_name}_tokens.bin").read_bytes()
    lens = struct.unpack(f"<{n}i", (out_dir / f"{split_name}_len.bin").read_bytes())
    ks = struct.unpack(f"<{n}i", (out_dir / f"{split_name}_k.bin").read_bytes())
    targets_raw = (out_dir / f"{split_name}_target.bin").read_bytes()
    outcomes = struct.unpack(f"<{n}i", (out_dir / f"{split_name}_outcome.bin").read_bytes())
    if len(tokens_raw) != n * t * 2:
        raise fb.PinError(f"tokens.bin size {len(tokens_raw)} != {n * t * 2}")
    roles = fmt.build_option_roles(tok.vocab, fb.K_MAX)
    cls_id, decide_id = fmt.CLS_ID, roles["decide_id"]
    sample_global = sorted(set(range(start, min(start + 50, end)))
                           | set(range(start, end, 1000)) | {end - 1})
    checked = 0
    token_mismatch = layout_bad = len_bad = k_bad = target_bad = outcome_bad = 0
    for g in sample_global:
        local = g - start
        item = full_items[g]  # canonical item at global ordinal g
        ids, valid_len = fnl.format_a1_row(item, tok, t)
        row = struct.unpack_from(f"<{t}H", tokens_raw, local * t * 2)
        checked += 1
        if list(row[:valid_len]) != ids[:valid_len] or any(row[valid_len:]):
            token_mismatch += 1
        if row[0] != cls_id or row[valid_len - 1] != decide_id:
            layout_bad += 1
        if lens[local] != valid_len:
            len_bad += 1
        k = len(fmt.options(item["question"]))
        if ks[local] != k:
            k_bad += 1
        trow = struct.unpack_from(f"<{fb.K_MAX}f", targets_raw, local * fb.K_MAX * 4)
        expect_t = list(item["target"]) + [0.0] * (fb.K_MAX - len(item["target"]))
        if list(trow) != expect_t:
            target_bad += 1
        if outcomes[local] != item["outcome"]:
            outcome_bad += 1
    ok = (token_mismatch == 0 and layout_bad == 0 and len_bad == 0
          and k_bad == 0 and target_bad == 0 and outcome_bad == 0)
    return {"rows_checked": checked, "max_seq_len": t,
            "sample_global_ordinals_first_last": [sample_global[0], sample_global[-1]],
            "token_row_mismatches": token_mismatch, "layout_violations": layout_bad,
            "len_mismatches": len_bad, "k_mismatches": k_bad,
            "target_mismatches": target_bad, "outcome_mismatches": outcome_bad,
            "ok": ok}


def cmd_shard_spotcheck(arm: str, shard_id: str, tag: str) -> int:
    """Global-ordinal spot check: re-encode the canonical train item at global
    ordinal g and compare byte-for-byte to the shard binary row at local index
    g - start. Proves the shard contains exactly the canonical contiguous
    slice in canonical order (aggregate-only output)."""
    verify_addendum()
    fmt, fnl, tok, vocab_sha, role_image = fb.load_arm(arm)
    full_items, items_sha = fb.load_items("train")
    if shard_id not in SHARD_DEFS:
        raise fb.PinError(f"unknown shard {shard_id!r}")
    start, end = SHARD_DEFS[shard_id]
    split_name = f"train-shard-{shard_id}"
    out_dir = fb.DATA / f"final-{arm}-build-{tag}" / split_name
    if not out_dir.is_dir():
        raise fb.PinError(f"missing shard dir {out_dir}")
    res = global_ordinal_spotcheck(full_items, start, end, out_dir, split_name,
                                   fmt, fnl, tok)
    if res["max_seq_len"] != fb.T:
        raise fb.PinError(f"shard build max_seq_len {res['max_seq_len']} != {fb.T}")
    out = {"schema": "nl1-ruletaker-shard-spotcheck-v1", "arm": arm,
           "shard": shard_id, "tag": tag, "split": split_name,
           "addendum_sha256": ADDENDUM_SHA,
           "row_range": {"start_ordinal": start, "end_ordinal_exclusive": end,
                         "rows": end - start},
           "sample": "global ordinals: first 50 of range + every 1000th in range "
                     "+ last ordinal of range (includes both shard boundary ordinals)",
           **res,
           "items_sha256": items_sha}
    path = fb.write_evidence(f"spotcheck-shard-{arm}-{shard_id}-{tag}.json", out)
    print(json.dumps({"evidence": str(path), "arm": arm, "shard": shard_id,
                      "tag": tag, "rows_checked": res["rows_checked"],
                      "ok": res["ok"]}, indent=1))
    return 0 if res["ok"] else 2


def main() -> int:
    os.umask(0o077)
    global REPRO_ARGV
    REPRO_ARGV = list(sys.argv)
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build-shard")
    p.add_argument("--arm", required=True, choices=fb.ARMS)
    p.add_argument("--tag", required=True, choices=("a", "b"))
    p.add_argument("--shard", required=True, choices=tuple(SHARD_DEFS))
    p = sub.add_parser("build-fullref")
    p.add_argument("--arm", required=True, choices=fb.ARMS)
    p = sub.add_parser("concat-proof")
    p.add_argument("--arm", required=True, choices=fb.ARMS)
    p.add_argument("--tag", required=True, choices=("a", "b"))
    p = sub.add_parser("shard-scan")
    p.add_argument("--arm", required=True, choices=fb.ARMS)
    p.add_argument("--shard", required=True, choices=tuple(SHARD_DEFS))
    p = sub.add_parser("shard-scan-proof")
    p.add_argument("--arm", required=True, choices=fb.ARMS)
    p = sub.add_parser("scan-reproof")
    p.add_argument("--arm", required=True, choices=fb.ARMS)
    p.add_argument("--split", required=True, choices=("val", "test"))
    sub.add_parser("group-leak-proof")
    p = sub.add_parser("shard-manifest")
    p.add_argument("--arm", required=True, choices=fb.ARMS)
    p.add_argument("--tag", required=True, choices=("a", "b"))
    p = sub.add_parser("compare-sharded")
    p.add_argument("--arm", required=True, choices=fb.ARMS)
    p = sub.add_parser("shard-crosscheck")
    p.add_argument("--arm", required=True, choices=fb.ARMS)
    p.add_argument("--shard", required=True, choices=tuple(SHARD_DEFS))
    p.add_argument("--tag", required=True, choices=("a", "b"))
    p = sub.add_parser("shard-spotcheck")
    p.add_argument("--arm", required=True, choices=fb.ARMS)
    p.add_argument("--shard", required=True, choices=tuple(SHARD_DEFS))
    p.add_argument("--tag", required=True, choices=("a", "b"))
    args = ap.parse_args()

    fb.EVIDENCE.mkdir(parents=True, exist_ok=True)
    os.chmod(fb.EVIDENCE, 0o700)

    if args.cmd == "build-shard":
        return cmd_build_shard(args.arm, args.tag, args.shard)
    if args.cmd == "build-fullref":
        return cmd_build_fullref(args.arm)
    if args.cmd == "concat-proof":
        return cmd_concat_proof(args.arm, args.tag)
    if args.cmd == "shard-scan":
        return cmd_shard_scan(args.arm, args.shard)
    if args.cmd == "shard-scan-proof":
        return cmd_shard_scan_proof(args.arm)
    if args.cmd == "scan-reproof":
        return cmd_scan_reproof(args.arm, args.split)
    if args.cmd == "group-leak-proof":
        return cmd_group_leak_proof()
    if args.cmd == "shard-manifest":
        return cmd_shard_manifest(args.arm, args.tag)
    if args.cmd == "compare-sharded":
        return cmd_compare_sharded(args.arm)
    if args.cmd == "shard-crosscheck":
        return cmd_shard_crosscheck(args.arm, args.shard, args.tag)
    if args.cmd == "shard-spotcheck":
        return cmd_shard_spotcheck(args.arm, args.shard, args.tag)
    return 2


if __name__ == "__main__":
    sys.exit(main())
