#!/usr/bin/env python3
"""NL1 Stage-0 fresh OD-disjoint screen of exact tokenizer-input bytes.

Seat pod-nl-data-pmc. CPU-only. Aggregate-only emissions.

Channels: the prior six (exact_field, exact_field_np, exact_stream,
exact_stream_np, shingle, stream_shingle) with VERBATIM semantics from the
accepted PMC survivor re-audit wrapper, PLUS exact-duplicate and
near-duplicate (12-token shingle Jaccard >= 0.8, bottom-16 sketch candidate
generation) transitive closure via union-find, PLUS positive controls
(six-channel OD control, short-evidence control, exact-dup closure control,
near-dup transitive closure control with a directly-clean partner, near-dup
mechanics controls, negative control).

Verdict convention (fail-closed, prior art): any direct or transitively
flagged unit -> BLOCKED__STOP_FOR_LEAD_RULING; insufficient evidence
(alpha<24) / unreadable / incomplete -> REVIEW_REQUIRED__STOP_FOR_LEAD_RULING;
else PASS__OD_DISJOINT_SCREEN_ONLY_NO_USE_AUTHORIZED. Exit 0 only on PASS.

Usage:
  python3 screen_inputs.py --pkg pmc --manifest M --manifest-sha256 S --out R
  python3 screen_inputs.py --pkg p0 --items-dir D --out R
  python3 screen_inputs.py --pkg ebooks --payload-dir D --out R \
      [--slice-paragraphs 10000] [--slice-rows 100]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl1common as C

T0 = time.time()

# Package pins (fail-closed).
PMC_RAW_ROOT = Path(
    "/home/carlid/dev/m5-external-data/scout-cycle02-20261223/pmc-cc0-5g-20261223")
PMC_DERIVED_ROOT = Path(
    "/home/carlid/dev/m5-external-data/scout-cycle02-20261223/"
    "pmc-cc0-5g-survivor-reaudit-20261223")
PMC_PINS = {
    "acceptance_log": (
        Path("/home/carlid/dev/m5-rig/logs/lead-pmc-survivor-acceptance-data-use-20261223.json"),
        "38deca102bb5a0dad0ef2432056fea31079487ee02676fde9a4803348eafd264"),
    "reaudit_report": (
        Path("/home/carlid/dev/m5-rig/logs/pod-corpora-pmc-survivor-reaudit-od-screen-20261223.json"),
        "13dda8d646b537c9a005adbc75ab83b1eeeccbf94233049cb25859e275fde3fa"),
    "derived_manifest": (
        PMC_DERIVED_ROOT / "manifest/pmc-cc0-5g-manifest.jsonl",
        "66087d7781971b40fb83c67af292d02937898983aca13d8590d275277789d366"),
    "quarantine_exclusion_list": (
        PMC_DERIVED_ROOT / "manifest/quarantine-exclusion-sha256.txt",
        "8bcf057d335f31bbc9aaa1d8806202134d0f26fc0cf2e1ee8abf7223bc8acd6e"),
    "raw_manifest": (
        PMC_RAW_ROOT / "manifest/pmc-cc0-5g-manifest.jsonl",
        "8f82a5fc10d8c2f97eac9c216dc217ed461a40ff7b774b205a31f507d86e41b4"),
}
P0_ITEMS_PINS = {
    "train": ("train-items.jsonl",
              "67b2c3afcf909d2691ae80286c2321244ad78741971d2841e0f0a92129b37e98"),
    "val": ("val-items.jsonl",
            "2cc82937416ea2607b97b21dc6e1e5dd151b46053d81c7071259c3e59ef7db6b"),
    "test": ("test-items.jsonl",
             "a813b905cf9a91929458f0f3f55cd02f40a8416fcc45076b263aa359020ec0bc"),
}
P0_SOURCE_DATA_MANIFEST = (
    Path("/home/carlid/dev/m5-rig/logs/arm2-t1024-data-manifest-b27706e.json"),
    "0db01833577de8420bf2304ecebf9b3917284d97b060b680794e2c62d16f7ace")
EBOOKS_PINS = {
    "train-00000-of-00002.parquet": (
        219906476,
        "09a748932912092d00dffae50f49c91f8d9c122cebb2c8df3b32a63a69c44cf6"),
    "train-00001-of-00002.parquet": (
        210331958,
        "2fdc4af4cf4b885523adb952c5df5ae03cc133296009f3f46fb57004bf16f1ee"),
}


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def peak_rss_bytes():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def tool_record():
    script = Path(__file__).resolve()
    return {
        "screen_script": str(script),
        "screen_script_sha256": C.sha_file(script),
        "common_module_sha256": C.sha_file(script.parent / "nl1common.py"),
        "worktree": str(C.WT),
        "worktree_git": C.git_state(C.WT),
        "pinned_module_sha256": dict(C.MODULE_SHA256),
    }


def verify_pins(pins):
    verified = {}
    for name, (path, sha) in pins.items():
        C.verified_file(path, sha, name)
        verified[name] = {"path": str(path), "sha256": sha}
    return verified


def scan_unit(fields, measure, external, od):
    """Verbatim six-channel match + stream-shingle sketch material."""
    matches, alpha = C.match_fields(fields, measure, external, od)
    stream = "\n".join(fields)
    tokens = measure.tokenize(stream)
    u64s = set()
    for _hex, u64 in C.shingle_pairs(tokens, measure):
        u64s.add(u64)
    return matches, alpha, u64s


def run_screen(units, measure, external, od, controls, unit_label,
               shingle_set_fn, extra_report=None):
    """units: list of dicts with keys content_hash, fields (or precomputed
    direct/alpha/sketch/n_shingles). Returns aggregate report dict (no unit
    identifiers).
    """
    n = len(units)
    per_channel = Counter()
    direct_matches = {}
    insufficient = 0
    unreadable = 0
    sketches = []
    content_hashes = []
    sizes = []
    scanned = 0
    for uid, unit in enumerate(units):
        if uid % 10000 == 0:
            print(f"PROGRESS screen unit {uid}/{n} rss={C.rss_bytes()}",
                  file=sys.stderr, flush=True)
            C.memory_guard()
        if unit.get("unreadable"):
            unreadable += 1
            sketches.append([])
            content_hashes.append(unit["content_hash"])
            sizes.append(0)
            continue
        matches = unit["direct"]
        alpha = unit["alpha"]
        scanned += 1
        if matches:
            direct_matches[uid] = matches
            per_channel.update(matches)
        if alpha < C.INSUFFICIENT_ALPHA:
            insufficient += 1
        sketches.append(unit["sketch"])
        content_hashes.append(unit["content_hash"])
        sizes.append(unit.get("n_shingles", 0))
    complete = (scanned + unreadable == n)
    print(f"PROGRESS closure start units={n} rss={C.rss_bytes()}",
          file=sys.stderr, flush=True)
    uf, closure_stats = C.closure_clusters(
        n, content_hashes, sketches, shingle_set_fn, sizes=sizes)
    print(f"PROGRESS closure done rss={C.rss_bytes()}", file=sys.stderr,
          flush=True)
    flagged_direct, flagged_transitive, prop_stats = C.propagate_matches(
        uf, direct_matches)
    matched_units = len(flagged_direct) + len(flagged_transitive)
    verdict = C.verdict_for(matched_units, insufficient, unreadable, complete)
    report = {
        "schema": "nl1-stage0-input-screen-v1",
        "aggregate_only": True,
        "raw_rows_ids_text_tokens_per_unit_hashes_shingles_emitted": False,
        "od_reference_role": "eval_only_never_training_input",
        "unit_label": unit_label,
        "units_expected": n,
        "units_scanned": scanned,
        "units_unreadable": unreadable,
        "units_insufficient_evidence_alpha_lt_24": insufficient,
        "scan_complete": complete,
        "direct_matched_units": len(flagged_direct),
        "per_channel_direct_matched_unit_counts": {
            c: per_channel[c] for c in C.CHANNELS},
        "transitively_flagged_units_no_direct_match": len(flagged_transitive),
        "total_flagged_units": matched_units,
        "closure": closure_stats,
        "propagation": prop_stats,
        "positive_controls": controls,
        "verdict": verdict,
        "decision_scope": "screen_only_no_pack_no_mix_no_gpu_no_training",
    }
    if extra_report:
        report.update(extra_report)
    return report, verdict, flagged_direct, flagged_transitive


def cmd_pmc(args):
    pins = verify_pins(PMC_PINS)
    C.verified_file(args.manifest, args.manifest_sha256, "pmc source manifest")
    measure, external = C.load_pinned_screen_modules()
    od_rows = C.load_od_rows()
    od = C.build_od(measure, external, od_rows)
    controls = C.run_positive_controls(measure, external, od, od_rows)

    manifest_records = []
    with open(args.manifest, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                manifest_records.append(json.loads(line))
    # Fail-closed: manifest must reference ONLY raw-root regular files,
    # never the symlink survivor view.
    for rec in manifest_records:
        path = rec["path"]
        C.require(path.startswith(str(PMC_RAW_ROOT) + os.sep),
                  "manifest path outside raw root")
        C.require("survivor-reaudit" not in path,
                  "manifest must not reference the symlink survivor view")

    units = []
    for idx, rec in enumerate(manifest_records):
        if idx % 10000 == 0:
            print(f"PROGRESS pmc pass1 {idx}/{len(manifest_records)} "
                  f"rss={C.rss_bytes()}", file=sys.stderr, flush=True)
            C.memory_guard()
        path = rec["path"]
        size = os.lstat(path).st_size
        if size != rec["bytes"] or size > C.MAX_UNIT_BYTES:
            units.append({"content_hash": rec["sha256"], "unreadable": True})
            continue
        try:
            with open(path, "rb") as handle:
                raw = handle.read()
            if C.sha_bytes(raw) != rec["sha256"]:
                units.append({"content_hash": rec["sha256"], "unreadable": True})
                continue
            text = raw.decode("utf-8")
        except Exception:
            units.append({"content_hash": rec["sha256"], "unreadable": True})
            continue
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        fields = paragraphs if paragraphs else (
            [text.strip()] if text.strip() else [])
        if not fields:
            units.append({"content_hash": rec["sha256"], "unreadable": True})
            continue
        matches, alpha, u64s = scan_unit(fields, measure, external, od)
        units.append({
            "content_hash": rec["sha256"],
            "direct": matches,
            "alpha": alpha,
            "sketch": C.bottom_k(u64s),
            "n_shingles": len(u64s),
        })

    def shingle_set_fn(uid):
        rec = manifest_records[uid]
        with open(rec["path"], "rb") as handle:
            text = handle.read().decode("utf-8")
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        fields = paragraphs if paragraphs else (
            [text.strip()] if text.strip() else [])
        stream = "\n".join(fields)
        tokens = measure.tokenize(stream)
        return {u64 for _hex, u64 in C.shingle_pairs(tokens, measure)}

    report, verdict, flagged_direct, flagged_transitive = run_screen(
        units, measure, external, od, controls, "pmc_cc0_survivor_regular_file",
        shingle_set_fn,
        extra_report={
            "pins_verified": pins,
            "manifest": {"path": str(args.manifest),
                         "sha256": args.manifest_sha256,
                         "records": len(manifest_records)},
            "input_root": str(PMC_RAW_ROOT),
            "symlink_survivor_view_used": False,
            "tool": tool_record(),
        })
    return finish(args, report, verdict, flagged_direct, flagged_transitive,
                  units, manifest_records)


def p0_content_fields(row):
    """Decision-content fields of a P0 source row: state text, instructions,
    and option (criteria) descriptions — mirroring the od_row_fields
    base=[state, instructions, *option_lines] structure.

    Categorical metadata labels (question.type, external_qtype) and the
    group identifier are EXCLUDED: one-word labels like "choice"/"noul"/
    "score" exist verbatim in the OD field index, so including them makes
    the exact_field channel fire on vocabulary overlap rather than content
    (proven artifact, recorded in the package report). The superset
    (all-string-values) run is kept separately as evidence.
    """
    fields = []
    state = row.get("state")
    if isinstance(state, str):
        fields.append(state)
    elif state is not None:
        fields.extend(C.text_values(state))
    question = row.get("question")
    if isinstance(question, dict):
        instructions = question.get("instructions")
        if isinstance(instructions, str):
            fields.append(instructions)
        elif instructions is not None:
            fields.extend(C.text_values(instructions))
        criteria = question.get("criteria")
        if isinstance(criteria, dict):
            fields.extend(v for v in criteria.values() if isinstance(v, str))
        elif criteria is not None:
            fields.extend(C.text_values(criteria))
    elif question is not None:
        fields.extend(C.text_values(question))
    return [f for f in fields if f]


def cmd_p0(args):
    items_dir = Path(args.items_dir)
    pins = {"source_data_manifest": {
        "path": str(P0_SOURCE_DATA_MANIFEST[0]),
        "sha256": P0_SOURCE_DATA_MANIFEST[1]}}
    C.verified_file(P0_SOURCE_DATA_MANIFEST[0], P0_SOURCE_DATA_MANIFEST[1],
                    "p0 source_data_manifest")
    measure, external = C.load_pinned_screen_modules()
    od_rows = C.load_od_rows()
    od = C.build_od(measure, external, od_rows)
    controls = C.run_positive_controls(measure, external, od, od_rows)

    units = []
    split_of_uid = []
    split_rows = Counter()
    stored_fields = []
    for split, (fname, sha) in sorted(P0_ITEMS_PINS.items()):
        path = items_dir / fname
        C.verified_file(path, sha, f"p0 {split} items")
        with open(path, "rb") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if args.p0_fields == "superset":
                    fields = list(C.text_values(row))
                else:
                    fields = p0_content_fields(row)
                if not fields:
                    units.append({"content_hash": C.sha_bytes(line),
                                  "unreadable": True})
                    stored_fields.append(None)
                    split_of_uid.append(split)
                    continue
                matches, alpha, u64s = scan_unit(fields, measure, external, od)
                units.append({
                    "content_hash": C.sha_bytes(line),
                    "direct": matches,
                    "alpha": alpha,
                    "sketch": C.bottom_k(u64s),
                    "n_shingles": len(u64s),
                })
                stored_fields.append(fields)
                split_of_uid.append(split)
                split_rows[split] += 1

    def shingle_set_fn(uid):
        fields = stored_fields[uid]
        C.require(fields is not None, "shingle re-computation for unreadable unit")
        stream = "\n".join(fields)
        tokens = measure.tokenize(stream)
        return {u64 for _hex, u64 in C.shingle_pairs(tokens, measure)}

    report, verdict, flagged_direct, flagged_transitive = run_screen(
        units, measure, external, od, controls, "p0_25100_source_row",
        shingle_set_fn,
        extra_report={
            "pins_verified": pins,
            "items_dir": str(items_dir),
            "items_file_sha256": {s: sha for s, (_f, sha) in
                                  sorted(P0_ITEMS_PINS.items())},
            "split_rows": dict(sorted(split_rows.items())),
            "field_granularity": (
                "content fields per row: state text + instructions + option "
                "(criteria) descriptions; categorical labels (question.type, "
                "external_qtype) and group identifier excluded (see "
                "p0_content_fields docstring)"
                if args.p0_fields == "content" else
                "superset: all string values of each source row (recursive, "
                "document order); includes categorical labels — known "
                "exact_field label-collision artifact mode"),
            "p0_fields_mode": args.p0_fields,
            "tool": tool_record(),
        })
    return finish(args, report, verdict, flagged_direct, flagged_transitive,
                  units, None, split_of_uid=split_of_uid)


def cmd_ebooks(args):
    payload_dir = Path(args.payload_dir)
    pins = {}
    for fname, (size, sha) in sorted(EBOOKS_PINS.items()):
        path = payload_dir / fname
        C.verified_file(path, sha, f"ebooks {fname}")
        C.require(path.stat().st_size == size, f"ebooks {fname} size mismatch")
        pins[fname] = {"path": str(path), "sha256": sha, "bytes": size}
    import pyarrow.parquet as pq  # venv python required
    measure, external = C.load_pinned_screen_modules()
    od_rows = C.load_od_rows()
    od = C.build_od(measure, external, od_rows)
    controls = C.run_positive_controls(measure, external, od, od_rows)

    import re
    para_split = re.compile(r"\n\s*\n")
    units = []
    stored = []
    para_count = 0
    row_count = 0
    total_rows = 0
    for fname in sorted(EBOOKS_PINS):
        pf = pq.ParquetFile(payload_dir / fname)
        total_rows += pf.metadata.num_rows
        for batch in pf.iter_batches(columns=["text"]):
            for text in batch.column("text").to_pylist():
                if row_count < args.slice_rows:
                    fields = [text] if text and text.strip() else []
                    if fields:
                        matches, alpha, u64s = scan_unit(fields, measure,
                                                         external, od)
                        units.append({
                            "content_hash": C.sha_bytes(text.encode("utf-8")),
                            "direct": matches, "alpha": alpha,
                            "sketch": C.bottom_k(u64s),
                            "n_shingles": len(u64s),
                            "kind": "row",
                        })
                        stored.append(fields)
                    row_count += 1
                if para_count < args.slice_paragraphs and text:
                    for para in para_split.split(text):
                        para = para.strip()
                        if not para:
                            continue
                        if para_count >= args.slice_paragraphs:
                            break
                        matches, alpha, u64s = scan_unit([para], measure,
                                                         external, od)
                        units.append({
                            "content_hash": C.sha_bytes(para.encode("utf-8")),
                            "direct": matches, "alpha": alpha,
                            "sketch": C.bottom_k(u64s),
                            "n_shingles": len(u64s),
                            "kind": "paragraph",
                        })
                        stored.append([para])
                        para_count += 1

    def shingle_set_fn(uid):
        stream = "\n".join(stored[uid])
        tokens = measure.tokenize(stream)
        return {u64 for _hex, u64 in C.shingle_pairs(tokens, measure)}

    kind_counts = Counter(u.get("kind", "?") for u in units)
    report, verdict, flagged_direct, flagged_transitive = run_screen(
        units, measure, external, od, controls, "standardebooks_slice_unit",
        shingle_set_fn,
        extra_report={
            "pins_verified": pins,
            "payload_dir": str(payload_dir),
            "payload_rows_total": total_rows,
            "slice_paragraph_units": para_count,
            "slice_row_units": row_count,
            "slice_unit_kinds": dict(sorted(kind_counts.items())),
            "slice_order": ("payload shard order (shard 0 then 1), row order "
                            "within shard, paragraph order within row"),
            "conversion": ("in-memory only; no text persisted; parquet read "
                           "via pyarrow " + __import__("pyarrow").__version__),
            "tool": tool_record(),
        })
    return finish(args, report, verdict, flagged_direct, flagged_transitive,
                  units, None)


def finish(args, report, verdict, flagged_direct, flagged_transitive,
           units, manifest_records, split_of_uid=None):
    report["generated_utc"] = now_utc()
    report["elapsed_s"] = round(time.time() - T0, 1)
    report["peak_rss_bytes"] = peak_rss_bytes()
    report["status"] = verdict
    if flagged_direct or flagged_transitive:
        # Private record only (0600, inside the 0700 evidence root); the
        # aggregate report above never carries unit identifiers.
        flagged = []
        for uid in sorted(flagged_direct | flagged_transitive):
            entry = {"unit_ordinal": uid,
                     "channels": sorted(units[uid].get("direct") or [])}
            if manifest_records is not None:
                entry["path"] = manifest_records[uid]["path"]
            if split_of_uid is not None:
                entry["split"] = split_of_uid[uid]
            flagged.append(entry)
        data = b"".join(json.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n"
                        for r in flagged)
        flag_path = (Path(args.out).parent
                     / f"flagged-units-{args.pkg}-private.jsonl")
        sha = C.write_exclusive(flag_path, data)
        report["flagged_units_private_record"] = {
            "path": str(flag_path), "sha256": sha, "count": len(flagged),
            "visibility": "private_evidence_root_only"}
    out_sha = C.write_json_exclusive(args.out, report)
    print("STAGE", json.dumps({"stage": "screen-done", "verdict": verdict,
                               "out": str(args.out), "sha256": out_sha}))
    return 0 if verdict == C.VERDICT_PASS else 2


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pkg", required=True,
                        choices=("pmc", "p0", "ebooks"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--items-dir", type=Path)
    parser.add_argument("--payload-dir", type=Path)
    parser.add_argument("--slice-paragraphs", type=int, default=10000)
    parser.add_argument("--slice-rows", type=int, default=100)
    parser.add_argument("--p0-fields", choices=("content", "superset"),
                        default="content")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.pkg == "pmc":
            C.require(args.manifest and args.manifest_sha256,
                      "pmc mode requires --manifest + --manifest-sha256")
            return cmd_pmc(args)
        if args.pkg == "p0":
            C.require(args.items_dir, "p0 mode requires --items-dir")
            return cmd_p0(args)
        C.require(args.payload_dir, "ebooks mode requires --payload-dir")
        return cmd_ebooks(args)
    except C.PinFailure as exc:
        report = {
            "schema": "nl1-stage0-input-screen-v1",
            "aggregate_only": True,
            "status": "GAP__PRECONDITION_FAILED",
            "error": str(exc),
            "generated_utc": now_utc(),
            "tool": tool_record(),
        }
        out_sha = C.write_json_exclusive(args.out, report)
        print("STAGE", json.dumps({"stage": "screen-gap", "error": str(exc),
                                   "out": str(args.out), "sha256": out_sha}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
