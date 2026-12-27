#!/usr/bin/env python3
"""Width-stratified diagnosis of exact-field screen matches (aggregate-only).

Seat pod-nl-data-pmc. Companion diagnostic to screen_inputs.py: stratifies
exact_field / exact_field_np matches by the alpha-token width of the matched
field, because the rig's own MED-10 doctrine holds that text below the fixed
12-token shingle width cannot be vetted by the shingle channels and short
exact matches are vocabulary overlap, not content copying.

Emits aggregate histograms only (no field text, no IDs, no hashes).

Usage:
  python3 diagnose_short_field_matches.py --pkg p0 --out R
  <se venv python> diagnose_short_field_matches.py --pkg ebooks --out R
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl1common as C
import screen_inputs as S

T0 = time.time()
SHINGLE_WIDTH = 12
P0_ITEMS_DIR = Path(
    "/home/carlid/dev/m5-rig/private/pod-corpora-data-mix-scale05-preflight-20261224/p0")
EBOOKS_PAYLOAD = Path(
    "/home/carlid/dev/m5-external-data/scout-cycle02-20261223-standardebooks/payload")
EBOOKS_PINS = {
    "train-00000-of-00002.parquet": "09a748932912092d00dffae50f49c91f8d9c122cebb2c8df3b32a63a69c44cf6",
    "train-00001-of-00002.parquet": "2fdc4af4cf4b885523adb952c5df5ae03cc133296009f3f46fb57004bf16f1ee",
}


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def field_width(field, measure):
    return sum(1 for t in measure.tokenize(field) if t.isalpha())


def exact_hit(field, measure, external, od):
    return (measure.h128(measure.norm(field)) in od["exact_fields"]
            or measure.h128(external._norm_no_punct(field))
            in od["exact_fields_np"])


def shingle_hit(fields, measure, od):
    text_shingles = set()
    for text in fields:
        text_shingles.update(measure._token_shingles(measure.tokenize(text)))
    stream = "\n".join(fields)
    stream_shingles = set(measure._token_shingles(measure.tokenize(stream)))
    return (bool(text_shingles & od["text_shingles"]),
            bool(stream_shingles & od["stream_shingles"]))


def diagnose_units(units, measure, external, od):
    """units: iterable of field-lists. Returns aggregate stratification."""
    width_hist = Counter()
    units_with_hit = 0
    units_with_width_gte_hit = 0
    units_with_width_lt_hit = 0
    shingle_hit_units = 0
    stream_shingle_hit_units = 0
    total = 0
    empty_norm_hits = 0
    for fields in units:
        total += 1
        hit = False
        hit_ge = False
        hit_lt = False
        for field in fields:
            if exact_hit(field, measure, external, od):
                hit = True
                w = field_width(field, measure)
                width_hist[w] += 1
                if w >= SHINGLE_WIDTH:
                    hit_ge = True
                else:
                    hit_lt = True
                if not external._norm_no_punct(field).strip():
                    empty_norm_hits += 1
        if hit:
            units_with_hit += 1
            if hit_ge:
                units_with_width_gte_hit += 1
            if hit_lt:
                units_with_width_lt_hit += 1
        sh, ssh = shingle_hit(fields, measure, od)
        if sh:
            shingle_hit_units += 1
        if ssh:
            stream_shingle_hit_units += 1
    return {
        "units_scanned": total,
        "units_with_any_exact_field_match": units_with_hit,
        "units_with_match_on_field_width_gte_12": units_with_width_gte_hit,
        "units_with_match_on_field_width_lt_12": units_with_width_lt_hit,
        "matched_field_alpha_width_histogram": dict(sorted(width_hist.items())),
        "matched_fields_normalizing_to_empty": empty_norm_hits,
        "units_with_shingle_channel_match": shingle_hit_units,
        "units_with_stream_shingle_channel_match": stream_shingle_hit_units,
        "shingle_width": SHINGLE_WIDTH,
    }


def cmd_p0(args):
    measure, external = C.load_pinned_screen_modules()
    od_rows = C.load_od_rows()
    od = C.build_od(measure, external, od_rows)

    def units():
        for fname in ("train-items.jsonl", "val-items.jsonl", "test-items.jsonl"):
            path = P0_ITEMS_DIR / fname
            C.verified_file(path, S.P0_ITEMS_PINS[fname.split("-")[0]][1],
                            fname)
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        yield S.p0_content_fields(json.loads(line))

    result = diagnose_units(units(), measure, external, od)
    result.update({
        "pkg": "p0",
        "field_granularity": "p0_content_fields (state + instructions + criteria)",
        "items_dir": str(P0_ITEMS_DIR),
    })
    return result


def cmd_ebooks(args):
    measure, external = C.load_pinned_screen_modules()
    od_rows = C.load_od_rows()
    od = C.build_od(measure, external, od_rows)
    import pyarrow.parquet as pq
    para_split = re.compile(r"\n\s*\n")

    def units():
        count = 0
        for fname in sorted(EBOOKS_PINS):
            C.verified_file(EBOOKS_PAYLOAD / fname, EBOOKS_PINS[fname], fname)
            pf = pq.ParquetFile(EBOOKS_PAYLOAD / fname)
            for batch in pf.iter_batches(columns=["text"]):
                for text in batch.column("text").to_pylist():
                    if count >= args.slice_paragraphs:
                        return
                    if not text:
                        continue
                    for para in para_split.split(text):
                        para = para.strip()
                        if not para:
                            continue
                        if count >= args.slice_paragraphs:
                            return
                        count += 1
                        yield [para]

    result = diagnose_units(units(), measure, external, od)
    result.update({
        "pkg": "ebooks",
        "field_granularity": "paragraph units (first %d, deterministic payload order)"
                             % args.slice_paragraphs,
        "payload_dir": str(EBOOKS_PAYLOAD),
    })
    return result


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pkg", required=True, choices=("p0", "ebooks"))
    parser.add_argument("--slice-paragraphs", type=int, default=10000)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = cmd_p0(args) if args.pkg == "p0" else cmd_ebooks(args)
        script = Path(__file__).resolve()
        result.update({
            "schema": "nl1-stage0-width-stratified-diagnosis-v1",
            "aggregate_only": True,
            "raw_rows_ids_text_emitted": False,
            "generated_utc": now_utc(),
            "elapsed_s": round(time.time() - T0, 1),
            "doctrine_note": (
                "MED-10 doctrine (realnl_training_producer.py): text below the "
                "fixed 12-token shingle width cannot be vetted by the shingle "
                "channels; short exact matches are vocabulary overlap. "
                "Matches on fields with >= 12 alpha tokens are shingle-capable "
                "content overlaps; matches below that width are stratified "
                "separately here."),
            "tool": {
                "script": str(script),
                "script_sha256": C.sha_file(script),
                "worktree": str(C.WT),
                "worktree_git": C.git_state(C.WT),
            },
        })
        sha = C.write_json_exclusive(args.out, result)
        print("STAGE", json.dumps({"stage": "diagnosis-done", "pkg": args.pkg,
                                   "out": str(args.out), "sha256": sha,
                                   "units_with_any_exact_field_match":
                                       result["units_with_any_exact_field_match"],
                                   "units_with_match_on_field_width_gte_12":
                                       result["units_with_match_on_field_width_gte_12"],
                                   "units_with_shingle_channel_match":
                                       result["units_with_shingle_channel_match"]}))
        return 0
    except C.PinFailure as exc:
        print("GAP", str(exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())
