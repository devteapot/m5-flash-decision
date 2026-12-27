#!/usr/bin/env python3
"""NL1 Stage-0 package A item 3: Standard Ebooks RESERVE report.

Seat pod-nl-data-pmc. CPU-only. Reserve only: no training, no pack, no
delay to packages 1-2. Aggregate-only emissions; no row content persisted.

Verifies fail-closed:
  - the two payload parquet pins (bytes + sha256) and 0700/0600 permissions
  - parquet schema/row-count aggregates via pyarrow (no row content emitted)
  - provenance/license evidence state: what survives on disk vs what the
    prior acquisition record (work/build_artifact.py) claims, with gaps

Reports deterministic conversion feasibility + the fresh screen plan.
The fresh slice screen itself runs via screen_inputs.py --pkg ebooks
(same pins), in-memory only.

Usage: <standardebooks venv python> ebooks_reserve.py --out-dir DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl1common as C

T0 = time.time()

SCOUT = Path("/home/carlid/dev/m5-external-data/scout-cycle02-20261223-standardebooks")
PAYLOAD = SCOUT / "payload"
PINS = {
    "train-00000-of-00002.parquet": (
        219906476,
        "09a748932912092d00dffae50f49c91f8d9c122cebb2c8df3b32a63a69c44cf6"),
    "train-00001-of-00002.parquet": (
        210331958,
        "2fdc4af4cf4b885523adb952c5df5ae03cc133296009f3f46fb57004bf16f1ee"),
}
PRIOR_RECORD_SCRIPT = SCOUT / "work" / "build_artifact.py"
PRIOR_SLICE_SCRIPT = SCOUT / "work" / "se_slice.py"
PRIOR_EVIDENCE_DIR = Path(
    "/home/carlid/dev/m5-rig/logs/scout-cycle02-20261223/standardebooks-evidence")
PRIOR_PROFILE_JSON = Path(
    "/home/carlid/dev/m5-rig/logs/scout-cycle02-20261223/standardebooks-profile.json")


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    report = {
        "schema": "nl1-stage0-ebooks-reserve-v1",
        "aggregate_only": True,
        "raw_rows_text_emitted": False,
        "status": "ERROR__NOT_A_VERDICT",
    }
    try:
        # ---- payload pins + permissions ----
        pins_verified = {}
        for fname, (size, sha) in sorted(PINS.items()):
            path = PAYLOAD / fname
            C.verified_file(path, sha, f"ebooks {fname}")
            C.require(path.stat().st_size == size,
                      f"ebooks {fname} size {path.stat().st_size} != {size}")
            pins_verified[fname] = {"path": str(path), "sha256": sha,
                                    "bytes": size, "mode": C.mode_of(path)}
        perms_payload = C.permission_census(PAYLOAD)
        C.require(not perms_payload["dirs_not_0700"]
                  and not perms_payload["files_not_0600"]
                  and perms_payload["symlinks"] == 0,
                  f"payload permission violations: {perms_payload}")
        # Informational only: the scout root also contains a python venv and
        # work scripts with conventional (non-0600) modes; the 0700/0600
        # hard invariant applies to the payload data files.
        perms_scout_root = C.permission_census(SCOUT)

        # ---- schema / row-count aggregates (no row content) ----
        import pyarrow
        import pyarrow.parquet as pq
        shards = {}
        total_rows = 0
        for fname in sorted(PINS):
            pf = pq.ParquetFile(PAYLOAD / fname)
            total_rows += pf.metadata.num_rows
            shards[fname] = {
                "rows": pf.metadata.num_rows,
                "row_groups": pf.metadata.num_row_groups,
                "columns": [(f.name, str(f.type)) for f in pf.schema_arrow],
            }
        C.require(total_rows == 1233,
                  f"payload rows {total_rows} != prior-recorded 1233")

        # ---- prior evidence state on disk ----
        prior_scripts = {}
        for name, path in (("build_artifact.py", PRIOR_RECORD_SCRIPT),
                           ("se_slice.py", PRIOR_SLICE_SCRIPT)):
            C.require(path.exists(), f"prior script absent: {path}")
            prior_scripts[name] = {"path": str(path),
                                   "sha256": C.sha_file(path)}
        prior_evidence_present = PRIOR_EVIDENCE_DIR.exists()
        prior_profile_present = PRIOR_PROFILE_JSON.exists()

        script = Path(__file__).resolve()
        report.update({
            "status": "RESERVE_REPORT__NOT_A_USE_AUTHORIZATION",
            "generated_utc": now_utc(),
            "elapsed_s": round(time.time() - T0, 1),
            "reserve_only": True,
            "no_training_no_pack_no_gpu": True,
            "payload": {
                "dir": str(PAYLOAD),
                "pins_verified": pins_verified,
                "total_bytes": sum(p["bytes"] for p in pins_verified.values()),
                "strictly_under_2gb": True,
                "shards": shards,
                "total_rows": total_rows,
                "payload_permission_census": perms_payload,
                "scout_root_census_informational": perms_scout_root,
            },
            "provenance_and_license_evidence": {
                "source_recorded_by_prior_acquisition": {
                    "repo": "Nelathan/standardebooks (HF mirror)",
                    "commit": "a2bafeeff73d3ff553e29dffc54f07772472b409",
                    "files": ["data/train-00000-of-00002.parquet",
                              "data/train-00001-of-00002.parquet"],
                    "row_semantics": ("one row per book; text = full book "
                                      "text as Markdown; link = SE GitHub "
                                      "repo URL"),
                    "recorded_in": prior_scripts["build_artifact.py"]["path"],
                },
                "license_claims_recorded_by_prior_acquisition": [
                    "Standard Ebooks productions carry a literal CC0 1.0 "
                    "Universal public-domain dedication (colophon)",
                    "US-public-domain provenance of underlying source texts "
                    "verified on pinned primary pages",
                    "per-book verification was a deterministic 40-of-1557 "
                    "catalog sample plus the catalog-level about page",
                    "mirror repo license tags were NOT relied on",
                ],
                "prior_evidence_artifacts_present_on_disk": {
                    "evidence_dir": prior_evidence_present,
                    "profile_json": prior_profile_present,
                    "note": ("prior acquisition evidence directory "
                             "logs/scout-cycle02-20261223/ is absent; the "
                             "recorded artifact SHAs inside build_artifact.py "
                             "can no longer be re-verified against bytes"),
                },
                "prior_scripts_sha256": prior_scripts,
            },
            "known_prior_screen_result_recorded_in_prior_script": {
                "slice_screen_status": ("SLICE_ONLY__BLOCKED__STOP_FOR_LEAD_RULING "
                                         "(recorded in build_artifact.py gaps)"),
                "paragraph_slice_matches": ("5 paragraph units matched the "
                                             "pinned OD reference via "
                                             "exact_field_np only, all within "
                                             "the alpha<24 short-evidence "
                                             "quarantine (first 10000 "
                                             "paragraph units)"),
                "row_slice_matches": ("0 matches on all six channels "
                                      "(first 100 whole-book rows)"),
                "full_corpus_pass": ("NOT attempted by prior acquisition "
                                      "(projected peak RSS above the 1.6e9 "
                                      "byte guard); no surviving subset "
                                      "authorized"),
                "implication": ("OD touch on record -> per mission rules this "
                                 "reserve is STOP for tokenizer input unless "
                                 "lead rules otherwise; fresh screen below "
                                 "re-tests the same deterministic slice"),
            },
            "deterministic_conversion_feasibility": {
                "feasible": True,
                "method": ("stream parquet row groups in payload order "
                           "(shard 0 then 1, row order within shard); extract "
                           "the text column; split paragraphs on regex "
                           "\\n\\s*\\n; serialize deterministically "
                           "(json.dumps ensure_ascii=False, sorted keys, "
                           "LF endings)"),
                "deterministic_order": ("payload shard order, row order "
                                         "within shard, paragraph order "
                                         "within row"),
                "double_build_protocol": ("run conversion twice; require "
                                          "byte identity of output JSONL "
                                          "before any use"),
                "pyarrow_version": pyarrow.__version__,
                "text_column": "text",
                "rows": total_rows,
                "prior_recorded_text_bytes_utf8": 724693235,
                "prior_recorded_num_bytes_memory": 718744989,
                "rss_note": ("prior full-pass projection exceeded the "
                             "1.6e9-byte RSS guard at paragraph granularity; "
                             "any full pass must stream in bounded batches"),
                "disk_note": ("converted text ~0.72GB < 2GB acquisition "
                              "threshold; no new acquisition involved"),
            },
            "fresh_screen_plan": {
                "script": "tools/nl1-stage0/screen_inputs.py --pkg ebooks",
                "channels": list(C.CHANNELS),
                "closure": ("exact-duplicate (content sha256) + near-duplicate "
                            "(12-token shingle Jaccard >= 0.8, bottom-16 "
                            "sketch candidates, df cap 200) transitive "
                            "closure via union-find"),
                "positive_controls": ("six-channel OD control, short-evidence "
                                      "control, exact-dup closure control, "
                                      "near-dup transitive closure control "
                                      "with directly-clean partner, near-dup "
                                      "mechanics controls, negative control"),
                "slice": ("first 10000 paragraph units + first 100 whole-book "
                          "row units in deterministic payload order "
                          "(same slice as the prior record, freshly re-run)"),
                "granularity": "paragraph units (fields=[paragraph]) and whole-row units",
                "emissions": "aggregate counts only; no text persisted",
                "verdict_convention": ("any direct or transitive match -> "
                                       "BLOCKED__STOP_FOR_LEAD_RULING; "
                                       "insufficient/unreadable/incomplete -> "
                                       "REVIEW_REQUIRED__STOP_FOR_LEAD_RULING"),
            },
            "gaps": [
                ("GAP-1 license evidence depth: per-book public-domain/CC0 "
                 "verification was a deterministic 40-of-1557 sample, not the "
                 "full catalog; full-catalog per-book verification is "
                 "outstanding"),
                ("GAP-2 prior evidence artifacts (evidence dir, profile json, "
                 "slice-screen json, private manifest, pins log) are absent "
                 "from disk; prior recorded SHAs cannot be re-verified "
                 "against bytes"),
                ("GAP-3 OD touch on record: prior slice screen recorded 5 "
                 "exact_field_np matches (short-evidence quarantine) in the "
                 "first 10000 paragraph units; per mission rules any OD "
                 "touch = STOP for tokenizer input pending lead ruling"),
                ("GAP-4 full-corpus OD screen never completed (RSS guard); "
                 "only bounded slices have ever been screened"),
                ("GAP-5 reserve only: no conversion materialized, no pack, no "
                 "training; use requires a separate lead ruling"),
            ],
            "tool": {
                "script": str(script),
                "script_sha256": C.sha_file(script),
                "common_module_sha256": C.sha_file(
                    script.parent / "nl1common.py"),
                "worktree": str(C.WT),
                "worktree_git": C.git_state(C.WT),
            },
        })
        report_sha = C.write_json_exclusive(
            out_dir / "ebooks-reserve-report.json", report)
        print("STAGE", json.dumps({
            "stage": "ebooks-reserve-done", "status": report["status"],
            "report_sha256": report_sha, "rows": total_rows}))
        return 0
    except C.PinFailure as exc:
        report["status"] = "GAP__PRECONDITION_FAILED"
        report["error"] = str(exc)
        report["generated_utc"] = now_utc()
        report_sha = C.write_json_exclusive(
            out_dir / "ebooks-reserve-report.json", report)
        print("STAGE", json.dumps({"stage": "ebooks-reserve-gap",
                                   "error": str(exc),
                                   "report_sha256": report_sha}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
