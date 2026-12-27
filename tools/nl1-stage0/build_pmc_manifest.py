#!/usr/bin/env python3
"""Build the NL1 PMC-CC0 REGULAR-FILE source manifest from the raw snapshot
plus the quarantine exclusion list (never the symlink survivor view).

Seat pod-nl-data-pmc, Stage-0 package A item 1. CPU-only. Fail-closed pins.
Double-build: the manifest is built twice from disk and byte identity is
required before anything is written. Emissions: the per-file manifest JSONL
(exact paths + sha256 + bytes) stays private in the 0700/0600 evidence root;
the report JSON is aggregate-only.

Cross-checks (all must pass, else GAP):
  - raw text/ entries are ALL regular files (no symlinks, no other types)
  - survivor set = raw files whose sha256 is not in the quarantine list
  - survivor count/bytes == derived manifest 66087d77… records/bytes
  - survivor (sha256, bytes) multiset == derived manifest multiset
  - per-record filename mapping (text_key basename) matches sha+bytes
  - raw manifest 8f82a5fc… multiset == all raw file hashes
  - set(raw hashes) - set(survivor hashes) == quarantine exclusion set
  - no quarantined hash present in the derived manifest
  - every survivor record: license_code CC0, text_md5_verified, etag match
  - permission census 0700 dirs / 0600 files on both roots

Usage: python3 build_pmc_manifest.py --out-dir DIR
Writes DIR/pmc-source-manifest.jsonl + DIR/pmc-manifest-report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl1common as C

T0 = time.time()

RAW_ROOT = Path(
    "/home/carlid/dev/m5-external-data/scout-cycle02-20261223/pmc-cc0-5g-20261223")
DERIVED_ROOT = Path(
    "/home/carlid/dev/m5-external-data/scout-cycle02-20261223/"
    "pmc-cc0-5g-survivor-reaudit-20261223")
PINS = {
    "acceptance_log": (
        Path("/home/carlid/dev/m5-rig/logs/lead-pmc-survivor-acceptance-data-use-20261223.json"),
        "38deca102bb5a0dad0ef2432056fea31079487ee02676fde9a4803348eafd264"),
    "reaudit_report": (
        Path("/home/carlid/dev/m5-rig/logs/pod-corpora-pmc-survivor-reaudit-od-screen-20261223.json"),
        "13dda8d646b537c9a005adbc75ab83b1eeeccbf94233049cb25859e275fde3fa"),
    "derived_manifest": (
        DERIVED_ROOT / "manifest/pmc-cc0-5g-manifest.jsonl",
        "66087d7781971b40fb83c67af292d02937898983aca13d8590d275277789d366"),
    "quarantine_exclusion_list": (
        DERIVED_ROOT / "manifest/quarantine-exclusion-sha256.txt",
        "8bcf057d335f31bbc9aaa1d8806202134d0f26fc0cf2e1ee8abf7223bc8acd6e"),
    "raw_manifest": (
        RAW_ROOT / "manifest/pmc-cc0-5g-manifest.jsonl",
        "8f82a5fc10d8c2f97eac9c216dc217ed461a40ff7b774b205a31f507d86e41b4"),
}
EXPECTED_RAW_FILES = 81053
EXPECTED_EXCLUDED = 3241
EXPECTED_SURVIVORS = 77812
EXPECTED_SURVIVOR_BYTES = 1812983039


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def load_exclusion_set():
    path, sha = PINS["quarantine_exclusion_list"]
    C.verified_file(path, sha, "quarantine exclusion list")
    entries = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                C.require(len(line) == 64 and all(
                    ch in "0123456789abcdef" for ch in line),
                    "exclusion entry not 64-hex")
                entries.add(line)
    C.require(len(entries) == EXPECTED_EXCLUDED,
              f"exclusion entries {len(entries)} != {EXPECTED_EXCLUDED}")
    return entries


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def build_once(text_dir: Path, exclusion: set):
    """One deterministic pass over the raw snapshot. Returns (manifest_bytes,
    stats). Order: filename byte-sort. Only regular files are accepted."""
    names = sorted(os.listdir(text_dir))
    lines = []
    all_hashes = []
    survivor_pairs = []
    survivor_bytes = 0
    excluded_files = 0
    excluded_bytes = 0
    non_regular = 0
    for name in names:
        path = text_dir / name
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode):
            non_regular += 1
            continue
        h = sha256_file(path)
        size = st.st_size
        all_hashes.append(h)
        if h in exclusion:
            excluded_files += 1
            excluded_bytes += size
            continue
        survivor_pairs.append((h, size))
        survivor_bytes += size
        lines.append(C.dumps(
            {"path": str(path), "sha256": h, "bytes": size},
            sort_keys=True, ensure_ascii=False) + "\n")
    manifest = "".join(lines).encode("utf-8")
    stats = {
        "raw_entries": len(names),
        "non_regular_entries": non_regular,
        "raw_regular_files_hashed": len(all_hashes),
        "excluded_files": excluded_files,
        "excluded_bytes": excluded_bytes,
        "survivor_files": len(survivor_pairs),
        "survivor_bytes": survivor_bytes,
        "all_hashes": all_hashes,
        "survivor_pairs": survivor_pairs,
    }
    return manifest, stats


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--identity-reference", default=None,
                        help="SHA-256 the rebuilt manifest must byte-match "
                             "(lead DATA-RULING-2026-12-27 PMC correction 3); "
                             "recorded as a proof in the report")
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    report = {
        "schema": "nl1-stage0-pmc-regular-file-manifest-v1",
        "aggregate_only": True,
        "raw_article_ids_text_tokens_emitted_in_report": False,
        "status": "ERROR__NOT_A_VERDICT",
    }
    try:
        # ---- fail-closed pins ----
        pins_verified = {}
        for name, (path, sha) in PINS.items():
            C.verified_file(path, sha, name)
            pins_verified[name] = {"path": str(path), "sha256": sha}
        exclusion = load_exclusion_set()
        text_dir = RAW_ROOT / "text"
        C.require(text_dir.is_dir(), "raw text dir absent")

        # ---- double build, require byte identity ----
        manifest_a, stats_a = build_once(text_dir, exclusion)
        manifest_b, stats_b = build_once(text_dir, exclusion)
        C.require(manifest_a == manifest_b, "double-build byte identity failed")
        strip = lambda s: {k: v for k, v in s.items()
                           if k not in ("all_hashes", "survivor_pairs")}
        C.require(strip(stats_a) == strip(stats_b),
                  "double-build stats identity failed")
        C.require(stats_a["survivor_pairs"] == stats_b["survivor_pairs"],
                  "double-build survivor pair identity failed")
        C.require(stats_a["non_regular_entries"] == 0,
                  "non-regular entries in raw text dir")
        C.require(stats_a["raw_regular_files_hashed"] == EXPECTED_RAW_FILES,
                  f"raw files {stats_a['raw_regular_files_hashed']} != "
                  f"{EXPECTED_RAW_FILES}")
        C.require(stats_a["excluded_files"] == EXPECTED_EXCLUDED,
                  f"excluded {stats_a['excluded_files']} != {EXPECTED_EXCLUDED}")
        C.require(stats_a["survivor_files"] == EXPECTED_SURVIVORS,
                  f"survivors {stats_a['survivor_files']} != {EXPECTED_SURVIVORS}")
        C.require(stats_a["survivor_bytes"] == EXPECTED_SURVIVOR_BYTES,
                  f"survivor bytes {stats_a['survivor_bytes']} != "
                  f"{EXPECTED_SURVIVOR_BYTES}")

        # ---- cross-check vs derived manifest 66087d77… ----
        derived = load_jsonl(PINS["derived_manifest"][0])
        C.require(len(derived) == EXPECTED_SURVIVORS,
                  f"derived records {len(derived)} != {EXPECTED_SURVIVORS}")
        derived_multiset = Counter((r["text_sha256"], r["bytes"]) for r in derived)
        survivor_multiset = Counter(stats_a["survivor_pairs"])
        C.require(derived_multiset == survivor_multiset,
                  "survivor multiset != derived manifest multiset")
        derived_bytes = sum(r["bytes"] for r in derived)
        C.require(derived_bytes == EXPECTED_SURVIVOR_BYTES,
                  "derived bytes mismatch")
        # per-record filename mapping (text_key basename) with sha+bytes
        # LF-only iteration (rig-jsonl-lint: str.splitlines() would split
        # valid U+2028/U+2029 inside JSON strings)
        survivor_by_name = {}
        for raw_line in C.iter_lf_lines(manifest_a):
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            rec = json.loads(line)
            survivor_by_name[os.path.basename(rec["path"])] = rec
        mapping_ok = 0
        for r in derived:
            fname = os.path.basename(r["text_key"])
            rec = survivor_by_name.get(fname)
            C.require(rec is not None, "derived record missing survivor file")
            C.require(rec["sha256"] == r["text_sha256"]
                      and rec["bytes"] == r["bytes"],
                      "derived record sha/bytes mismatch vs raw file")
            mapping_ok += 1
        C.require(mapping_ok == EXPECTED_SURVIVORS, "mapping count mismatch")
        # no quarantined hash present in derived manifest
        derived_hashes = {r["text_sha256"] for r in derived}
        C.require(not (derived_hashes & exclusion),
                  "quarantined hash present in derived manifest")
        # license + provenance aggregates over derived records
        license_counts = Counter(r.get("license_code") for r in derived)
        C.require(license_counts.get("CC0") == EXPECTED_SURVIVORS
                  and len(license_counts) == 1,
                  f"derived license codes not uniformly CC0: {license_counts}")
        md5_verified = sum(1 for r in derived if r.get("text_md5_verified"))
        etag_match = sum(1 for r in derived if r.get("json_etag_md5_match"))
        C.require(md5_verified == EXPECTED_SURVIVORS
                  and etag_match == EXPECTED_SURVIVORS,
                  "provenance verification flags incomplete")

        # ---- cross-check vs raw manifest 8f82a5fc… ----
        raw_records = load_jsonl(PINS["raw_manifest"][0])
        C.require(len(raw_records) == EXPECTED_RAW_FILES,
                  f"raw manifest records {len(raw_records)} != {EXPECTED_RAW_FILES}")
        raw_multiset = Counter(r["text_sha256"] for r in raw_records)
        disk_multiset = Counter(stats_a["all_hashes"])
        C.require(raw_multiset == disk_multiset,
                  "raw manifest hash multiset != on-disk raw files")
        raw_hash_set = set(stats_a["all_hashes"])
        survivor_hash_set = {h for h, _b in stats_a["survivor_pairs"]}
        C.require(raw_hash_set - survivor_hash_set == exclusion,
                  "raw-minus-survivor hash set != quarantine exclusion set")
        raw_license = Counter(r.get("license_code") for r in raw_records)
        survivor_record_licenses = Counter(
            r.get("license_code") for r in raw_records
            if r["text_sha256"] in survivor_hash_set)
        C.require(set(survivor_record_licenses) == {"CC0"}
                  and sum(survivor_record_licenses.values())
                  == EXPECTED_SURVIVORS,
                  "non-CC0 license among survivor raw records")

        # ---- permissions census (aggregate) ----
        perms_raw = C.permission_census(RAW_ROOT)
        perms_derived = C.permission_census(DERIVED_ROOT)
        C.require(not perms_raw["dirs_not_0700"]
                  and not perms_raw["files_not_0600"],
                  f"raw root permission violations: {perms_raw}")
        C.require(not perms_derived["dirs_not_0700"]
                  and not perms_derived["files_not_0600"],
                  f"derived root permission violations: {perms_derived}")

        # ---- write immutable outputs ----
        manifest_path = out_dir / "pmc-source-manifest.jsonl"
        manifest_sha = C.write_exclusive(manifest_path, manifest_a)
        identity_proof = None
        if args.identity_reference:
            C.require(manifest_sha == args.identity_reference,
                      f"rebuilt manifest sha {manifest_sha} != reference "
                      f"{args.identity_reference} (byte change would require "
                      f"a new full OD screen per DATA-RULING-2026-12-27)")
            identity_proof = {
                "reference_sha256": args.identity_reference,
                "rebuilt_sha256": manifest_sha,
                "byte_identity": True,
                "note": ("rebuild after splitlines-lint fix produced "
                         "byte-identical manifest; no byte change, so the "
                         "existing full OD screen stands per ruling"),
            }
        script = Path(__file__).resolve()
        report.update({
            "status": "PASS__REGULAR_FILE_MANIFEST_BUILT",
            "generated_utc": now_utc(),
            "elapsed_s": round(time.time() - T0, 1),
            "pins_verified": pins_verified,
            "raw_root": str(RAW_ROOT),
            "derived_root": str(DERIVED_ROOT),
            "symlink_survivor_view_used": False,
            "double_build_byte_identity": True,
            "counts": {
                "raw_regular_files": stats_a["raw_regular_files_hashed"],
                "non_regular_entries": stats_a["non_regular_entries"],
                "quarantine_excluded_files": stats_a["excluded_files"],
                "quarantine_excluded_bytes": stats_a["excluded_bytes"],
                "survivor_files": stats_a["survivor_files"],
                "survivor_bytes": stats_a["survivor_bytes"],
                "derived_manifest_records": len(derived),
                "raw_manifest_records": len(raw_records),
                "filename_mapping_verified_records": mapping_ok,
            },
            "cross_checks": {
                "survivor_multiset_equals_derived_manifest": True,
                "derived_bytes_equal": True,
                "per_record_filename_sha_bytes_mapping": True,
                "no_quarantined_hash_in_derived": True,
                "raw_manifest_multiset_equals_disk": True,
                "raw_minus_survivor_equals_exclusion_set": True,
            },
            "license_evidence": {
                "derived_license_code_counts": dict(license_counts),
                "raw_manifest_license_code_counts": dict(raw_license),
                "survivor_raw_record_license_counts":
                    dict(survivor_record_licenses),
                "text_md5_verified_records": md5_verified,
                "json_etag_md5_match_records": etag_match,
                "note": ("per-article CC0 license_code with ETag/MD5-verified "
                         "provenance in both manifests; acquisition prereg "
                         "and census under raw root (prereg.json, census/)"),
            },
            "permission_census": {"raw_root": perms_raw,
                                  "derived_root": perms_derived},
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha,
                         "bytes": len(manifest_a),
                         "records": stats_a["survivor_files"]},
            "identity_proof": identity_proof,
            "tool": {
                "script": str(script),
                "script_sha256": C.sha_file(script),
                "common_module_sha256": C.sha_file(
                    script.parent / "nl1common.py"),
                "worktree": str(C.WT),
                "worktree_git": C.git_state(C.WT),
            },
            "gaps": [],
        })
        report_sha = C.write_json_exclusive(
            out_dir / "pmc-manifest-report.json", report)
        print("STAGE", C.dumps({
            "stage": "manifest-done", "status": report["status"],
            "manifest_sha256": manifest_sha, "report_sha256": report_sha,
            "survivor_files": stats_a["survivor_files"],
            "survivor_bytes": stats_a["survivor_bytes"]}))
        return 0
    except C.PinFailure as exc:
        report["status"] = "GAP__PRECONDITION_FAILED"
        report["error"] = str(exc)
        report["generated_utc"] = now_utc()
        report_sha = C.write_json_exclusive(
            out_dir / "pmc-manifest-report.json", report)
        print("STAGE", C.dumps({"stage": "manifest-gap", "error": str(exc),
                                   "report_sha256": report_sha}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
