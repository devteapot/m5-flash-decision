#!/usr/bin/env python3
"""p0_control_count.py — canonical PMC token counting for the control rebuild.

P0-COMPARABILITY-RULING-2026-12-27.md items 1-2:
  - use only pmc-tokenizer-input-manifest.json (SHA-256 8b92ca85…) in exact
    file/line order; rehash EVERY file fail-closed; prove the manifest
    contains no P0/RuleTaker/OD paths;
  - count tokens with canonical evals/od-adapter/format.py tokenize semantics
    over all 8,561,980 lines;
  - write a structured od-token-counts-v1 manifest with source_data_sha256 =
    the PMC manifest SHA and source_rows = 8561980 (raw counts private 0600;
    reports aggregate-only).

Line convention mirrors the tokenizer seat's inflate_prep.py (whole-file
strict UTF-8 decode, split('\\n'), drop one trailing empty) so the line census
is comparable. Census pins (fail-closed): 77,812 files / 1,812,983,039 bytes /
8,561,980 lines; total base tokens cross-checked against the tokenizer seat's
scratch/base_counts.json (378,356,721).

Usage: p0_control_count.py --out MANIFEST.json --report REPORT.json
Refuses to overwrite existing outputs. Run twice in fresh processes for the
deterministic double-build byte-identity check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p0_common as C  # noqa: E402
from p0_control_preregister import PMC_MANIFEST_PATH, PMC_MANIFEST_SHA256  # noqa: E402

EXPECTED_FILES = 77812
EXPECTED_BYTES = 1812983039
EXPECTED_LINES = 8561980          # ruling pin
EXPECTED_TOTAL_TOKENS = 378356721  # cross-check vs tokenizer seat base_counts.json
BASE_COUNTS_PATH = Path(
    "/home/carlid/dev/m5-rig/private/pod-nl-tokenizer-v1/"
    "final-vocab-2026-12-27/scratch/base_counts.json")
ALLOWED_DIR = ("/home/carlid/dev/m5-external-data/scout-cycle02-20261223/"
               "pmc-cc0-5g-20261223/text/")
FILENAME_RE = re.compile(r"^PMC\d+\.\d+\.txt$")
FORBIDDEN_MARKERS = ("p0", "ruletaker", "rule", "opendecisions", "decisionbank",
                     "opendecision", "/od", "od-")


def screen_paths(files: list[dict]) -> dict:
    """Prove the manifest contains no P0/RuleTaker/OD paths (fail-closed)."""
    bad_dir = [f["path"] for f in files if not f["path"].startswith(ALLOWED_DIR)]
    bad_name = [f["path"] for f in files
                if not FILENAME_RE.match(f["path"].rsplit("/", 1)[-1])]
    bad_marker = [f["path"] for f in files
                  if any(m in f["path"].lower() for m in FORBIDDEN_MARKERS)]
    result = {
        "files": len(files),
        "outside_allowed_dir": len(bad_dir),
        "bad_filename_pattern": len(bad_name),
        "forbidden_marker_hits": len(bad_marker),
        "allowed_dir": ALLOWED_DIR,
        "aggregate_only": True,
    }
    if bad_dir or bad_name or bad_marker:
        raise ValueError(f"PMC manifest path screen FAILED: {result}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="od-token-counts-v1 manifest path")
    parser.add_argument("--report", required=True, help="aggregate report path")
    args = parser.parse_args()
    out_path = Path(args.out)
    report_path = Path(args.report)
    for p in (out_path, report_path):
        if p.exists():
            raise SystemExit(f"refuse to overwrite existing file: {p}")

    fmt, _f1 = C.load_format_modules()
    t0 = time.time()
    manifest_bytes = C.verified_bytes(PMC_MANIFEST_PATH, PMC_MANIFEST_SHA256,
                                      "PMC tokenizer-input manifest")
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("format") != "nl1-tokenizer-input-manifest-v1":
        raise SystemExit("PMC manifest format mismatch")
    files = manifest["files"]
    path_screen = screen_paths(files)

    counts = Counter()
    n_files = 0
    n_bytes = 0
    n_lines = 0
    n_tokens = 0
    rehash_failures = 0
    for rec in files:
        path = rec["path"]
        with open(path, "rb") as handle:
            data = handle.read()
        if (hashlib.sha256(data).hexdigest() != rec["sha256"]
                or len(data) != rec["bytes"]):
            rehash_failures += 1
            raise SystemExit(f"manifest rehash mismatch: {path}")
        n_files += 1
        n_bytes += len(data)
        text = data.decode("utf-8")  # strict: fail closed on invalid UTF-8
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        for line in lines:
            toks = fmt.tokenize(line)
            counts.update(toks)
            n_lines += 1
            n_tokens += len(toks)

    census = {
        "files": n_files, "files_pin": EXPECTED_FILES,
        "bytes": n_bytes, "bytes_pin": EXPECTED_BYTES,
        "lines": n_lines, "lines_pin": EXPECTED_LINES,
        "total_base_tokens": n_tokens,
        "total_base_tokens_crosscheck": EXPECTED_TOTAL_TOKENS,
        "unique_tokens": len(counts),
        "rehash_failures": rehash_failures,
    }
    census_ok = (n_files == EXPECTED_FILES and n_bytes == EXPECTED_BYTES
                 and n_lines == EXPECTED_LINES and rehash_failures == 0)
    token_crosscheck_ok = n_tokens == EXPECTED_TOTAL_TOKENS
    # optional cross-check against the tokenizer seat's recorded census
    base_counts_census = None
    if BASE_COUNTS_PATH.exists():
        bc = json.loads(BASE_COUNTS_PATH.read_bytes().decode("utf-8"))
        base_counts_census = {
            "path": str(BASE_COUNTS_PATH),
            "sha256": C.sha256_file(BASE_COUNTS_PATH),
            "documents_lines": bc.get("documents_lines"),
            "total_base_tokens": bc.get("total_base_tokens"),
            "corpus_bytes": bc.get("corpus_bytes"),
            "manifest_files": bc.get("manifest_files"),
            "lines_match": bc.get("documents_lines") == n_lines,
            "tokens_match": bc.get("total_base_tokens") == n_tokens,
            "bytes_match": bc.get("corpus_bytes") == n_bytes,
            "files_match": bc.get("manifest_files") == n_files,
        }

    report = {
        "schema": "p0-control-count-report-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seat_head_commit": C.git_head(C.REPO_ROOT),
        "pmc_manifest_path": str(PMC_MANIFEST_PATH),
        "pmc_manifest_sha256": PMC_MANIFEST_SHA256,
        "path_screen": path_screen,
        "census": census,
        "census_ok": census_ok,
        "token_crosscheck_ok": token_crosscheck_ok,
        "base_counts_crosscheck": base_counts_census,
        "tokenize_semantics": ("canonical evals/od-adapter/format.py tokenize "
                               "(pinned regex [a-z0-9]+|[^\\sa-z0-9] over "
                               "text.lower())"),
        "line_convention": ("whole-file strict UTF-8 decode, split('\\n'), "
                            "drop one trailing empty (mirrors tokenizer seat "
                            "inflate_prep.py)"),
        "file_order": "exact manifest order, sequential single process",
        "elapsed_s": round(time.time() - t0, 3),
        "aggregate_only": True,
        "raw_token_strings_in_report": False,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")

    if not census_ok or not token_crosscheck_ok:
        print(json.dumps({"STOP": "census mismatch", "census": census,
                          "report": str(report_path)}, indent=2))
        return 3

    payload = {
        "schema": "od-token-counts-v1",
        "source_data_sha256": PMC_MANIFEST_SHA256,
        "source_rows": n_lines,
        "counts": dict(counts),
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")

    # fail-closed reload through the canonical structured loader
    loaded, provenance = fmt.load_token_counts_json(out_path,
                                                    require_structured=True)
    if loaded != dict(counts):
        raise SystemExit("counts manifest reload mismatch")
    if provenance.get("source_data_sha256") != PMC_MANIFEST_SHA256 \
            or provenance.get("source_rows") != n_lines:
        raise SystemExit("counts manifest provenance mismatch")

    print(json.dumps({
        "manifest": str(out_path),
        "manifest_sha256": C.sha256_file(out_path),
        "manifest_bytes": out_path.stat().st_size,
        "report": str(report_path),
        "report_sha256": C.sha256_file(report_path),
        "census": census,
        "census_ok": census_ok,
        "token_crosscheck_ok": token_crosscheck_ok,
        "elapsed_s": report["elapsed_s"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
