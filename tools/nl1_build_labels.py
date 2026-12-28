#!/usr/bin/env python3
"""WS-B2 build (lead ruling WSB2-BUILD-RULING-20261228): corpus-wide source
re-verification + pinned journal-label derivation for all 77,812 manifest
records.

Establishes "sources exact-SHA identical" (fail-closed per-source: lstat
regular non-symlink, exact size, exact sha256, strict UTF-8, forbidden chars
U+0001/2/3) so sealed phase-1 fingerprint/verified-pairs evidence is reusable,
and derives the journal label per ordinal from the pinned source headers
(same derivation validated 104/104 against sealed phase-1 labels).

Null-label rule (ruling): missing/null labels fail closed to the
cross-journal channel.

Outputs (build evidence root, 0600):
  build-r1/journal-labels.jsonl        one record per ordinal, manifest order
  build-r1/source-reverify-report.json aggregate-only verification report
"""
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nl1_stage2_containment_common as C  # noqa: E402

EVID = "/home/carlid/dev/m5-rig/private/pod-nl1-residual-evidence"
BUILD = f"{EVID}/build-r1"
MANIFEST = "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/pmc-source-manifest.jsonl"
MANIFEST_SHA = "42bdc05924413a81e661c6d1efc4f50852de39155e55b5430a0d59e33ff60b70"
RULING = ("/home/carlid/dev/m5-rig/private/lead-nl1-data-review-v1"
          "/WSB2-BUILD-RULING-20261228.md")
RULING_SHA = "1a0f1f904f959c2ee65a37064bbacd0518c45a299eb2cbf85b60eb2c8ab7515d"

PREFIX = 8192
WORD_RE = re.compile(r"[a-z0-9]+")
NLM_ID_RE = re.compile(r"NLM Journal ID:\s*([0-9A-Za-z]+)")
NLM_ABBR_RE = re.compile(r"NLM Title Abbreviation:\s*([^\n]+)")
JOBS = 24
CHUNK = 512


def derive_label(prefix_text: str):
    """Journal label from header prefix (validated derivation)."""
    words = WORD_RE.findall(prefix_text.lower())
    key = None
    for i, w in enumerate(words):
        if w == "abbreviation":
            key = " ".join(words[i:i + 4])
            break
    m = NLM_ID_RE.search(prefix_text)
    nlm_id = m.group(1) if m else None
    m2 = NLM_ABBR_RE.search(prefix_text)
    abbr = m2.group(1).strip() if m2 else None
    return key, nlm_id, abbr


def verify_one(rec):
    """Fail-closed per-source verification + label derivation."""
    path = rec["path"]
    try:
        st = os.lstat(path)
    except OSError:
        return (rec["ordinal"], False, "UNREADABLE", None, None, None)
    import stat as _stat
    if _stat.S_ISLNK(st.st_mode):
        return (rec["ordinal"], False, "SYMLINK", None, None, None)
    if not _stat.S_ISREG(st.st_mode):
        return (rec["ordinal"], False, "NOT_REGULAR", None, None, None)
    if st.st_size != rec["bytes"]:
        return (rec["ordinal"], False, "SIZE_MISMATCH", None, None, None)
    with open(path, "rb") as fh:
        raw = fh.read()
    if hashlib.sha256(raw).hexdigest() != rec["sha256"]:
        return (rec["ordinal"], False, "SHA_MISMATCH", None, None, None)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return (rec["ordinal"], False, "UTF8_DECODE", None, None, None)
    for ch in ("\x01", "\x02", "\x03"):
        if ch in text:
            return (rec["ordinal"], False, "FORBIDDEN_CHAR", None, None, None)
    prefix = raw[:PREFIX].decode("utf-8", errors="replace")
    key, nlm_id, abbr = derive_label(prefix)
    return (rec["ordinal"], True, None, key, nlm_id, abbr)


def main():
    t0 = time.time()
    os.umask(0o077)
    for path, want in ((MANIFEST, MANIFEST_SHA), (RULING, RULING_SHA)):
        got = C.sha256_file(path)
        if got != want:
            print(f"FATAL pin mismatch {path}: {got} want {want}")
            return 2
    records = [json.loads(l) for l in open(MANIFEST, encoding="utf-8") if l.strip()]
    for i, r in enumerate(records):
        r["ordinal"] = i
    n = len(records)
    assert n == 77812

    os.makedirs(BUILD, exist_ok=True)
    os.chmod(BUILD, 0o700)

    results = [None] * n
    with Pool(JOBS) as pool:
        for chunk_start in range(0, n, CHUNK):
            chunk = records[chunk_start:chunk_start + CHUNK]
            for res in pool.map(verify_one, chunk):
                results[res[0]] = res
            if chunk_start % (CHUNK * 20) == 0:
                print(f"  verified {chunk_start + len(chunk)}/{n}", flush=True)

    failures = {}
    labels_path = f"{BUILD}/journal-labels.jsonl"
    fd = os.open(labels_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    n_null = 0
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        for rec, res in zip(records, results):
            ordinal, ok, code, key, nlm_id, abbr = res
            if not ok:
                failures[code] = failures.get(code, 0) + 1
                continue
            if key is None:
                n_null += 1
            fh.write(json.dumps({
                "ordinal": ordinal, "src_sha256": rec["sha256"],
                "journal_key": key, "nlm_journal_id": nlm_id,
                "nlm_title_abbrev": abbr,
            }, sort_keys=True) + "\n")

    total_bytes = sum(r["bytes"] for r in records)
    verdict = "PASS" if not failures else "FAIL"
    report = {
        "schema": "nl1-build-source-reverify-v1",
        "aggregate_only": True,
        "manifest": {"path": MANIFEST, "sha256": MANIFEST_SHA, "records": n},
        "ruling": {"path": RULING, "sha256": RULING_SHA},
        "producer_sha256": C.sha256_file(os.path.abspath(__file__)),
        "files_verified": n - sum(failures.values()),
        "files_failed": sum(failures.values()),
        "failure_codes": failures,
        "total_bytes": total_bytes,
        "null_journal_labels": n_null,
        "null_label_rule": "fail closed to cross-journal channel",
        "label_derivation": "first 'abbreviation' word + next 3 normalized "
                            "header words (validated 104/104 vs sealed "
                            "phase-1 labels)",
        "elapsed_s": round(time.time() - t0, 1),
        "generated_utc": C.now_utc(),
        "verdict": verdict,
    }
    rep_path = f"{BUILD}/source-reverify-report.json"
    fd = os.open(rep_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": verdict, "files_verified": report["files_verified"],
                      "failures": failures, "null_labels": n_null,
                      "elapsed_s": report["elapsed_s"],
                      "labels_sha256": C.sha256_file(labels_path),
                      "report_sha256": C.sha256_file(rep_path)}, indent=1))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
