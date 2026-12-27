#!/usr/bin/env python3
"""Publish the persistent P0-25100 remaining-row data manifest (CPU-only).

Seat pod-nl-data-pmc. Authority: private/lead-newline-v1/
P0-REMAINING-USE-RULING-2026-12-27.md (sha256 e14aa600…) — "pod-nl-data-pmc
may now publish a persistent private regular-file remaining-row data manifest
and prove deterministic double-build byte identity to the three targets above,
with aggregate-only reports and 0700/0600 permissions. Keep raw rows in the
approved private data area, not aggregate evidence reports."

What this script does (fail-closed at every step):
  1. Verifies every pin: the ruling, the three pinned P0 items files, the
     source_data_manifest, the seat quarantine report + exclusions record,
     the p0-verify report, the as-reported screen report, the pinned
     quarantine-build script, and the six lead verification files the ruling
     relies on (private/lead-verify-p0-quarantine-v1/).
  2. Cross-checks the ruling's three authorized-row targets (rows/bytes/SHA)
     against the seat quarantine report's recorded materialization targets.
  3. DOUBLE-BUILD of the exact remaining bytes via two independent paths:
     - Path A: pinned exclusions record (52c51412…) + loaded units iterated
       in exact cmd_p0 ordinal order (test, train, val; non-blank binary
       lines; ordinal = global index).
     - Path B: a fresh subprocess re-run of the PINNED quarantine build
       (p0_quarantine_build.py, sha-pinned), which must reproduce the
       exclusions record byte-identically (sha 52c51412…); materialization
       then re-reads the pinned items files fresh with ordinals re-derived
       by independent counting.
     Both paths must produce byte-identical per-split output AND equal the
     ruling's three target SHA-256/bytes/rows.
  4. Writes the three remaining-row files ONCE as regular files (O_EXCL,
     0600) into the output data directory (0700), then re-verifies on disk:
     regular-file type (lstat, not symlink), mode, SHA, bytes, row count,
     and an order/membership chain (every published line's SHA-256 equals
     the content hash of the unit at its expected kept ordinal, strictly
     increasing ordinals per split).
  5. Verifies split integrity on the published rows: group -> single split
     (zero cross-split leaks), distinct group count, membership exactly the
     complement of the exclusion set over all 25,100 ordinals.
  6. Writes the aggregate-only manifest JSON (raw UTF-8, O_EXCL, 0600) with
     all pins, the double-build proof, on-disk verification, split
     integrity, scope constraints from the ruling, and tool SHAs.

Verify mode (--verify-against DIR) re-runs the same double-build in a fresh
process, requires byte identity against the published files in DIR, re-verifies
them on disk, and files cross-process-verification.json into DIR (O_EXCL).

Scope (from the ruling): Stage-2 decision-row source manifest/pack
preparation only; NO tokenizer input, Stage-1 raw-LM data, external
DecisionBank shard expansion, OD-tainted rows, model training, GPU/pool
submits, shape probes, or OD eval. Binary pack/re-tokenization waits for
final vocab/reference-mask pins. Any byte/membership/split change requires
a new complete screen and separate lead ruling. OD remains eval-only.

Usage:
  python3 publish_p0_remaining.py --out-dir DIR
      Publish mode (hardening ruling c163e86d… findings 3+4): DIR must be
      ABSENT; the build completes in a fresh sibling staging directory
      (.<name>.staging-<pid>), all verification runs there, then the staging
      directory is atomically renamed to DIR. Failed staging directories are
      preserved in place with a gap report inside (disclosed policy).
  python3 publish_p0_remaining.py --verify-against DIR --report-out FILE
      Verify mode (finding 2): DIR is READ-ONLY (never written to; the
      existing seat data directory is refused); the fresh double-build is
      compared against DIR byte-for-byte and the report goes only to the
      explicit fresh FILE path.
"""
from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl1common as C
import screen_inputs as S
import p0_quarantine_build as Q

T0 = time.time()

EVIDENCE_ROOT = Path("/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1")
LEAD_VERIFY_DIR = Path("/home/carlid/dev/m5-rig/private/lead-verify-p0-quarantine-v1")
DEFAULT_ITEMS_DIR = Q.DEFAULT_ITEMS_DIR

SPLITS = tuple(sorted(S.P0_ITEMS_PINS))  # ('test', 'train', 'val') — cmd_p0 order

# ---- fail-closed pins ------------------------------------------------------
RULING_PIN = (
    Path("/home/carlid/dev/m5-rig/private/lead-newline-v1/P0-REMAINING-USE-RULING-2026-12-27.md"),
    "e14aa6006ea781fc5d229f4151b2c998323c5fec2292c2dd060899b01a3a41ad")
HARDENING_RULING_PIN = (
    Path("/home/carlid/dev/m5-rig/private/lead-newline-v1/P0-PUBLISH-HARDENING-RULING-2026-12-27.md"),
    "c163e86d75b5f8349e59e25579cd710ee9fbc0707fc649ab776cf4979cb77fb4")
QUARANTINE_REPORT_PIN = (
    EVIDENCE_ROOT / "p0-quarantine/p0-quarantine-report.json",
    "1c196a54299c3b5948447ce7326606d344a5643c2ecc373216c8935211c068b3")
EXCLUSIONS_PIN = (
    EVIDENCE_ROOT / "p0-quarantine/p0-quarantine-exclusions-private.jsonl",
    "52c51412471d0bf16140643c797de625b78515dfc80373fe95059fd9c235bb2d")
P0_VERIFY_REPORT_PIN = (
    EVIDENCE_ROOT / "p0-verify-report.json",
    "4d9d4a2769807e0c67ec6a3bb9ae28c0c5c77f90308edb9e1e8ee281ede3cab5")
AS_REPORTED_REPORT_PIN = (
    EVIDENCE_ROOT / "screen-p0-report.json",
    "62fb8a859057bc7629af3fc2f4e7b449b909f53212cb92882701f5dfe046c26f")
QUARANTINE_SCRIPT_PIN = (
    Path(__file__).resolve().parent / "p0_quarantine_build.py",
    "516a1727e04ca2a89174e3ec0a0e3895a01b1ece561c112f260a6593f4f3dd3e")
# Lead verification files the ruling relies on (SHAs cited in the ruling).
LEAD_VERIFY_PINS = {
    "verification-summary.json": "a4e5176fc2be00cf4d13c3996abdc9279db84f8e8a44fc6d9c9bf7e09c189f74",
    "input-sha-verification.json": "342c3ed2310118923f53c6f8c304762d381a2ac13e6dfb761917982d2adf9779",
    "check1-report-semantic-diff.json": "4f890f2807f760db386c300954e89ae9377103092f4221b2e314128731c89e22",
    "check2-rederivation.json": "beaaad59f5c0c26a26537ca127a9c27ea7e15fca2941f7bbffade205a101447f",
    "check3-materialization.json": "9f9d221f450a9be1642a0c3b3123d41d0add9ee739c1c129ae8a1f24cf3e2f96",
    "check4-screen.json": "38dfb41a3d5ae8b5ad32213293129ddb529127db3db645472d490bb3f4ce6a85",
}

# Ruling "Exact rows authorized" table (P0-REMAINING-USE-RULING-2026-12-27.md).
TARGETS = {
    "test": {"rows": 1861, "bytes": 1369406,
             "sha256": "099bfe8082601a7e3acc12fcf2cd92442f0f24b1c1366b8fb18ee63d91723934"},
    "train": {"rows": 12790, "bytes": 10678312,
              "sha256": "f9103e1e42629baa700e8387006f25299c5aa44d13704617c60159aa5e4e937c"},
    "val": {"rows": 1927, "bytes": 1369548,
            "sha256": "6f3aeb0c31b2dd1f8f22c462e16ee639f8af09a6986ee2200ea9109ec7e41b14"},
}
EXPECTED_TOTAL_UNITS = 25100
EXPECTED_EXCLUSIONS = 8522
EXPECTED_TAG_COUNTS = {"direct": 6869, "transitive_only": 42,
                       "insufficient_alpha_lt_24": 1883}
EXPECTED_DIRECT_INSUFFICIENT_OVERLAP = 272
EXPECTED_EXCLUDED_PER_SPLIT = {"test": 1146, "train": 6790, "val": 586}
EXPECTED_DISTINCT_GROUPS_REMAINING = 14936
OUT_FILENAMES = {split: f"remaining-{split}-items.jsonl" for split in SPLITS}
MANIFEST_FILENAME = "remaining-rows-manifest.json"
VERIFY_FILENAME = "cross-process-verification.json"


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
        "script": str(script),
        "script_sha256": C.sha_file(script),
        "common_module_sha256": C.sha_file(script.parent / "nl1common.py"),
        "screen_inputs_module_sha256": C.sha_file(script.parent / "screen_inputs.py"),
        "quarantine_script_sha256": C.sha_file(script.parent / "p0_quarantine_build.py"),
        "worktree": str(C.WT),
        "worktree_git": C.git_state(C.WT),
    }


def verify_pins(items_dir):
    """Fail-closed verification of the full authority/evidence chain.
    Hardening ruling c163e86d… finding 1: private data/evidence inputs get
    lstat type/mode closure (regular non-symlink, exact 0600) before
    reading; the source-code script pin gets the declared source-mode
    policy."""
    pins = {}
    C.verified_private_file(RULING_PIN[0], RULING_PIN[1],
                            "P0 remaining-use ruling", expect_mode=0o600)
    pins["ruling"] = {"path": str(RULING_PIN[0]), "sha256": RULING_PIN[1]}
    C.verified_private_file(HARDENING_RULING_PIN[0], HARDENING_RULING_PIN[1],
                            "P0 publish hardening ruling", expect_mode=0o600)
    pins["hardening_ruling"] = {"path": str(HARDENING_RULING_PIN[0]),
                                 "sha256": HARDENING_RULING_PIN[1]}
    for name, (path, sha) in (("quarantine_report", QUARANTINE_REPORT_PIN),
                              ("exclusions_record", EXCLUSIONS_PIN),
                              ("p0_verify_report", P0_VERIFY_REPORT_PIN),
                              ("as_reported_screen_report", AS_REPORTED_REPORT_PIN)):
        C.verified_private_file(path, sha, name, expect_mode=0o600)
        pins[name] = {"path": str(path), "sha256": sha}
    C.verified_source_file(QUARANTINE_SCRIPT_PIN[0], QUARANTINE_SCRIPT_PIN[1],
                           "quarantine_script")
    pins["quarantine_script"] = {"path": str(QUARANTINE_SCRIPT_PIN[0]),
                                 "sha256": QUARANTINE_SCRIPT_PIN[1],
                                 "mode_policy": "source: regular non-symlink, not group/other-writable"}
    C.verified_private_file(S.P0_SOURCE_DATA_MANIFEST[0], S.P0_SOURCE_DATA_MANIFEST[1],
                            "p0 source_data_manifest", expect_mode=0o600)
    pins["source_data_manifest"] = {"path": str(S.P0_SOURCE_DATA_MANIFEST[0]),
                                    "sha256": S.P0_SOURCE_DATA_MANIFEST[1]}
    items = {}
    for split, (fname, sha) in sorted(S.P0_ITEMS_PINS.items()):
        path = items_dir / fname
        C.verified_private_file(path, sha, f"p0 {split} items", expect_mode=0o600)
        items[split] = {"path": str(path), "sha256": sha,
                        "bytes": path.stat().st_size, "mode": C.mode_of(path)}
    pins["items_files"] = items
    lead_verify = {}
    for fname, sha in sorted(LEAD_VERIFY_PINS.items()):
        path = LEAD_VERIFY_DIR / fname
        C.verified_private_file(path, sha, f"lead verification {fname}",
                                expect_mode=0o600)
        lead_verify[fname] = {"path": str(path), "sha256": sha}
    pins["lead_verification_files"] = lead_verify
    return pins


def read_exclusions(path, expect_mode=0o600):
    """Read an exclusions record; return entries + aggregate checks.
    Hardening ruling finding 1: lstat type/mode closure before reading."""
    C.require_private_file_meta(path, "exclusions record", expect_mode=expect_mode)
    entries = []
    with open(path, "rb") as handle:
        for line in handle:
            if line.strip():
                entries.append(json.loads(line))
    excl_set = {e["unit_ordinal"] for e in entries}
    C.require(len(excl_set) == len(entries), "duplicate ordinals in exclusions")
    tag_counts = Counter()
    double_tagged = 0
    per_split = Counter()
    for e in entries:
        per_split[e["split"]] += 1
        cats = e["categories"]
        for c in cats:
            tag_counts[c] += 1
        if "direct" in cats and "insufficient_alpha_lt_24" in cats:
            double_tagged += 1
    C.require(len(entries) == EXPECTED_EXCLUSIONS,
              f"exclusion entries {len(entries)} != {EXPECTED_EXCLUSIONS}")
    C.require(dict(tag_counts) == EXPECTED_TAG_COUNTS,
              f"exclusion tag counts {dict(tag_counts)} != {EXPECTED_TAG_COUNTS}")
    C.require(double_tagged == EXPECTED_DIRECT_INSUFFICIENT_OVERLAP,
              f"direct+insufficient overlap {double_tagged} != "
              f"{EXPECTED_DIRECT_INSUFFICIENT_OVERLAP}")
    C.require(len(entries) == (EXPECTED_TAG_COUNTS["direct"]
                               + EXPECTED_TAG_COUNTS["transitive_only"]
                               + EXPECTED_TAG_COUNTS["insufficient_alpha_lt_24"]
                               - EXPECTED_DIRECT_INSUFFICIENT_OVERLAP),
              "exclusion arithmetic 6869+42+1883-272 != 8522")
    C.require(dict(per_split) == EXPECTED_EXCLUDED_PER_SPLIT,
              f"excluded per split {dict(per_split)} != {EXPECTED_EXCLUDED_PER_SPLIT}")
    return entries, excl_set, {"tag_counts": dict(tag_counts),
                               "direct_insufficient_overlap": double_tagged,
                               "per_split": dict(per_split)}


def load_units_light(items_dir, pins=None):
    """Load units in EXACT cmd_p0 order (sorted splits = test, train, val;
    non-blank binary lines; ordinal = global index; content_hash = sha256 of
    the raw line including trailing LF). No screen computation."""
    pins = pins if pins is not None else S.P0_ITEMS_PINS
    units = []
    for split, (fname, sha) in sorted(pins.items()):
        path = items_dir / fname
        C.verified_private_file(path, sha, f"p0 {split} items", expect_mode=0o600)
        total_lines = 0
        nonblank = 0
        with open(path, "rb") as handle:
            for line in handle:
                total_lines += 1
                if not line.strip():
                    continue
                nonblank += 1
                row = json.loads(line)
                units.append({"ordinal": len(units), "split": split, "raw": line,
                              "content_hash": C.sha_bytes(line),
                              "group": str(row.get("group"))})
        C.require(total_lines == nonblank,
                  f"{split}: blank lines present (ordinal semantics would diverge)")
    C.require(len(units) == EXPECTED_TOTAL_UNITS,
              f"units {len(units)} != {EXPECTED_TOTAL_UNITS}")
    return units


def path_a_materialize(units, excl_set):
    """Path A: filter loaded units (ordinal order) by the pinned exclusion
    set; concatenate kept raw lines per split in original order."""
    splits = sorted({u["split"] for u in units})
    bufs = {split: [] for split in splits}
    kept = {split: [] for split in splits}
    for u in units:
        if u["ordinal"] in excl_set:
            continue
        bufs[u["split"]].append(u["raw"])
        kept[u["split"]].append(u["ordinal"])
    return ({split: b"".join(bufs[split]) for split in splits}, kept)


def materialize_fresh(items_dir, excl_set, pins=None, expected_total=None):
    """Path B materialization: fresh re-read of the pinned items files with
    ordinals re-derived by independent counting (same cmd_p0 order)."""
    pins = pins if pins is not None else S.P0_ITEMS_PINS
    expected_total = expected_total if expected_total is not None else EXPECTED_TOTAL_UNITS
    bufs = {split: [] for split in sorted(pins)}
    kept = {split: [] for split in sorted(pins)}
    ordinal = 0
    for split, (fname, sha) in sorted(pins.items()):
        path = items_dir / fname
        C.verified_private_file(path, sha, f"p0 {split} items (fresh re-read)",
                                expect_mode=0o600)
        with open(path, "rb") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if ordinal not in excl_set:
                    bufs[split].append(line)
                    kept[split].append(ordinal)
                ordinal += 1
    C.require(ordinal == expected_total,
              f"fresh ordinal count {ordinal} != {expected_total}")
    return ({split: b"".join(bufs[split]) for split in bufs}, kept, ordinal)


def path_b_rederive_exclusions():
    """Path B membership: fresh subprocess re-run of the PINNED quarantine
    build; it must reproduce the exclusions record byte-identically.
    Hardening ruling: the subprocess gets a FRESH absent output directory
    (the new canonical quarantine build rejects pre-existing dirs)."""
    script, script_sha = QUARANTINE_SCRIPT_PIN
    C.verified_source_file(script, script_sha, "pinned quarantine build script")
    with tempfile.TemporaryDirectory(prefix="p0-remaining-pathB-") as tmp:
        qout = Path(tmp) / "qout"  # fresh absent dir for the canonical build
        run = subprocess.run(
            [sys.executable, str(script), "--out-dir", str(qout)],
            capture_output=True, text=True, cwd=str(C.WT))
        C.require(run.returncode == 0,
                  "path B quarantine re-run failed: "
                  f"{run.stdout[-300:]} {run.stderr[-300:]}")
        reproduced = qout / "p0-quarantine-exclusions-private.jsonl"
        C.verified_private_file(reproduced, EXCLUSIONS_PIN[1],
                                "path B reproduced exclusions record",
                                expect_mode=0o600)
        entries_b, excl_set_b, _ = read_exclusions(reproduced)
        stage_line = [l for l in run.stdout.split("\n") if l.startswith("STAGE")]
        return excl_set_b, {"script_sha256": script_sha,
                            "reproduced_exclusions_sha256": EXCLUSIONS_PIN[1],
                            "exit_code": run.returncode,
                            "stage_line": stage_line[-1] if stage_line else None}


def check_targets_against_quarantine_report():
    """Fail-closed cross-check: ruling targets == seat quarantine report's
    recorded materialization targets."""
    qreport = json.loads(QUARANTINE_REPORT_PIN[0].read_text(encoding="utf-8"))
    files = qreport["remaining_bytes_double_build"]["files"]
    for split in SPLITS:
        rec = files[split]
        C.require(rec["sha256_materialization_target"] == TARGETS[split]["sha256"],
                  f"{split}: ruling target sha != quarantine report target")
        C.require(rec["rows"] == TARGETS[split]["rows"]
                  and rec["bytes"] == TARGETS[split]["bytes"],
                  f"{split}: ruling target rows/bytes != quarantine report")
    C.require(qreport["quarantine_accounting"]["remaining_total"]
              == sum(TARGETS[s]["rows"] for s in SPLITS),
              "quarantine report remaining total != ruling total")
    return {"quarantine_report_remaining_total":
            qreport["quarantine_accounting"]["remaining_total"],
            "targets_match_quarantine_report": True}


def verify_published_file(path, split, target, units, kept_ordinals):
    """On-disk verification of one published remaining-row file: regular
    file (lstat, not symlink), mode 0600, SHA/bytes/rows vs the ruling
    target, and the order/membership chain (each line's sha256 equals the
    content hash of the unit at its expected kept ordinal)."""
    path = Path(path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise C.PinFailure(f"published file absent: {path}")
    C.require(stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode),
              f"{path} is not a regular file")
    C.require(stat.S_IMODE(st.st_mode) == 0o600,
              f"{path} mode {oct(stat.S_IMODE(st.st_mode))} != 0600")
    C.require(C.sha_file(path) == target["sha256"],
              f"{path} sha != ruling target")
    C.require(path.stat().st_size == target["bytes"],
              f"{path} bytes != ruling target")
    lines = []
    with open(path, "rb") as handle:
        for line in handle:
            if line.strip():
                lines.append(line)
    C.require(len(lines) == target["rows"],
              f"{path} rows {len(lines)} != {target['rows']}")
    C.require(len(lines) == len(kept_ordinals),
              f"{path} row count != kept ordinal count")
    for j, line in enumerate(lines):
        ordinal = kept_ordinals[j]
        C.require(C.sha_bytes(line) == units[ordinal]["content_hash"],
                  f"{path} line {j} content hash != unit {ordinal} (order chain)")
        C.require(units[ordinal]["split"] == split,
                  f"{path} line {j} unit {ordinal} split mismatch")
    ordinals = kept_ordinals
    C.require(all(ordinals[i] < ordinals[i + 1] for i in range(len(ordinals) - 1)),
              f"{path} kept ordinals not strictly increasing (order)")
    return {"path": str(path), "sha256": target["sha256"],
            "bytes": target["bytes"], "rows": target["rows"],
            "mode": C.mode_of(path), "type": "regular_file",
            "order_chain_verified": True,
            "kept_ordinals_strictly_increasing": True}


def published_group_census(out_dir):
    """Group -> split census over the published rows (aggregate only)."""
    published = []
    for split in SPLITS:
        with open(out_dir / OUT_FILENAMES[split], "rb") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                published.append({"group": str(row.get("group")), "split": split})
    leaks, distinct = Q.group_leak_census(published)
    C.require(leaks == 0, f"published group cross-split leaks: {leaks}")
    C.require(distinct == EXPECTED_DISTINCT_GROUPS_REMAINING,
              f"published distinct groups {distinct} != "
              f"{EXPECTED_DISTINCT_GROUPS_REMAINING}")
    return {"group_cross_split_leaks": leaks, "distinct_groups": distinct,
            "rows": len(published)}


def build_double(items_dir):
    """Run the full double-build; return all artifacts for reporting."""
    # membership source A: pinned exclusions record
    _, excl_set_a, excl_stats = read_exclusions(EXCLUSIONS_PIN[0])
    # membership source B: fresh subprocess re-derivation (pinned script)
    excl_set_b, path_b_info = path_b_rederive_exclusions()
    C.require(excl_set_a == excl_set_b,
              "path A/B exclusion membership symmetric difference nonzero")
    # materialization path A: loaded units in ordinal order
    units = load_units_light(items_dir)
    bytes_a, kept_a = path_a_materialize(units, excl_set_a)
    # materialization path B: fresh re-read, independently counted ordinals
    bytes_b, kept_b, total_b = materialize_fresh(items_dir, excl_set_b)
    C.require(total_b == EXPECTED_TOTAL_UNITS, "path B ordinal total mismatch")
    C.require(kept_a == kept_b, "path A/B kept ordinal sets differ")
    # membership completeness over all ordinals
    kept_all = set()
    for split in SPLITS:
        kept_all.update(kept_a[split])
    C.require(kept_all.isdisjoint(excl_set_a), "kept/excluded overlap nonzero")
    C.require(kept_all | excl_set_a == set(range(EXPECTED_TOTAL_UNITS)),
              "kept+excluded != all 25100 ordinals")
    # byte identity between paths and vs ruling targets
    per_split = {}
    for split in SPLITS:
        C.require(bytes_a[split] == bytes_b[split],
                  f"{split}: path A/B byte identity failed")
        sha = C.sha_bytes(bytes_a[split])
        C.require(sha == TARGETS[split]["sha256"],
                  f"{split}: double-build sha {sha} != ruling target")
        C.require(len(bytes_a[split]) == TARGETS[split]["bytes"],
                  f"{split}: double-build bytes != ruling target")
        per_split[split] = {
            "path_a_sha256": C.sha_bytes(bytes_a[split]),
            "path_b_sha256": C.sha_bytes(bytes_b[split]),
            "byte_identity": True,
            "target_sha256": TARGETS[split]["sha256"],
            "target_equality": True,
            "rows": TARGETS[split]["rows"],
            "bytes": TARGETS[split]["bytes"],
        }
    return {"units": units, "excl_set": excl_set_a, "excl_stats": excl_stats,
            "kept": kept_a, "bytes": bytes_a, "per_split": per_split,
            "path_b_info": path_b_info}


def _require_real_dir(path, what, expect_mode=0o700):
    """lstat-based real-directory check (no symlink following)."""
    path = Path(path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise C.PinFailure(f"{what} absent: {path}")
    C.require(not stat.S_ISLNK(st.st_mode), f"{what} is a symlink: {path}")
    C.require(stat.S_ISDIR(st.st_mode), f"{what} is not a directory: {path}")
    C.require(stat.S_IMODE(st.st_mode) == expect_mode,
              f"{what} mode {oct(stat.S_IMODE(st.st_mode))} != "
              f"{oct(expect_mode)}: {path}")
    return st


def _safe_report_path(path, what):
    """Explicit FRESH report path (hardening ruling c163e86d… finding 2):
    parent must be an existing real non-symlink directory with no symlink
    ancestors; the report file itself must be absent (O_EXCL write later).
    Reports never go into a verify target tree."""
    path = Path(path)
    parent = path.parent
    try:
        st = os.lstat(parent)
    except FileNotFoundError:
        raise C.PinFailure(f"{what}: report parent dir absent: {parent}")
    C.require(not stat.S_ISLNK(st.st_mode),
              f"{what}: report parent is a symlink: {parent}")
    C.require(stat.S_ISDIR(st.st_mode),
              f"{what}: report parent is not a directory: {parent}")
    C.check_no_symlink_ancestors(parent, what)
    try:
        os.lstat(path)
        raise C.PinFailure(f"{what}: report path already exists: {path}")
    except FileNotFoundError:
        pass
    return path


def snapshot_tree(root):
    """Snapshot a directory tree (relative path -> type/mode/sha256) for
    read-only immutability proofs (hardening ruling finding 2 tests)."""
    root = Path(root)
    snap = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in sorted(dirnames) + sorted(filenames):
            p = Path(dirpath) / name
            st = os.lstat(p)
            rel = str(p.relative_to(root))
            if stat.S_ISLNK(st.st_mode):
                snap[rel] = {"type": "symlink",
                             "mode": oct(stat.S_IMODE(st.st_mode))}
            elif stat.S_ISDIR(st.st_mode):
                snap[rel + "/"] = {"type": "dir",
                                   "mode": oct(stat.S_IMODE(st.st_mode))}
            elif stat.S_ISREG(st.st_mode):
                snap[rel] = {"type": "regular",
                             "mode": oct(stat.S_IMODE(st.st_mode)),
                             "sha256": C.sha_file(p)}
            else:
                snap[rel] = {"type": "other",
                             "mode": oct(stat.S_IMODE(st.st_mode))}
    return snap


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items-dir", type=Path, default=DEFAULT_ITEMS_DIR)
    parser.add_argument("--out-dir", type=Path,
                        help="publish mode: FINAL directory (must be absent; "
                             "staging + atomic rename)")
    parser.add_argument("--verify-against", type=Path,
                        help="verify mode: READ-ONLY target tree")
    parser.add_argument("--report-out", type=Path,
                        help="verify mode: explicit FRESH report file path "
                             "(reports never go into the verify target)")
    args = parser.parse_args(argv)
    C.require(bool(args.out_dir) != bool(args.verify_against),
              "exactly one of --out-dir / --verify-against required")
    verify_mode = bool(args.verify_against)
    if verify_mode:
        C.require(args.report_out,
                  "verify mode requires --report-out FILE (reports never go "
                  "into the verify target tree)")
    report = {"schema": "nl1-stage0-p0-remaining-manifest-v1",
              "aggregate_only": True,
              "raw_rows_in_reports": False,
              "od_reference_role": "eval_only_never_training_input",
              "status": "ERROR__NOT_A_VERDICT"}
    state = {"staging": None, "report_out": None, "report_written": False}
    try:
        pins = verify_pins(args.items_dir)
        target_check = check_targets_against_quarantine_report()
        verify_target = None
        report_path = None
        if verify_mode:
            # ---- verify mode setup BEFORE the build so gap reports always
            # have their explicit fresh destination (finding 2) ----
            verify_target = Path(args.verify_against)
            seat_data = (EVIDENCE_ROOT / "p0-remaining-data").resolve()
            C.require(Path(verify_target).resolve() != seat_data,
                      "verify target must not be the existing seat data "
                      "directory (hardening ruling: never point verification "
                      "there)")
            _require_real_dir(verify_target, "verify target", expect_mode=0o700)
            C.check_no_symlink_ancestors(verify_target, "verify target")
            report_path = _safe_report_path(args.report_out,
                                            "verification report")
            state["report_out"] = report_path
        build = build_double(args.items_dir)

        if verify_mode:
            # ---- verify mode: target tree is READ-ONLY (finding 2) ----
            target = verify_target
            published = {}
            for split in SPLITS:
                path = target / OUT_FILENAMES[split]
                published[split] = verify_published_file(
                    path, split, TARGETS[split], build["units"],
                    build["kept"][split])
                with open(path, "rb") as handle:
                    on_disk = handle.read()
                C.require(on_disk == build["bytes"][split],
                          f"{split}: fresh double-build bytes != published "
                          f"file (cross-process byte identity failed)")
            census = published_group_census(target)
            verification = {
                "schema": "nl1-stage0-p0-remaining-cross-process-verification-v1",
                "aggregate_only": True,
                "status": "PASS__CROSS_PROCESS_BYTE_IDENTITY_TO_TARGETS",
                "generated_utc": now_utc(),
                "elapsed_s": round(time.time() - T0, 1),
                "peak_rss_bytes": peak_rss_bytes(),
                "ruling": pins["ruling"],
                "hardening_ruling": pins["hardening_ruling"],
                "verify_target_read_only": True,
                "report_path": str(report_path),
                "method": ("fresh process re-ran the full double-build (path A: "
                           "pinned exclusions record + loaded units; path B: "
                           "subprocess re-run of the pinned quarantine build + "
                           "fresh re-read) and compared against the published "
                           "files byte-for-byte; the target tree was not "
                           "written to"),
                "fresh_double_build_per_split": build["per_split"],
                "path_b_rederivation": build["path_b_info"],
                "published_files_on_disk": published,
                "cross_process_byte_identity_per_split": True,
                "target_equality_per_split": True,
                "published_group_census": census,
                "pins_verified": pins,
                "tool": tool_record(),
            }
            sha = C.write_json_exclusive(report_path, verification)
            state["report_written"] = True
            print("STAGE", C.dumps({
                "stage": "p0-remaining-verify-done",
                "status": verification["status"],
                "verification_sha256": sha,
                "report_path": str(report_path),
                "published": {s: published[s]["sha256"] for s in SPLITS}}))
            return 0

        # ---- publish mode: staging + atomic rename (findings 3+4) ----
        final = Path(args.out_dir)
        try:
            os.lstat(final)
            raise C.PinFailure(f"publish final directory already exists: {final}")
        except FileNotFoundError:
            pass
        C.check_no_symlink_ancestors(final.parent, "publish out dir")
        staging = final.parent / f".{final.name}.staging-{os.getpid()}"
        C.safe_fresh_output_dir(staging, "publish staging dir")
        state["staging"] = staging
        # write the three row files into STAGING (O_EXCL, 0600, regular)
        for split in SPLITS:
            C.write_exclusive(staging / OUT_FILENAMES[split],
                              build["bytes"][split])
        # complete verification in staging BEFORE atomic publication
        published = {}
        for split in SPLITS:
            info = verify_published_file(
                staging / OUT_FILENAMES[split], split, TARGETS[split],
                build["units"], build["kept"][split])
            info["staged_path_verified"] = info.pop("path")
            info["path"] = str(final / OUT_FILENAMES[split])
            published[split] = info
        census = published_group_census(staging)
        manifest = {
            "schema": "nl1-stage0-p0-remaining-manifest-v1",
            "aggregate_only": True,
            "raw_rows_in_this_manifest": False,
            "raw_rows_location": ("private data area (final directory), regular "
                                  "files, 0600; NOT in aggregate evidence reports"),
            "od_reference_role": "eval_only_never_training_input",
            "status": "PASS__PERSISTENT_DOUBLE_BUILD_BYTE_IDENTITY_TO_RULING_TARGETS",
            "generated_utc": now_utc(),
            "elapsed_s": round(time.time() - T0, 1),
            "peak_rss_bytes": peak_rss_bytes(),
            "authority": {
                "ruling": pins["ruling"],
                "hardening_ruling": pins["hardening_ruling"],
                "ruling_scope": ("Stage-2 decision-row source manifest/pack "
                                 "preparation only; re-tokenization only after "
                                 "final vocab/reference-mask pins exist"),
                "lead_verification_relies_on": pins["lead_verification_files"],
            },
            "pins_verified": pins,
            "authorized_rows": {
                "source": "P0-REMAINING-USE-RULING-2026-12-27.md exact-rows table",
                "targets": {s: TARGETS[s] for s in SPLITS},
                "total_rows": sum(TARGETS[s]["rows"] for s in SPLITS),
                "cross_check": target_check,
            },
            "exclusion_set": {
                "path": pins["exclusions_record"]["path"],
                "sha256": pins["exclusions_record"]["sha256"],
                "entries": EXPECTED_EXCLUSIONS,
                **build["excl_stats"],
                "arithmetic": "6869 direct + 42 transitive-only + 1883 insufficient - 272 overlap = 8522",
            },
            "double_build": {
                "method": ("two independent paths: (A) pinned exclusions record "
                           "+ loaded units in exact cmd_p0 ordinal order; "
                           "(B) fresh subprocess re-run of the pinned quarantine "
                           "build (must reproduce the exclusions record "
                           "byte-identically) + fresh re-read with independently "
                           "counted ordinals"),
                "path_b_rederivation": build["path_b_info"],
                "membership_symmetric_difference": 0,
                "per_split": build["per_split"],
                "byte_identity_per_split": True,
                "target_equality_per_split": True,
            },
            "publication": {
                "mode": "fresh staging directory + complete verification + "
                        "atomic os.rename to a previously absent final directory",
                "staging_dir": str(staging),
                "final_dir": str(final),
                "final_dir_previously_absent": True,
                "failed_staging_policy": ("failed staging directories are "
                                          "PRESERVED in place (sibling "
                                          ".<name>.staging-<pid>) with a gap "
                                          "report inside; never deleted or "
                                          "overwritten"),
            },
            "published_files": published,
            "split_integrity": {
                "original_split_order_preserved": True,
                "order_chain_verified": ("every published line sha256 equals the "
                                         "content hash of the unit at its kept "
                                         "ordinal; ordinals strictly increasing"),
                "membership": ("kept ordinals exactly the complement of the "
                               "8522-exclusion set over all 25100 ordinals"),
                **census,
                "whole_group_component_assignment": ("preserved: rows only "
                                                     "removed (whole screen "
                                                     "components), never moved "
                                                     "between splits"),
            },
            "scope_constraints": {
                "permitted": ("deterministic Stage-2 decision-row source "
                              "manifest/pack preparation; re-tokenization only "
                              "after final vocab/reference-mask pins exist"),
                "not_authorized": ("tokenizer training input, Stage-1 raw-LM "
                                   "data, external DecisionBank shard expansion, "
                                   "OD-tainted rows, model training, GPU/pool "
                                   "submits, shape probes, OD eval"),
                "binaries": "wait for final vocab/reference-mask pins",
                "change_control": ("any byte/membership/split change requires a "
                                   "new complete screen and separate lead ruling"),
                "od": "eval-only; score.py untouched",
            },
            "residual_limitations": [
                ("bottom-16/df-cap transitive-closure heuristic remains a "
                 "disclosed residual limitation, not an all-pairs proof "
                 "(ruling text)"),
            ],
            "tool": tool_record(),
        }
        manifest_sha = C.write_json_exclusive(staging / MANIFEST_FILENAME,
                                             manifest)
        # atomic publication to the previously absent final directory
        C.atomic_publish_dir(staging, final, "publish")
        state["staging"] = None  # renamed away
        # post-rename verification of the final directory
        post = {}
        for split in SPLITS:
            p = final / OUT_FILENAMES[split]
            st = os.lstat(p)
            C.require(stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode),
                      f"post-rename {p} is not a regular file")
            C.require(stat.S_IMODE(st.st_mode) == 0o600,
                      f"post-rename {p} mode != 0600")
            C.require(C.sha_file(p) == TARGETS[split]["sha256"],
                      f"post-rename {p} sha != target")
            post[split] = {"sha256": TARGETS[split]["sha256"],
                           "mode": C.mode_of(p), "type": "regular_file"}
        C.require(C.sha_file(final / MANIFEST_FILENAME) == manifest_sha,
                  "post-rename manifest sha mismatch")
        _require_real_dir(final, "published final dir", expect_mode=0o700)
        print("STAGE", C.dumps({
            "stage": "p0-remaining-publish-done",
            "status": manifest["status"],
            "manifest_sha256": manifest_sha,
            "final_dir": str(final),
            "post_rename_verified": post,
            "files": {s: published[s]["sha256"] for s in SPLITS},
            "rows": {s: published[s]["rows"] for s in SPLITS}}))
        return 0
    except C.PinFailure as exc:
        report["status"] = "GAP__PRECONDITION_FAILED"
        report["error"] = str(exc)
        report["generated_utc"] = now_utc()
        report["tool"] = tool_record()
        gap_sha = None
        gap_location = None
        if verify_mode:
            # finding 2: never write into the verify target; the gap report
            # goes only to the explicit fresh report path.
            if state["report_out"] is not None and not state["report_written"]:
                try:
                    gap_sha = C.write_json_exclusive(state["report_out"], report)
                    gap_location = str(state["report_out"])
                    state["report_written"] = True
                except Exception:
                    gap_sha = None
        else:
            # finding 4 disclosed policy: a failed staging directory is
            # PRESERVED in place (never deleted or overwritten) and disclosed.
            staging = state["staging"]
            if staging is not None and Path(staging).is_dir():
                try:
                    gap_path = Path(staging) / "publish-gap-report.json"
                    gap_sha = C.write_json_exclusive(gap_path, report)
                    gap_location = str(gap_path)
                except Exception:
                    gap_sha = None
        print("STAGE", C.dumps({
            "stage": "p0-remaining-gap",
            "mode": "verify" if verify_mode else "publish",
            "error": str(exc),
            "gap_report": gap_location,
            "gap_report_sha256": gap_sha,
            "staging_preserved": bool(state["staging"])}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
