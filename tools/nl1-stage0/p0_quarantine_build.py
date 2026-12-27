#!/usr/bin/env python3
"""NL1 Stage-0 P0-25100 deterministic quarantine build (CPU-only).

Seat pod-nl-data-pmc. Authority: private/lead-newline-v1/PLAN.md
(sha256 2704e130…) + DATA-RULING-2026-12-27.md (sha256 6b1255de…), P0 section:
the short-field width waiver is REJECTED; P0 may continue only through this
new deterministic quarantine build.

What this build does (fail-closed, aggregate-only):
  1. Re-verifies every pin: P0 items files (3 SHAs), source_data_manifest,
     the as-reported screen report + its flagged record, the p0-verify
     report (license/provenance chain anchor), the OD reference, the pinned
     screen modules, the ruling and plan files.
  2. Re-derives the as-reported screen EXACTLY (empty_norm_fix=False,
     closure params of commit 73068a8: sizes=None, df_cap=200,
     max_pairs=2,000,000, cache_max_units=20000, max_jaccard_evals=1,000,000)
     and cross-checks every result-neutral statistic against the pinned
     as-reported report, including exact equality of the flagged ordinal set
     with the pinned flagged record. Any mismatch = GAP, stop.
  3. Computes the quarantine set Q = every unit whose as-reported closure
     component contains any direct / transitive-only / insufficient-evidence
     (alpha<24) unit (whole-component quarantine for all three categories —
     a superset of the ruling's literal minimum, with exact unique-yield
     accounting under BOTH readings).
  4. Verifies split integrity on the remaining rows: group_id -> single
     split (zero leaks), quarantine is component-whole, and censuses
     screen-component cross-split structure (full set and remaining).
  5. Double-builds the exact remaining bytes in-process via two independent
     code paths (loaded-unit order vs fresh re-read with re-derived
     ordinals), requires byte identity per split, and records the per-split
     SHAs/bytes/row counts as materialization verification targets. NO raw
     row bytes are persisted (mission: no emission of raw OD or third-party
     rows; reports and private records are metadata-only).
  6. Re-runs the complete six-channel + transitive screen with the
     degenerate empty-normalization fix applied uniformly on BOTH sides
     (OD index and candidate), with the current fail-closed closure defaults
     (sizes ON, df_cap 200, cache 1200, jaccard-eval cap 400,000 — trip =
     GAP), plus positive controls (run_positive_controls with
     empty_norm_fix=True and run_empty_norm_fix_controls).
  7. Emits aggregate censuses on the remaining raw lines (G10 namespace
     controls U+0001/U+0002/U+0003, U+2028/U+2029, lone surrogates,
     non-ASCII raw bytes, JSON \\u escapes) and discloses residual
     limitations (bottom-16/df-cap closure heuristic is not an all-pairs
     proof).

Outputs (new immutable paths, 0700 dir / 0600 files, O_EXCL writes):
  <out-dir>/p0-quarantine-exclusions-private.jsonl  (ordinals+categories only)
  <out-dir>/p0-quarantine-report.json               (aggregate-only report)

Verdict convention (fail-closed, prior art): any direct or transitive match
in the re-screen -> BLOCKED__STOP_FOR_LEAD_RULING; insufficient/unreadable/
incomplete or any cross-check failure or surviving cross-split screen
component -> REVIEW_REQUIRED__STOP_FOR_LEAD_RULING (or GAP); else
PASS__OD_DISJOINT_SCREEN_ONLY_NO_USE_AUTHORIZED. Exit 0 only on PASS with
all cross-checks green. P0 remains STOP until lead verifies; no
re-tokenization, no pack, no training.

Usage: python3 p0_quarantine_build.py --items-dir D --out-dir DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl1common as C
import screen_inputs as S  # verbatim p0_content_fields / P0_ITEMS_PINS / scan semantics

T0 = time.time()

EVIDENCE_ROOT = Path("/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1")
DEFAULT_ITEMS_DIR = Path(
    "/home/carlid/dev/m5-rig/private/pod-corpora-data-mix-scale05-preflight-20261224/p0")

# Fail-closed pins (all verified before any use).
AS_REPORTED_REPORT_PIN = (
    EVIDENCE_ROOT / "screen-p0-report.json",
    "62fb8a859057bc7629af3fc2f4e7b449b909f53212cb92882701f5dfe046c26f")
FLAGGED_RECORD_PIN = (
    EVIDENCE_ROOT / "flagged-units-p0-private.jsonl",
    "a721e7d0ca45cae7fa89858ca31fad659cec62ad8f3f2e65f75d93d2c03d82b6")
P0_VERIFY_REPORT_PIN = (
    EVIDENCE_ROOT / "p0-verify-report.json",
    "4d9d4a2769807e0c67ec6a3bb9ae28c0c5c77f90308edb9e1e8ee281ede3cab5")
RULING_PIN = (
    Path("/home/carlid/dev/m5-rig/private/lead-newline-v1/DATA-RULING-2026-12-27.md"),
    "6b1255de6a5a082f0573ddf0862e9d7e06e436ece2ce354633967a21a1a17e75")
PLAN_PIN = (
    Path("/home/carlid/dev/m5-rig/private/lead-newline-v1/PLAN.md"),
    "2704e13026d5f268d204c681d1344c1953881932d16c755249b5a724e37414e0")

# As-reported closure parameters (commit 73068a8 semantics, see module
# docstring): reproduced exactly via current closure_clusters with
# sizes=None (size filter off), an unbounded-in-practice cache
# (20000 > 13,429 cached units in the as-reported run, so no eviction),
# and a jaccard-eval cap above the as-reported 474,784 evaluations.
SIZES_ON = "on"
AS_REPORTED_CLOSURE_PARAMS = {
    "sizes": None,
    "df_cap": C.SKETCH_DF_CAP,
    "max_pairs": C.MAX_CANDIDATE_PAIRS,
    "cache_max_units": 20000,
    "max_jaccard_evals": 1_000_000,
}
# Current fail-closed closure defaults for the fixed re-screen.
RESCREEN_CLOSURE_PARAMS = {
    "sizes": SIZES_ON,
    "df_cap": C.SKETCH_DF_CAP,
    "max_pairs": C.MAX_CANDIDATE_PAIRS,
    "cache_max_units": 1200,
    "max_jaccard_evals": 400000,
}
CLOSURE_PARAM_DISPLAY = {
    "sizes": {None: "None (size filter off)",
              SIZES_ON: "on (per-unit distinct shingle counts)"},
}

# Closure stat keys compared for exact equality against the as-reported
# report (result-neutral under the old->new code delta; see
# DISCLOSED_STAT_DIFFERENCES).
CLOSURE_CROSS_CHECK_KEYS = (
    "candidate_pairs", "candidate_pairs_truncated", "df_cap", "max_pairs_cap",
    "jaccard_threshold", "exact_dup_clusters", "exact_dup_edges",
    "near_dup_edges", "sketch_values_indexed", "sketch_values_skipped_df_cap",
    "cluster_count", "largest_cluster_units", "multi_unit_clusters",
)
DISCLOSED_STAT_DIFFERENCES = {
    "candidate_pairs_evaluated": (
        "as-reported code (73068a8) incremented the evaluated counter before "
        "the already-connected skip; current code increments after it. The "
        "union-find partition, near_dup_edges, and all cluster statistics are "
        "identical; only this counter's semantics differ."),
    "units_with_cached_shingles": (
        "as-reported reported final cache size (unbounded cache); current "
        "code reports peak cache size with a bounded cache. With "
        "cache_max_units=20000 no eviction occurs, so peak == final."),
}

G10_CONTROLS = ("\u0001", "\u0002", "\u0003")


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
        "worktree": str(C.WT),
        "worktree_git": C.git_state(C.WT),
        "pinned_module_sha256": dict(C.MODULE_SHA256),
    }


def scan_unit_kw(fields, measure, external, od, empty_norm_fix):
    """Mirror of screen_inputs.scan_unit (byte-identical channel semantics)
    with the empty_norm_fix kwarg threaded through match_fields."""
    matches, alpha = C.match_fields(fields, measure, external, od,
                                    empty_norm_fix=empty_norm_fix)
    stream = "\n".join(fields)
    tokens = measure.tokenize(stream)
    u64s = set()
    for _hex, u64 in C.shingle_pairs(tokens, measure):
        u64s.add(u64)
    return matches, alpha, u64s


def row_census_flags(row, raw_line):
    """Aggregate census flags for one source row (booleans only)."""
    texts = list(C.text_values(row))
    flags = {"non_ascii_raw_bytes": any(b > 0x7F for b in raw_line),
             "json_u_escape_in_raw_line": b"\\u" in raw_line,
             "lone_surrogate": False}
    for ch_name, ch in (("u0001", "\u0001"), ("u0002", "\u0002"),
                        ("u0003", "\u0003"), ("u2028", "\u2028"),
                        ("u2029", "\u2029")):
        flags[ch_name] = any(ch in t for t in texts)
    flags["lone_surrogate"] = any(
        0xD800 <= ord(c) <= 0xDFFF for t in texts for c in t)
    return flags


def load_units(items_dir, measure, external, od, empty_norm_fix):
    """EXACT cmd_p0 unit construction (screen_inputs.py): splits in
    sorted(P0_ITEMS_PINS) order (test, train, val), non-blank binary lines
    in file order, unit ordinal = global index, content_hash = sha256 of the
    raw line bytes including the trailing LF. Rows are NOT retained (only
    the group id and aggregate census flags) — no raw row persistence."""
    units = []
    for split, (fname, sha) in sorted(S.P0_ITEMS_PINS.items()):
        path = items_dir / fname
        C.verified_private_file(path, sha, f"p0 {split} items", expect_mode=0o600)
        with open(path, "rb") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                uid = len(units)
                base = {"uid": uid, "split": split, "raw": line,
                        "group": str(row.get("group")),
                        "content_hash": C.sha_bytes(line),
                        "census": row_census_flags(row, line)}
                fields = S.p0_content_fields(row)
                if not fields:
                    base["fields"] = None
                    base["unreadable"] = True
                    units.append(base)
                    continue
                matches, alpha, u64s = scan_unit_kw(
                    fields, measure, external, od, empty_norm_fix)
                base.update({"fields": fields, "unreadable": False,
                             "direct": matches, "alpha": alpha,
                             "sketch": C.bottom_k(u64s),
                             "n_shingles": len(u64s)})
                units.append(base)
                if uid % 10000 == 0:
                    print(f"PROGRESS load unit {uid} rss={C.rss_bytes()}",
                          file=sys.stderr, flush=True)
                    C.memory_guard()
    return units


def make_shingle_set_fn(units, measure):
    """Mirror of cmd_p0's shingle_set_fn (recompute from stored fields)."""
    def shingle_set_fn(uid):
        fields = units[uid]["fields"]
        C.require(fields is not None,
                  "shingle re-computation for unreadable unit")
        stream = "\n".join(fields)
        tokens = measure.tokenize(stream)
        return {u64 for _hex, u64 in C.shingle_pairs(tokens, measure)}
    return shingle_set_fn


def screen_units(units, measure, external, od, empty_norm_fix, closure_params,
                 label):
    """Run the six-channel direct scan + closure + propagation over the given
    unit list (fresh indices 0..n-1 in list order). Returns a dict with
    aggregate results and the per-unit direct-match map (private, in-memory
    only)."""
    n = len(units)
    direct_matches = {}
    per_channel = Counter()
    insufficient = 0
    unreadable = 0
    scanned = 0
    content_hashes = []
    sketches = []
    sizes = []
    for i, unit in enumerate(units):
        if i % 10000 == 0:
            print(f"PROGRESS {label} scan {i}/{n} rss={C.rss_bytes()}",
                  file=sys.stderr, flush=True)
            C.memory_guard()
        if unit.get("unreadable"):
            unreadable += 1
            content_hashes.append(unit["content_hash"])
            sketches.append([])
            sizes.append(0)
            continue
        matches, alpha = C.match_fields(
            unit["fields"], measure, external, od,
            empty_norm_fix=empty_norm_fix)
        C.require(alpha == unit["alpha"],
                  f"{label}: alpha drift for unit {i} (od-independent)")
        scanned += 1
        if matches:
            direct_matches[i] = matches
            per_channel.update(matches)
        if alpha < C.INSUFFICIENT_ALPHA:
            insufficient += 1
        content_hashes.append(unit["content_hash"])
        sketches.append(unit["sketch"])
        sizes.append(unit.get("n_shingles", 0))
    complete = (scanned + unreadable == n)
    print(f"PROGRESS {label} closure start n={n} rss={C.rss_bytes()}",
          file=sys.stderr, flush=True)
    params = dict(closure_params)
    sizes_arg = sizes if params.pop("sizes") == SIZES_ON else None
    uf, closure_stats = C.closure_clusters(
        n, content_hashes, sketches, make_shingle_set_fn(units, measure),
        sizes=sizes_arg, **params)
    print(f"PROGRESS {label} closure done rss={C.rss_bytes()}",
          file=sys.stderr, flush=True)
    flagged_direct, flagged_transitive, prop_stats = C.propagate_matches(
        uf, direct_matches)
    return {
        "n": n, "scanned": scanned, "unreadable": unreadable,
        "insufficient": insufficient, "complete": complete,
        "direct_matches": direct_matches, "per_channel": per_channel,
        "uf": uf, "closure_stats": closure_stats,
        "flagged_direct": flagged_direct,
        "flagged_transitive": flagged_transitive,
        "prop_stats": prop_stats,
    }


def overlap_accounting(sets):
    """Exact unique-yield accounting over named sets: sizes, all pairwise
    overlaps, triple overlap, union. Aggregate counts only."""
    names = sorted(sets)
    out = {"sizes": {k: len(sets[k]) for k in names}}
    pairwise = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairwise[f"{a}&{b}"] = len(sets[a] & sets[b])
    out["pairwise_overlaps"] = pairwise
    if len(names) >= 3:
        triple = set.intersection(*(sets[k] for k in names[:3]))
        out["triple_overlap_first3"] = len(triple)
    union = set.union(*(sets[k] for k in names)) if names else set()
    out["union"] = len(union)
    return out, union


def group_leak_census(units):
    """group id -> set of splits; returns (leak count, distinct groups)."""
    g2s = defaultdict(set)
    for u in units:
        g2s[u["group"]].add(u["split"])
    leaks = sum(1 for s in g2s.values() if len(s) > 1)
    return leaks, len(g2s)


def component_cross_split_census(units, uf):
    """Screen-closure components (full-set roots) spanning >1 split among
    the given units. Aggregate count only."""
    root2splits = defaultdict(set)
    for u in units:
        root2splits[uf.find(u["uid"])].add(u["split"])
    return sum(1 for s in root2splits.values() if len(s) > 1)


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items-dir", type=Path, default=DEFAULT_ITEMS_DIR)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    out_dir = args.out_dir
    report = {
        "schema": "nl1-stage0-p0-quarantine-build-v1",
        "aggregate_only": True,
        "raw_rows_ids_text_tokens_per_unit_hashes_emitted": False,
        "raw_row_bytes_persisted": False,
        "od_reference_role": "eval_only_never_training_input",
        "status": "ERROR__NOT_A_VERDICT",
    }
    cross_checks = []  # collected across the build; included in GAP reports
    created_out_dir = False
    try:
        # Output-directory safety (hardening ruling c163e86d… finding 3):
        # fresh absent directory, lstat symlink/ancestor rejection, mkdir
        # 0700, never chmod a pre-existing directory.
        C.safe_fresh_output_dir(out_dir, "quarantine out dir")
        created_out_dir = True
        # ---- 1. pins --------------------------------------------------
        pins = {}
        for name, (path, sha) in (
                ("as_reported_screen_report", AS_REPORTED_REPORT_PIN),
                ("flagged_record", FLAGGED_RECORD_PIN),
                ("p0_verify_report", P0_VERIFY_REPORT_PIN),
                ("ruling", RULING_PIN), ("plan", PLAN_PIN)):
            C.verified_private_file(path, sha, name, expect_mode=0o600)
            pins[name] = {"path": str(path), "sha256": sha}
        C.verified_private_file(S.P0_SOURCE_DATA_MANIFEST[0],
                                S.P0_SOURCE_DATA_MANIFEST[1],
                                "p0 source_data_manifest", expect_mode=0o600)
        pins["source_data_manifest"] = {
            "path": str(S.P0_SOURCE_DATA_MANIFEST[0]),
            "sha256": S.P0_SOURCE_DATA_MANIFEST[1]}
        items_pins = {}
        for split, (fname, sha) in sorted(S.P0_ITEMS_PINS.items()):
            path = args.items_dir / fname
            C.verified_private_file(path, sha, f"p0 {split} items",
                                     expect_mode=0o600)
            items_pins[split] = {"path": str(path), "sha256": sha,
                                 "bytes": path.stat().st_size,
                                 "mode": C.mode_of(path)}
        pins["items_files"] = items_pins
        measure, external = C.load_pinned_screen_modules()
        od_rows = C.load_od_rows()
        pins["od_reference"] = {"path": str(C.OD_PATH), "sha256": C.OD_SHA256,
                                "rows": C.OD_ROWS}
        pins["screen_modules"] = dict(C.MODULE_SHA256)

        as_reported = json.loads(AS_REPORTED_REPORT_PIN[0].read_text(
            encoding="utf-8"))
        flagged_entries = []
        with open(FLAGGED_RECORD_PIN[0], "r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    flagged_entries.append(json.loads(line))

        # ---- 2. exact re-derivation of the as-reported screen ----------
        od_unfixed = C.build_od(measure, external, od_rows,
                                empty_norm_fix=False)
        units = load_units(args.items_dir, measure, external, od_unfixed,
                           empty_norm_fix=False)
        n = len(units)
        deriv = screen_units(units, measure, external, od_unfixed,
                             empty_norm_fix=False,
                             closure_params=AS_REPORTED_CLOSURE_PARAMS,
                             label="as-reported-rederivation")
        uf = deriv["uf"]

        def check(name, expected, actual):
            ok = (expected == actual)
            cross_checks.append({"check": name, "expected": expected,
                                 "actual": actual, "pass": ok})
            return ok

        check("units_expected", as_reported["units_expected"], n)
        check("units_scanned", as_reported["units_scanned"], deriv["scanned"])
        check("units_unreadable", as_reported["units_unreadable"],
              deriv["unreadable"])
        check("insufficient_alpha_lt_24",
              as_reported["units_insufficient_evidence_alpha_lt_24"],
              deriv["insufficient"])
        check("direct_matched_units", as_reported["direct_matched_units"],
              len(deriv["flagged_direct"]))
        check("per_channel_direct_counts",
              as_reported["per_channel_direct_matched_unit_counts"],
              {c: deriv["per_channel"][c] for c in C.CHANNELS})
        check("transitive_only_units",
              as_reported["transitively_flagged_units_no_direct_match"],
              len(deriv["flagged_transitive"]))
        check("total_flagged_units", as_reported["total_flagged_units"],
              len(deriv["flagged_direct"]) + len(deriv["flagged_transitive"]))
        check("clusters_with_direct_match",
              as_reported["propagation"]["clusters_with_direct_match"],
              deriv["prop_stats"]["clusters_with_direct_match"])
        for key in CLOSURE_CROSS_CHECK_KEYS:
            check(f"closure.{key}", as_reported["closure"][key],
                  deriv["closure_stats"][key])
        check("closure.units_with_cached_shingles_peak",
              as_reported["closure"]["units_with_cached_shingles"],
              deriv["closure_stats"]["units_with_cached_shingles_peak"])

        # flagged ordinal set + per-entry channels/split vs pinned record
        # (aggregate counts only — ordinals stay in the private record)
        my_flagged = deriv["flagged_direct"] | deriv["flagged_transitive"]
        pinned_ordinals = {e["unit_ordinal"] for e in flagged_entries}
        check("flagged_ordinal_set_size", len(pinned_ordinals), len(my_flagged))
        check("flagged_ordinal_set_symmetric_difference", 0,
              len(pinned_ordinals ^ my_flagged))
        entry_mismatch = 0
        for e in flagged_entries:
            uid = e["unit_ordinal"]
            if uid not in my_flagged:
                entry_mismatch += 1
                continue
            expected_channels = sorted(units[uid].get("direct") or [])
            if e["channels"] != expected_channels:
                entry_mismatch += 1
            if e["split"] != units[uid]["split"]:
                entry_mismatch += 1
        check("flagged_record_entry_channels_and_split_mismatches", 0,
              entry_mismatch)
        check("flagged_record_count",
              as_reported["flagged_units_private_record"]["count"],
              len(flagged_entries))

        insufficient_uids = {u["uid"] for u in units
                             if not u["unreadable"]
                             and u["alpha"] < C.INSUFFICIENT_ALPHA}
        check("insufficient_ordinal_count",
              as_reported["units_insufficient_evidence_alpha_lt_24"],
              len(insufficient_uids))

        # Fail-closed: if the re-derivation diverges from the pinned
        # as-reported screen in ANY result-neutral statistic, the quarantine
        # set would be untrustworthy — abort before computing it.
        failed = [cc["check"] for cc in cross_checks if not cc["pass"]]
        C.require(not failed,
                  "as-reported re-derivation cross-check(s) failed: "
                  + ", ".join(failed))

        disclosed_stats = {
            "candidate_pairs_evaluated": {
                "as_reported": as_reported["closure"]["candidate_pairs_evaluated"],
                "rederived": deriv["closure_stats"]["candidate_pairs_evaluated"],
                "reason": DISCLOSED_STAT_DIFFERENCES["candidate_pairs_evaluated"]},
            "units_with_cached_shingles": {
                "as_reported": as_reported["closure"]["units_with_cached_shingles"],
                "rederived_peak": deriv["closure_stats"]["units_with_cached_shingles_peak"],
                "reason": DISCLOSED_STAT_DIFFERENCES["units_with_cached_shingles"]},
        }

        # ---- 3. quarantine set + exact unique-yield accounting ----------
        seeds = {
            "direct": set(deriv["flagged_direct"]),
            "transitive_only": set(deriv["flagged_transitive"]),
            "insufficient_alpha_lt_24": insufficient_uids,
        }
        accounting, seed_union = overlap_accounting(seeds)
        bad_roots = {uf.find(uid) for uid in seed_union}
        Q = {uid for uid in range(n) if uf.find(uid) in bad_roots}
        # literal-minimum reading of the ruling: direct+transitive units
        # themselves + whole components of insufficient units.
        insufficient_roots = {uf.find(uid) for uid in insufficient_uids}
        Q_min = (seeds["direct"] | seeds["transitive_only"]
                 | {uid for uid in range(n)
                    if uf.find(uid) in insufficient_roots})
        # component wholeness: every component is fully in Q or fully out
        root_members = Counter()
        root_quarantined = Counter()
        for uid in range(n):
            root = uf.find(uid)
            root_members[root] += 1
            if uid in Q:
                root_quarantined[root] += 1
        wholeness_violations = sum(
            1 for root in root_members
            if 0 < root_quarantined[root] < root_members[root])
        check("quarantine_component_wholeness_violations", 0,
              wholeness_violations)

        remaining = [u for u in units if u["uid"] not in Q]
        quarantined_per_split = Counter(u["split"] for u in units
                                        if u["uid"] in Q)
        remaining_per_split = Counter(u["split"] for u in remaining)
        distinct_hashes_remaining = len({u["content_hash"] for u in remaining})

        # ---- 4. split integrity ----------------------------------------
        full_leaks, full_groups = group_leak_census(units)
        rem_leaks, rem_groups = group_leak_census(remaining)
        check("group_cross_split_leaks_full_set", 0, full_leaks)
        check("group_cross_split_leaks_remaining", 0, rem_leaks)
        check("distinct_groups_full_set", 19627, full_groups)
        full_xsplit = component_cross_split_census(units, uf)
        rem_xsplit = component_cross_split_census(remaining, uf)

        # ---- 5. double-build of the exact remaining bytes --------------
        # Path A: loaded units in ordinal order.
        bufs_a = defaultdict(list)
        for u in units:
            if u["uid"] not in Q:
                bufs_a[u["split"]].append(u["raw"])
        # Path B: independent fresh re-read, ordinals re-derived by counting.
        bufs_b = defaultdict(list)
        ordinal = 0
        for split, (fname, _sha) in sorted(S.P0_ITEMS_PINS.items()):
            with open(args.items_dir / fname, "rb") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    if ordinal not in Q:
                        bufs_b[split].append(line)
                    ordinal += 1
        check("double_build_ordinal_count", n, ordinal)
        remaining_files = {}
        for split in sorted(S.P0_ITEMS_PINS):
            data_a = b"".join(bufs_a[split])
            data_b = b"".join(bufs_b[split])
            check(f"double_build_byte_identity_{split}", C.sha_bytes(data_a),
                  C.sha_bytes(data_b))
            remaining_files[split] = {
                "rows": len(bufs_a[split]), "bytes": len(data_a),
                "sha256_materialization_target": C.sha_bytes(data_a),
                "persisted": False,
                "note": ("bytes not persisted (no raw third-party row "
                         "emission); deterministically materializable from "
                         "the pinned items files plus the exclusion record; "
                         "sha256 above is the verification target")}

        # ---- 6. fixed-semantics re-screen of the exact remaining bytes --
        od_fixed = C.build_od(measure, external, od_rows, empty_norm_fix=True)
        controls_fixed = C.run_positive_controls(
            measure, external, od_fixed, od_rows, empty_norm_fix=True)
        enf_controls = C.run_empty_norm_fix_controls(measure, external, od_rows)
        # fail-closed: no remaining unit may match under the UNFIXED
        # semantics either (any such unit was direct-flagged and quarantined)
        unfixed_direct_remaining = sum(1 for u in remaining if u["direct"])
        check("unfixed_direct_matches_on_remaining", 0,
              unfixed_direct_remaining)
        rescreen = screen_units(remaining, measure, external, od_fixed,
                                empty_norm_fix=True,
                                closure_params=RESCREEN_CLOSURE_PARAMS,
                                label="fixed-rescreen")
        matched = (len(rescreen["flagged_direct"])
                   + len(rescreen["flagged_transitive"]))
        verdict = C.verdict_for(matched, rescreen["insufficient"],
                                rescreen["unreadable"], rescreen["complete"])

        # ---- 7. censuses on the remaining raw lines ---------------------
        census_keys = ("non_ascii_raw_bytes", "json_u_escape_in_raw_line",
                       "lone_surrogate", "u0001", "u0002", "u0003",
                       "u2028", "u2029")
        censuses = {k: sum(1 for u in remaining if u["census"][k])
                     for k in census_keys}

        # ---- exclusion record (ordinals + categories only) --------------
        exclusions = []
        for u in units:
            uid = u["uid"]
            if uid not in Q:
                continue
            cats = []
            if uid in seeds["direct"]:
                cats.append("direct")
            if uid in seeds["transitive_only"]:
                cats.append("transitive_only")
            if uid in insufficient_uids:
                cats.append("insufficient_alpha_lt_24")
            if not cats:
                cats.append("component_association")
            exclusions.append({"unit_ordinal": uid, "split": u["split"],
                               "categories": cats})

        # ---- verdict assembly -------------------------------------------
        gaps = []
        all_checks_pass = all(cc["pass"] for cc in cross_checks)
        if not all_checks_pass:
            gaps.append("one or more fail-closed cross-checks failed")
        if rem_xsplit > 0:
            gaps.append(
                f"{rem_xsplit} screen-closure components span multiple "
                f"splits among remaining rows (full set: {full_xsplit}); "
                f"pre-existing near-duplicate cross-split structure under "
                f"the screen relation — lead ruling required")
            verdict = C.VERDICT_REVIEW
        if censuses["u0001"] or censuses["u0002"] or censuses["u0003"]:
            gaps.append("G10 namespace controls present in remaining rows")
            verdict = C.VERDICT_REVIEW
        if censuses["lone_surrogate"]:
            gaps.append("lone surrogates present in remaining rows")
            verdict = C.VERDICT_REVIEW
        status = verdict if all_checks_pass else "GAP__CROSS_CHECK_FAILED"

        # Fail-closed: the exclusion record is emitted ONLY when every
        # cross-check passed; otherwise no derived artifact is persisted.
        excl_path = out_dir / "p0-quarantine-exclusions-private.jsonl"
        excl_sha = None
        if all_checks_pass:
            excl_data = b"".join(
                C.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8")
                + b"\n" for r in exclusions)
            excl_sha = C.write_exclusive(excl_path, excl_data)

        report.update({
            "status": status,
            "build_status": ("COMPLETE__AWAITING_LEAD_VERIFICATION"
                             if all_checks_pass else "GAP__SEE_CROSS_CHECKS"),
            "generated_utc": now_utc(),
            "elapsed_s": round(time.time() - T0, 1),
            "peak_rss_bytes": peak_rss_bytes(),
            "authority": {
                "plan": pins["plan"], "ruling": pins["ruling"],
                "ruling_p0_section": (
                    "short-field width waiver REJECTED; deterministic "
                    "quarantine build required; P0 remains STOP until lead "
                    "verifies; no re-tokenization")},
            "pins_verified": pins,
            "as_reported_rederivation": {
                "semantics": "empty_norm_fix=False (verbatim accepted-wrapper)",
                "closure_params": {
                    k: CLOSURE_PARAM_DISPLAY.get(k, {}).get(v, v)
                    for k, v in AS_REPORTED_CLOSURE_PARAMS.items()},
                "cross_checks": cross_checks,
                "all_cross_checks_pass": all_checks_pass,
                "disclosed_stat_differences": disclosed_stats,
            },
            "quarantine_accounting": {
                "category_sizes": accounting["sizes"],
                "pairwise_overlaps": accounting["pairwise_overlaps"],
                "triple_overlap": accounting.get("triple_overlap_first3"),
                "seed_union": accounting["union"],
                "quarantined_total_superset_reading": len(Q),
                "quarantined_by_component_association_only": len(Q - seed_union),
                "quarantined_total_literal_minimum_reading": len(Q_min),
                "superset_delta_over_literal_minimum": len(Q - Q_min),
                "quarantined_per_split": dict(sorted(quarantined_per_split.items())),
                "remaining_total": len(remaining),
                "remaining_per_split": dict(sorted(remaining_per_split.items())),
                "distinct_content_hashes_remaining": distinct_hashes_remaining,
                "component_wholeness_violations": wholeness_violations,
                "reading_note": (
                    "superset reading quarantines whole components of all "
                    "three categories (peer message); literal-minimum reading "
                    "quarantines direct+transitive units themselves plus whole "
                    "components of insufficient units (ruling text); both are "
                    "reported exactly"),
            },
            "split_integrity": {
                "group_cross_split_leaks_full_set": full_leaks,
                "group_cross_split_leaks_remaining": rem_leaks,
                "distinct_groups_full_set": full_groups,
                "distinct_groups_remaining": rem_groups,
                "screen_component_cross_split_full_set": full_xsplit,
                "screen_component_cross_split_remaining": rem_xsplit,
                "note": ("group leaks are hard fail-closed checks (0 "
                         "required); screen-component cross-split censuses "
                         "are disclosed aggregates under the screen's "
                         "heuristic near-dup relation"),
            },
            "remaining_bytes_double_build": {
                "method": ("two independent in-process builds: (A) loaded "
                           "units in ordinal order; (B) fresh re-read of the "
                           "pinned items files with ordinals re-derived by "
                           "counting; byte identity required per split"),
                "byte_identity_per_split": all(
                    cc["pass"] for cc in cross_checks
                    if cc["check"].startswith("double_build_byte_identity")),
                "files": remaining_files,
            },
            "exclusion_record": ({
                "path": str(excl_path), "sha256": excl_sha,
                "entries": len(exclusions),
                "format": "unit_ordinal + split + categories (metadata only)",
                "visibility": "private_evidence_root_only"}
                if excl_sha is not None else {
                "written": False,
                "reason": ("fail-closed: cross-checks failed; no derived "
                           "exclusion artifact emitted")}),
            "fixed_rescreen": {
                "semantics": ("empty_norm_fix=True uniformly on OD-index and "
                              "candidate sides; nonempty short matches NOT "
                              "waived"),
                "closure_params": {
                    k: CLOSURE_PARAM_DISPLAY.get(k, {}).get(v, v)
                    for k, v in RESCREEN_CLOSURE_PARAMS.items()},
                "units": rescreen["n"],
                "units_scanned": rescreen["scanned"],
                "units_unreadable": rescreen["unreadable"],
                "units_insufficient_evidence_alpha_lt_24": rescreen["insufficient"],
                "scan_complete": rescreen["complete"],
                "direct_matched_units": len(rescreen["flagged_direct"]),
                "per_channel_direct_matched_unit_counts": {
                    c: rescreen["per_channel"][c] for c in C.CHANNELS},
                "transitively_flagged_units_no_direct_match":
                    len(rescreen["flagged_transitive"]),
                "total_flagged_units": matched,
                "unfixed_direct_matches_on_remaining":
                    unfixed_direct_remaining,
                "closure": rescreen["closure_stats"],
                "propagation": rescreen["prop_stats"],
                "positive_controls": controls_fixed,
                "empty_norm_fix_controls": enf_controls,
                "verdict": verdict,
            },
            "censuses_remaining_raw_lines": {
                "rows": len(remaining),
                "g10_namespace_controls_u0001_u0002_u0003_rows": {
                    k: censuses[k] for k in ("u0001", "u0002", "u0003")},
                "u2028_rows": censuses["u2028"],
                "u2029_rows": censuses["u2029"],
                "lone_surrogate_rows": censuses["lone_surrogate"],
                "non_ascii_raw_byte_rows": censuses["non_ascii_raw_bytes"],
                "json_u_escape_rows": censuses["json_u_escape_in_raw_line"],
                "note": "aggregate counts only; no row content emitted",
            },
            "residual_limitations": [
                ("closure near-duplicate detection uses a bottom-16 sketch "
                 "with df_cap=200 candidate generation and a Jaccard>=0.8 "
                 "threshold on 12-token shingles: a disclosed heuristic, not "
                 "an all-pairs proof (ruling text)"),
                ("the fixed re-screen closure runs with the current "
                 "fail-closed defaults (size filter on, cache 1200, "
                 "jaccard-eval cap 400000); a cap trip would abort as GAP"),
                ("candidate_pairs_evaluated counter semantics differ from "
                 "the as-reported run (disclosed above); partition-identical"),
                ("screen-component cross-split censuses use the screen's "
                 "heuristic relation, not the producer's split-assignment "
                 "relation"),
            ],
            "gaps": gaps,
            "decision_scope": ("screen_only_no_pack_no_mix_no_gpu_no_training; "
                               "P0 remains STOP until lead verifies this "
                               "build and screen; no re-tokenization; only "
                               "the previously authorized P0-25100 "
                               "clean-member lineage was considered"),
            "tool": tool_record(),
        })
        report_sha = C.write_json_exclusive(
            out_dir / "p0-quarantine-report.json", report)
        print("STAGE", C.dumps({
            "stage": "p0-quarantine-done", "status": status,
            "verdict": verdict, "quarantined": len(Q),
            "remaining": len(remaining),
            "remaining_per_split": dict(sorted(remaining_per_split.items())),
            "report_sha256": report_sha, "exclusions_sha256": excl_sha}))
        return 0 if (status == C.VERDICT_PASS and all_checks_pass) else 2
    except C.PinFailure as exc:
        report["status"] = "GAP__PRECONDITION_FAILED"
        report["error"] = str(exc)
        if cross_checks:
            report["cross_checks_partial"] = cross_checks
        report["generated_utc"] = now_utc()
        report["tool"] = tool_record()
        # Gap evidence is written only into a directory this process safely
        # created (fresh, 0700); an unsafe/existing output path is never
        # written into (hardening ruling c163e86d… finding 3).
        report_sha = None
        if created_out_dir:
            try:
                report_sha = C.write_json_exclusive(
                    out_dir / "p0-quarantine-report.json", report)
            except Exception:
                report_sha = None
        print("STAGE", C.dumps({"stage": "p0-quarantine-gap",
                                "error": str(exc),
                                "out_dir_created": created_out_dir,
                                "report_sha256": report_sha}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
