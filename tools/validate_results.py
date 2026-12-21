#!/usr/bin/env python3
"""validate_results.py — read-only, stdlib-only validator for results-jev.tsv.

Validates raw result rows in results-jev.tsv against authoritative sources
(pool/done/<jobid>.json metrics, corroborated by pool/logs/<jobid>.log where
available). NEVER writes anything: all files are opened read-only.

WHY: async reviewer-metrics found historical job cea379e6 had TSV latency_ms
1.560 while its done JSON and log both say 1.543. Row positions shift and
descriptions embed reference job IDs, so rows must be located by an EXPLICIT
primary embedded job ID — never by row number, never by naively matching any
ID mentioned in a (possibly paired) description.

ROW CLASSIFICATION:
  1. CORRECTION row — description contains the established marker
     "APPEND-ONLY PROVENANCE CORRECTION for embedded job ID <id>".
     Primary job = <id> (the marker is explicit and authoritative). The row's
     own cells are still validated against that job's source.
  2. AGGREGATE row — description contains a strong aggregate marker:
     "PAIRED VERDICT", "mean of seeds", plural "jobs <id>" (e.g.
     "jobs d47e09b9 + 85ea819d"), or "vs refs". Skipped for raw-cell
     comparison unless the description contains the explicit raw override
     marker "[raw]".
  3. RAW row — otherwise, if the description embeds "job <id>"/"Job <id>"
     (case-insensitive) mentions. PRIMARY ATTRIBUTION IS BY CELL EVIDENCE:
     every candidate mention (excluding ones immediately preceded by
     "reference"/"ref") is scored by how many of the row's cells match that
     candidate's authoritative source within rounding tolerance (commit
     exact, floats within half a unit of the cell's last decimal, steps
     exact). The highest-scoring candidate is the primary; ties break to the
     earliest mention. This defeats reference-ID ambiguity both ways: a
     reference mentioned first loses because its source contradicts the
     cells, and a primary mentioned last (e.g. capitalized "Job c0efba96.")
     wins because its source matches. If no candidate has a source JSON, the
     first mention is used and the row is reported as NO SOURCE. If the best
     candidate matches at most one cell while others mismatch, a
     "cells largely contradict embedded candidate" note is emitted
     (provenance gap) and mismatches are still reported against that
     candidate.
  4. NO-PRIMARY row — no usable embedded job ID (early pre-pool history,
     offline analyses). Unverifiable; skipped, not malformed.

COMPARISON: commit (exact string), val_nll/val_brier/val_kl/val_acc/val_ece/
latency_ms (float, tolerance = half a unit of the TSV cell's last decimal
place, i.e. decimal rounding only; integer-looking cells require exact match),
steps (exact integer vs metrics.num_steps). Cells containing "-" are skipped
(offline/no-GPU rows). Authoritative source = done JSON metrics; the referenced
log (done JSON "log" field, else pool/logs/<id>.log) corroborates and supplies
fallback values for fields the JSON lacks — JSON vs log disagreements beyond
rounding are reported as SOURCE CONFLICTS (warnings, exit-neutral) because the
tool cannot adjudicate them.

CORRECTIONS: a mismatch on row i for job J is CORRECTED if a LATER row
(line j > i) with the same primary job J AND the same commit cell (provenance
continuity — prevents chaining across different experiments that share a
reference job ID) matches the source on that field. Typically the later row is
an APPEND-ONLY PROVENANCE CORRECTION row. Corrected historical mismatches are
reported but do NOT affect the exit code. Nothing is ever rewritten.

EXIT CODES: 0 = no uncorrected mismatches and no malformed rows (corrected
historical mismatches, source conflicts, unverifiable/unattributed rows are
reported but exit-neutral); 1 = at least one uncorrected mismatch or malformed
row; 2 = usage error.

USAGE:
  python3 tools/validate_results.py --all [--repo DIR]
  python3 tools/validate_results.py --job <8-hex-id> [--repo DIR]

DESIGN ASSUMPTIONS / KNOWN FALSE-POSITIVE RISKS:
  * Cell-evidence attribution assumes a raw row's cells come from its primary
    job's run. Documented mixed-provenance rows (e.g. line 95 "IC-9 legacy
    cleanup", whose commit/latency cells come from the cleanup run while the
    metric cells bit-match the referenced baseline job 29ef4e7d) are reported
    as uncorrected mismatches — the description documents the intent, but the
    tool cannot adjudicate; a human reviews.
  * Intentional, description-documented commit relabels (job f99576af: TSV
    rows deliberately use content-verified commit d447a6d while the done JSON
    records HEAD 3758bb1 — reviewer-metrics WARNING-2) are reported as
    uncorrected commit mismatches unless an append-only correction row exists.
  * A verdict row that carries raw cells but embeds only a reference job ID
    (real case: line 63, loop8-b VERDICT, cells = job 8b0093f3's metrics,
    only embedded ID = reference 40c98e52) is reported as mismatches against
    the embedded ID plus a "cells match NO embedded candidate" note — a
    genuine provenance gap needing an ID-targeted correction row.
  * Aggregate detection is marker-based; a paired row lacking all markers
    would be treated as raw and likely produce mismatches (safe direction:
    over-reporting, never silent passing).
  * Old-schema done JSONs (val_all_ce/val_action_ce era) lack val_nll etc.;
    those fields are reported as "source lacks field" and skipped, which can
    lower a candidate's attribution score.
  * Bit-identical twin jobs (determinism-check pairs) tie on metric cells;
    the commit cell and earliest-mention tie-break resolve attribution.
"""

import argparse
import glob
import json
import os
import re
import sys

FLOAT_FIELDS = ["val_nll", "val_brier", "val_kl", "val_acc", "val_ece", "latency_ms"]
ALL_FIELDS = ["commit"] + FLOAT_FIELDS + ["steps"]
# TSV column index per field (header: commit val_nll val_brier val_kl val_acc
# val_ece latency_ms steps status description)
COL = {"commit": 0, "val_nll": 1, "val_brier": 2, "val_kl": 3, "val_acc": 4,
       "val_ece": 5, "latency_ms": 6, "steps": 7, "status": 8, "description": 9}
NCOLS = 10

CORRECTION_RE = re.compile(
    r"APPEND-ONLY PROVENANCE CORRECTION for embedded job ID ([0-9a-f]{8})", re.I)
VERDICT_SUPERSEDE_RE = re.compile(
    r"supersedes verdict marker:\s*(.+?);\s*actual primary job ([0-9a-f]{8})", re.I)
COMMIT_PROV_RE = re.compile(
    r"commit-provenance correction from ([0-9a-f]{7,8}) to ([0-9a-f]{7,8})", re.I)
BITIDENTITY_RE = re.compile(r"EXACT match to baseline job [0-9a-f]{8}", re.I)
RUNTAG_RE = re.compile(r"run tag \d{8}-\d{6}-[0-9a-f]+", re.I)
JOB_RE = re.compile(r"\b[Jj]ob ([0-9a-f]{8})\b")
REF_PREFIX_RE = re.compile(r"(reference|ref)\s+$", re.I)
PLURAL_JOBS_RE = re.compile(r"\b[Jj]obs [0-9a-f]{8}")
AGGREGATE_MARKERS = ("PAIRED VERDICT", "mean of seeds", "vs refs")
RAW_OVERRIDE = "[raw]"
JOB_ID_RE = re.compile(r"^[0-9a-f]{8}$")

LOG_FIELD_RES = {
    "val_nll": re.compile(r"^val_nll:\s*([0-9.eE+-]+)\s*$", re.M),
    "val_brier": re.compile(r"^val_brier:\s*([0-9.eE+-]+)\s*$", re.M),
    "val_kl": re.compile(r"^val_kl:\s*([0-9.eE+-]+)\s*$", re.M),
    "val_acc": re.compile(r"^val_acc:\s*([0-9.eE+-]+)\s*$", re.M),
    "val_ece": re.compile(r"^val_ece:\s*([0-9.eE+-]+)\s*$", re.M),
    "latency_ms": re.compile(r"^latency_ms:\s*([0-9.eE+-]+)\s*$", re.M),
    "num_steps": re.compile(r"^num_steps:\s*(\d+)\s*$", re.M),
}


def _decimals(cell):
    """Number of decimal places in a numeric cell string."""
    cell = cell.strip()
    if "." not in cell:
        return 0
    return len(cell.split(".", 1)[1])


def rounding_tol(cell):
    """Tolerance allowing decimal rounding only: half a unit of the cell's
    last displayed decimal place. Integer-looking cells require exact match."""
    d = _decimals(cell)
    if d == 0:
        return 1e-9
    return 0.5 * (10.0 ** (-d)) + 1e-12


def classify_row(desc):
    """Return (kind, candidates, note).

    kind in {correction, aggregate, raw, no_primary}; candidates is a list of
    (position, job_id) mentions in order (correction rows: the single marker
    ID). Attribution among candidates happens later via cell evidence."""
    m = CORRECTION_RE.search(desc)
    if m:
        return "correction", [(m.start(1), m.group(1).lower())], \
            "append-only provenance correction marker"
    if BITIDENTITY_RE.search(desc) and RUNTAG_RE.search(desc):
        # comparison/external-provenance row: explicit bit-identity verification
        # against a baseline job plus an external run tag (e.g. IC-9 legacy
        # cleanup). Its commit/latency cells may belong to the external run,
        # NOT to the baseline job — skip raw-cell equality against the baseline.
        return "comparison", [], ("comparison/external-provenance row "
                                  "(bit-identity verification + external run tag)")
    is_agg = (any(marker in desc for marker in AGGREGATE_MARKERS)
              or PLURAL_JOBS_RE.search(desc))
    if is_agg and RAW_OVERRIDE not in desc:
        return "aggregate", [], "aggregate/paired marker present"
    cands = []
    for m in JOB_RE.finditer(desc):
        if REF_PREFIX_RE.search(desc[:m.start()]):
            continue  # "reference job <id>" / "ref job <id>" — never primary
        cands.append((m.start(), m.group(1).lower()))
    if not cands:
        return "no_primary", [], "no embedded primary job ID"
    seen = []
    for pos, jid in cands:
        if jid not in [j for _, j in seen]:
            seen.append((pos, jid))
    note = None
    if len(seen) > 1:
        note = ("multiple embedded job IDs %s; attribution by cell evidence"
                % [j for _, j in seen])
    if is_agg:  # aggregate marker but explicit [raw] override
        note = (note + "; " if note else "") + "aggregate marker overridden by [raw]"
    return "raw", seen, note


def load_sources(repo):
    """Load pool/done/*.json -> {job_id: done-JSON dict}. Read-only."""
    sources = {}
    for path in sorted(glob.glob(os.path.join(repo, "pool", "done", "*.json"))):
        try:
            with open(path, "r") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        jid = (d.get("id") or os.path.basename(path)[:-5]).lower()
        sources[jid] = d
    return sources


def parse_log(path):
    """Parse val_*/latency_ms/num_steps lines from a training log. Read-only.
    Values are normalized to float (int for num_steps)."""
    out = {}
    try:
        with open(path, "r", errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return None
    for field, rx in LOG_FIELD_RES.items():
        m = rx.search(text)
        if m:
            raw = m.group(1)
            out[field] = int(raw) if field == "num_steps" else float(raw)
    return out or None


def source_values(repo, job_id, sources, log_cache):
    """Authoritative values for a job: done JSON metrics + log corroboration.

    Returns dict: json_present, fields{f: value} (JSON authoritative, log
    fallback for missing fields), log_fields, log_path."""
    d = sources.get(job_id.lower())
    if d is None:
        return {"json_present": False, "fields": {}, "log_fields": {}, "log_path": None}
    metrics = d.get("metrics", {}) or {}
    fields = {"commit": d.get("commit", "")}
    for f in FLOAT_FIELDS:
        if metrics.get(f) is not None:
            fields[f] = metrics[f]
    if metrics.get("num_steps") is not None:
        fields["steps"] = metrics["num_steps"]
    log_path = d.get("log") or os.path.join(repo, "pool", "logs", job_id + ".log")
    if log_path not in log_cache:
        log_cache[log_path] = parse_log(log_path) if os.path.exists(log_path) else None
    log_fields = log_cache[log_path] or {}
    for f in FLOAT_FIELDS:
        if f not in fields and f in log_fields:
            fields[f] = log_fields[f]
    if "steps" not in fields and "num_steps" in log_fields:
        fields["steps"] = log_fields["num_steps"]
    return {"json_present": True, "fields": fields,
            "log_fields": log_fields, "log_path": log_path}


def compare_cells(cells, src):
    """Compare a row's cells against source values.

    Returns (mismatches, unverifiable, n_matched): mismatches maps
    field -> (tsv_value, source_value, tol); unverifiable lists
    (field, reason); n_matched counts fields compared and within tolerance."""
    mismatches = {}
    unverifiable = []
    n_matched = 0
    fields = src["fields"]
    for f in ALL_FIELDS:
        cell = cells[COL[f]].strip()
        if cell == "-":
            unverifiable.append((f, "cell is '-' (no value)"))
            continue
        if f not in fields:
            unverifiable.append((f, "source lacks field"))
            continue
        src_val = fields[f]
        if f == "commit":
            if cell.lower() != str(src_val).strip().lower():
                mismatches[f] = (cell, src_val, 0.0)
            else:
                n_matched += 1
        elif f == "steps":
            try:
                tsv_int = int(cell)
            except ValueError:
                unverifiable.append((f, "steps cell not an integer: %r" % cell))
                continue
            if tsv_int != int(src_val):
                mismatches[f] = (cell, src_val, 0)
            else:
                n_matched += 1
        else:
            try:
                tsv_val = float(cell)
            except ValueError:
                unverifiable.append((f, "cell not numeric: %r" % cell))
                continue
            tol = rounding_tol(cell)
            if abs(tsv_val - float(src_val)) > tol:
                mismatches[f] = (cell, src_val, tol)
            else:
                n_matched += 1
    return mismatches, unverifiable, n_matched


def attribute_primary(cells, candidates, repo, sources, log_cache):
    """Cell-evidence attribution among candidate job-ID mentions.

    Returns (primary_id, src, note, is_gap). is_gap is True when the best
    candidate's source largely contradicts the row's cells (<=1 field matched
    and >=1 mismatched) — a PROVENANCE GAP: the row's cells belong to a job
    that is not properly embedded. Highest n_matched wins; ties break to the
    earliest mention. Candidates without a source JSON are only used when no
    candidate has one (then first mention, reported as NO SOURCE)."""
    best = None  # ((n_matched, -position), jid, src, n_matched, n_mismatched)
    for pos, jid in candidates:
        src = source_values(repo, jid, sources, log_cache)
        if not src["json_present"]:
            continue
        mism, _, n_matched = compare_cells(cells, src)
        key = (n_matched, -pos)
        if best is None or key > best[0]:
            best = (key, jid, src, n_matched, len(mism))
    if best is None:
        pos, jid = candidates[0]
        src = source_values(repo, jid, sources, log_cache)
        return jid, src, "no candidate has a source JSON; primary = first mention", False
    # best = ((n_matched, -position), jid, src, n_matched, n_mismatched)
    _, jid, src, n_matched, n_mismatched = best
    first_jid = candidates[0][1]
    notes = []
    if jid != first_jid:
        notes.append("primary attributed to %s by cell evidence (first mention was %s)"
                     % (jid, first_jid))
    is_gap = n_matched <= 1 and n_mismatched >= 1
    if is_gap:
        notes.append("PROVENANCE GAP: cells largely contradict embedded candidate's "
                     "source (matched %d fields, mismatched %d) — cells belong to a job "
                     "that is not properly embedded" % (n_matched, n_mismatched))
    return jid, src, "; ".join(notes) if notes else None, is_gap


def validate_repo(repo, job=None):
    """Run the full validation. Returns a report dict (see format_report)."""
    tsv_path = os.path.join(repo, "results-jev.tsv")
    sources = load_sources(repo)
    log_cache = {}
    report = {
        "repo": repo, "tsv_path": tsv_path, "mode": job or "all",
        "n_source_jobs": len(sources),
        "rows_total": 0, "rows_raw": 0, "rows_correction": 0,
        "rows_aggregate_skipped": [], "rows_no_primary": [],
        "rows_comparison_skipped": [],
        "malformed": [], "ambiguity_notes": [],
        "mismatches": [],          # uncorrected raw-cell mismatches
        "provenance_gaps": [],     # rows whose cells contradict the embedded ID
        "corrected": [],           # historical, superseded
        "source_conflicts": [],
        "no_source": [],
        "unverifiable_cells": [],
        "job_source_summary": None,
    }
    if not os.path.exists(tsv_path):
        report["malformed"].append({"line": 0, "reason": "results-jev.tsv not found at %s" % tsv_path})
        return report

    with open(tsv_path, "r") as fh:
        lines = fh.read().split("\n")

    parsed = []  # dicts: line, kind, primary, cells, desc, mismatches, src
    for idx, raw in enumerate(lines, start=1):
        if idx == 1 or not raw.strip():
            continue  # header / blank
        report["rows_total"] += 1
        cells = raw.split("\t")
        if len(cells) != NCOLS:
            report["malformed"].append({
                "line": idx, "reason": "expected %d tab-separated fields, got %d"
                % (NCOLS, len(cells)), "snippet": raw[:80]})
            continue
        desc = cells[COL["description"]]
        kind, candidates, note = classify_row(desc)
        if note and kind not in ("no_primary", "comparison"):
            report["ambiguity_notes"].append({"line": idx, "note": note, "snippet": desc[:80]})
        if kind == "comparison":
            report["rows_comparison_skipped"].append(idx)
            if note:
                report["ambiguity_notes"].append({"line": idx, "note": note, "snippet": desc[:80]})
            continue
        if kind == "aggregate":
            if job is None or (candidates and any(j == job for _, j in candidates)):
                report["rows_aggregate_skipped"].append(idx)
            continue
        if kind == "no_primary":
            if job is None:
                report["rows_no_primary"].append(idx)
            continue
        # raw or correction: attribute primary
        gap = False
        verdict_marker = actual_primary = commit_prov = None
        if kind == "correction":
            primary = candidates[0][1]
            src = source_values(repo, primary, sources, log_cache)
            attr_note = None
            vm = VERDICT_SUPERSEDE_RE.search(desc)
            if vm:
                verdict_marker, actual_primary = vm.group(1).strip(), vm.group(2).lower()
            cp = COMMIT_PROV_RE.search(desc)
            if cp:
                commit_prov = (cp.group(1).lower(), cp.group(2).lower())
        else:
            primary, src, attr_note, gap = attribute_primary(cells, candidates, repo,
                                                             sources, log_cache)
        if attr_note:
            report["ambiguity_notes"].append({"line": idx, "note": attr_note,
                                              "snippet": desc[:80]})
        if job is not None and primary != job:
            continue
        if kind == "correction":
            report["rows_correction"] += 1
        else:
            report["rows_raw"] += 1
        for f in FLOAT_FIELDS:
            cell = cells[COL[f]].strip()
            if cell != "-":
                try:
                    float(cell)
                except ValueError:
                    report["malformed"].append({
                        "line": idx, "reason": "field %s not numeric: %r" % (f, cell),
                        "snippet": desc[:80]})
        try:
            if cells[COL["steps"]].strip() != "-":
                int(cells[COL["steps"]].strip())
        except ValueError:
            report["malformed"].append({
                "line": idx, "reason": "steps not an integer: %r" % cells[COL["steps"]],
                "snippet": desc[:80]})
        parsed.append({"line": idx, "kind": kind, "primary": primary,
                       "cells": cells, "desc": desc, "mismatches": {}, "src": src,
                       "gap": gap, "verdict_marker": verdict_marker,
                       "actual_primary": actual_primary, "commit_prov": commit_prov})

    # source comparison
    for row in parsed:
        jid = row["primary"]
        src = row["src"]
        if not src["json_present"]:
            report["no_source"].append({"line": row["line"], "job": jid,
                                        "snippet": row["desc"][:80]})
            continue
        mismatches, unverifiable, _ = compare_cells(row["cells"], src)
        row["mismatches"] = mismatches
        for f, reason in unverifiable:
            if reason == "source lacks field":
                report["unverifiable_cells"].append(
                    {"line": row["line"], "job": jid, "field": f, "reason": reason})
        for f in FLOAT_FIELDS:
            jv = src["fields"].get(f)
            lv = src["log_fields"].get(f)
            if jv is None or lv is None:
                continue
            try:
                if abs(float(jv) - float(lv)) > rounding_tol(repr(lv)):
                    report["source_conflicts"].append({
                        "job": jid, "field": f, "json": jv, "log": lv,
                        "log_path": src["log_path"]})
            except (ValueError, TypeError):
                pass
        if "steps" in src["fields"] and "num_steps" in src["log_fields"]:
            if int(src["fields"]["steps"]) != int(src["log_fields"]["num_steps"]):
                report["source_conflicts"].append({
                    "job": jid, "field": "steps", "json": src["fields"]["steps"],
                    "log": src["log_fields"]["num_steps"], "log_path": src["log_path"]})

    if job is not None:
        src = source_values(repo, job, sources, log_cache)
        if src["json_present"]:
            report["job_source_summary"] = {"job": job, "fields": src["fields"],
                                            "log_path": src["log_path"]}
        # keep attribution notes focused on the selected job's rows
        keep_lines = {r["line"] for r in parsed}
        report["ambiguity_notes"] = [a for a in report["ambiguity_notes"]
                                     if a["line"] in keep_lines]

    # ---- correction mechanisms -------------------------------------------------
    # (1) ordinary chain: later row, same primary, same commit cell, field matches
    # (2) commit-provenance phrase: later correction row carries
    #     "commit-provenance correction from OLD to NEW"; earlier row with same
    #     primary and commit cell == OLD may link even though commit cells differ
    # (3) verdict-marker gap link: later correction row carries
    #     "supersedes verdict marker: M; actual primary job P"; an earlier
    #     PROVENANCE GAP row whose desc contains M is explained when P's source
    #     matches the gap row's cells (cell evidence)
    def field_matches_later(later, f):
        if f in later["mismatches"]:
            return False
        cell = later["cells"][COL[f]].strip()
        return cell != "-"

    for row in parsed:
        if row["gap"]:
            continue  # gaps handled separately below
        for f, (tsv_val, src_val, tol) in row["mismatches"].items():
            corrected_by = None
            c1 = row["cells"][COL["commit"]].strip().lower()
            for later in parsed:
                if later["line"] <= row["line"] or later["primary"] != row["primary"]:
                    continue
                c2 = later["cells"][COL["commit"]].strip().lower()
                if later.get("commit_prov"):
                    old, new = later["commit_prov"]
                    # mechanism (2): explicit phrase + both IDs present; the
                    # earlier row's commit cell must equal OLD
                    if c1 != old:
                        continue
                else:
                    # mechanism (1): ordinary chain requires same commit cell
                    if c1 != "-" and c2 != "-" and c1 != c2:
                        continue
                if field_matches_later(later, f):
                    corrected_by = later["line"]
                    break
            entry = {"line": row["line"], "job": row["primary"], "field": f,
                     "tsv": tsv_val, "source": src_val, "tol": tol,
                     "kind": row["kind"], "snippet": row["desc"][:90]}
            if corrected_by is not None:
                entry["corrected_by_line"] = corrected_by
                report["corrected"].append(entry)
            else:
                report["mismatches"].append(entry)

    # provenance gaps: categorized separately; explained only by a targeted
    # later correction naming the frozen verdict marker + actual primary ID
    for row in parsed:
        if not row["gap"]:
            continue
        gap_entry = {"line": row["line"], "job": row["primary"],
                     "fields": dict(row["mismatches"]), "snippet": row["desc"][:90],
                     "explained_by": None}
        for later in parsed:
            if later["line"] <= row["line"] or not later.get("verdict_marker"):
                continue
            if later["verdict_marker"] not in row["desc"]:
                continue  # marker must name THIS frozen verdict row
            actual = later.get("actual_primary")
            if not actual:
                continue
            src_actual = source_values(repo, actual, sources, log_cache)
            if not src_actual["json_present"]:
                continue
            _, _, n_matched = compare_cells(row["cells"], src_actual)
            if n_matched >= 6:  # cell evidence: gap row's cells belong to actual primary
                gap_entry["explained_by"] = later["line"]
                gap_entry["actual_primary"] = actual
                break
        report["provenance_gaps"].append(gap_entry)
    return report


def format_report(report):
    out = []
    out.append("=== results-jev.tsv validation (mode=%s) ===" % report["mode"])
    out.append("repo: %s" % report["repo"])
    out.append("sources: %d done JSONs in pool/done/ (+ logs where available)"
               % report["n_source_jobs"])
    out.append("rows: %d data rows | raw=%d correction=%d | aggregate-skipped=%d | "
               "comparison-skipped=%d | no-primary=%d | malformed=%d"
               % (report["rows_total"], report["rows_raw"], report["rows_correction"],
                  len(report["rows_aggregate_skipped"]),
                  len(report["rows_comparison_skipped"]),
                  len(report["rows_no_primary"]),
                  len(report["malformed"])))
    if report["job_source_summary"]:
        s = report["job_source_summary"]
        out.append("")
        out.append("-- source summary for job %s (log: %s)" % (s["job"], s["log_path"]))
        for f in ALL_FIELDS:
            if f in s["fields"]:
                out.append("   %-12s %s" % (f, s["fields"][f]))
    if report["mismatches"]:
        out.append("")
        out.append("UNCCORRECTED MISMATCHES (%d):" % len(report["mismatches"]))
        for m in report["mismatches"]:
            out.append("  line %d job %s field %s: TSV %r vs source %r (tol %g)%s"
                       % (m["line"], m["job"], m["field"], m["tsv"], m["source"],
                          m["tol"], "" if m["kind"] == "raw" else " [%s row]" % m["kind"]))
            out.append("      desc: %s" % m["snippet"])
    if report["provenance_gaps"]:
        out.append("")
        n_unexplained = sum(1 for g in report["provenance_gaps"] if not g["explained_by"])
        out.append("PROVENANCE GAPS (%d total, %d unexplained):"
                   % (len(report["provenance_gaps"]), n_unexplained))
        for g in report["provenance_gaps"]:
            status = ("EXPLAINED by line %d (actual primary %s)"
                      % (g["explained_by"], g.get("actual_primary"))
                      if g["explained_by"] else "UNEXPLAINED")
            out.append("  line %d job %s [%s] fields=%s"
                       % (g["line"], g["job"], status, sorted(g["fields"].keys())))
            out.append("      desc: %s" % g["snippet"])
    if report["corrected"]:
        out.append("")
        out.append("CORRECTED HISTORICAL MISMATCHES (%d, superseded by later rows — exit-neutral):"
                   % len(report["corrected"]))
        for m in report["corrected"]:
            out.append("  line %d job %s field %s: TSV %r vs source %r -> superseded by line %d"
                       % (m["line"], m["job"], m["field"], m["tsv"], m["source"],
                          m["corrected_by_line"]))
            out.append("      desc: %s" % m["snippet"])
    if report["source_conflicts"]:
        out.append("")
        out.append("SOURCE CONFLICTS (done JSON vs log, exit-neutral warnings): %d"
                   % len(report["source_conflicts"]))
        for c in report["source_conflicts"]:
            out.append("  job %s field %s: JSON %r vs log %r (%s)"
                       % (c["job"], c["field"], c["json"], c["log"], c["log_path"]))
    if report["malformed"]:
        out.append("")
        out.append("MALFORMED ROWS (%d):" % len(report["malformed"]))
        for m in report["malformed"]:
            out.append("  line %s: %s | %s" % (m["line"], m["reason"], m.get("snippet", "")))
    if report["no_source"]:
        out.append("")
        out.append("NO SOURCE JSON (unverifiable, exit-neutral): %d" % len(report["no_source"]))
        for n in report["no_source"]:
            out.append("  line %d job %s | %s" % (n["line"], n["job"], n["snippet"]))
    if report["unverifiable_cells"]:
        out.append("")
        out.append("SOURCE LACKS FIELD (skipped cells, exit-neutral): %d"
                   % len(report["unverifiable_cells"]))
        for u in report["unverifiable_cells"][:20]:
            out.append("  line %d job %s field %s: %s" % (u["line"], u["job"], u["field"], u["reason"]))
        if len(report["unverifiable_cells"]) > 20:
            out.append("  ... and %d more" % (len(report["unverifiable_cells"]) - 20))
    if report["ambiguity_notes"]:
        important = [a for a in report["ambiguity_notes"]
                     if "PROVENANCE GAP" in a["note"] or "attributed to" in a["note"]]
        routine = [a for a in report["ambiguity_notes"] if a not in important]
        out.append("")
        out.append("ATTRIBUTION NOTES (multi-ID rows / cell-evidence attribution): %d"
                   % len(report["ambiguity_notes"]))
        for a in important:
            out.append("  line %d: %s" % (a["line"], a["note"]))
        for a in routine[:10]:
            out.append("  line %d: %s" % (a["line"], a["note"]))
        if len(routine) > 10:
            out.append("  ... and %d more routine marker notes" % (len(routine) - 10))
    out.append("")
    n_unexplained_gaps = sum(1 for g in report["provenance_gaps"] if not g["explained_by"])
    n_bad = (len(report["mismatches"]) + len(report["malformed"]) + n_unexplained_gaps)
    out.append("SUMMARY: uncorrected_mismatches=%d unexplained_provenance_gaps=%d malformed=%d "
               "corrected_historical=%d explained_gaps=%d source_conflicts=%d -> EXIT %d"
               % (len(report["mismatches"]), n_unexplained_gaps, len(report["malformed"]),
                  len(report["corrected"]),
                  sum(1 for g in report["provenance_gaps"] if g["explained_by"]),
                  len(report["source_conflicts"]),
                  1 if n_bad else 0))
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only validator for results-jev.tsv "
                                           "against pool/done JSONs and logs.")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="validate all rows")
    group.add_argument("--job", metavar="ID", help="validate only rows whose primary "
                                                   "embedded job ID is ID (8 hex chars)")
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="repo root containing results-jev.tsv and pool/ (default: parent of tools/)")
    args = ap.parse_args(argv)
    job = None
    if args.job:
        job = args.job.strip().lower()
        if not JOB_ID_RE.match(job):
            ap.error("--job must be an 8-char lowercase hex job ID, got %r" % args.job)
    report = validate_repo(args.repo, job=job)
    print(format_report(report))
    n_unexplained_gaps = sum(1 for g in report["provenance_gaps"] if not g["explained_by"])
    n_bad = (len(report["mismatches"]) + len(report["malformed"]) + n_unexplained_gaps)
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
