#!/usr/bin/env python3
"""test_validate_results.py — unittest suite for tools/validate_results.py.

All fixtures are built in tempfile.TemporaryDirectory (fake repo trees with
results-jev.tsv + pool/done/*.json + pool/logs/*.log). The real repo is never
touched. Run from the repo root:

    python3 tools/test_validate_results.py -v
    # or: cd tools && python3 -m unittest test_validate_results -v

Coverage (per manager spec): ID-vs-row-position, reference-ID ambiguity,
decimal rounding, corrected mismatch, uncorrected mismatch, malformed TSV,
missing source JSON/log behavior — plus correction-row-self-error, --job mode
filtering, aggregate skip + [raw] override, old-schema source-lacks-field,
and JSON-vs-log source conflicts.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validate_results as vr

HEADER = "commit\tval_nll\tval_brier\tval_kl\tval_acc\tval_ece\tlatency_ms\tsteps\tstatus\tdescription"


def cell(commit, nll, brier, kl, acc, ece, lat, steps, status, desc):
    return "\t".join([commit, nll, brier, kl, acc, ece, lat, steps, status, desc])


def make_repo(root, rows, jobs):
    """rows: list of TSV line strings (without header). jobs: dict id ->
    {'commit': str, 'metrics': {...}, 'log': str-or-None (log body)}."""
    os.makedirs(os.path.join(root, "pool", "done"), exist_ok=True)
    os.makedirs(os.path.join(root, "pool", "logs"), exist_ok=True)
    with open(os.path.join(root, "results-jev.tsv"), "w") as fh:
        fh.write(HEADER + "\n")
        for r in rows:
            fh.write(r + "\n")
    for jid, spec in jobs.items():
        log_rel = os.path.join("pool", "logs", jid + ".log")
        log_abs = os.path.join(root, log_rel)
        if spec.get("log") is not None:
            with open(log_abs, "w") as fh:
                fh.write(spec["log"])
        done = {"id": jid, "commit": spec.get("commit", "abcdef0"),
                "metrics": spec.get("metrics", {}),
                "log": log_abs if spec.get("log") is not None else
                       os.path.join(root, "pool", "logs", "nonexistent_" + jid + ".log")}
        with open(os.path.join(root, "pool", "done", jid + ".json"), "w") as fh:
            json.dump(done, fh)


def log_body(nll="0.716858", brier="0.008536", kl="0.022810", acc="0.926200",
             ece="0.014283", lat="1.543", steps="38400"):
    return ("val_nll:          %s\nval_brier:        %s\nval_kl:           %s\n"
            "val_acc:          %s\nval_ece:          %s\nlatency_ms:       %s\n"
            "num_steps:        %s\n" % (nll, brier, kl, acc, ece, lat, steps))


def std_metrics(nll=0.716858, lat=1.543, steps=38400):
    return {"val_nll": nll, "val_brier": 0.008536, "val_kl": 0.022810,
            "val_acc": 0.9262, "val_ece": 0.014283, "latency_ms": lat,
            "num_steps": steps, "exit_code": 0}


def run_cli(repo, *args):
    """Run vr.main with stdout captured; return (exit_code, output)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = vr.main(list(args) + ["--repo", repo])
    return code, buf.getvalue()


class TestClassifyRow(unittest.TestCase):
    def test_correction_marker(self):
        kind, cands, _ = vr.classify_row(
            "APPEND-ONLY PROVENANCE CORRECTION for embedded job ID cea379e6: ...")
        self.assertEqual(kind, "correction")
        self.assertEqual([j for _, j in cands], ["cea379e6"])

    def test_aggregate_markers(self):
        for desc in ("loop9-b PAIRED VERDICT (jobs cea379e6 seed42 + 811fd6ed seed123)",
                     "loop7-a PAIRED VERDICT (mean of seeds 42+123 vs canonical pairs)",
                     "combo (jobs d47e09b9 + 85ea819d) mean nll 0.714",
                     "x vs refs 5bac04c5 + 0752b708"):
            kind, cands, _ = vr.classify_row(desc)
            self.assertEqual(kind, "aggregate", desc)
            self.assertEqual(cands, [])

    def test_raw_override(self):
        kind, cands, _ = vr.classify_row(
            "PAIRED VERDICT ... [raw] cells below are job aaaaaaaa raw metrics job aaaaaaaa")
        self.assertEqual(kind, "raw")
        self.assertEqual([j for _, j in cands], ["aaaaaaaa"])

    def test_reference_job_excluded(self):
        kind, cands, _ = vr.classify_row(
            "seed42 run (job aaaaaaaa): nll 0.7 vs canonical reference job bbbbbbbb (nll 0.5)")
        self.assertEqual(kind, "raw")
        self.assertEqual([j for _, j in cands], ["aaaaaaaa"])

    def test_capitalized_job_mention_is_candidate(self):
        # real line 32/36 pattern: primary mentioned last as "Job <id>."
        kind, cands, _ = vr.classify_row(
            "run ... paired confirmation submitted (job bbbbbbbb) against base. Job aaaaaaaa.")
        self.assertEqual(kind, "raw")
        self.assertEqual([j for _, j in cands], ["bbbbbbbb", "aaaaaaaa"])

    def test_multi_id_note(self):
        kind, cands, note = vr.classify_row(
            "run (job aaaaaaaa) vs pair job bbbbbbbb and job cccccccc")
        self.assertEqual([j for _, j in cands], ["aaaaaaaa", "bbbbbbbb", "cccccccc"])
        self.assertIsNotNone(note)
        self.assertIn("cell evidence", note)

    def test_no_primary(self):
        kind, cands, _ = vr.classify_row("Jev baseline: first GPU run, no ids here")
        self.assertEqual((kind, cands), ("no_primary", []))

    def test_weak_paired_mean_mention_stays_raw(self):
        # real line 66 pattern: raw seed42 row mentioning a historical paired mean
        kind, cands, _ = vr.classify_row(
            "loop7-a seed42 (retest; failed paired at 2387 steps, paired mean +0.029); "
            "job e7ed87f0, Modal T4, EXACTLY 38400 steps")
        self.assertEqual(kind, "raw")
        self.assertEqual([j for _, j in cands], ["e7ed87f0"])


class TestRoundingTolerance(unittest.TestCase):
    def test_half_unit_last_decimal(self):
        self.assertAlmostEqual(vr.rounding_tol("1.560"), 0.0005, places=9)
        # 6-decimal cell -> half a unit of the 6th decimal (plus 1e-12 epsilon)
        self.assertAlmostEqual(vr.rounding_tol("0.716858"), 5e-7, places=9)
        self.assertLessEqual(abs(vr.rounding_tol("0.716858") - 5e-7), 2e-12)  # float eps margin

    def test_integer_cell_requires_exact(self):
        self.assertEqual(vr.rounding_tol("2"), 1e-9)


class ValidatorFixtureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_id_vs_row_position(self):
        """Rows are located by embedded ID, never by row number: shifting a
        row's position must not change the finding for that job."""
        jobs = {"aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(), "log": log_body()}}
        bad_row = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                       "0.014283", "9.999", "38400", "diagnostic",
                       "run (job aaaaaaaa): latency wrong")
        with tempfile.TemporaryDirectory() as r1:
            make_repo(r1, [bad_row], jobs)  # bad row at line 2
            rep1 = vr.validate_repo(r1)
        with tempfile.TemporaryDirectory() as r2:
            # same bad row now at line 5 after three filler rows
            fillers = [cell("abcdef0", "-", "-", "-", "-", "-", "-", "-", "diagnostic",
                            "filler no id %d" % i) for i in range(3)]
            make_repo(r2, fillers + [bad_row], jobs)
            rep2 = vr.validate_repo(r2)
        # both find exactly one uncorrected latency mismatch for aaaaaaaa...
        self.assertEqual(len(rep1["mismatches"]), 1)
        self.assertEqual(len(rep2["mismatches"]), 1)
        self.assertEqual(rep1["mismatches"][0]["job"], "aaaaaaaa")
        self.assertEqual(rep2["mismatches"][0]["job"], "aaaaaaaa")
        self.assertEqual(rep2["mismatches"][0]["field"], "latency_ms")
        # ...but at different line numbers (position-independent identification)
        self.assertEqual(rep1["mismatches"][0]["line"], 2)
        self.assertEqual(rep2["mismatches"][0]["line"], 5)
        # a LATER matching row for the same job corrects the earlier mismatch
        with tempfile.TemporaryDirectory() as r3:
            good_row = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                            "0.014283", "1.543", "38400", "diagnostic",
                            "run (job aaaaaaaa): latency right")
            make_repo(r3, [bad_row, good_row], jobs)
            rep3 = vr.validate_repo(r3)
        self.assertEqual(rep3["mismatches"], [])
        self.assertEqual(len(rep3["corrected"]), 1)
        self.assertEqual(rep3["corrected"][0]["corrected_by_line"], 3)

    def test_reference_id_ambiguity(self):
        jobs = {
            "aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(), "log": log_body()},
            "bbbbbbbb": {"commit": "bbbbbb0", "metrics": std_metrics(nll=0.5, lat=9.9), "log": None},
        }
        # raw row: primary aaaaaaaa, reference job bbbbbbbb mentioned later;
        # cells match aaaaaaaa's source, NOT bbbbbbbb's
        raw = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                   "0.014283", "1.543", "38400", "diagnostic",
                   "seed42 (job aaaaaaaa): nll 0.7169 vs canonical reference job bbbbbbbb (nll 0.5)")
        # aggregate row: cells match NEITHER source; must be skipped
        agg = cell("abcdef0", "0.600000", "0.010000", "0.030000", "0.910000",
                   "0.015000", "1.558", "38400", "inconclusive",
                   "PAIRED VERDICT (jobs aaaaaaaa seed42 + bbbbbbbb seed123 vs refs): mean 0.6")
        make_repo(self.root, [raw, agg], jobs)
        rep = vr.validate_repo(self.root)
        self.assertEqual(rep["mismatches"], [], "reference ID must not become primary")
        self.assertEqual(rep["rows_aggregate_skipped"], [3])
        self.assertEqual(rep["rows_raw"], 1)

    def test_decimal_rounding(self):
        jobs = {"aaaaaaaa": {"commit": "abcdef0",
                             "metrics": std_metrics(nll=0.1234565, lat=1.543),
                             "log": log_body(nll="0.123457", lat="1.543")}}
        ok_rounded = cell("abcdef0", "0.123457", "0.008536", "0.022810", "0.926200",
                          "0.014283", "1.543", "38400", "diagnostic",
                          "run (job aaaaaaaa): rounded nll ok")  # |0.123457-0.1234565|=5e-7 <= tol
        bad_latency = cell("abcdef0", "0.123457", "0.008536", "0.022810", "0.926200",
                           "0.014283", "1.560", "38400", "diagnostic",
                           "run (job aaaaaaaa): latency transcription error")
        make_repo(self.root, [ok_rounded, bad_latency], jobs)
        rep = vr.validate_repo(self.root)
        fields = {(m["line"], m["field"]) for m in rep["mismatches"]}
        self.assertEqual(fields, {(3, "latency_ms")}, "rounding within tolerance must pass; "
                                                     "1.560 vs 1.543 must fail")
        m = rep["mismatches"][0]
        self.assertEqual(m["job"], "aaaaaaaa")
        self.assertEqual(m["tsv"], "1.560")
        self.assertEqual(m["source"], 1.543)
        self.assertIn("latency transcription error", m["snippet"])

    def test_corrected_mismatch_exit_zero(self):
        jobs = {"cea379e6": {"commit": "274363c", "metrics": std_metrics(), "log": log_body()}}
        historical = cell("274363c", "0.716858", "0.008536", "0.022810", "0.926200",
                          "0.014283", "1.560", "38400", "inconclusive",
                          "seed42 (job cea379e6): latency 1.560 historical")
        correction = cell("274363c", "0.716858", "0.008536", "0.022810", "0.926200",
                          "0.014283", "1.543", "38400", "diagnostic",
                          "APPEND-ONLY PROVENANCE CORRECTION for embedded job ID cea379e6: "
                          "historical latency_ms cell 1.560 was a transcription error; "
                          "authoritative done JSON and log record 1.543. This row supersedes.")
        make_repo(self.root, [historical, correction], jobs)
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 0, "corrected historical mismatch must be exit-neutral\n" + out)
        self.assertIn("CORRECTED HISTORICAL MISMATCHES (1", out)
        self.assertIn("superseded by line 3", out)
        self.assertNotIn("UNCCORRECTED MISMATCHES (", out)
        self.assertIn("SUMMARY: uncorrected_mismatches=0", out)
        rep = vr.validate_repo(self.root)
        self.assertEqual(len(rep["corrected"]), 1)
        self.assertEqual(rep["corrected"][0]["corrected_by_line"], 3)
        self.assertEqual(rep["mismatches"], [])

    def test_uncorrected_mismatch_exit_one(self):
        jobs = {"aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(), "log": log_body()}}
        row = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                   "0.014283", "1.560", "38400", "diagnostic",
                   "run (job aaaaaaaa): bad latency, no correction")
        make_repo(self.root, [row], jobs)
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 1)
        self.assertIn("UNCCORRECTED MISMATCHES (1)", out)
        self.assertIn("job aaaaaaaa field latency_ms: TSV '1.560' vs source 1.543", out)
        self.assertIn("bad latency, no correction", out)

    def test_correction_row_itself_wrong(self):
        jobs = {"aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(), "log": log_body()}}
        correction = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                          "0.014283", "7.777", "38400", "diagnostic",
                          "APPEND-ONLY PROVENANCE CORRECTION for embedded job ID aaaaaaaa: "
                          "but this correction row itself has a wrong latency")
        make_repo(self.root, [correction], jobs)
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 1)
        self.assertIn("field latency_ms: TSV '7.777' vs source 1.543", out)
        self.assertIn("[correction row]", out)

    def test_malformed_tsv(self):
        jobs = {"aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(), "log": log_body()}}
        good = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                    "0.014283", "1.543", "38400", "diagnostic", "run (job aaaaaaaa) ok")
        short_row = "abcdef0\t0.716858\t0.008536"  # only 3 fields
        nonnumeric = cell("abcdef0", "not_a_number", "0.008536", "0.022810", "0.926200",
                          "0.014283", "1.543", "38400", "diagnostic", "run (job aaaaaaaa) bad nll")
        bad_steps = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                         "0.014283", "1.543", "many", "diagnostic", "run (job aaaaaaaa) bad steps")
        make_repo(self.root, [good, short_row, nonnumeric, bad_steps], jobs)
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 1)
        self.assertIn("MALFORMED ROWS (3)", out)
        self.assertIn("expected 10 tab-separated fields, got 3", out)
        self.assertIn("field val_nll not numeric", out)
        self.assertIn("steps not an integer", out)

    def test_missing_source_json_and_log(self):
        # row references a job with no done JSON at all (ffffffff = valid hex, absent)
        ghost = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                     "0.014283", "1.543", "38400", "diagnostic",
                     "run (job ffffffff): no source anywhere")
        # job with done JSON but missing log file
        jobs = {"aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(), "log": None}}
        make_repo(self.root, [ghost], jobs)
        # add the JSON-only job's row after building (log absent on disk)
        with open(os.path.join(self.root, "results-jev.tsv"), "a") as fh:
            fh.write(cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                          "0.014283", "1.543", "38400", "diagnostic",
                          "run (job aaaaaaaa): json only, log missing") + "\n")
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 0, "missing sources are exit-neutral\n" + out)
        self.assertIn("NO SOURCE JSON (unverifiable, exit-neutral): 1", out)
        self.assertIn("job ffffffff", out)
        rep = vr.validate_repo(self.root)
        self.assertEqual(rep["mismatches"], [])
        self.assertEqual(len(rep["no_source"]), 1)

    def test_source_conflict_json_vs_log(self):
        jobs = {"aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(lat=1.543),
                             "log": log_body(lat="9.999")}}  # log disagrees with JSON
        row = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                   "0.014283", "1.543", "38400", "diagnostic",
                   "run (job aaaaaaaa): TSV matches JSON")
        make_repo(self.root, [row], jobs)
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 0, "source conflicts are exit-neutral warnings\n" + out)
        self.assertIn("SOURCE CONFLICTS", out)
        self.assertIn("job aaaaaaaa field latency_ms: JSON 1.543 vs log 9.999", out)
        rep = vr.validate_repo(self.root)
        self.assertEqual(rep["mismatches"], [])

    def test_old_schema_source_lacks_field(self):
        jobs = {"aaaaaaaa": {"commit": "abcdef0",
                             "metrics": {"val_all_ce": 0.9, "val_action_ce": 0.8,
                                         "num_steps": 2387, "exit_code": 0},
                             "log": None}}
        row = cell("abcdef0", "0.900000", "-", "-", "-", "-", "-", "2387", "diagnostic",
                   "old-schema run (job aaaaaaaa)")
        make_repo(self.root, [row], jobs)
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 0)
        self.assertIn("SOURCE LACKS FIELD", out)
        rep = vr.validate_repo(self.root)
        lacked = {u["field"] for u in rep["unverifiable_cells"]}
        self.assertIn("val_nll", lacked)
        self.assertEqual(rep["mismatches"], [])

    def test_job_mode_filter(self):
        jobs = {
            "aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(), "log": log_body()},
            "bbbbbbbb": {"commit": "bbbbbb0", "metrics": std_metrics(nll=0.5, lat=2.0),
                         "log": log_body(nll="0.500000", lat="2.000")},
        }
        row_a_bad = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                         "0.014283", "1.560", "38400", "diagnostic", "run (job aaaaaaaa) bad")
        row_b_bad = cell("bbbbbb0", "0.500000", "0.008536", "0.022810", "0.926200",
                         "0.014283", "9.999", "38400", "diagnostic", "run (job bbbbbbbb) bad")
        make_repo(self.root, [row_a_bad, row_b_bad], jobs)
        code, out = run_cli(self.root, "--job", "aaaaaaaa")
        self.assertEqual(code, 1)
        self.assertIn("job aaaaaaaa", out)
        self.assertNotIn("job bbbbbbbb field", out)
        self.assertIn("source summary for job aaaaaaaa", out)
        code2, out2 = run_cli(self.root, "--job", "bbbbbbbb")
        self.assertEqual(code2, 1)
        self.assertIn("job bbbbbbbb field latency_ms: TSV '9.999' vs source 2.0", out2)
        self.assertNotIn("job aaaaaaaa field", out2)

    def test_job_mode_invalid_id(self):
        with self.assertRaises(SystemExit) as cm:
            run_cli(self.root, "--job", "nothex")
        self.assertEqual(cm.exception.code, 2)

    def test_dash_cells_skipped(self):
        jobs = {"aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(), "log": log_body()}}
        row = cell("abcdef0", "-", "-", "-", "-", "-", "-", "-", "diagnostic",
                   "offline analysis (job aaaaaaaa) no GPU cells")
        make_repo(self.root, [row], jobs)
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 0)
        rep = vr.validate_repo(self.root)
        self.assertEqual(rep["mismatches"], [])


    def test_cell_evidence_attribution_capitalized_primary(self):
        """Real line-36 pattern: reference mentioned FIRST as '(job bbbbbbbb)',
        true primary mentioned LAST as capitalized 'Job aaaaaaaa.' — cells
        match aaaaaaaa's source, so attribution must pick aaaaaaaa."""
        jobs = {
            "aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(), "log": log_body()},
            "bbbbbbbb": {"commit": "bbbbbb0", "metrics": std_metrics(nll=0.5, lat=9.9),
                         "log": log_body(nll="0.500000", lat="9.900")},
        }
        row = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                   "0.014283", "1.543", "38400", "diagnostic",
                   "seed42 run ... paired rerun submitted (job bbbbbbbb) vs base. Job aaaaaaaa.")
        make_repo(self.root, [row], jobs)
        rep = vr.validate_repo(self.root)
        self.assertEqual(rep["mismatches"], [],
                         "cell evidence must attribute to aaaaaaaa, not the first-mentioned reference")
        notes = [a["note"] for a in rep["ambiguity_notes"]]
        self.assertTrue(any("attributed to aaaaaaaa by cell evidence" in n for n in notes),
                        "attribution change must be noted: %s" % notes)

    def test_provenance_gap_categorized(self):
        """Sole embedded candidate whose source contradicts the cells: categorized
        as PROVENANCE GAP (not dumped into raw mismatches); unexplained -> exit 1."""
        jobs = {"bbbbbbbb": {"commit": "bbbbbb0",
                             "metrics": {"val_nll": 0.5, "val_brier": 0.09, "val_kl": 0.09,
                                         "val_acc": 0.5, "val_ece": 0.09, "latency_ms": 9.9,
                                         "num_steps": 100, "exit_code": 0},
                             "log": log_body(nll="0.500000", brier="0.090000", kl="0.090000",
                                             acc="0.500000", ece="0.090000", lat="9.900",
                                             steps="100")}}
        row = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                   "0.014283", "1.543", "38400", "discard",
                   "VERDICT row ... reference (job bbbbbbbb) ... cells actually from another job")
        make_repo(self.root, [row], jobs)
        rep = vr.validate_repo(self.root)
        self.assertEqual(rep["mismatches"], [], "gap fields must not be dumped into raw mismatches")
        self.assertEqual(len(rep["provenance_gaps"]), 1)
        gap = rep["provenance_gaps"][0]
        self.assertIsNone(gap["explained_by"])
        self.assertEqual(gap["job"], "bbbbbbbb")
        self.assertGreaterEqual(len(gap["fields"]), 6)
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 1, "unexplained provenance gap must fail the audit")
        self.assertIn("PROVENANCE GAPS (1 total, 1 unexplained)", out)

    def test_chain_requires_same_commit_cell(self):
        """A later row with the same primary but a DIFFERENT commit cell must not
        supersede (real line-63->68 bogus-chain pattern)."""
        jobs = {"aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(), "log": log_body()}}
        bad = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                   "0.014283", "9.999", "38400", "diagnostic", "run (job aaaaaaaa) bad latency")
        # later row, same primary, good latency, but DIFFERENT commit cell
        other_provenance = cell("fffffff", "0.716858", "0.008536", "0.022810", "0.926200",
                                "0.014283", "1.543", "38400", "diagnostic",
                                "run (job aaaaaaaa) other commit provenance")
        make_repo(self.root, [bad, other_provenance], jobs)
        rep = vr.validate_repo(self.root)
        lat_mism = [m for m in rep["mismatches"] if m["field"] == "latency_ms" and m["line"] == 2]
        self.assertEqual(len(lat_mism), 1, "different commit cell must block the correction chain")
        self.assertEqual(rep["corrected"], [])
        # same commit cell -> chain allowed
        with tempfile.TemporaryDirectory() as r2:
            good_same_commit = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                                    "0.014283", "1.543", "38400", "diagnostic",
                                    "run (job aaaaaaaa) re-listed with correct latency")
            make_repo(r2, [bad, good_same_commit], jobs)
            rep2 = vr.validate_repo(r2)
        self.assertEqual([m for m in rep2["mismatches"] if m["field"] == "latency_ms"], [])
        self.assertEqual(len(rep2["corrected"]), 1)
        self.assertEqual(rep2["corrected"][0]["corrected_by_line"], 3)


    def test_provenance_gap_superseded_by_verdict_marker(self):
        """Real line-63 pattern: gap row names only reference job; a later targeted
        correction naming the frozen verdict marker + actual primary (whose source
        matches the gap row's cells) explains it -> exit 0."""
        jobs = {
            "bbbbbbbb": {"commit": "bbbbbb0",
                         "metrics": {"val_nll": 0.5, "val_brier": 0.09, "val_kl": 0.09,
                                     "val_acc": 0.5, "val_ece": 0.09, "latency_ms": 9.9,
                                     "num_steps": 100, "exit_code": 0},
                         "log": log_body(nll="0.500000", brier="0.090000", kl="0.090000",
                                         acc="0.500000", ece="0.090000", lat="9.900", steps="100")},
            "aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(), "log": log_body()},
        }
        gap_row = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                       "0.014283", "1.543", "38400", "discard",
                       "loop8-b muon_lr 0.005 VERDICT at canonical 38400 steps: single-seed "
                       "evidence ... reference (job bbbbbbbb) ... cells belong to actual primary")
        correction = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                          "0.014283", "1.543", "38400", "diagnostic",
                          "APPEND-ONLY PROVENANCE CORRECTION for embedded job ID aaaaaaaa: "
                          "supersedes verdict marker: loop8-b muon_lr 0.005 VERDICT; actual "
                          "primary job aaaaaaaa. The frozen verdict row named only reference "
                          "job bbbbbbbb (reference-only). No metric verdict changes.")
        make_repo(self.root, [gap_row, correction], jobs)
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 0, "targeted verdict-marker correction must explain the gap\n" + out)
        rep = vr.validate_repo(self.root)
        self.assertEqual(len(rep["provenance_gaps"]), 1)
        self.assertEqual(rep["provenance_gaps"][0]["explained_by"], 3)
        self.assertEqual(rep["provenance_gaps"][0]["actual_primary"], "aaaaaaaa")
        self.assertIn("PROVENANCE GAPS (1 total, 0 unexplained)", out)

    def test_bogus_cross_experiment_correction_fails(self):
        """A later correction that does NOT name this row's verdict marker, or names
        an actual primary whose source contradicts the cells, must NOT explain the gap."""
        jobs = {
            "bbbbbbbb": {"commit": "bbbbbb0",
                         "metrics": {"val_nll": 0.5, "val_brier": 0.09, "val_kl": 0.09,
                                     "val_acc": 0.5, "val_ece": 0.09, "latency_ms": 9.9,
                                     "num_steps": 100, "exit_code": 0},
                         "log": log_body(nll="0.500000", brier="0.090000", kl="0.090000",
                                         acc="0.500000", ece="0.090000", lat="9.900", steps="100")},
            "aaaaaaaa": {"commit": "abcdef0", "metrics": std_metrics(), "log": log_body()},
        }
        gap_row = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                       "0.014283", "1.543", "38400", "discard",
                       "loop8-b muon_lr 0.005 VERDICT ... reference (job bbbbbbbb) ...")
        # bogus 1: correction names a DIFFERENT verdict marker (cross-experiment)
        bogus_marker = cell("abcdef0", "0.716858", "0.008536", "0.022810", "0.926200",
                            "0.014283", "1.543", "38400", "diagnostic",
                            "APPEND-ONLY PROVENANCE CORRECTION for embedded job ID aaaaaaaa: "
                            "supersedes verdict marker: some OTHER experiment VERDICT; actual "
                            "primary job aaaaaaaa.")
        # bogus 2: marker matches but actual primary's source contradicts the cells
        bogus_primary = cell("bbbbbb0", "0.500000", "0.090000", "0.090000", "0.500000",
                             "0.090000", "9.900", "100", "diagnostic",
                             "APPEND-ONLY PROVENANCE CORRECTION for embedded job ID bbbbbbbb: "
                             "supersedes verdict marker: loop8-b muon_lr 0.005 VERDICT; actual "
                             "primary job bbbbbbbb.")
        make_repo(self.root, [gap_row, bogus_marker], jobs)
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 1, "wrong-marker correction must not explain the gap")
        self.assertIn("PROVENANCE GAPS (1 total, 1 unexplained)", out)
        with tempfile.TemporaryDirectory() as r2:
            make_repo(r2, [gap_row, bogus_primary], jobs)
            code2, out2 = run_cli(r2, "--all")
        self.assertEqual(code2, 1, "contradicting actual-primary must not explain the gap")
        self.assertIn("PROVENANCE GAPS (1 total, 1 unexplained)", out2)

    def test_commit_provenance_phrase_links_different_commit_cells(self):
        """Real f99576af pattern: frozen row carries content commit d447a6d while the
        done JSON HEAD is 3758bb1; a later correction with the parseable phrase
        'commit-provenance correction from d447a6d to 3758bb1' supersedes the commit
        (and stale latency) cells -> exit 0. Without the phrase the link is blocked."""
        jobs = {"ffffffff": {"commit": "3758bb1",
                             "metrics": std_metrics(nll=0.776914, lat=1.567),
                             "log": log_body(nll="0.776914", lat="1.567")}}
        frozen = cell("d447a6d", "0.776914", "0.008536", "0.022810", "0.926200",
                      "0.014283", "1.560", "38400", "diagnostic",
                      "Window 256 seed123 paired run (job ffffffff): ... CODE IDENTITY NOTE: "
                      "done JSON labels commit 3758bb1 while the file held d447a6d state ...")
        phrase_correction = cell("3758bb1", "0.776914", "0.008536", "0.022810", "0.926200",
                                 "0.014283", "1.567", "38400", "diagnostic",
                                 "APPEND-ONLY PROVENANCE CORRECTION for embedded job ID ffffffff: "
                                 "commit-provenance correction from d447a6d to 3758bb1. d447a6d "
                                 "remains the verified shipped-content commit; this supersedes the "
                                 "earlier commit-cell ambiguity and the stale 1.560 latency cell.")
        make_repo(self.root, [frozen, phrase_correction], jobs)
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 0, "commit-provenance phrase must link different commit cells\n" + out)
        rep = vr.validate_repo(self.root)
        corrected_fields = {(m["line"], m["field"]) for m in rep["corrected"]}
        self.assertEqual(corrected_fields, {(2, "commit"), (2, "latency_ms")})
        self.assertEqual(rep["mismatches"], [])
        # negative: same later row WITHOUT the phrase -> commit cells differ -> blocked
        with tempfile.TemporaryDirectory() as r2:
            plain_relist = cell("3758bb1", "0.776914", "0.008536", "0.022810", "0.926200",
                                "0.014283", "1.567", "38400", "diagnostic",
                                "run (job ffffffff) re-listed with authoritative cells")
            make_repo(r2, [frozen, plain_relist], jobs)
            code2, out2 = run_cli(r2, "--all")
            rep2 = vr.validate_repo(r2)
        self.assertEqual(code2, 1, "without the parseable phrase, different commit cells block the link")
        self.assertTrue(any(m["field"] == "commit" for m in rep2["mismatches"]))

    def test_comparison_row_skipped(self):
        """Real IC-9 pattern: explicit bit-identity verification + external run tag.
        Commit/latency cells belong to the external run; quality cells bit-match the
        baseline. Must be classified 'comparison' and skipped — no false mismatches."""
        jobs = {"29ef4e7d": {"commit": "fd5b24d",
                             "metrics": {"val_nll": 1.533043, "val_brier": 0.373254,
                                         "val_kl": 0.838994, "val_acc": 0.2514,
                                         "val_ece": 0.037069, "latency_ms": 1.553,
                                         "num_steps": 200, "exit_code": 0},
                             "log": log_body(nll="1.533043", brier="0.373254", kl="0.838994",
                                             acc="0.251400", ece="0.037069", lat="1.553",
                                             steps="200")}}
        row = cell("849596b", "1.533043", "0.373254", "0.838994", "0.251400", "0.037069",
                   "1.536", "200", "diagnostic",
                   "IC-9 legacy cleanup bit-identity verification (Modal run tag "
                   "20261221-132425-a9cfea, direct modal_run.py): EXACT match to baseline job "
                   "29ef4e7d / commit fd5b24d on val_nll, val_brier, val_kl, val_acc, val_ece "
                   "and num_steps; latency 1.536ms not a comparison gate.")
        make_repo(self.root, [row], jobs)
        kind, _, _ = vr.classify_row(row.split("\t")[9])
        self.assertEqual(kind, "comparison")
        code, out = run_cli(self.root, "--all")
        self.assertEqual(code, 0, "comparison rows must not produce raw-cell mismatches\n" + out)
        rep = vr.validate_repo(self.root)
        self.assertEqual(rep["rows_comparison_skipped"], [2])
        self.assertEqual(rep["mismatches"], [])
        self.assertEqual(rep["provenance_gaps"], [])
        self.assertIn("comparison-skipped=1", out)


if __name__ == "__main__":
    unittest.main()