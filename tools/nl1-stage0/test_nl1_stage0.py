#!/usr/bin/env python3
"""Unit tests for NL1 Stage-0 package A tools (pod-nl-data-pmc).

Run: python3 tools/nl1-stage0/test_nl1_stage0.py
Fast tests use synthetic fixtures; the positive-control test loads the
pinned OD reference read-only (eval-only denial use) and the pinned screen
modules from this worktree.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nl1common as C

PUBLISH_QUARANTINE_REPORT = Path(
    "/home/carlid/dev/m5-rig/private/pod-nl-data-pmc-v1/p0-quarantine/"
    "p0-quarantine-report.json")


class TestShinglePairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measure, cls.external = C.load_pinned_screen_modules()

    def test_hex_matches_pinned_token_shingles(self):
        samples = [
            "The quick brown fox jumps over the lazy dog near the river bank "
            "while scientists measure every single variable carefully.",
            "Short text.",
            "",
            "a " * 50,
        ]
        for text in samples:
            tokens = self.measure.tokenize(text)
            expected = set(self.measure._token_shingles(tokens))
            got = {hexv for hexv, _u in C.shingle_pairs(tokens, self.measure)}
            self.assertEqual(expected, got)

    def test_u64_derivation_deterministic(self):
        tokens = self.measure.tokenize("one two three four five six seven "
                                       "eight nine ten eleven twelve thirteen")
        first = [u for _h, u in C.shingle_pairs(tokens, self.measure)]
        second = [u for _h, u in C.shingle_pairs(tokens, self.measure)]
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)  # 13 words -> 2 windows of 12


class TestMatchFieldsChannels(unittest.TestCase):
    """Channel semantics on a synthetic OD index (no real OD needed)."""

    @classmethod
    def setUpClass(cls):
        cls.measure, cls.external = C.load_pinned_screen_modules()

    def _fake_od(self):
        m, e = self.measure, self.external
        field = ("Alpha beta gamma delta epsilon zeta eta theta iota kappa "
                 "lambda mu")
        stream = field + "\n" + "nu xi omicron pi rho sigma tau upsilon"
        od = {
            "exact_fields": {m.h128(m.norm(field))},
            "exact_fields_np": {m.h128(e._norm_no_punct(field))},
            "exact_streams": {m.h128(m.norm(stream))},
            "exact_streams_np": {m.h128(e._norm_no_punct(stream))},
            "text_shingles": set(m._token_shingles(m.tokenize(field))),
            "stream_shingles": set(m._token_shingles(m.tokenize(stream))),
        }
        return od, field, stream

    def test_all_six_channels_fire(self):
        od, field, stream = self._fake_od()
        matches, alpha = C.match_fields([field, "tau upsilon phi chi psi omega"],
                                         self.measure, self.external, od)
        # field matches exact_field/exact_field_np/shingle; the joined stream
        # of the two fields is NOT the od stream, so stream channels stay off
        self.assertIn("exact_field", matches)
        self.assertIn("exact_field_np", matches)
        self.assertIn("shingle", matches)
        self.assertNotIn("exact_stream", matches)

    def test_stream_channels_fire_on_exact_stream(self):
        od, field, stream = self._fake_od()
        parts = stream.split("\n")
        matches, alpha = C.match_fields(parts, self.measure, self.external, od)
        self.assertEqual(set(C.CHANNELS), matches)

    def test_punctuation_insensitive_channel(self):
        od, field, _stream = self._fake_od()
        punctuated = field.replace(" ", " ,  ")
        matches, _ = C.match_fields([punctuated], self.measure, self.external, od)
        self.assertIn("exact_field_np", matches)
        self.assertNotIn("exact_field", matches)

    def test_no_match_on_unrelated(self):
        od, _field, _stream = self._fake_od()
        matches, alpha = C.match_fields(["completely unrelated words here "
                                         "with no overlap whatsoever today"],
                                         self.measure, self.external, od)
        self.assertEqual(set(), matches)

    def test_alpha_count(self):
        od, _field, _stream = self._fake_od()
        _m, alpha = C.match_fields(["one two three"], self.measure,
                                   self.external, od)
        self.assertEqual(3, alpha)


class TestClosure(unittest.TestCase):
    def test_union_find(self):
        uf = C.UnionFind(4)
        uf.union(0, 1)
        uf.union(2, 3)
        self.assertEqual(uf.find(0), uf.find(1))
        self.assertNotEqual(uf.find(0), uf.find(2))
        uf.union(1, 2)
        self.assertEqual(uf.find(0), uf.find(3))

    def test_jaccard(self):
        self.assertEqual(1.0, C.jaccard({1, 2}, {1, 2}))
        self.assertEqual(0.0, C.jaccard({1}, {2}))
        self.assertEqual(0.0, C.jaccard(set(), {1}))
        self.assertAlmostEqual(1 / 3, C.jaccard({1, 2}, {2, 3}))

    def test_candidate_pairs_and_df_cap(self):
        sketches = [[1, 2, 3], [1, 4, 5], [9, 9, 9], [1, 7, 8]]
        pairs, stats = C.candidate_pairs(sketches, df_cap=200)
        self.assertIn((0, 1), pairs)
        self.assertIn((0, 3), pairs)
        self.assertIn((1, 3), pairs)
        self.assertNotIn((2, 0), pairs)
        # df cap: value 1 appears in 3 units; cap 2 skips it
        pairs2, stats2 = C.candidate_pairs(sketches, df_cap=2)
        self.assertEqual([], pairs2)
        self.assertEqual(1, stats2["sketch_values_skipped_df_cap"])

    def test_closure_exact_and_near_dup(self):
        # units 0,1 exact dup (same hash); 2 near-dup of 0 (jaccard 1.0 on
        # shingles but different content hash); 3 unrelated
        hashes = ["h0", "h0", "h2", "h3"]
        shingle_sets = [{1, 2, 3}, {1, 2, 3}, {1, 2, 3}, {7, 8, 9}]
        sketches = [C.bottom_k(sorted(s)) for s in shingle_sets]
        uf, stats = C.closure_clusters(
            4, hashes, sketches, lambda uid: shingle_sets[uid],
            jaccard_threshold=0.8)
        self.assertEqual(uf.find(0), uf.find(1))
        self.assertEqual(uf.find(0), uf.find(2))
        self.assertNotEqual(uf.find(0), uf.find(3))
        self.assertEqual(1, stats["exact_dup_clusters"])

    def test_closure_size_filter_rigorous(self):
        # sizes incompatible with J>=0.8 must be skipped without evaluation
        hashes = ["h0", "h1"]
        shingle_sets = [{1, 2, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}]
        sketches = [C.bottom_k(sorted(s)) for s in shingle_sets]
        sizes = [3, 10]  # min/max = 0.3 < 0.8 -> filtered
        uf, stats = C.closure_clusters(
            2, hashes, sketches, lambda uid: shingle_sets[uid],
            jaccard_threshold=0.8, sizes=sizes)
        self.assertNotEqual(uf.find(0), uf.find(1))
        self.assertEqual(1, stats["candidate_pairs_size_filtered"])
        self.assertEqual(0, stats["candidate_pairs_evaluated"])

    def test_propagate_transitive(self):
        uf = C.UnionFind(4)
        uf.union(0, 1)
        uf.union(1, 2)
        direct = {0: {"exact_field"}}
        flagged_direct, flagged_transitive, stats = C.propagate_matches(uf, direct)
        self.assertEqual({0}, flagged_direct)
        self.assertEqual({1, 2}, flagged_transitive)
        self.assertEqual(1, stats["clusters_with_direct_match"])
        self.assertEqual(2, stats["units_flagged_transitive_only"])

    def test_verdicts(self):
        self.assertEqual(C.VERDICT_BLOCKED, C.verdict_for(1, 0, 0, True))
        self.assertEqual(C.VERDICT_REVIEW, C.verdict_for(0, 1, 0, True))
        self.assertEqual(C.VERDICT_REVIEW, C.verdict_for(0, 0, 1, True))
        self.assertEqual(C.VERDICT_REVIEW, C.verdict_for(0, 0, 0, False))
        self.assertEqual(C.VERDICT_PASS, C.verdict_for(0, 0, 0, True))


class TestManifestBuilderFixture(unittest.TestCase):
    def test_double_build_and_exclusion(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import build_pmc_manifest as B
        with tempfile.TemporaryDirectory() as tmp:
            text_dir = Path(tmp) / "text"
            text_dir.mkdir()
            (text_dir / "b.txt").write_bytes(b"bravo content")
            (text_dir / "a.txt").write_bytes(b"alpha content")
            (text_dir / "c.txt").write_bytes(b"charlie content")
            os.symlink(text_dir / "a.txt", text_dir / "link.txt")
            import hashlib
            excluded = {hashlib.sha256(b"charlie content").hexdigest()}
            m1, s1 = B.build_once(text_dir, excluded)
            m2, s2 = B.build_once(text_dir, excluded)
            self.assertEqual(m1, m2)
            self.assertEqual(1, s1["non_regular_entries"])  # the symlink
            self.assertEqual(1, s1["excluded_files"])
            self.assertEqual(2, s1["survivor_files"])
            lines = [json.loads(l.decode("utf-8")) for l in C.iter_lf_lines(m1)
                     if l.strip()]
            self.assertEqual(["a.txt", "b.txt"],
                             [os.path.basename(r["path"]) for r in lines])
            for rec in lines:
                self.assertEqual(
                    rec["sha256"],
                    hashlib.sha256((text_dir / os.path.basename(
                        rec["path"])).read_bytes()).hexdigest())

    def test_write_exclusive_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.json"
            C.write_exclusive(path, b"one")
            with self.assertRaises(FileExistsError):
                C.write_exclusive(path, b"two")
            self.assertEqual(b"one", path.read_bytes())
            self.assertEqual("0o600", C.mode_of(path))


class TestP0ContentFields(unittest.TestCase):
    def test_labels_excluded_content_included(self):
        import screen_inputs as S
        row = {
            "state": "A patient considers treatment options carefully today.",
            "question": {
                "type": "choice",
                "instructions": "Which option is safest for the patient?",
                "criteria": {"1": "first choice described", "2": "second choice described"},
            },
            "group": "db-group-12345",
            "external_qtype": "choice",
        }
        fields = S.p0_content_fields(row)
        self.assertIn(row["state"], fields)
        self.assertIn(row["question"]["instructions"], fields)
        self.assertIn("first choice described", fields)
        self.assertIn("second choice described", fields)
        self.assertNotIn("choice", fields)
        self.assertNotIn("db-group-12345", fields)
        self.assertEqual(4, len(fields))

    def test_superset_includes_labels(self):
        row = {"state": "s", "question": {"type": "choice", "instructions": "i",
                                          "criteria": {"1": "c"}},
               "group": "g", "external_qtype": "choice"}
        fields = list(C.text_values(row))
        self.assertIn("choice", fields)
        self.assertIn("g", fields)


class TestExitCodeSemantics(unittest.TestCase):
    """Fail-closed process exit semantics: exit 0 ONLY on PASS."""

    def test_finish_returns_verdict_code(self):
        import tempfile
        import screen_inputs as S
        with tempfile.TemporaryDirectory() as tmp:
            class A:
                pass
            a = A()
            a.pkg = "p0"
            a.out = str(Path(tmp) / "r1.json")
            self.assertEqual(2, S.finish(a, {}, C.VERDICT_BLOCKED,
                                         set(), set(), [], None))
            a.out = str(Path(tmp) / "r2.json")
            self.assertEqual(2, S.finish(a, {}, C.VERDICT_REVIEW,
                                         set(), set(), [], None))
            a.out = str(Path(tmp) / "r3.json")
            self.assertEqual(0, S.finish(a, {}, C.VERDICT_PASS,
                                         set(), set(), [], None))

    def test_cmd_functions_return_finish_value(self):
        import inspect
        import screen_inputs as S
        for fn in ("cmd_pmc", "cmd_p0", "cmd_ebooks"):
            body = inspect.getsource(getattr(S, fn))
            self.assertIn("return finish(", body,
                          f"{fn} must propagate finish()'s exit code")

    def test_main_gap_path_returns_2(self):
        import tempfile
        import screen_inputs as S
        with tempfile.TemporaryDirectory() as tmp:
            rc = S.main(["--pkg", "p0", "--items-dir", "/nonexistent-dir-xyz",
                         "--out", str(Path(tmp) / "gap.json")])
            self.assertEqual(2, rc)


class TestRawUTF8Encoding(unittest.TestCase):
    """Lead directive 2026-12-27: interchange JSON must be raw UTF-8
    (ensure_ascii=False); C++ \\u decoding is not Unicode-safe."""

    def test_write_json_exclusive_emits_raw_utf8(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            C.write_json_exclusive(path, {"prose": "±2pp §3.2 — … ≥12", "n": 1})
            raw = path.read_bytes()
            self.assertNotIn(b"\\u", raw)
            self.assertIn("±2pp §3.2 — … ≥12".encode("utf-8"), raw)
            # round-trips through a standard JSON parser
            self.assertEqual("±2pp §3.2 — … ≥12",
                             json.loads(raw.decode("utf-8"))["prose"])

    def test_ascii_content_byte_identical_under_both_settings(self):
        import tempfile
        obj = {"path": "/x/PMC1.1.txt", "sha256": "ab" * 32, "bytes": 10}
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.json"
            C.write_json_exclusive(p1, obj)
            expected = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()
            self.assertEqual(expected, p1.read_bytes())


class TestIterLFLinesU2028U2029(unittest.TestCase):
    """rig-jsonl-lint / DATA-RULING-2026-12-27: LF-only iteration must keep
    JSON records containing literal U+2028/U+2029 intact."""

    def test_u2028_u2029_inside_json_string_preserved(self):
        rec1 = {"path": "/x/a\u2028b\u2029c.txt", "sha256": "ab" * 32, "bytes": 7}
        rec2 = {"path": "/x/d.txt", "sha256": "cd" * 32, "bytes": 3}
        payload = ((json.dumps(rec1, ensure_ascii=False) + "\n")
                   + (json.dumps(rec2, ensure_ascii=False) + "\n")).encode("utf-8")
        lines = [json.loads(l.decode("utf-8")) for l in C.iter_lf_lines(payload)
                 if l.strip()]
        self.assertEqual(2, len(lines))
        self.assertEqual("/x/a\u2028b\u2029c.txt", lines[0]["path"])
        self.assertEqual("/x/d.txt", lines[1]["path"])

    def test_trailing_newline_and_blank_lines(self):
        payload = b'{"a":1}\n\n{"b":2}\n'
        lines = [l for l in C.iter_lf_lines(payload) if l.strip()]
        self.assertEqual(2, len(lines))


class TestEmptyNormFixControls(unittest.TestCase):
    """Lead DATA-RULING-2026-12-27 P0 quarantine build: degenerate empty
    normalization fixed uniformly on both sides; nonempty short matches not
    waived. Loads the pinned OD reference read-only (eval-only denial use)."""

    def test_empty_norm_fix_controls(self):
        measure, external = C.load_pinned_screen_modules()
        rows = C.load_od_rows()
        results = C.run_empty_norm_fix_controls(measure, external, rows)
        self.assertTrue(results["degenerate_h128_empty_present_unfixed"])
        self.assertTrue(results["degenerate_h128_empty_absent_fixed"])
        self.assertTrue(results["degenerate_candidates_matched_unfixed"])
        self.assertEqual([], results["degenerate_candidates_matched_fixed"])
        self.assertTrue(results["nonempty_short_match_still_detected_under_fix"])
        self.assertTrue(results["six_channel_control_under_fix"])
        self.assertTrue(results["short_evidence_control_under_fix"])

    def test_default_semantics_unchanged_without_fix(self):
        # empty_norm_fix=False must reproduce the verbatim wrapper behavior:
        # degenerate candidates still match when h128('') is in the index.
        measure, external = C.load_pinned_screen_modules()
        rows = C.load_od_rows()
        od = C.build_od(measure, external, rows, empty_norm_fix=False)
        matches, _ = C.match_fields(["—", "***"], measure, external, od,
                                    empty_norm_fix=False)
        self.assertTrue(matches)  # degenerate match still possible (old semantics)


class TestPositiveControlsWithPinnedOD(unittest.TestCase):
    """Loads the pinned OD reference read-only (eval-only denial use)."""

    def test_controls(self):
        measure, external = C.load_pinned_screen_modules()
        rows = C.load_od_rows()
        od = C.build_od(measure, external, rows)
        results = C.run_positive_controls(measure, external, od, rows)
        self.assertTrue(results["six_channel_od_control"]["detected_all_six_channels"])
        self.assertTrue(results["short_evidence_control"]["detected"])
        self.assertTrue(results["exact_dup_closure_control"]["cluster_formed"])
        near = results["near_dup_transitive_closure_control"]
        self.assertTrue(near["near_dup_partner_flagged_transitively"])
        self.assertTrue(near["partner_direct_channels_empty"])
        self.assertTrue(near["negative_control_unflagged"])
        for name, entry in results["near_dup_mechanics_control"].items():
            self.assertEqual(entry["expected_clustered"], entry["clustered"], name)


class TestP0QuarantineBuildHelpers(unittest.TestCase):
    """Pure-helper tests for p0_quarantine_build.py (synthetic data only)."""

    def test_overlap_accounting_exact(self):
        import p0_quarantine_build as Q
        sets = {"direct": {1, 2, 3, 4}, "transitive_only": {3, 5},
                "insufficient_alpha_lt_24": {4, 5, 6}}
        accounting, union = Q.overlap_accounting(sets)
        self.assertEqual(accounting["sizes"],
                         {"direct": 4, "insufficient_alpha_lt_24": 3,
                          "transitive_only": 2})
        self.assertEqual(accounting["pairwise_overlaps"]
                         ["direct&insufficient_alpha_lt_24"], 1)
        self.assertEqual(accounting["pairwise_overlaps"]
                         ["direct&transitive_only"], 1)
        self.assertEqual(accounting["pairwise_overlaps"]
                         ["insufficient_alpha_lt_24&transitive_only"], 1)
        self.assertEqual(accounting["triple_overlap_first3"], 0)
        self.assertEqual(accounting["union"], 6)
        self.assertEqual(union, {1, 2, 3, 4, 5, 6})

    def test_group_leak_census(self):
        import p0_quarantine_build as Q
        units = [{"group": "a", "split": "train"},
                 {"group": "a", "split": "train"},
                 {"group": "b", "split": "val"},
                 {"group": "c", "split": "test"},
                 {"group": "c", "split": "train"}]
        leaks, distinct = Q.group_leak_census(units)
        self.assertEqual(leaks, 1)  # group c spans test+train
        self.assertEqual(distinct, 3)
        clean = [u for u in units if u["group"] != "c"]
        leaks2, distinct2 = Q.group_leak_census(clean)
        self.assertEqual((leaks2, distinct2), (0, 2))

    def test_component_cross_split_census(self):
        import p0_quarantine_build as Q
        uf = C.UnionFind(4)
        uf.union(0, 1)  # component {0,1}
        uf.union(2, 3)  # component {2,3}
        units = [{"uid": 0, "split": "train"}, {"uid": 1, "split": "val"},
                 {"uid": 2, "split": "test"}, {"uid": 3, "split": "test"}]
        self.assertEqual(Q.component_cross_split_census(units, uf), 1)
        same = [{"uid": 0, "split": "train"}, {"uid": 1, "split": "train"},
                {"uid": 2, "split": "test"}, {"uid": 3, "split": "test"}]
        self.assertEqual(Q.component_cross_split_census(same, uf), 0)

    def test_row_census_flags(self):
        import p0_quarantine_build as Q
        # raw UTF-8 row, no JSON control chars: no \u escapes expected
        row = {"state": "caf\u00e9", "question": {"instructions": "x\u2028y"}}
        raw = json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n"
        flags = Q.row_census_flags(row, raw)
        self.assertTrue(flags["non_ascii_raw_bytes"])
        self.assertFalse(flags["json_u_escape_in_raw_line"])
        self.assertFalse(flags["u0001"])
        self.assertTrue(flags["u2028"])
        self.assertFalse(flags["u2029"])
        self.assertFalse(flags["lone_surrogate"])
        # U+0001 is a JSON control char: spec-mandated \u escape in raw JSON
        row3 = {"state": "a\u0001b"}
        raw3 = json.dumps(row3, ensure_ascii=False).encode("utf-8") + b"\n"
        flags3 = Q.row_census_flags(row3, raw3)
        self.assertTrue(flags3["u0001"])
        self.assertTrue(flags3["json_u_escape_in_raw_line"])
        self.assertFalse(flags3["u0002"])
        self.assertFalse(flags3["u0003"])
        # lone surrogate via JSON escape + raw \u escape census
        raw2 = b'{"state": "\\ud800"}\n'
        row2 = json.loads(raw2)
        flags2 = Q.row_census_flags(row2, raw2)
        self.assertTrue(flags2["lone_surrogate"])
        self.assertTrue(flags2["json_u_escape_in_raw_line"])
        self.assertFalse(flags2["non_ascii_raw_bytes"])

    def test_positive_controls_under_empty_norm_fix(self):
        # The fixed re-screen runs controls with empty_norm_fix=True on the
        # fixed index; they must all still fire (loads pinned OD read-only).
        measure, external = C.load_pinned_screen_modules()
        rows = C.load_od_rows()
        od_fixed = C.build_od(measure, external, rows, empty_norm_fix=True)
        results = C.run_positive_controls(measure, external, od_fixed, rows,
                                          empty_norm_fix=True)
        self.assertTrue(
            results["six_channel_od_control"]["detected_all_six_channels"])
        self.assertTrue(results["short_evidence_control"]["detected"])
        self.assertTrue(results["exact_dup_closure_control"]["cluster_formed"])
        near = results["near_dup_transitive_closure_control"]
        self.assertTrue(near["near_dup_partner_flagged_transitively"])
        self.assertTrue(near["negative_control_unflagged"])


class TestPublishP0Remaining(unittest.TestCase):
    """Helpers for publish_p0_remaining.py (P0-REMAINING-USE-RULING-2026-12-27
    persistent double-build manifest). Synthetic data unless noted."""

    def _synthetic_items_dir(self, tmp):
        """Three split files with known lines; returns (dir, pins, lines)."""
        import hashlib
        d = Path(tmp) / "items"
        d.mkdir()
        pins = {}
        lines = {}
        for split, rows in (("test", [b'{"group":"g1","state":"a"}\n',
                                      b'{"group":"g2","state":"b"}\n']),
                            ("train", [b'{"group":"g1","state":"c"}\n',
                                       b'{"group":"g3","state":"d"}\n',
                                       b'{"group":"g4","state":"e"}\n']),
                            ("val", [b'{"group":"g5","state":"f"}\n'])):
            fname = f"{split}-items.jsonl"
            data = b"".join(rows)
            (d / fname).write_bytes(data)
            pins[split] = (fname, hashlib.sha256(data).hexdigest())
            lines[split] = rows
        return d, pins, lines

    def test_load_units_light_order_and_hashes(self):
        import tempfile
        import publish_p0_remaining as P
        with tempfile.TemporaryDirectory() as tmp:
            d, pins, lines = self._synthetic_items_dir(tmp)
            # EXPECTED_TOTAL_UNITS is 25100; patch for the synthetic size
            orig = P.EXPECTED_TOTAL_UNITS
            P.EXPECTED_TOTAL_UNITS = 6
            try:
                units = P.load_units_light(d, pins=pins)
            finally:
                P.EXPECTED_TOTAL_UNITS = orig
            self.assertEqual(len(units), 6)
            # cmd_p0 order: test, train, val
            self.assertEqual([u["split"] for u in units],
                             ["test", "test", "train", "train", "train", "val"])
            self.assertEqual([u["ordinal"] for u in units], list(range(6)))
            for u in units:
                self.assertEqual(u["content_hash"], C.sha_bytes(u["raw"]))
            self.assertEqual(units[0]["group"], "g1")

    def test_load_units_light_rejects_blank_lines(self):
        import tempfile
        import publish_p0_remaining as P
        with tempfile.TemporaryDirectory() as tmp:
            d, pins, _ = self._synthetic_items_dir(tmp)
            # inject a blank line into the test file and re-pin
            data = (d / "test-items.jsonl").read_bytes() + b"\n"
            (d / "test-items.jsonl").write_bytes(data)
            import hashlib
            pins["test"] = ("test-items.jsonl", hashlib.sha256(data).hexdigest())
            orig = P.EXPECTED_TOTAL_UNITS
            P.EXPECTED_TOTAL_UNITS = 6
            try:
                with self.assertRaises(C.PinFailure):
                    P.load_units_light(d, pins=pins)
            finally:
                P.EXPECTED_TOTAL_UNITS = orig

    def test_path_a_and_fresh_materialize_agree(self):
        import tempfile
        import publish_p0_remaining as P
        with tempfile.TemporaryDirectory() as tmp:
            d, pins, lines = self._synthetic_items_dir(tmp)
            orig = P.EXPECTED_TOTAL_UNITS
            P.EXPECTED_TOTAL_UNITS = 6
            try:
                units = P.load_units_light(d, pins=pins)
            finally:
                P.EXPECTED_TOTAL_UNITS = orig
            excl = {1, 3}  # exclude test line 2 and train line 1 (ordinals)
            bytes_a, kept_a = P.path_a_materialize(units, excl)
            bytes_b, kept_b, total = P.materialize_fresh(
                d, excl, pins=pins, expected_total=6)
            self.assertEqual(total, 6)
            self.assertEqual(kept_a, kept_b)
            self.assertEqual(bytes_a, bytes_b)
            self.assertEqual(kept_a["test"], [0])
            self.assertEqual(kept_a["train"], [2, 4])
            self.assertEqual(kept_a["val"], [5])
            self.assertEqual(bytes_a["test"], lines["test"][0])
            self.assertEqual(bytes_a["train"],
                             lines["train"][0] + lines["train"][2])
            self.assertEqual(bytes_a["val"], lines["val"][0])

    def test_read_exclusions_aggregate_checks(self):
        import tempfile
        from collections import Counter as _C
        import publish_p0_remaining as P
        # Build a synthetic exclusions record with EXACTLY the expected
        # aggregate shape: direct 6869 (272 of them also insufficient),
        # transitive_only 42, insufficient 1883, overlap 272, per-split
        # test 1146 / train 6790 / val 586, total 8522.
        # direct-only 6597 + double 272 + insuff-only 1611 + trans 42 = 8522
        plan = []
        plan += [("test", ["direct"])] * 1000
        plan += [("test", ["direct", "insufficient_alpha_lt_24"])] * 146
        plan += [("train", ["direct"])] * 5097
        plan += [("train", ["direct", "insufficient_alpha_lt_24"])] * 126
        plan += [("train", ["insufficient_alpha_lt_24"])] * 1525
        plan += [("train", ["transitive_only"])] * 42
        plan += [("val", ["direct"])] * 500
        plan += [("val", ["insufficient_alpha_lt_24"])] * 86
        tc = _C()
        ps = _C()
        ov = 0
        for split, cats in plan:
            ps[split] += 1
            for c in cats:
                tc[c] += 1
            if len(cats) == 2:
                ov += 1
        self.assertEqual(tc["direct"], 6869)
        self.assertEqual(tc["transitive_only"], 42)
        self.assertEqual(tc["insufficient_alpha_lt_24"], 1883)
        self.assertEqual(ov, 272)
        self.assertEqual(dict(ps), {"test": 1146, "train": 6790, "val": 586})
        entries = [{"unit_ordinal": i, "split": split, "categories": list(cats)}
                   for i, (split, cats) in enumerate(plan)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "excl.jsonl"
            p.write_bytes(b"".join(
                C.dumps(e, sort_keys=True).encode() + b"\n" for e in entries))
            out_entries, excl_set, stats = P.read_exclusions(p)
            self.assertEqual(len(out_entries), 8522)
            self.assertEqual(len(excl_set), 8522)
            self.assertEqual(stats["tag_counts"], P.EXPECTED_TAG_COUNTS)
            self.assertEqual(stats["direct_insufficient_overlap"], 272)
            self.assertEqual(stats["per_split"], P.EXPECTED_EXCLUDED_PER_SPLIT)

    def test_read_exclusions_rejects_bad_arithmetic(self):
        import tempfile
        import publish_p0_remaining as P
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "excl.jsonl"
            p.write_bytes(b'{"unit_ordinal": 0, "split": "test", "categories": ["direct"]}\n')
            with self.assertRaises(C.PinFailure):
                P.read_exclusions(p)

    def test_verify_published_file_chain(self):
        import tempfile
        import publish_p0_remaining as P
        with tempfile.TemporaryDirectory() as tmp:
            d, pins, lines = self._synthetic_items_dir(tmp)
            orig = P.EXPECTED_TOTAL_UNITS
            P.EXPECTED_TOTAL_UNITS = 6
            try:
                units = P.load_units_light(d, pins=pins)
            finally:
                P.EXPECTED_TOTAL_UNITS = orig
            excl = {1, 3}
            bytes_a, kept_a = P.path_a_materialize(units, excl)
            out = Path(tmp) / "out"
            out.mkdir(mode=0o700)
            target = {"rows": 1, "bytes": len(bytes_a["test"]),
                      "sha256": C.sha_bytes(bytes_a["test"])}
            f = out / "remaining-test-items.jsonl"
            f.write_bytes(bytes_a["test"])
            os.chmod(f, 0o600)
            info = P.verify_published_file(f, "test", target, units,
                                           kept_a["test"])
            self.assertTrue(info["order_chain_verified"])
            self.assertEqual(info["rows"], 1)
            # tamper: wrong content must fail the chain
            f.write_bytes(lines["test"][1])
            os.chmod(f, 0o600)
            with self.assertRaises(C.PinFailure):
                P.verify_published_file(f, "test", target, units, kept_a["test"])

    @unittest.skipUnless(PUBLISH_QUARANTINE_REPORT.exists(),
                         "seat quarantine report not present")
    def test_targets_match_quarantine_report(self):
        import publish_p0_remaining as P
        result = P.check_targets_against_quarantine_report()
        self.assertTrue(result["targets_match_quarantine_report"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
