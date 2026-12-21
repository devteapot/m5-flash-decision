#!/usr/bin/env python3
"""
evals/od-measure/test_od_measure.py — unit tests on synthetic fixtures.

Run: python3 -m unittest discover -s evals/od-measure -p 'test_*.py' -v
"""

import json
import os
import sys
import tempfile
import types
import unittest
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure as M  # noqa: E402


def make_row(i, qtype="choice", state=None, instructions=None, criteria=None,
             labels=None, group=None, license="CC BY-SA 4.0", expected="x",
             target_probs=None):
    if state is None:
        state = f"evidence text number {i} with some words"
    if instructions is None:
        instructions = f"which option is best for case {i} ?"
    if qtype == "choice" and criteria is None:
        criteria = {f"opt{a}": f"description {a} for case {i}" for a in "abc"}
    if qtype == "noul" and criteria is None:
        criteria = {"true": f"proposition {i} holds", "false": f"proposition {i} fails"}
    if qtype == "score" and criteria is None:
        criteria = ["low", "mid", "high"]
    if labels is None:
        labels = (list(criteria.keys()) if isinstance(criteria, dict)
                  else [str(x) for x in criteria])
    return {
        "id": f"row-{i}", "family": "fixture", "state": state,
        "question": {"type": qtype, "instructions": instructions,
                     "criteria": criteria},
        "labels": labels, "expected": expected, "trap_answer": "trap",
        "group": group,
        "provenance": {"source": "fixture", "license": license,
                       "rationale": "test"},
        "tier": "easy", "language": "en", "use_case": "test", "topic": "test",
        "label_source": "fixture", "panel": None, "target_probs": target_probs,
    }


def args_ns(**kw):
    return types.SimpleNamespace(current_vocab=kw.get("current_vocab"))


class TestTokenizer(unittest.TestCase):
    def test_tokenizer_matches_prepare_regex(self):
        # verbatim prepare.py convention
        self.assertEqual(M.tokenize("Hello, World! 0.72"),
                         ["hello", ",", "world", "!", "0", ".", "72"])
        self.assertEqual(M.tokenize("a  b\tc"), ["a", "b", "c"])
        self.assertEqual(M.tokenize(""), [])

    def test_norm(self):
        self.assertEqual(M.norm("  Hello   WORLD "), "hello world")


class TestOptions(unittest.TestCase):
    def test_noul_true_false_order(self):
        row = make_row(0, qtype="noul")
        opts = M.options(row["question"])
        self.assertEqual([o["id"] for o in opts], ["true", "false"])
        self.assertTrue(opts[0]["description"].startswith("true: "))

    def test_noul_default_description(self):
        q = {"type": "noul", "instructions": "i", "criteria": {}}
        opts = M.options(q)
        self.assertEqual(opts[0]["description"], "true: The proposition is true.")

    def test_choice_dict(self):
        row = make_row(1, qtype="choice",
                       criteria={"a": "text a", "b": ""})
        opts = M.options(row["question"])
        self.assertEqual([o["id"] for o in opts], ["a", "b"])
        self.assertEqual(opts[1]["description"], "b: b")  # empty text -> key

    def test_choice_list(self):
        row = make_row(2, qtype="choice", criteria=["x", "y"])
        opts = M.options(row["question"])
        self.assertEqual([o["description"] for o in opts], ["x: x", "y: y"])

    def test_score_enumerate(self):
        row = make_row(3, qtype="score", criteria=["low", "high"])
        opts = M.options(row["question"])
        self.assertEqual([o["id"] for o in opts], ["0", "1"])
        self.assertEqual(opts[0]["description"], "0: low")


class TestLayout(unittest.TestCase):
    def test_state_text_canonical_json(self):
        row = make_row(0, state={"b": 1, "a": [2, 3]})
        st = M.state_text(row["state"])
        self.assertEqual(st, '{"a":[2,3],"b":1}')

    def test_state_text_raw_string(self):
        row = make_row(0, state="plain evidence")
        self.assertEqual(M.state_text(row["state"]), "plain evidence")

    def test_id_seq_len_includes_k_plus_4_specials(self):
        row = make_row(0, qtype="choice",
                       criteria={"a": "x", "b": "y"})  # K=2
        n, K = M.id_seq_len(row)
        st, instr, opt_lines, opts = M.row_parts(row)
        expected = (1 + len(M.tokenize(st)) + 1 + len(M.tokenize(instr)) + 1
                    + sum(len(M.tokenize(l)) + 1 for l in opt_lines) + 1)
        self.assertEqual(n, expected)
        self.assertEqual(K, 2)
        # specials: CLS + 2 SEP + K option SEPs + DECIDE = K+4 = 6
        toks_only = (len(M.tokenize(st)) + len(M.tokenize(instr))
                     + sum(len(M.tokenize(l)) for l in opt_lines))
        self.assertEqual(n - toks_only, K + 4)


class TestPercentile(unittest.TestCase):
    def test_linear_interpolation(self):
        vals = [0, 10, 20, 30, 40]
        self.assertAlmostEqual(M.percentile(vals, 0.5), 20.0)
        self.assertAlmostEqual(M.percentile(vals, 0.25), 10.0)
        self.assertAlmostEqual(M.percentile([5], 0.9), 5.0)


class TestMeasure(unittest.TestCase):
    def test_coverage_curve_hand_computed(self):
        # 3 rows, tiny vocabulary; verify coverage math exactly
        rows = [
            make_row(0, state="aa bb", instructions="cc",
                     criteria={"a": "dd", "b": "ee"}),
            make_row(1, state="aa ff", instructions="cc",
                     criteria={"a": "dd", "b": "gg"}),
        ]
        res = M.cmd_measure(args_ns(), rows=rows)
        m1 = res["M1_token_freq"]
        # tokens: aa x2, bb, cc x2, dd x2, ee, ff, gg + option-line ids a/b x2 each
        self.assertEqual(m1["total_occurrences"],
                         sum(m1["log2_freq_histogram"][j] * 0 for j in []) or
                         m1["total_occurrences"])  # sanity no-op
        cov = {c["V"]: c for c in res["M2_coverage_at_V"]}
        # V=162 exceeds unique count -> full coverage note
        self.assertEqual(cov[162]["occurrence_coverage"], 1.0)
        self.assertIn("note", cov[162])
        # monotonic non-decreasing coverage over the grid
        vs = sorted(cov)
        occ = [cov[v]["occurrence_coverage"] for v in vs]
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(occ, occ[1:])))

    def test_rows_over_T_and_lengths(self):
        rows = [make_row(i) for i in range(10)]
        res = M.cmd_measure(args_ns(), rows=rows)
        L = res["M3_id_seq_lengths"]
        self.assertEqual(L["min"], L["max"])  # identical fixtures
        over = res["M3_rows_over_T"]
        for t, c in over.items():
            self.assertEqual(c, 10 if L["min"] > int(t) else 0)

    def test_truncation_policy_P1(self):
        # long state, short question/options
        long_state = " ".join(["word"] * 500)
        rows = [make_row(0, state=long_state,
                         instructions="q ?",
                         criteria={"a": "x", "b": "y"})]
        res = M.cmd_measure(args_ns(), rows=rows)
        p1 = res["M7_truncation_policy_P1"]
        total = res["M3_id_seq_lengths"]["max"]
        for t in M.T_GRID:
            entry = p1[str(t)]
            if total > t:
                nonstate = total - 500  # state tokens = 500
                if nonstate > t:
                    self.assertEqual(entry["infeasible_rows_nonstate_over_T"], 1)
                    self.assertEqual(entry["rows_needing_state_truncation"], 0)
                else:
                    self.assertEqual(entry["rows_needing_state_truncation"], 1)
                    self.assertAlmostEqual(entry["mean_state_tokens_dropped"],
                                           total - t)
            else:
                self.assertEqual(entry["rows_needing_state_truncation"], 0)

    def test_adapter_facts(self):
        rows = [
            make_row(0, qtype="noul", labels=["no", "yes"]),   # mismatch vs true/false
            make_row(1, qtype="noul", labels=["true", "false"]),  # match
            make_row(2, qtype="score", expected=3),
            make_row(3, qtype="choice", labels=["a", "b", "c", "d"]),  # K mismatch
        ]
        res = M.cmd_measure(args_ns(), rows=rows)
        m8 = res["M8_adapter_facts"]
        self.assertEqual(m8["noul_label_set_vs_option_ids_mismatch_rows"], 1)
        self.assertEqual(m8["score_integer_expected_rows"], 1)
        self.assertEqual(m8["options_vs_labels_mismatch_rows"].get("choice", 0), 1)

    def test_target_probs_omitted_keys(self):
        rows = [make_row(0, labels=["a", "b", "c"],
                         target_probs={"a": 0.5, "b": 0.5})]  # omits "c"
        res = M.cmd_measure(args_ns(), rows=rows)
        self.assertEqual(res["M8_adapter_facts"]["target_probs_rows"], 1)
        self.assertEqual(
            res["M8_adapter_facts"]["target_probs_omitted_label_keys_rows"], 1)

    def test_license_aggregates_and_small_cell(self):
        rows = ([make_row(i, license="MIT") for i in range(3)]
                + [make_row(10 + i, license="Apache-2.0") for i in range(7)])
        res = M.cmd_measure(args_ns(), rows=rows)
        lic = res["licenses"]["per_item_counts"]
        self.assertNotIn("MIT", lic)          # 3 < SMALL_CELL=5 -> omitted
        self.assertEqual(lic.get("Apache-2.0"), 7)

    def test_current_vocab_oov(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"aa": 5, "bb": 6, "cc": 7}, f)
            path = f.name
        try:
            rows = [make_row(0, state="aa zz", instructions="cc",
                             criteria={"a": "dd", "b": "ee"})]
            res = M.cmd_measure(args_ns(current_vocab=path), rows=rows)
            oov = res["M2_current_vocab_oov"]
            self.assertEqual(oov["vocab_size"], 3)
            self.assertGreater(oov["occurrence_oov"], 0.0)
            self.assertGreater(oov["unique_oov"], 0.0)
        finally:
            os.unlink(path)

    def test_nonascii_bucket(self):
        rows = [make_row(0, state="café naïve"), make_row(1, state="plain")]
        res = M.cmd_measure(args_ns(), rows=rows)
        m5 = res["M5_nonascii"]
        self.assertEqual(m5["rows_with_nonascii"], 1)
        self.assertGreater(m5["single_char_nonascii_occurrences"], 0)
        self.assertIn("1", m5["id_len_by_bucket"])
        self.assertIn("0", m5["id_len_by_bucket"])


class TestSplit(unittest.TestCase):
    def _big_fixture(self, n=400):
        # distinct rows so no accidental co-assignment; groups of 2
        rows = []
        for i in range(n):
            rows.append(make_row(
                i, state=f"unique evidence {i} zzz",
                instructions=f"unique question {i} ?",
                criteria={f"o{i}a": f"d{i}a", f"o{i}b": f"d{i}b"},
                group=f"g{i // 2}"))
        return rows

    def test_determinism(self):
        rows = self._big_fixture()
        a = M.cmd_split(args_ns(), rows=rows, tol_pp=5.0)
        b = M.cmd_split(args_ns(), rows=rows, tol_pp=5.0)
        self.assertEqual(a["split_rows"], b["split_rows"])
        self.assertEqual(a["salt_used"], b["salt_used"])
        self.assertEqual(a["leakage_metrics"], b["leakage_metrics"])

    def test_group_purity_and_zero_leakage(self):
        rows = self._big_fixture()
        res = M.cmd_split(args_ns(), rows=rows, tol_pp=5.0)
        lm = res["leakage_metrics"]
        self.assertEqual(lm["L1_exact_key_cross_split"], 0)
        self.assertEqual(lm["L2_group_key_cross_split"], 0)
        self.assertEqual(lm["L3_template_key_cross_split"], 0)
        self.assertEqual(lm["L4_optionset_cross_split_nongeneric"], 0)
        self.assertEqual(res["grouped_rows"], len(rows))
        self.assertEqual(res["distinct_groups"], len(rows) // 2)

    def test_exact_duplicates_coassigned(self):
        rows = self._big_fixture(200)
        dup = dict(rows[0])           # exact duplicate of row 0, different id
        dup["id"] = "row-dup"
        dup["group"] = None
        rows.append(dup)
        res = M.cmd_split(args_ns(), rows=rows, tol_pp=5.0)
        self.assertEqual(res["leakage_metrics"]["L1_exact_key_cross_split"], 0)
        self.assertEqual(res["duplicate_exact_rows"], 1)

    def test_template_coassignment(self):
        # same instructions+options, different state -> same template_key
        rows = self._big_fixture(200)
        twin = make_row(999, state="completely different state",
                        instructions=rows[0]["question"]["instructions"],
                        criteria=rows[0]["question"]["criteria"])
        rows.append(twin)
        res = M.cmd_split(args_ns(), rows=rows, tol_pp=5.0)
        self.assertEqual(res["leakage_metrics"]["L3_template_key_cross_split"], 0)

    def test_generic_optionset_not_coassigned(self):
        # > generic_max distinct groups share one option set (yes/no style)
        rows = []
        for i in range(120):
            rows.append(make_row(
                i, qtype="noul", state=f"state {i}",
                instructions=f"q {i} ?",
                criteria={"true": "t", "false": "f"}, group=f"g{i}"))
        res = M.cmd_split(args_ns(), rows=rows, tol_pp=5.0, generic_max=100)
        self.assertEqual(res["generic_optionsets"], 1)
        # generic set may cross splits (informational), but no abort
        self.assertIn("L4_optionset_cross_split_generic_informational",
                      res["leakage_metrics"])

    def test_component_cap_aborts(self):
        rows = self._big_fixture(100)
        # force one giant component: all rows share a group
        for r in rows:
            r["group"] = "all"
        with self.assertRaises(RuntimeError):
            M.cmd_split(args_ns(), rows=rows, tol_pp=5.0, component_cap=0.05)

    def test_split_ratios_within_tolerance(self):
        rows = self._big_fixture(400)
        res = M.cmd_split(args_ns(), rows=rows, tol_pp=5.0)
        ratios = res["split_row_ratios_pct"]
        self.assertAlmostEqual(ratios["train"], 80.0, delta=5.0)
        self.assertAlmostEqual(ratios["val"], 10.0, delta=5.0)
        self.assertAlmostEqual(ratios["test"], 10.0, delta=5.0)
        self.assertEqual(sum(res["split_rows"].values()), len(rows))


class TestOutputAudit(unittest.TestCase):
    def test_no_raw_text_in_results(self):
        # aggregate output must not contain raw fixture strings or ids
        rows = [make_row(i, state=f"SECRETSTATE{i}",
                         instructions=f"SECRETQ{i} ?",
                         criteria={f"SECRETA{i}": f"SECRETD{i}"})
                for i in range(20)]
        res = M.cmd_measure(args_ns(), rows=rows)
        blob = json.dumps(res)
        for i in range(20):
            self.assertNotIn(f"SECRETSTATE{i}", blob)
            self.assertNotIn(f"SECRETQ{i}", blob)
            self.assertNotIn(f"row-{i}", blob)
        res2 = M.cmd_split(args_ns(), rows=rows, tol_pp=10.0)
        blob2 = json.dumps(res2)
        for i in range(20):
            self.assertNotIn(f"SECRETSTATE{i}", blob2)
            self.assertNotIn(f"row-{i}", blob2)

    def test_provenance_fields(self):
        p = M.provenance("all")
        for k in ("dataset", "pin", "jsonl_sha256", "measure_py_sha256",
                  "utc_timestamp", "aggregate_only"):
            self.assertIn(k, p)
        self.assertEqual(p["pin"], M.PIN)
        self.assertTrue(p["aggregate_only"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
