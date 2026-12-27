#!/usr/bin/env python3
"""Unit tests for the NL1 RuleTaker Stage-0 package.

All fixtures are SYNTHETIC theories authored for this test file (invented
entity/predicate tokens: zee/yara/xo, glim/tor/narf, blorps). No third-party
rows and no OD text appear here.
"""
from __future__ import annotations

import unittest

from common import (Literal, RepParseError, parse_literal_rep, parse_rep,
                    parse_rule_rep)
from prover import (STATUS_AMBIGUOUS, STATUS_OK, STATUS_PARSE_ERROR, prove)


def lit(arg1, rel, arg2, pol):
    return f'("{arg1}" "{rel}" "{arg2}" "{pol}")'


def rule(lhs_lits, rhs_lit):
    inner = " ".join(lhs_lits)
    return f'(({inner}) -> {rhs_lit})'


def meta(rid, facts, rules, questions):
    return {
        "id": rid,
        "triples": {f"triple{i+1}": {"text": "t", "representation": r}
                    for i, r in enumerate(facts)},
        "rules": {f"rule{i+1}": {"text": "r", "representation": r}
                  for i, r in enumerate(rules)},
        "questions": {qk: {"question": "q", "representation": rep,
                           "answer": ans, "strategy": strat,
                           "QDep": 0, "QLen": 1}
                      for qk, (rep, ans, strat) in questions.items()},
    }


class TestParser(unittest.TestCase):
    def test_attribute_literal(self):
        l = parse_literal_rep(lit("zee", "is", "glim", "+"))
        self.assertEqual((l.pred, l.args, l.sign), ("glim", ("zee",), "+"))

    def test_relation_literal(self):
        l = parse_literal_rep(lit("zee", "blorps", "yara", "-"))
        self.assertEqual((l.pred, l.args, l.sign), ("blorps", ("zee", "yara"), "-"))

    def test_multiword_arg(self):
        l = parse_literal_rep(lit("zee prime", "is", "glim", "+"))
        self.assertEqual(l.args, ("zee prime",))

    def test_rule_single_lhs(self):
        lhs, rhs = parse_rule_rep(rule([lit("something", "is", "glim", "+")],
                                       lit("something", "is", "tor", "+")))
        self.assertEqual(len(lhs), 1)
        self.assertEqual(lhs[0].sign, "+")
        self.assertEqual((rhs.pred, rhs.sign), ("tor", "+"))

    def test_rule_multi_lhs_with_naf(self):
        lhs, rhs = parse_rule_rep(rule(
            [lit("something", "is", "glim", "+"), lit("something", "is", "tor", "~")],
            lit("something", "blorps", "yara", "-")))
        self.assertEqual([l.sign for l in lhs], ["+", "~"])
        self.assertEqual(rhs.sign, "-")

    def test_rule_bare_lhs_sexp(self):
        # lhs written as a bare literal sexp (no extra wrapping list)
        lhs, rhs = parse_rule_rep(
            f'({lit("something", "is", "glim", "+")} -> {lit("something", "is", "tor", "+")})')
        self.assertEqual(len(lhs), 1)

    def test_bad_polarity(self):
        with self.assertRaises(RepParseError):
            parse_literal_rep(lit("zee", "is", "glim", "?"))

    def test_unterminated(self):
        with self.assertRaises(RepParseError):
            parse_rep('("zee" "is" "glim"')


class TestProver(unittest.TestCase):
    def test_chain_and_cwa(self):
        # facts: glim(zee). rule: glim(X) -> tor(X).
        m = meta("T1",
                 [lit("zee", "is", "glim", "+")],
                 [rule([lit("something", "is", "glim", "+")],
                       lit("something", "is", "tor", "+"))],
                 {"Q1": (lit("zee", "is", "tor", "+"), True, "proof"),
                  "Q2": (lit("yara", "is", "tor", "+"), False, "random"),
                  "Q3": (lit("zee", "is", "tor", "-"), False, "inv-proof"),
                  "Q4": (lit("yara", "is", "tor", "-"), True, "inv-random")})
        r = prove(m)
        self.assertEqual(r.status, STATUS_OK)
        self.assertEqual((r.cwa_match, r.cwa_mismatch), (4, 0))
        # OWA: provable -> true; unproven & not negated -> unknown
        self.assertEqual(r.owa_labels["Q1"], "true")
        self.assertEqual(r.owa_labels["Q2"], "unknown")
        self.assertEqual(r.owa_labels["Q3"], "false")   # tor(zee) provable
        self.assertEqual(r.owa_labels["Q4"], "unknown")

    def test_explicit_negation(self):
        # facts: glim(zee), -narf(zee)  (explicit negative fact)
        m = meta("T2",
                 [lit("zee", "is", "glim", "+"), lit("zee", "is", "narf", "-")],
                 [],
                 {"Q1": (lit("zee", "is", "narf", "+"), False, "random"),
                  "Q2": (lit("zee", "is", "narf", "-"), True, "proof"),
                  "Q3": (lit("yara", "is", "narf", "+"), False, "random"),
                  "Q4": (lit("yara", "is", "narf", "-"), True, "inv-random")})
        r = prove(m)
        self.assertEqual(r.status, STATUS_OK)
        self.assertEqual((r.cwa_match, r.cwa_mismatch), (4, 0))
        self.assertEqual(r.owa_labels["Q1"], "false")   # narf(zee) in P_neg
        self.assertEqual(r.owa_labels["Q2"], "true")
        self.assertEqual(r.owa_labels["Q3"], "unknown")  # neither provable
        self.assertEqual(r.owa_labels["Q4"], "unknown")

    def test_naf_retraction_stratified(self):
        # facts: glim(zee). rule1: glim(X) -> tor(X). rule2: [~tor(X)] -> narf(X).
        # tor(zee) is provable, so narf(zee) must NOT be provable (retraction).
        m = meta("T3",
                 [lit("zee", "is", "glim", "+")],
                 [rule([lit("something", "is", "glim", "+")],
                       lit("something", "is", "tor", "+")),
                  rule([lit("something", "is", "tor", "~")],
                       lit("something", "is", "narf", "+"))],
                 {"Q1": (lit("zee", "is", "tor", "+"), True, "proof"),
                  "Q2": (lit("zee", "is", "narf", "+"), False, "random"),
                  "Q3": (lit("yara", "is", "narf", "+"), True, "proof")})
        r = prove(m)
        self.assertEqual(r.status, STATUS_OK)
        self.assertEqual((r.cwa_match, r.cwa_mismatch), (3, 0))
        self.assertEqual(r.owa_labels["Q2"], "unknown")
        self.assertEqual(r.owa_labels["Q3"], "true")  # tor(yara) unprovable -> NAF fires

    def test_oscillation_detected(self):
        # rule: [~glim(X)] -> glim(X); no facts => non-stratified oscillation
        m = meta("T4",
                 [],
                 [rule([lit("something", "is", "glim", "~")],
                       lit("something", "is", "glim", "+"))],
                 {"Q1": (lit("zee", "is", "glim", "+"), False, "random")})
        r = prove(m)
        self.assertEqual(r.status, STATUS_AMBIGUOUS)
        self.assertEqual(r.reason, "oscillation")

    def test_inconsistency_detected(self):
        m = meta("T5",
                 [lit("zee", "is", "glim", "+"), lit("zee", "is", "glim", "-")],
                 [],
                 {"Q1": (lit("zee", "is", "glim", "+"), True, "proof")})
        r = prove(m)
        self.assertEqual(r.status, STATUS_AMBIGUOUS)
        self.assertEqual(r.reason, "inconsistent")

    def test_two_variables_grounded(self):
        # rule with two distinct variables: someone/something
        m = meta("T6",
                 [lit("zee", "blorps", "yara", "+")],
                 [rule([lit("someone", "blorps", "something", "+")],
                       lit("someone", "is", "tor", "+"))],
                 {"Q1": (lit("zee", "is", "tor", "+"), True, "proof"),
                  "Q2": (lit("yara", "is", "tor", "+"), False, "random")})
        r = prove(m)
        self.assertEqual(r.status, STATUS_OK)
        self.assertEqual((r.cwa_match, r.cwa_mismatch), (2, 0))

    def test_variable_in_fact_is_parse_error(self):
        m = meta("T7",
                 [lit("something", "is", "glim", "+")],
                 [],
                 {"Q1": (lit("zee", "is", "glim", "+"), True, "proof")})
        r = prove(m)
        self.assertEqual(r.status, STATUS_PARSE_ERROR)

    def test_undefined_lhs_sign_ambiguous(self):
        m = meta("T8",
                 [lit("zee", "is", "glim", "+")],
                 [rule([lit("something", "is", "glim", "-")],
                       lit("something", "is", "tor", "+"))],
                 {"Q1": (lit("zee", "is", "tor", "+"), True, "proof")})
        r = prove(m)
        self.assertEqual(r.status, STATUS_AMBIGUOUS)


if __name__ == "__main__":
    unittest.main()
