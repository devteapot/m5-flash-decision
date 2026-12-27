#!/usr/bin/env python3
"""Independent deterministic prover for RuleTaker meta-file representations.

Used for two frozen gates (PREREG §6):
  P1 provenance: reproduce every official CWA label from the official lisp
     representations with an independent signed-Datalog + NAF engine.
  P2 OWA derivation: derive three-valued labels from the prover's provable
     sets (only if P1 shows zero mismatches on retained rulebases).

Semantics (pre-registered):
  - facts (triples): sign '+' adds positive atom to P_pos; sign '-' adds the
    atom to P_neg (explicit negation provable).
  - rules: lhs sign '+' requires the positive atom in P_pos; lhs sign '~' is
    negation-as-failure (atom NOT in P_pos, evaluated against the previous
    fixpoint iteration); lhs sign '-' is undefined in the official format and
    flags the rulebase ambiguous (fail-closed). rhs '+' adds to P_pos, rhs '-'
    adds to P_neg.
  - variables {"something","someone"} ground over all constants of the
    rulebase (args appearing in facts/questions).
  - fixpoint: proper T_P iteration from the empty state WITH retraction
    (S_{k+1} = facts ∪ {rhs : lhs+ ⊆ S_k, lhs~ ∩ S_k = ∅}); a repeated
    non-consecutive state (oscillation), >MAX_ITER iterations, >MAX_GROUND
    instances, or an atom provable both positively and negatively
    (inconsistency) flags the rulebase ambiguous.
  - CWA prediction for question literal (atom A, sign p):
      p='+' -> True iff A in P_pos
      p='-' -> True iff A not in P_pos
  - OWA derivation for question literal (atom A, sign p):
      p='+' -> true if A in P_pos; false if A in P_neg; else unknown
      p='-' -> true if A in P_neg; false if A in P_pos; else unknown
"""
from __future__ import annotations

from dataclasses import dataclass, field

from common import (VARIABLES, Literal, RepParseError, parse_literal_rep,
                    parse_rule_rep)

MAX_ITER = 1000
MAX_GROUND_INSTANCES = 200_000

STATUS_OK = "ok"
STATUS_AMBIGUOUS = "ambiguous"
STATUS_PARSE_ERROR = "parse_error"


@dataclass
class RulebaseResult:
    rulebase_id: str
    status: str = STATUS_OK
    reason: str = ""
    n_questions: int = 0
    cwa_match: int = 0
    cwa_mismatch: int = 0
    owa_labels: dict = field(default_factory=dict)   # qkey -> true/false/unknown
    strategy_agree: int = 0                          # OWA vs strategy cross-check
    strategy_disagree: int = 0


def _ground_rules(rules, constants):
    """Ground every rule over the cartesian product of its variables."""
    instances = []  # (lhs_atoms_pos, lhs_atoms_naf, rhs_atom, rhs_sign)
    for lhs, rhs in rules:
        variables = sorted({a for lit in lhs + [rhs] for a in lit.args
                            if a in VARIABLES})
        if not variables:
            mappings = [{}]
        else:
            mappings = []
            def rec(i, cur):
                if i == len(variables):
                    mappings.append(dict(cur))
                    return
                for c in constants:
                    cur[variables[i]] = c
                    rec(i + 1, cur)
                cur.pop(variables[i], None)
            rec(0, {})
        for m in mappings:
            glhs = [lit.ground(m) for lit in lhs]
            grhs = rhs.ground(m)
            pos = [l.atom_key() for l in glhs if l.sign == "+"]
            naf = [l.atom_key() for l in glhs if l.sign == "~"]
            bad = [l for l in glhs if l.sign not in ("+", "~")]
            if bad:
                raise ValueError("undefined lhs sign")
            if grhs.sign not in ("+", "-"):
                raise ValueError("undefined rhs sign")
            instances.append((pos, naf, grhs.atom_key(), grhs.sign))
            if len(instances) > MAX_GROUND_INSTANCES:
                raise ValueError("too many ground instances")
    return instances


def prove(meta_row: dict) -> RulebaseResult:
    """Run the independent prover over one official meta-file row."""
    res = RulebaseResult(rulebase_id=str(meta_row.get("id")))
    try:
        facts = []           # (atom_key, sign)
        for t in (meta_row.get("triples") or {}).values():
            lit = parse_literal_rep(t["representation"])
            if lit.sign not in ("+", "-"):
                raise RepParseError("bad fact sign")
            if any(a in VARIABLES for a in lit.args):
                raise RepParseError("variable in fact")
            facts.append((lit.atom_key(), lit.sign))
        rules = []
        for r in (meta_row.get("rules") or {}).values():
            lhs, rhs = parse_rule_rep(r["representation"])
            rules.append((lhs, rhs))
        questions = []       # (qkey, Literal, official_answer, strategy)
        for qkey, q in (meta_row.get("questions") or {}).items():
            lit = parse_literal_rep(q["representation"])
            if lit.sign not in ("+", "-"):
                raise RepParseError("bad question sign")
            if any(a in VARIABLES for a in lit.args):
                raise RepParseError("variable in question")
            questions.append((qkey, lit, bool(q.get("answer")),
                              q.get("strategy")))
    except (RepParseError, ValueError, KeyError) as e:
        res.status = STATUS_PARSE_ERROR
        res.reason = f"{type(e).__name__}"
        return res

    constants = sorted({a for atom, _ in facts for a in atom[1]}
                       | {a for _, lit, _, _ in questions for a in lit.args})
    try:
        instances = _ground_rules(rules, constants)
    except ValueError as e:
        res.status = STATUS_AMBIGUOUS
        res.reason = str(e)
        return res

    facts_pos = {atom for atom, sign in facts if sign == "+"}
    facts_neg = {atom for atom, sign in facts if sign == "-"}
    # Proper T_P iteration FROM EMPTY with retraction (perfect-model semantics
    # for stratified programs; oscillation => non-stratified => ambiguous).
    pos, neg = set(), set()
    seen = {(frozenset(pos), frozenset(neg))}
    converged = False
    for _ in range(MAX_ITER):
        new_pos = set(facts_pos)
        new_neg = set(facts_neg)
        for lhs_pos, lhs_naf, rhs_atom, rhs_sign in instances:
            if all(a in pos for a in lhs_pos) and \
               all(a not in pos for a in lhs_naf):
                if rhs_sign == "+":
                    new_pos.add(rhs_atom)
                else:
                    new_neg.add(rhs_atom)
        state = (frozenset(new_pos), frozenset(new_neg))
        if new_pos == pos and new_neg == neg:
            converged = True
            break
        if state in seen:
            res.status = STATUS_AMBIGUOUS
            res.reason = "oscillation"
            return res
        seen.add(state)
        pos, neg = new_pos, new_neg
    if not converged:
        res.status = STATUS_AMBIGUOUS
        res.reason = "max_iter"
        return res
    if pos & neg:
        res.status = STATUS_AMBIGUOUS
        res.reason = "inconsistent"
        return res

    res.n_questions = len(questions)
    for qkey, lit, answer, strategy in questions:
        atom = lit.atom_key()
        # P1: CWA prediction vs official answer
        if lit.sign == "+":
            predicted = atom in pos
        else:
            predicted = atom not in pos
        if predicted == answer:
            res.cwa_match += 1
        else:
            res.cwa_mismatch += 1
        # P2: OWA derivation
        if lit.sign == "+":
            if atom in pos:
                owa = "true"
            elif atom in neg:
                owa = "false"
            else:
                owa = "unknown"
        else:
            if atom in neg:
                owa = "true"
            elif atom in pos:
                owa = "false"
            else:
                owa = "unknown"
        res.owa_labels[qkey] = owa
        # strategy cross-check (aggregate only)
        expected_by_strategy = {"proof": "true", "inv-proof": "false"}.get(
            strategy, "unknown")
        if owa == expected_by_strategy:
            res.strategy_agree += 1
        else:
            res.strategy_disagree += 1
    return res
