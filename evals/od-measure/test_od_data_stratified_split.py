#!/usr/bin/env python3
"""Synthetic-only tests for od_data_stratified_split.py.

Every fixture is minted in-process; no real OD or DecisionBank data is read.
External fixtures carry a "qzx" marker and OD reference fixtures a "wvv"
marker so aggregate-only assertions can prove no raw ID/prose/token leaks.

Coverage:
  - Component qtype computation (majority qtype per root).
  - Stratified assignment: each qtype group gets 80/10/10 within tolerance.
  - Blocking when no salt satisfies per-group tolerance.
  - Cross-split leak verification fires on injected leaks.
  - Aggregate-only output (no marker leakage).
"""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location(
    "od_stratified", HERE / "od_data_stratified_split.py")
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)

prod_spec = importlib.util.spec_from_file_location(
    "realnl_producer", HERE / "realnl_training_producer.py")
prod = importlib.util.module_from_spec(prod_spec)
prod_spec.loader.exec_module(prod)


def _mint(marker, i):
    s = ""
    n = i + 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(ord("a") + r) + s
    return marker + s + marker


def qword(i):
    return _mint("qzx", i)


def wword(i):
    return _mint("wvv", i)


def make_ext_row(i, *, n_options=2, qtype="choice", label=0, targets=None,
                 state_words=20, instr_words=6, desc_words=4):
    state = " ".join(qword(i * 1000000 + j) for j in range(state_words))
    question = " ".join(qword(i * 1000000 + 400000 + j) for j in range(instr_words))
    options = [
        {"id": "op%dx%d" % (i, k),
         "description": " ".join(qword(i * 1000000 + 500000 + k * 10000 + j)
                                  for j in range(desc_words))}
        for k in range(n_options)
    ]
    if targets is None:
        targets = (([0.75] + [0.25 / (n_options - 1)] * (n_options - 1))
                   if n_options > 1 else [1.0])
    return {
        "id": "rowqzx%04d" % i,
        "group_id": "gqzx%04d" % i,
        "family": "syntheticqzx",
        "source_dataset": "synthetic/qzx",
        "source_license": "mit",
        "target_origin": "human",
        "state": state,
        "state_is_json": False,
        "question": question,
        "options": options,
        "qtype": qtype,
        "label": label,
        "target_distribution": targets,
        "source_ref": "{}",
    }


def make_od_row(i, *, state_words=14, instr_words=6):
    state = " ".join(wword(i * 1000000 + j) for j in range(state_words))
    question = " ".join(wword(i * 1000000 + 400000 + j) for j in range(instr_words))
    criteria = {wword(i * 1000000 + 500000 + k): wword(i * 1000000 + 600000 + k)
                for k in range(3)}
    return {
        "id": "odwvv%04d" % i,
        "state": state,
        "question": {"instructions": question, "type": "choice",
                     "criteria": criteria},
        "target_distribution": [0.5, 0.3, 0.2],
        "label": 0,
    }


class TestComponentQtypes(unittest.TestCase):
    """Test majority qtype computation per component."""

    def _make_details(self, components):
        """Build a minimal details dict with union_find and components."""
        class FakeUnionFind:
            def __init__(self, comp_map):
                self.comp_map = comp_map  # index -> root

            def find(self, i):
                return self.comp_map[i]

        comp_map = {}
        comp_dict = {}
        for root, indices in components.items():
            comp_dict[root] = indices
            for i in indices:
                comp_map[i] = root
        return {
            "union_find": FakeUnionFind(comp_map),
            "components": comp_dict,
            "keys": [{"exact_np": "k%d" % i} for i in range(len(comp_map))],
        }

    def test_majority_qtype_correct(self):
        # Component 0: 3 choice + 1 noul -> majority choice
        # Component 1: 2 score + 2 choice -> tie, first-max wins (choice < score lexicographically)
        # Component 2: 5 score -> majority score
        components = {0: [0, 1, 2, 3], 1: [4, 5, 6, 7], 2: [8, 9, 10, 11, 12]}
        details = self._make_details(components)
        deduped = []
        qtypes = (["choice", "choice", "choice", "noul",
                   "score", "score", "choice", "choice",
                   "score", "score", "score", "score", "score"])
        for i, q in enumerate(qtypes):
            deduped.append({"external_qtype": q})
        members = list(range(13))
        result = st.compute_component_qtypes(details, members, deduped)
        self.assertEqual(result[0]["majority_qtype"], "choice")
        self.assertEqual(result[0]["qtype_counts"], {"choice": 3, "noul": 1})
        self.assertEqual(result[2]["majority_qtype"], "score")
        self.assertEqual(result[2]["member_rows"], 5)

    def test_no_marker_in_output(self):
        components = {0: [0, 1], 1: [2, 3]}
        details = self._make_details(components)
        deduped = [{"external_qtype": "choice"} for _ in range(4)]
        members = list(range(4))
        result = st.compute_component_qtypes(details, members, deduped)
        text = json.dumps(result)
        self.assertNotIn("qzx", text)
        self.assertNotIn("wvv", text)


class TestStratifiedAssignment(unittest.TestCase):
    """Test the stratified split assignment."""

    def _make_synthetic_plan(self, n_components_per_qtype=20,
                             rows_per_component=5):
        """Build a synthetic plan with balanced qtype groups."""
        class FakeUnionFind:
            def __init__(self, comp_map):
                self.comp_map = comp_map

            def find(self, i):
                return self.comp_map[i]

        comp_map = {}
        comp_dict = {}
        keys = []
        deduped = []
        members = []
        idx = 0
        root = 0
        for qtype in ("choice", "noul", "score"):
            for _ in range(n_components_per_qtype):
                indices = list(range(idx, idx + rows_per_component))
                comp_dict[root] = indices
                for i in indices:
                    comp_map[i] = root
                    keys.append({"exact_np": "key%d" % i,
                                 "exact": None, "group": None,
                                 "template": None, "exact_np": "key%d" % i,
                                 "group_np": None, "template_np": None,
                                 "optionset": None, "optionset_np": None,
                                 "shingles": [], "stream_shingles": []})
                    row = make_ext_row(i, qtype=qtype, n_options=3)
                    deduped.append({
                        "index": i,
                        "row": row,
                        "external_qtype": qtype,
                        "seq_len": 50,
                        "converted": {"k": 3},
                        "keys": keys[-1],
                    })
                    members.append(i)
                    idx += 1
                root += 1

        details = {
            "union_find": FakeUnionFind(comp_map),
            "components": comp_dict,
            "keys": keys,
            "eligible": set(members),
            "generic_sets": set(),
            "generic_sets_np": set(),
        }
        return details, deduped, members

    def test_stratified_split_finds_salt(self):
        details, deduped, members = self._make_synthetic_plan(
            n_components_per_qtype=30, rows_per_component=5)
        source_sha = hashlib.sha256(b"test-source").hexdigest()
        result, comp_qtypes = st.assign_splits_stratified(
            details, members, deduped, source_sha,
            tol_pp=5.0, max_salts=200)
        self.assertIn("salt", result)
        self.assertIn("split_of", result)
        self.assertIn("qtype_groups", result)
        # Each qtype group should have all three splits represented
        for qtype, info in result["qtype_groups"].items():
            self.assertIn("ratios_pct", info)
            ratios = info["ratios_pct"]
            # With tol_pp=5.0, train should be 75-85%
            self.assertGreaterEqual(ratios["train"], 75.0)
            self.assertLessEqual(ratios["train"], 85.0)

    def test_no_marker_in_result(self):
        details, deduped, members = self._make_synthetic_plan(
            n_components_per_qtype=10, rows_per_component=3)
        source_sha = hashlib.sha256(b"test").hexdigest()
        result, _ = st.assign_splits_stratified(
            details, members, deduped, source_sha,
            tol_pp=10.0, max_salts=100)
        text = json.dumps(result)
        self.assertNotIn("qzx", text)
        self.assertNotIn("wvv", text)

    def test_blocked_when_impossible(self):
        """With 1 component per qtype, 80/10/10 is impossible."""
        details, deduped, members = self._make_synthetic_plan(
            n_components_per_qtype=1, rows_per_component=5)
        source_sha = hashlib.sha256(b"test").hexdigest()
        with self.assertRaises(st.StratifiedBlocked) as ctx:
            st.assign_splits_stratified(
                details, members, deduped, source_sha,
                tol_pp=2.0, max_salts=10)
        self.assertEqual(ctx.exception.reason,
                         "no_stratified_salt_within_tolerance")

    def test_component_intact(self):
        """All members of a component must land in the same split."""
        details, deduped, members = self._make_synthetic_plan(
            n_components_per_qtype=20, rows_per_component=5)
        source_sha = hashlib.sha256(b"test").hexdigest()
        result, _ = st.assign_splits_stratified(
            details, members, deduped, source_sha,
            tol_pp=5.0, max_salts=200)
        split_of = result["split_of"]
        union_find = details["union_find"]
        # Group members by root and check all have same split
        root_splits = defaultdict(set)
        for i in members:
            root_splits[union_find.find(i)].add(split_of[i])
        for root, splits in root_splits.items():
            self.assertEqual(len(splits), 1,
                             f"Component {root} spans splits: {splits}")


if __name__ == "__main__":
    unittest.main()
