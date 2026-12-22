#!/usr/bin/env python3
"""Synthetic tests for the aggregate cap/split evidence script."""

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "cap_split_dryrun", HERE / "realnl_cap_split_dryrun.py")
dry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dry)


def _key(value):
    return {
        "exact": value,
        "group": value,
        "template": value,
        "optionset": value,
        "exact_np": value,
        "group_np": value,
        "template_np": value,
        "optionset_np": value,
        "shingles": frozenset({value}),
        "stream_shingles": frozenset({value}),
        "short_shingles": frozenset({value}),
    }


class EvidenceScriptTests(unittest.TestCase):
    def test_every_leak_channel_is_emitted(self):
        details = {
            "keys": [_key("shared"), _key("shared")],
            "generic_sets": set(),
            "generic_sets_np": set(),
        }
        leaks, informational = dry._leak_checks(
            details, [0, 1], {0: "train", 1: "val"},
            [{"group_id": "same"}, {"group_id": "same"}])
        expected = {
            "raw_group_id_cross_split", "exact_cross_split", "group_cross_split",
            "template_cross_split", "exact_np_cross_split", "group_np_cross_split",
            "template_np_cross_split", "optionset_cross_split",
            "optionset_np_cross_split", "shingles_cross_split",
            "stream_shingles_cross_split", "short_shingles_cross_split",
        }
        self.assertEqual(set(leaks), expected)
        self.assertTrue(all(value == 1 for value in leaks.values()), leaks)
        self.assertEqual(informational["optionset_generic_cross_split"], 0)
        self.assertEqual(informational["optionset_np_generic_cross_split"], 0)

    def test_generic_optionset_crossing_is_informational_only(self):
        details = {
            "keys": [_key("shared"), _key("shared")],
            "generic_sets": {"shared"},
            "generic_sets_np": {"shared"},
        }
        leaks, informational = dry._leak_checks(
            details, [0, 1], {0: "train", 1: "val"},
            [{"group_id": "a"}, {"group_id": "b"}])
        self.assertEqual(leaks["optionset_cross_split"], 0)
        self.assertEqual(leaks["optionset_np_cross_split"], 0)
        self.assertEqual(informational["optionset_generic_cross_split"], 1)
        self.assertEqual(informational["optionset_np_generic_cross_split"], 1)

    def test_component_assignment_is_deterministic_and_whole_root(self):
        union_find = dry.measure.UnionFind(20)
        for index in range(0, 20, 2):
            union_find.union(index, index + 1)
        members = list(range(20))
        details = {"union_find": union_find}
        first = dry._assign_splits(details, members, "a" * 64, 100)
        second = dry._assign_splits(details, members, "a" * 64, 100)
        self.assertEqual(first, second)
        _assignment, split_of, selected, roots, _best = first
        self.assertIsNotNone(selected)
        for index in range(0, 20, 2):
            self.assertEqual(split_of[index], split_of[index + 1])
        self.assertEqual(len(roots), 10)
        self.assertEqual(sum(selected["counts"].values()), 20)

    def test_dirty_head_is_rejected(self):
        with mock.patch.object(dry.subprocess, "check_output",
                               side_effect=["a" * 40 + "\n", " M dirty\n"]):
            with self.assertRaises(RuntimeError):
                dry._git_head()


if __name__ == "__main__":
    unittest.main()
