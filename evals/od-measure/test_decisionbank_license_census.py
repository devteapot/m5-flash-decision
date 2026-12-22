#!/usr/bin/env python3
"""Synthetic-only tests for decisionbank_license_census.py.

No real DecisionBank or OD data is read. Controls cover the fail-closed
label emission policy (raw / hashed / suppressed), the per-shard streaming
counters, and the shard-verification refusal.
"""

import hashlib
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


census = _load("test_census", HERE / "decisionbank_license_census.py")
prod = census.prod
measure = census.measure


def _mint(marker, i):
    s = ""
    n = i + 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(ord("a") + r) + s
    return marker + s + marker


def qword(i):
    return _mint("qzx", i)


def make_db_row(i, *, license_label="mit", qtype="choice", n_options=2,
                state_is_json=False, valid=True):
    state = " ".join(qword(i * 1000000 + j) for j in range(20))
    if state_is_json:
        state = json.dumps({"k": state})
    row = {
        "state": state,
        "state_is_json": state_is_json,
        "question": " ".join(qword(i * 1000000 + 400000 + j) for j in range(6)),
        "qtype": qtype,
        "options": [
            {"id": "op%dx%d" % (i, k),
             "description": " ".join(qword(i * 1000000 + 500000 + k * 10000 + j)
                                     for j in range(4))}
            for k in range(n_options)
        ],
        "target_distribution": [1.0] + [0.0] * (n_options - 1),
        "label": 0,
        "group_id": "gqzx%04d" % i,
        "source_license": license_label,
        "source_dataset": "dataset-%d" % (i % 3),
        "target_origin": "human",
    }
    if not valid:
        row["state_is_json"] = True  # inconsistent with plain-text state
        row["state"] = "not json ["
    return row


class LabelEmissionPolicyTest(unittest.TestCase):
    def test_controlled_vocab_label_emitted_raw(self):
        emitted = census._emit_value("apache-2.0", 7, 5)
        self.assertEqual(emitted["emitted"], "raw")
        self.assertEqual(emitted["value"], "apache-2.0")
        self.assertEqual(emitted["count"], 7)

    def test_free_text_label_hashed_at_or_above_small_cell(self):
        emitted = census._emit_value("CC BY 4.0 (see https://example.com/x)", 5, 5)
        self.assertEqual(emitted["emitted"], "hashed")
        self.assertNotIn("value", emitted)
        self.assertEqual(emitted["value_sha128"],
                         measure.h128("CC BY 4.0 (see https://example.com/x)"))
        self.assertEqual(emitted["count"], 5)

    def test_free_text_label_suppressed_below_small_cell(self):
        emitted = census._emit_value("CC BY 4.0 (see https://example.com/x)", 4, 5)
        self.assertEqual(emitted["emitted"], "suppressed")
        self.assertNotIn("count", emitted)
        self.assertNotIn("value", emitted)
        self.assertNotIn("value_sha128", emitted)

    def test_nonstr_label_never_raw(self):
        emitted = census._emit_value("<nonstr>", 10, 5)
        # "<nonstr>" fails the controlled-vocab regex -> hashed, never raw.
        self.assertEqual(emitted["emitted"], "hashed")


class KBucketTest(unittest.TestCase):
    def test_k_buckets(self):
        self.assertEqual(census._k_bucket({"options": [1, 2]}), "2")
        self.assertEqual(census._k_bucket({"options": list(range(8))}), "8")
        self.assertEqual(census._k_bucket({"options": list(range(9))}), "9")
        self.assertEqual(census._k_bucket({"options": list(range(16))}), "16")
        self.assertEqual(census._k_bucket({"options": list(range(17))}), "gt16")
        self.assertEqual(census._k_bucket({"options": []}), "invalid")
        self.assertEqual(census._k_bucket({"options": "notalist"}), "invalid")
        self.assertEqual(census._k_bucket({}), "invalid")


class StreamShardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="census-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _write_shard(self, rows, name="shard.jsonl"):
        path = self.tmp / name
        path.write_bytes(b"".join(
            json.dumps(r, sort_keys=True).encode("utf-8") + b"\n" for r in rows))
        return path

    def test_stream_counts_per_label(self):
        rows = (
            [make_db_row(i, license_label="mit") for i in range(5)]
            + [make_db_row(100 + i, license_label="cc0-1.0", qtype="noul",
                           n_options=2) for i in range(3)]
            + [make_db_row(200 + i, license_label="free text label !!",
                           state_is_json=True) for i in range(2)]
            + [make_db_row(300, license_label="mit", valid=False)]
        )
        path = self._write_shard(rows)
        filename, per_label = census.stream_shard((str(path), "shard.jsonl"))
        self.assertEqual(filename, "shard.jsonl")
        self.assertEqual(per_label["mit"]["rows"], 6)
        self.assertEqual(per_label["mit"]["strict_valid"],
                         {"valid": 5, "invalid": 1})
        self.assertEqual(per_label["mit"]["invalid_reasons"],
                         {"invalid_json_state": 1})
        self.assertEqual(per_label["cc0-1.0"]["rows"], 3)
        self.assertEqual(per_label["cc0-1.0"]["qtype"], {"noul": 3})
        self.assertEqual(per_label["free text label !!"]["rows"], 2)
        self.assertEqual(per_label["free text label !!"]["state_is_json"],
                         {"true": 2})
        # source_dataset values are hashed, never raw
        for entry in per_label.values():
            for key in entry["source_datasets"]:
                self.assertEqual(len(key), 32)
                self.assertNotIn("dataset-", key)

    def test_k_bucket_counting(self):
        rows = [make_db_row(i, n_options=9) for i in range(2)]
        rows.append(make_db_row(50, n_options=4))
        rows.append(make_db_row(60, n_options=17))
        path = self._write_shard(rows)
        _filename, per_label = census.stream_shard((str(path), "shard.jsonl"))
        entry = per_label["mit"]
        self.assertEqual(entry["k_buckets"], {"9": 2, "4": 1, "gt16": 1})


class ShardVerificationRefusalTest(unittest.TestCase):
    def test_build_census_refuses_unverified_shards(self):
        tmp = Path(tempfile.mkdtemp(prefix="census-test-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        # Empty dir: all six pinned shards missing -> verification fails.
        with self.assertRaises(RuntimeError):
            census.build_census(tmp, od_rows=[{"id": "x"}], workers=1)


if __name__ == "__main__":
    unittest.main()
