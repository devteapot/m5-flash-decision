#!/usr/bin/env python3
"""Synthetic-only tests for siqa_full_scale_probe.py.

No real SIQA or OD data is read. Controls: pin-verified full-split loading
(including a sha-mismatch refusal), the positional label join, the K
histogram, and the K9..16 reference citation.
"""

import hashlib
import importlib.util
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = _load("test_siqa_scale", HERE / "siqa_full_scale_probe.py")
adapters = probe.adapters


def _mint(marker, i):
    s = ""
    n = i + 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(ord("a") + r) + s
    return marker + s + marker


def qword(i):
    return _mint("qzx", i)


def make_siqa_source_row(i, n_words=20):
    return {
        "context": " ".join(qword(i * 1000000 + j) for j in range(n_words)),
        "question": " ".join(qword(i * 1000000 + 400000 + j) for j in range(8)),
        "answerA": " ".join(qword(i * 1000000 + 500000 + j) for j in range(4)),
        "answerB": " ".join(qword(i * 1000000 + 510000 + j) for j in range(4)),
        "answerC": " ".join(qword(i * 1000000 + 520000 + j) for j in range(4)),
    }


def build_synthetic_zip(path: Path, n_rows=5, labels=("1", "2", "3", "1", "2")):
    """Mint a SIQA-shaped zip: train.jsonl + train-labels.lst members."""
    rows = [make_siqa_source_row(100 + i) for i in range(n_rows)]
    member = b"".join(json.dumps(r, sort_keys=True).encode("utf-8") + b"\n"
                      for r in rows)
    labels_member = ("\n".join(labels[:n_rows]) + "\n").encode("utf-8")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("socialiqa-train-dev/train.jsonl", member)
        zf.writestr("socialiqa-train-dev/train-labels.lst", labels_member)
    return {
        "zip_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "member": "socialiqa-train-dev/train.jsonl",
        "member_sha256": hashlib.sha256(member).hexdigest(),
        "labels_member": "socialiqa-train-dev/train-labels.lst",
        "labels_member_sha256": hashlib.sha256(labels_member).hexdigest(),
    }


class LoadFullSiqaTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="siqa-scale-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_loads_full_split_with_positional_join(self):
        zip_path = self.tmp / "socialiqa-train-dev.zip"
        pins = build_synthetic_zip(zip_path, n_rows=5)
        rows, record = probe.load_full_siqa(zip_path, pins)
        self.assertEqual(len(rows), 5)
        self.assertEqual([r["label"] for r in rows], ["1", "2", "3", "1", "2"])
        self.assertEqual(rows[0]["context"],
                         make_siqa_source_row(100)["context"])
        self.assertTrue(record["zip_sha256_pin_verified"])
        self.assertTrue(record["member_sha256_pin_verified"])
        self.assertTrue(record["labels_member_sha256_pin_verified"])
        self.assertEqual(record["member_rows_total"], 5)
        self.assertEqual(record["rows_loaded"], 5)
        self.assertEqual(record["label_join_dropped"], 0)

    def test_zip_sha_mismatch_refused(self):
        zip_path = self.tmp / "socialiqa-train-dev.zip"
        pins = build_synthetic_zip(zip_path, n_rows=5)
        pins["zip_sha256"] = "0" * 64  # tampered pin
        with self.assertRaises(RuntimeError):
            probe.load_full_siqa(zip_path, pins)

    def test_member_sha_mismatch_refused(self):
        zip_path = self.tmp / "socialiqa-train-dev.zip"
        pins = build_synthetic_zip(zip_path, n_rows=5)
        pins["member_sha256"] = "0" * 64
        with self.assertRaises(RuntimeError):
            probe.load_full_siqa(zip_path, pins)

    def test_bad_label_dropped_and_counted(self):
        zip_path = self.tmp / "socialiqa-train-dev.zip"
        pins = build_synthetic_zip(zip_path, n_rows=5,
                                   labels=("1", "9", "3", "1", "2"))
        rows, record = probe.load_full_siqa(zip_path, pins)
        self.assertEqual(len(rows), 4)
        self.assertEqual(record["label_join_dropped"], 1)


class KHistogramTest(unittest.TestCase):
    def test_histogram_buckets(self):
        rows = []
        for i, k in enumerate([3, 3, 3, 10, 17]):
            adapted, reason = adapters.adapt_siqa(
                {"context": " ".join(qword(i * 1000 + j) for j in range(20)),
                 "question": " ".join(qword(i * 1000 + 400 + j) for j in range(8)),
                 "answerA": "a%d" % i, "answerB": "b%d" % i, "answerC": "c%d" % i,
                 "label": "2"})
            self.assertIsNone(reason)
            rows.append(adapted)
        # SIQA adapter always emits K=3; craft extra rows directly for buckets
        rows.append({"options": [{"id": str(j), "description": "d"} for j in range(10)]})
        rows.append({"options": [{"id": str(j), "description": "d"} for j in range(17)]})
        rows.append({"options": "notalist"})
        hist = probe.k_histogram(rows)
        self.assertEqual(hist.get("3"), 5)
        self.assertEqual(hist.get("10"), 1)
        self.assertEqual(hist.get("gt16"), 1)
        self.assertEqual(hist.get("invalid"), 1)
        self.assertNotIn("9", hist)


class Kmax16ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="siqa-scale-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_missing_artifact_recorded(self):
        ref = probe.kmax16_reference(self.tmp)
        self.assertEqual(ref["status"], "missing")

    def test_reference_sha_and_headline(self):
        fake = {
            "schema": "kmax16-plan-evidence-v1",
            "population": {"counts": {"collected_k9_16": 8963},
                           "census_crosscheck": {"matches_census": True}},
            "control_kmax8": {"status": "blocked", "reason": "no_feasible_eligible_rows",
                              "details": {"feasible_count": 0}},
            "treatment_kmax16": {
                "status": "ok", "members": 2471,
                "audit": {"blocking_match_rows": 0},
                "leak_checks": {"exact_cross_split": 0},
                "split": {"split_rows": {"train": 1964, "val": 275, "test": 232}},
                "cap_quarantine": {"eligible_rows_removed": 5666},
            },
        }
        path = self.tmp / "kmax16-plan-evidence-v1.json"
        path.write_bytes(json.dumps(fake).encode("utf-8"))
        ref = probe.kmax16_reference(self.tmp)
        self.assertEqual(ref["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(ref["treatment_kmax16_headline"]["members"], 2471)
        self.assertEqual(ref["treatment_kmax16_headline"]["blocking_match_rows"], 0)
        self.assertTrue(ref["treatment_kmax16_headline"]["leaks_all_zero"])
        self.assertNotIn("details", ref["control_kmax8"])


if __name__ == "__main__":
    unittest.main()
