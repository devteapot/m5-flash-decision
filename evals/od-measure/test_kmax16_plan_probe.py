#!/usr/bin/env python3
"""Synthetic-only tests for kmax16_plan_probe.py.

No real DecisionBank or OD data is read. Controls: the K9..16 collection
filter, the k_max=8 control (must BLOCK with feasible_count=0 — every row
is a k_over_max exclusion), and the k_max=16 treatment (must plan
successfully with zero cross-split leaks on a salt-feasible fixture).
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


probe = _load("test_kmax16_probe", HERE / "kmax16_plan_probe.py")
prod = probe.prod

SRC = hashlib.sha256(b"synthetic-source-pin").hexdigest()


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


def make_db_row(i, *, license_label="mit", n_options=10, gid=None):
    """Synthetic DecisionBank-schema row with per-row distinct content."""
    return {
        "state": " ".join(qword(i * 1000000 + j) for j in range(20)),
        "state_is_json": False,
        "question": " ".join(qword(i * 1000000 + 400000 + j) for j in range(6)),
        "qtype": "choice",
        "options": [
            {"id": "op%dx%d" % (i, k),
             "description": " ".join(qword(i * 1000000 + 500000 + k * 10000 + j)
                                     for j in range(4))}
            for k in range(n_options)
        ],
        "target_distribution": [1.0] + [0.0] * (n_options - 1),
        "label": 0,
        "group_id": gid or ("gqzx%04d" % i),
        "source_license": license_label,
        "source_dataset": "synthetic",
        "target_origin": "human",
    }


def make_od_row(i):
    state = " ".join(wword(i * 1000000 + j) for j in range(14))
    instr = " ".join(wword(i * 1000000 + 400000 + j) for j in range(6))
    criteria = {
        "odop%dx%d" % (i, k): " ".join(wword(i * 1000000 + 500000 + k * 10000 + j)
                                        for j in range(4))
        for k in range(2)
    }
    return {
        "id": "odwvv%04d" % i,
        "state": state,
        "question": {"type": "choice", "instructions": instr, "criteria": criteria},
        "group": "gwvv%04d" % i,
        "labels": list(criteria),
        "expected": next(iter(criteria)),
    }


def make_k10_fixture(n_components=20, rows_per_component=6):
    """120 K=10 rows in 20 group components (salt-feasible split fixture,
    mirroring the existing producer test convention: components at exactly
    5% of n are not oversized under the strictly-greater cap rule)."""
    rows = []
    idx = 0
    for c in range(n_components):
        gid = "gqzxcomp%03d" % c
        for _ in range(rows_per_component):
            rows.append(make_db_row(idx, n_options=10, gid=gid))
            idx += 1
    return rows


class CollectFilterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="kmax16-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _write_shard(self, name, rows):
        path = self.tmp / name
        path.write_bytes(b"".join(
            json.dumps(r, sort_keys=True).encode("utf-8") + b"\n" for r in rows))
        return path

    def test_collects_only_allowlist_k9_16(self):
        # Use the probe's own shard filename set so the filter streams them.
        names = sorted(probe.db.SHARD_SHA256)
        rows_by_shard = {n: [] for n in names}
        rows_by_shard[names[0]] = [
            make_db_row(1, n_options=10),                       # collect
            make_db_row(2, n_options=16),                       # collect
            make_db_row(3, n_options=8),                        # k out of range
            make_db_row(4, n_options=17),                       # k out of range
            make_db_row(5, n_options=10, license_label="cc-by-nc-4.0"),  # NC
            make_db_row(6, n_options=10, license_label="unknown"),      # unknown
        ]
        rows_by_shard[names[1]] = [make_db_row(7, n_options=9)]  # collect
        for n, rows in rows_by_shard.items():
            self._write_shard(n, rows)
        collected, counts = probe.collect_k9_16_rows(self.tmp)
        self.assertEqual(len(collected), 3)
        self.assertEqual(counts["scanned"], 7)
        # allowlist rows: 4 mit in shard 0 + 1 mit in shard 1 (NC/unknown excluded)
        self.assertEqual(counts["allowlist_rows"], 5)
        self.assertEqual(counts["collected_k9_16"], 3)
        self.assertEqual(counts["allowlist_k_out_of_range"], 2)
        self.assertEqual(counts["invalid_options_skipped"], 0)
        ks = sorted(len(r["options"]) for r in collected)
        self.assertEqual(ks, [9, 10, 16])

    def test_invalid_options_skipped_and_counted(self):
        names = sorted(probe.db.SHARD_SHA256)
        bad = make_db_row(10, n_options=10)
        bad["options"] = "notalist"
        self._write_shard(names[0], [bad])
        for n in names[1:]:
            self._write_shard(n, [])
        collected, counts = probe.collect_k9_16_rows(self.tmp)
        self.assertEqual(collected, [])
        self.assertEqual(counts["invalid_options_skipped"], 1)


class PlanProbeTest(unittest.TestCase):
    def test_control_blocks_and_treatment_plans(self):
        rows = make_k10_fixture()
        od_rows = [make_od_row(900 + k) for k in range(8)]
        result = probe.run_plan_probe(rows, od_rows, SRC)

        # Control: k_max=8 — all K=10 rows are k_over_max exclusions.
        control = result["control_kmax8"]
        self.assertEqual(control["status"], "blocked")
        self.assertEqual(control["reason"], "no_feasible_eligible_rows")
        self.assertEqual(control["details"]["feasible_count"], 0)

        # Treatment: k_max=16 — the same rows plan successfully.
        treatment = result["treatment_kmax16"]
        self.assertEqual(treatment["status"], "ok")
        self.assertEqual(treatment["k_max"], 16)
        self.assertEqual(treatment["members"], 120)
        self.assertEqual(treatment["audit"]["blocking_match_rows"], 0)
        self.assertTrue(all(v == 0 for v in treatment["leak_checks"].values()))
        self.assertEqual(treatment["feasibility_reasons"], {})
        # strict-valid funnel: all 120 rows valid, none excluded
        self.assertEqual(treatment["invalid_reasons"], {})

    def test_probe_records_source_sha_and_input_rows(self):
        rows = make_k10_fixture(n_components=20, rows_per_component=6)
        od_rows = [make_od_row(900 + k) for k in range(8)]
        result = probe.run_plan_probe(rows, od_rows, SRC)
        self.assertEqual(result["source_sha256"], SRC)
        self.assertEqual(result["input_rows"], 120)


if __name__ == "__main__":
    unittest.main()
