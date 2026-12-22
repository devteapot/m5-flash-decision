#!/usr/bin/env python3
"""test_pool_fifo.py — stdlib unittest coverage for pool.py submitted-FIFO claiming.

Run from anywhere:
    python3 tools/test_pool_fifo.py -v
or:
    python3 -m unittest discover -s tools -p 'test_pool_fifo.py' -v

All tests use temporary directories — they never touch real pool state.
The pool module is loaded from ../pool/pool.py via importlib so the module
globals (QUEUE/CLAIMED/DONE/LOGS) can be pointed at temp dirs per test.
"""

import importlib.util
import json
import os
import tempfile
import threading
import types
import unittest
from unittest import mock

POOL_PY = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, "pool", "pool.py"
)


def load_pool():
    spec = importlib.util.spec_from_file_location("pool_under_test", POOL_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PoolFIFOTest(unittest.TestCase):
    def setUp(self):
        self.pool = load_pool()
        self.tmp = tempfile.TemporaryDirectory()
        root = self.tmp.name
        self.pool.QUEUE = os.path.join(root, "queue")
        self.pool.CLAIMED = os.path.join(root, "claimed")
        self.pool.DONE = os.path.join(root, "done")
        self.pool.LOGS = os.path.join(root, "logs")
        self.pool.ensure_dirs()
        self.pool.log = lambda msg: None  # silence worker logs

    def tearDown(self):
        self.tmp.cleanup()

    def write_job(self, fname, job_id, submitted, provider="colab", priority=None):
        job = {
            "id": job_id,
            "worktree": "/tmp/x",
            "provider": provider,
            "gpu": "T4",
            "time_budget": 60,
            "extra": "",
            "desc": "t",
        }
        if submitted is not None:
            job["submitted"] = submitted
        if priority is not None:
            job["priority"] = priority
        with open(os.path.join(self.pool.QUEUE, fname), "w") as f:
            json.dump(job, f)
        return job

    def test_fifo_order_beats_uuid_alphabetical(self):
        # Alphabetical filename order is the exact opposite of submitted order.
        self.write_job("ffffffff.json", "ffffffff", 100.0)
        self.write_job("abcdefab.json", "abcdefab", 200.0)
        self.write_job("00000000.json", "00000000", 300.0)
        self.assertEqual(
            self.pool.queue_candidates("colab"),
            ["ffffffff.json", "abcdefab.json", "00000000.json"],
        )

    def test_provider_filter_semantics_preserved(self):
        self.write_job("a1.json", "a1", 1.0, provider="modal")
        self.write_job("a2.json", "a2", 2.0, provider="colab")
        self.write_job("a3.json", "a3", 3.0, provider="any")
        self.assertEqual(self.pool.queue_candidates("colab"), ["a2.json", "a3.json"])
        self.assertEqual(self.pool.queue_candidates("modal"), ["a1.json", "a3.json"])
        # Existing semantics: an "any"-provider worker only sees "any" jobs
        # (docstring says otherwise; changing that is out of scope here).
        self.assertEqual(self.pool.queue_candidates("any"), ["a3.json"])

    def test_missing_submitted_falls_back_to_mtime(self):
        self.write_job("zzzz.json", "zzzz", None)
        self.write_job("aaaa.json", "aaaa", None)
        old, new = 1_000_000.0, 2_000_000.0
        os.utime(os.path.join(self.pool.QUEUE, "zzzz.json"), (old, old))
        os.utime(os.path.join(self.pool.QUEUE, "aaaa.json"), (new, new))
        self.assertEqual(
            self.pool.queue_candidates("colab"), ["zzzz.json", "aaaa.json"]
        )

    def test_invalid_and_non_json_files_skipped(self):
        self.write_job("ok.json", "ok", 1.0)
        with open(os.path.join(self.pool.QUEUE, "broken.json"), "w") as f:
            f.write("{not json")
        with open(os.path.join(self.pool.QUEUE, "note.txt"), "w") as f:
            f.write("ignore me")
        self.assertEqual(self.pool.queue_candidates("colab"), ["ok.json"])

    def test_equal_submitted_tie_breaks_by_filename(self):
        self.write_job("b.json", "b", 5.0)
        self.write_job("a.json", "a", 5.0)
        self.assertEqual(self.pool.queue_candidates("colab"), ["a.json", "b.json"])

    def test_submit_records_submitted_timestamp(self):
        args = types.SimpleNamespace(
            worktree="/tmp/x", provider="colab", gpu="T4",
            time_budget=60, extra="", desc="t",
        )
        self.pool.submit(args)
        files = os.listdir(self.pool.QUEUE)
        self.assertEqual(len(files), 1)
        with open(os.path.join(self.pool.QUEUE, files[0])) as f:
            job = json.load(f)
        self.assertIsInstance(job["submitted"], float)
        self.assertEqual(job["id"] + ".json", files[0])

    def test_worker_loop_claims_oldest_first(self):
        self.write_job("ffffffff.json", "ffffffff", 100.0)
        self.write_job("00000000.json", "00000000", 300.0)
        self.write_job("abcdefab.json", "abcdefab", 200.0)
        ran = []
        stop = threading.Event()

        def fake_run_job(job, worker_id):
            ran.append(job["id"])
            stop.set()  # stop after the first claimed job

        self.pool.run_job = fake_run_job
        self.pool.worker_loop("w1", "colab", stop)
        self.assertEqual(ran, ["ffffffff"])
        # Claim consumed: gone from queue and from the worker's claimed dir.
        self.assertEqual(
            sorted(os.listdir(self.pool.QUEUE)),
            ["00000000.json", "abcdefab.json"],
        )
        self.assertEqual(os.listdir(os.path.join(self.pool.CLAIMED, "w1")), [])

    def test_worker_loop_skips_candidate_lost_to_race(self):
        self.write_job("ffffffff.json", "ffffffff", 100.0)
        self.write_job("abcdefab.json", "abcdefab", 200.0)
        ran = []
        stop = threading.Event()

        def fake_run_job(job, worker_id):
            ran.append(job["id"])
            stop.set()

        self.pool.run_job = fake_run_job
        real_rename = os.rename
        lost = {"done": False}

        def flaky_rename(src, dst):
            # Simulate another worker winning the race for the oldest job.
            if not lost["done"] and src.endswith("ffffffff.json"):
                lost["done"] = True
                raise OSError("claimed by another worker")
            return real_rename(src, dst)

        with mock.patch.object(os, "rename", flaky_rename):
            self.pool.worker_loop("w1", "colab", stop)
        self.assertEqual(ran, ["abcdefab"])


    def test_priority_class_beats_submitted_order(self):
        self.write_job("old.json", "old", 100.0, priority=5)
        self.write_job("new.json", "new", 200.0, priority=-1)
        self.assertEqual(self.pool.queue_candidates("colab"), ["new.json", "old.json"])

    def test_fifo_within_same_priority_class(self):
        self.write_job("zz.json", "zz", 100.0, priority=3)
        self.write_job("aa.json", "aa", 200.0, priority=3)
        self.assertEqual(self.pool.queue_candidates("colab"), ["zz.json", "aa.json"])

    def test_missing_priority_defaults_to_zero(self):
        self.write_job("legacy.json", "legacy", 150.0)  # no priority field
        self.write_job("low.json", "low", 999.0, priority=-1)
        self.write_job("high.json", "high", 1.0, priority=1)
        self.assertEqual(
            self.pool.queue_candidates("colab"),
            ["low.json", "legacy.json", "high.json"],
        )

    def test_invalid_priority_falls_back_to_default(self):
        self.write_job("str.json", "str", 100.0, priority="high")
        self.write_job("neg.json", "neg", 200.0, priority=-1)
        self.assertEqual(self.pool.queue_candidates("colab"), ["neg.json", "str.json"])

    def test_submit_records_priority_field(self):
        base = dict(worktree="/tmp/x", provider="colab", gpu="T4",
                    time_budget=60, extra="", desc="t")
        self.pool.submit(types.SimpleNamespace(priority=7, **base))
        self.pool.submit(types.SimpleNamespace(**base))  # no priority attr
        prios = []
        for fname in os.listdir(self.pool.QUEUE):
            with open(os.path.join(self.pool.QUEUE, fname)) as f:
                prios.append(json.load(f)["priority"])
        self.assertEqual(sorted(prios), [0, 7])


if __name__ == "__main__":
    unittest.main()
