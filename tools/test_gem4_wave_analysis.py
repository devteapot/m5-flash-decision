#!/usr/bin/env python3
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

MODULE_PATH = Path(__file__).with_name("gem4_wave_analysis.py")
SPEC = importlib.util.spec_from_file_location("gem4_wave_analysis", MODULE_PATH)
wave = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(wave)


def metric_body(nll=0.5, steps=38400, exit_code=0):
    return {
        "val_nll": nll,
        "val_brier": 0.05,
        "val_kl": 0.08,
        "val_ece": 0.01,
        "val_acc": 0.9,
        "num_steps": steps,
        "exit_code": exit_code,
        "latency_ms": 1.25,
        "peak_vram_mb": 780.0,
    }


class WaveAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.pool = Path(self.temp.name)
        for name in ("done", "queue", "claimed"):
            (self.pool / name).mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def write_job(self, job_id, arm, lane="P1", state="done", metrics=None,
                  finished=1.0, desc=None, elapsed=10.0):
        if desc is None:
            if arm == "main":
                desc = f"gem4-wave: MAIN {lane} 38400st seed42"
            elif arm == "port":
                desc = f"gem4-wave-fix: PORTED {lane} 38400st seed42"
            else:
                desc = f"gem4-wave-fix: PORTED {lane} 38400st seed42 determinism repeat"
        data = {
            "id": job_id,
            "desc": desc,
            "metrics": metric_body() if metrics is None else metrics,
            "finished": finished,
            "elapsed_sec": elapsed,
            "local_exit": (metrics or metric_body()).get("exit_code", 0),
            "commit": "abc1234",
            "worktree": "/tmp/unused",
        }
        if state == "claimed":
            path = self.pool / "claimed" / "worker-1" / f"{job_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path = self.pool / state / f"{job_id}.json"
        path.write_text(json.dumps(data))

    def write_p1_wave(self, port_metrics=None, repeat_metrics=None):
        self.write_job("m", "main", metrics=metric_body(nll=0.6))
        self.write_job("p", "port", metrics=port_metrics or metric_body())
        self.write_job("r", "repeat", metrics=repeat_metrics or metric_body())

    def run_wave(self, specs, discover=False):
        argv = ["--pool", str(self.pool)]
        if discover:
            argv.append("--discover")
        argv.extend(specs)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            rc = wave.main(argv)
        return rc, output.getvalue()

    def test_quality_determinism_ignores_latency_vram_and_elapsed(self):
        repeat = metric_body()
        repeat["latency_ms"] = 9.75
        repeat["peak_vram_mb"] = 9999.0
        self.write_p1_wave(repeat_metrics=repeat)
        # Top-level elapsed is also non-quality evidence.
        path = self.pool / "done" / "r.json"
        data = json.loads(path.read_text())
        data["elapsed_sec"] = 99999.0
        path.write_text(json.dumps(data))
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 0, output)
        self.assertIn("P1: DETERMINISM PASS", output)
        self.assertIn("log-parsed", output)
        self.assertIn("latency/VRAM/elapsed excluded", output)
        self.assertNotIn("bit-identical", output)

    def test_quality_difference_fails(self):
        self.write_p1_wave(repeat_metrics=metric_body(nll=0.500001))
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 1, output)
        self.assertIn("DETERMINISM FAIL", output)
        self.assertIn("val_nll", output)

    def test_num_steps_difference_fails(self):
        self.write_p1_wave(repeat_metrics=metric_body(steps=38399))
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 1, output)
        self.assertIn("num_steps", output)

    def test_missing_quality_field_fails(self):
        repeat = metric_body()
        del repeat["val_acc"]
        self.write_p1_wave(repeat_metrics=repeat)
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 1, output)
        self.assertIn("missing required fields", output)
        self.assertIn("val_acc", output)

    def test_failed_repeat_fails(self):
        self.write_p1_wave(repeat_metrics=metric_body(exit_code=1))
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 1, output)
        self.assertIn("FAILED arm(s)", output)

    def test_claimed_repeat_is_incomplete_not_success(self):
        self.write_job("m", "main", metrics=metric_body(nll=0.6))
        self.write_job("p", "port")
        self.write_job("r", "repeat", state="claimed", metrics={})
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 2, output)
        self.assertIn("VERDICT: INCOMPLETE", output)

    def test_missing_job_is_failure(self):
        rc, output = self.run_wave(["P1:main=missing"])
        self.assertEqual(rc, 1, output)
        self.assertIn("NOT FOUND", output)

    def test_bare_discover_retains_defaults_and_repeat_arms(self):
        for index, spec in enumerate(wave.DEFAULT_SPECS):
            lane_arm, job_id = spec.split("=", 1)
            lane, arm = lane_arm.split(":", 1)
            self.write_job(job_id, arm, lane=lane, state="queue", metrics={})
            # Live priority queues prefix filenames; lookup must use the JSON ID.
            (self.pool / "queue" / f"{job_id}.json").rename(
                self.pool / "queue" / f"{index:03d}-{job_id}.json")
        rc, output = self.run_wave([], discover=True)
        self.assertEqual(rc, 2, output)
        self.assertIn("P1:repeat=307369a4", output)
        self.assertIn("P2:repeat=1057b1bb", output)
        self.assertIn("V162:repeat=84df915d", output)

    def test_discover_adds_p2_repeat(self):
        self.write_job("m", "main", lane="P2", metrics=metric_body(nll=0.7))
        self.write_job("p", "port", lane="P2")
        self.write_job("r", "repeat", lane="P2", finished=2.0)
        rc, output = self.run_wave(["P2:main=m", "P2:port=p"], discover=True)
        self.assertEqual(rc, 0, output)
        self.assertIn("[discover] P2:repeat=r", output)
        self.assertIn("P2: DETERMINISM PASS", output)

    def test_explicit_spec_is_not_replaced_by_discovery(self):
        self.write_job("p", "port", finished=1.0)
        self.write_job("new", "port", finished=99.0,
                       metrics=metric_body(nll=0.4))
        rc, output = self.run_wave(["P1:port=p"], discover=True)
        self.assertNotEqual(rc, 0)
        self.assertIn("P1   port   p", output)
        self.assertNotIn("P1   port   new", output)

    def test_invalid_spec_is_cli_error(self):
        rc, output = self.run_wave(["bad-spec"])
        self.assertEqual(rc, 2, output)
        self.assertIn("CLI ERROR", output)


if __name__ == "__main__":
    unittest.main()
