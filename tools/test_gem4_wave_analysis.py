#!/usr/bin/env python3
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

MODULE_PATH = Path(__file__).with_name("gem4_wave_analysis.py")
SPEC = importlib.util.spec_from_file_location("gem4_wave_analysis", MODULE_PATH)
wave = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(wave)

BASE_IDENTITY = {
    "commit": "abc1234",
    "worktree": "/tmp/unused",
    "provider": "modal",
    "gpu": "T4",
    "extra": "--max-steps 38400 --seed 42 --no-volume-save",
    "time_budget": 10800.0,
}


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
                  finished=1.0, desc=None, elapsed=10.0, identity=None,
                  local_exit=None):
        if desc is None:
            if arm == "main":
                desc = f"gem4-wave: MAIN {lane} 38400st seed42"
            elif arm == "port":
                desc = f"gem4-wave-fix: PORTED {lane} 38400st seed42"
            else:
                desc = f"gem4-wave-fix: PORTED {lane} 38400st seed42 determinism repeat"
        metrics = metric_body() if metrics is None else metrics
        if local_exit is None:
            local_exit = metrics.get("exit_code", 0) if isinstance(metrics, dict) else 0
        data = {
            "id": job_id,
            "desc": desc,
            "metrics": metrics,
            "finished": finished,
            "elapsed_sec": elapsed,
            "local_exit": local_exit,
            **BASE_IDENTITY,
            **(identity or {}),
        }
        if state == "claimed":
            path = self.pool / "claimed" / "worker-1" / f"{job_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path = self.pool / state / f"{job_id}.json"
        path.write_text(json.dumps(data))
        return path

    def write_p1_wave(self, port_metrics=None, repeat_metrics=None,
                      port_identity=None, repeat_identity=None):
        self.write_job("m", "main", metrics=metric_body(nll=0.6))
        self.write_job("p", "port", metrics=port_metrics or metric_body(),
                       identity=port_identity)
        self.write_job("r", "repeat", metrics=repeat_metrics or metric_body(),
                       identity=repeat_identity)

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
        path = self.pool / "done" / "r.json"
        data = json.loads(path.read_text())
        data["elapsed_sec"] = 99999.0
        path.write_text(json.dumps(data))
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 0, output)
        self.assertIn("P1: DETERMINISM PASS", output)
        self.assertIn("repeat identity matched", output)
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
        self.assertIn("missing required metric val_acc", output)

    def test_failed_repeat_fails(self):
        self.write_p1_wave(repeat_metrics=metric_body(exit_code=1))
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 1, output)
        self.assertIn("FAILED", output)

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
            path = self.write_job(job_id, arm, lane=lane, state="queue", metrics={})
            path.rename(self.pool / "queue" / f"{index:03d}-{job_id}.json")
        rc, output = self.run_wave([], discover=True)
        self.assertEqual(rc, 2, output)
        self.assertIn("P1:repeat=307369a4", output)
        self.assertIn("P2:repeat=1057b1bb", output)
        self.assertIn("V162:repeat=84df915d", output)
        self.assertNotIn("NOT FOUND", output)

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
        self.write_job("new", "port", finished=99.0, metrics=metric_body(nll=0.4))
        rc, output = self.run_wave(["P1:port=p"], discover=True)
        self.assertNotEqual(rc, 0)
        self.assertIn("P1   port   p", output)
        self.assertNotIn("P1   port   new", output)

    def test_invalid_spec_is_cli_error(self):
        rc, output = self.run_wave(["bad-spec"])
        self.assertEqual(rc, 2, output)
        self.assertIn("CLI ERROR", output)

    def test_prefix_lookup_uses_json_id_not_first_filename(self):
        wrong = self.write_job("wrong", "port", state="queue", metrics={})
        wrong.rename(self.pool / "queue" / "000-p.json")
        correct = self.write_job("p", "port", state="queue", metrics={})
        correct.rename(self.pool / "queue" / "001-p.json")
        state, data = wave.find_job(self.pool, "p")
        self.assertEqual(state, "queue")
        self.assertEqual(data["id"], "p")

    def test_prefix_lookup_rejects_multiple_valid_candidates(self):
        first = self.write_job("p", "port", state="queue", metrics={})
        first.rename(self.pool / "queue" / "000-p.json")
        second = self.write_job("p", "port", state="queue", metrics={})
        second.rename(self.pool / "queue" / "001-p.json")
        rc, output = self.run_wave(["P1:port=p"])
        self.assertEqual(rc, 1, output)
        self.assertIn("ambiguous job p", output)

    def test_prefix_suffix_with_wrong_json_id_is_not_selected(self):
        wrong = self.write_job("wrong", "port", state="queue", metrics={})
        wrong.rename(self.pool / "queue" / "000-p.json")
        rc, output = self.run_wave(["P1:port=p"])
        self.assertEqual(rc, 1, output)
        self.assertIn("NOT FOUND", output)

    def test_glob_metacharacter_job_id_is_rejected_literally(self):
        self.write_job("p", "port", state="queue", metrics={})
        rc, output = self.run_wave(["P1:port=*"])
        self.assertEqual(rc, 2, output)
        self.assertIn("CLI ERROR", output)
        with self.assertRaises(wave.EvidenceError):
            wave.find_job(self.pool, "*")

    def test_done_and_queue_duplicate_id_is_ambiguous(self):
        self.write_job("p", "port", state="done")
        self.write_job("p", "port", state="queue", metrics={})
        rc, output = self.run_wave(["P1:port=p"])
        self.assertEqual(rc, 1, output)
        self.assertIn("ambiguous job p", output)

    def test_done_filename_id_mismatch_fails(self):
        path = self.write_job("p", "port")
        data = json.loads(path.read_text())
        data["id"] = "other"
        path.write_text(json.dumps(data))
        rc, output = self.run_wave(["P1:port=p"])
        self.assertEqual(rc, 1, output)
        self.assertIn("ID mismatch", output)

    def test_conflicting_exit_fields_fail_closed(self):
        for local, parsed in ((1, 0), (0, 1)):
            with self.subTest(local=local, parsed=parsed):
                self.tearDown()
                self.setUp()
                metrics = metric_body(exit_code=parsed)
                self.write_p1_wave(repeat_metrics=metrics)
                path = self.pool / "done" / "r.json"
                data = json.loads(path.read_text())
                data["local_exit"] = local
                path.write_text(json.dumps(data))
                rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
                self.assertEqual(rc, 1, output)
                self.assertIn("exit-field conflict", output)
                self.assertNotIn("VERDICT: COMPLETE", output)

    def test_non_finite_metric_fails_without_traceback(self):
        self.write_p1_wave(repeat_metrics=metric_body(nll=math.nan))
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 1, output)
        self.assertIn("must be finite", output)
        self.assertNotIn("Traceback", output)

    def test_wrong_type_metric_fails_without_traceback(self):
        self.write_p1_wave(repeat_metrics=metric_body(nll="bad"))
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 1, output)
        self.assertIn("must be numeric", output)
        self.assertNotIn("Traceback", output)

    def test_wrong_type_descriptive_metric_fails(self):
        repeat = metric_body()
        repeat["latency_ms"] = "fast"
        self.write_p1_wave(repeat_metrics=repeat)
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 1, output)
        self.assertIn("latency_ms must be numeric", output)

    def test_fractional_num_steps_fails(self):
        self.write_p1_wave(repeat_metrics=metric_body(steps=38400.5))
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 1, output)
        self.assertIn("num_steps must be a positive integer", output)

    def test_malformed_done_json_is_structured_failure(self):
        (self.pool / "done" / "m.json").write_text("{not-json")
        rc, output = self.run_wave(["P1:main=m"])
        self.assertEqual(rc, 1, output)
        self.assertIn("unreadable record", output)
        self.assertNotIn("Traceback", output)

    def test_repeat_identity_mismatch_fails(self):
        replacements = {
            "commit": "different",
            "worktree": "/tmp/different",
            "provider": "colab",
            "gpu": "L4",
            "extra": "--max-steps 38400 --seed 43 --no-volume-save",
            "time_budget": 9999.0,
        }
        for field, value in replacements.items():
            with self.subTest(field=field):
                self.tearDown()
                self.setUp()
                self.write_p1_wave(repeat_identity={field: value})
                rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
                self.assertEqual(rc, 1, output)
                self.assertIn("DETERMINISM FAIL", output)
                self.assertIn(field, output)

    def test_repeat_identity_must_include_seed(self):
        self.write_p1_wave(repeat_identity={"extra": "--max-steps 38400 --no-volume-save"})
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 1, output)
        self.assertIn("explicit numeric --seed", output)

    def test_failed_discovered_new_arm_is_ignored(self):
        self.write_job("p", "port")
        self.write_job("bad", "main", metrics=metric_body(exit_code=1))
        rc, output = self.run_wave(["P1:port=p"], discover=True)
        self.assertEqual(rc, 2, output)
        self.assertIn("ignored unsuccessful bad", output)
        self.assertNotIn("[discover] P1:main=bad", output)

    def test_invalid_discovered_new_arm_is_ignored(self):
        self.write_job("p", "port")
        self.write_job("bad", "main", metrics=metric_body(nll=math.nan))
        rc, output = self.run_wave(["P1:port=p"], discover=True)
        self.assertEqual(rc, 2, output)
        self.assertIn("ignored invalid bad", output)
        self.assertNotIn("[discover] P1:main=bad", output)

    def test_lane_comparison_without_repeat_can_complete(self):
        self.write_job("m", "main", metrics=metric_body(nll=0.6))
        self.write_job("p", "port")
        rc, output = self.run_wave(["P1:main=m", "P1:port=p"])
        self.assertEqual(rc, 0, output)
        self.assertIn("P1: repeat not requested", output)
        self.assertIn("VERDICT: COMPLETE", output)

    def test_duplicate_arm_spec_is_rejected(self):
        rc, output = self.run_wave(["P1:port=p", "P1:port=r"])
        self.assertEqual(rc, 2, output)
        self.assertIn("duplicate spec", output)

    def test_huge_integer_metric_is_structured_failure(self):
        self.write_p1_wave(repeat_metrics=metric_body(nll=10 ** 4000))
        rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
        self.assertEqual(rc, 1, output)
        self.assertIn("must be finite", output)
        self.assertNotIn("Traceback", output)

    def test_non_finite_delta_is_structured_failure(self):
        self.write_job("m", "main", metrics=metric_body(nll=-1e308))
        self.write_job("p", "port", metrics=metric_body(nll=1e308))
        rc, output = self.run_wave(["P1:main=m", "P1:port=p"])
        self.assertEqual(rc, 1, output)
        self.assertIn("delta val_nll must be finite", output)
        self.assertNotIn("Traceback", output)

    def test_nonpositive_finished_is_rejected(self):
        for finished in (0.0, -1.0):
            with self.subTest(finished=finished):
                self.tearDown()
                self.setUp()
                path = self.write_job("r", "repeat", finished=finished)
                data = json.loads(path.read_text())
                with self.assertRaisesRegex(wave.EvidenceError, "finished must be positive"):
                    wave.finished_time(data)
                rc, output = self.run_wave(["P1:repeat=r"])
                self.assertEqual(rc, 1, output)
                self.assertIn("finished must be positive", output)
                self.assertNotIn("VERDICT: COMPLETE", output)

    def test_nonpositive_discovered_finished_is_not_selected(self):
        for finished in (0.0, -1.0):
            with self.subTest(finished=finished):
                self.tearDown()
                self.setUp()
                self.write_job("m", "main")
                self.write_job("p", "port")
                self.write_job("r", "repeat", finished=finished)
                rc, output = self.run_wave(["P1:main=m", "P1:port=p"], discover=True)
                self.assertIn("ignored invalid r: finished must be positive", output)
                self.assertNotIn("[discover] P1:repeat=r", output)
                self.assertNotIn("DETERMINISM PASS", output)

    def test_top_level_elapsed_is_validated(self):
        for elapsed in ("bad", -1.0, math.nan):
            with self.subTest(elapsed=elapsed):
                self.tearDown()
                self.setUp()
                self.write_p1_wave()
                path = self.pool / "done" / "r.json"
                data = json.loads(path.read_text())
                data["elapsed_sec"] = elapsed
                path.write_text(json.dumps(data))
                rc, output = self.run_wave(["P1:main=m", "P1:port=p", "P1:repeat=r"])
                self.assertEqual(rc, 1, output)
                self.assertIn("elapsed_sec", output)
                self.assertNotIn("VERDICT: COMPLETE", output)
                self.assertNotIn("Traceback", output)


if __name__ == "__main__":
    unittest.main()
