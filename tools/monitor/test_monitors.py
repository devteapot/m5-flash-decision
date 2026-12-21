#!/usr/bin/env python3
"""test_monitors.py — stdlib unittest coverage for tools/monitor/training.py
and tools/monitor/topology.py.

Run from anywhere:
    python3 tools/monitor/test_monitors.py -v
or:
    python3 -m unittest discover -s tools/monitor -p 'test_*.py' -v

All tests use temporary directories — they never touch real pool state.
"""

import io
import json
import os
import shutil
import signal
import sys
import tempfile
import time
import unittest

try:
    import fcntl
    import pty
    import select
    import struct
    import termios
    HAVE_PTY = True
except ImportError:
    HAVE_PTY = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import topology  # noqa: E402
import training  # noqa: E402

CMD = "command: cmake -B build -S . && ./build/train --max-steps 1000\n"
MCMD = "[modal] command: cmake -B build -S . && ./build/train --max-steps 1000\n"
PREEMPT = ("Container terminated due to preemption. Your Function will be "
           "restarted with the same input.\n")


def metric_lines(steps, base=0.9, slope=0.0001, brier=0.02):
    """Valid metric lines for the given step numbers."""
    return "".join(
        f"step {s} ({s * 0.13:.1f}s): train_nll={base - s * slope:.4f} "
        f"train_brier={brier}\n" for s in steps)


def write_log(path, text):
    with open(path, "w") as f:
        f.write(text)


def build_big_repo(root, now, census_age_s=20 * 60):
    """Large synthetic repo for compact-height tests: FULL topology frame is
    ~50 lines — many idle/retired agents, several groups, live pool state, an
    unclassified agent, a state conflict, and a STALE census."""
    os.makedirs(os.path.join(root, "swarm"), exist_ok=True)
    os.makedirs(os.path.join(root, "pool", "queue"), exist_ok=True)
    os.makedirs(os.path.join(root, "pool", "claimed"), exist_ok=True)
    groups = {
        "experiments": {"label": "EXP", "description": "d"},
        "reviewers": {"label": "REV", "description": "d"},
        "research": {"label": "RES", "description": "d"},
        "infrastructure": {"label": "INF", "description": "d"},
    }
    agents = {}
    for name in ("run1", "run2"):
        agents[name] = {"group": "experiments", "enabled": True, "disposition": "active"}
    for i in range(12):
        agents[f"idle{i:02d}"] = {"group": "experiments", "enabled": True,
                                  "disposition": "active"}
    for i in range(10):
        agents[f"old{i:02d}"] = {"group": "experiments", "enabled": False,
                                 "disposition": "complete"}
    for i in range(8):
        agents[f"rev{i}"] = {"group": "reviewers", "enabled": True,
                             "disposition": "active"}
    agents["revidle"] = {"group": "reviewers", "enabled": True, "disposition": "active"}
    for i in range(3):
        agents[f"res{i}"] = {"group": "research", "enabled": False,
                             "disposition": "complete"}
    for i in range(5):
        agents[f"inf{i}"] = {"group": "infrastructure", "enabled": False,
                             "disposition": "complete"}
    with open(os.path.join(root, "swarm", "roster.json"), "w") as f:
        json.dump({"updated_at": "2026-12-21T12:00:00Z", "manager": "/root",
                   "groups": groups, "agents": agents}, f)

    census = [("run1", "running"), ("run2", "running")]
    census += [(f"idle{i:02d}", "idle") for i in range(12)]
    census += [(f"rev{i}", "running") for i in range(8)]
    census += [("revidle", "idle")]
    census += [("rogue-1", "running"),   # UNCLASSIFIED (not in roster)
               ("old00", "running")]     # STATE CONFLICT (roster disabled)
    with open(os.path.join(root, "pool", "agent-census.json"), "w") as f:
        json.dump({"captured_at": time.strftime("%Y-%m-%dT%H:%M:%S.000Z",
                                                time.gmtime(now - census_age_s)),
                   "source": "tools.agents.list",
                   "agents": [{"name": n, "status": s} for n, s in census]}, f)

    for j in ("q1", "q2", "q3"):
        with open(os.path.join(root, "pool", "queue", j + ".json"), "w") as f:
            json.dump({"id": j}, f)
    for w, job in (("modal-1", "aaa11111"), ("modal-2", "bbb22222")):
        os.makedirs(os.path.join(root, "pool", "claimed", w), exist_ok=True)
        with open(os.path.join(root, "pool", "claimed", w, job + ".json"), "w") as f:
            json.dump({"id": job}, f)
    os.makedirs(os.path.join(root, "pool", "claimed", "modal-3"), exist_ok=True)
    os.makedirs(os.path.join(root, "reviews"), exist_ok=True)
    with open(os.path.join(root, "reviews", "rev0-findings.md"), "w") as f:
        f.write("# findings\n")


def build_training_repo(root):
    """Minimal repo with one claimed job and a 10-sample log."""
    pool = os.path.join(root, "pool")
    os.makedirs(os.path.join(pool, "claimed", "modal-1"), exist_ok=True)
    os.makedirs(os.path.join(pool, "queue"), exist_ok=True)
    os.makedirs(os.path.join(pool, "logs"), exist_ok=True)
    with open(os.path.join(pool, "claimed", "modal-1", "deadbeef.json"), "w") as f:
        json.dump({"id": "deadbeef", "desc": "pty test job",
                   "extra": "--max-steps 1000"}, f)
    write_log(os.path.join(pool, "logs", "deadbeef.log"),
              CMD + metric_lines(range(50, 501, 50)))
    with open(os.path.join(pool, "queue", "q1.json"), "w") as f:
        json.dump({"id": "q1"}, f)


class TrainingParseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = os.path.join(self.tmp.name, "job.log")

    def parse(self, text):
        write_log(self.log, text)
        return training.parse_log(self.log)

    def test_current_attempt_after_preemption(self):
        """After a preemption + restart marker, only the new attempt's
        samples feed the curve; pre-preemption losses are never mixed in."""
        text = (CMD + MCMD
                + metric_lines(range(50, 1001, 50), base=0.9)   # attempt 1
                + PREEMPT + MCMD
                + metric_lines(range(50, 301, 50), base=0.5))   # attempt 2
        info = self.parse(text)
        self.assertEqual(info["preemptions"], 1)
        self.assertEqual(info["attempts"], 2)
        self.assertFalse(info["restarting"])
        steps = [s[0] for s in info["samples"]]
        self.assertEqual(steps, [50, 100, 150, 200, 250, 300])
        # latest values come from attempt 2 only
        self.assertAlmostEqual(info["samples"][-1][2], 0.5 - 300 * 0.0001)
        # every sample's NLL belongs to attempt 2's curve (all <= 0.5)
        self.assertTrue(all(s[2] <= 0.5 for s in info["samples"]))
        self.assertEqual(info["ever_samples"], 20 + 6)

    def test_step_reset_without_command_marker(self):
        """A decreasing step counter alone also starts a new attempt."""
        text = (CMD + metric_lines(range(50, 501, 50))
                + metric_lines(range(50, 201, 50), base=0.4))
        info = self.parse(text)
        self.assertEqual(info["attempts"], 2)
        self.assertEqual([s[0] for s in info["samples"]], [50, 100, 150, 200])
        self.assertTrue(all(s[2] <= 0.4 for s in info["samples"]))

    def test_torn_and_malformed_lines_skipped(self):
        """Torn/half-written/garbage lines never enter the curve."""
        text = (CMD
                + metric_lines([50, 100])
                + "step 150 (19.5s): train_nll=0.12\n"                       # torn: no brier
                + "step 200 (26.0s): train_nll=0.11 train_brier=0.\n"        # torn: cut value
                + "step 225 (29.2s): train_nll=0.11 train_brier=\n"          # torn: empty value
                + "step 2x0 (26.0s): train_nll=0.1 train_brier=0.02\n"       # malformed step
                + "step 250 (32.5s): train_nll=abc train_brier=0.02\n"       # malformed nll
                + "step 300 (39.0s): train_nll=0.1 train_brier=0.02 trailing\n"  # trailing junk
                + "random log noise\n"
                + metric_lines([350]))
        info = self.parse(text)
        self.assertEqual([s[0] for s in info["samples"]], [50, 100, 350])

    def test_restart_with_no_new_samples(self):
        """Command marker after the last sample → restart state, empty curve."""
        text = CMD + metric_lines(range(50, 501, 50)) + PREEMPT + MCMD
        info = self.parse(text)
        self.assertEqual(info["samples"], [])
        self.assertTrue(info["restarting"])
        self.assertEqual(info["preemptions"], 1)
        self.assertEqual(training.classify_state(info), "restart")

    def test_build_state(self):
        """Command echoed but no metric line yet → build (first attempt)."""
        info = self.parse(CMD + MCMD + "run_tag: 20261221-120000-abc\n")
        self.assertEqual(info["samples"], [])
        self.assertEqual(info["ever_samples"], 0)
        self.assertEqual(training.classify_state(info), "build")
        # double command echo at attempt start is NOT an extra attempt
        self.assertEqual(info["attempts"], 1)

    def test_no_log_state(self):
        info = training.parse_log(os.path.join(self.tmp.name, "missing.log"))
        self.assertFalse(info["exists"])
        self.assertEqual(training.classify_state(info), "no-log")

    def test_max_steps_from_last_command(self):
        text = CMD + MCMD.replace("--max-steps 1000", "--max-steps 2400") + metric_lines([50])
        info = self.parse(text)
        self.assertEqual(info["max_steps_cmd"], 2400)

    def test_sparkline(self):
        self.assertEqual(training.sparkline([], 10), "")
        flat = training.sparkline([0.5, 0.5, 0.5], 10)
        self.assertEqual(flat, training.SPARK_CHARS[3] * 3)
        spark = training.sparkline([0.1, 0.5, 0.9], 10)
        self.assertEqual(len(spark), 3)
        self.assertEqual(spark[0], training.SPARK_CHARS[0])   # min → lowest block
        self.assertEqual(spark[-1], training.SPARK_CHARS[-1])  # max → highest block
        # wider values than width → most recent samples win (right-aligned)
        spark = training.sparkline([0.1, 0.2, 0.3, 0.4], 2)
        self.assertEqual(len(spark), 2)

    def test_trend(self):
        improving = [(s, 1.0, 1.0 - s * 0.01, 0.0) for s in range(10)]
        arrow, delta = training.trend_of(improving)
        self.assertEqual(arrow, "↓")
        self.assertLess(delta, 0)
        worsening = [(s, 1.0, 0.5 + s * 0.01, 0.0) for s in range(10)]
        arrow, delta = training.trend_of(worsening)
        self.assertEqual(arrow, "↑")
        flat = [(s, 1.0, 0.5, 0.0) for s in range(10)]
        arrow, _ = training.trend_of(flat)
        self.assertEqual(arrow, "→")
        arrow, delta = training.trend_of([(50, 1.0, 0.5, 0.0)])
        self.assertIsNone(arrow)
        self.assertIsNone(delta)


class TrainingFrameTests(unittest.TestCase):
    """Frame-level checks against a synthetic repo."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        repo = self.tmp.name
        pool = os.path.join(repo, "pool")
        os.makedirs(os.path.join(pool, "claimed", "modal-1"))
        os.makedirs(os.path.join(pool, "queue"))
        os.makedirs(os.path.join(pool, "logs"))
        job = {"id": "deadbeef", "desc": "x" * 200, "extra": "--max-steps 1000"}
        with open(os.path.join(pool, "claimed", "modal-1", "deadbeef.json"), "w") as f:
            json.dump(job, f)
        write_log(os.path.join(pool, "logs", "deadbeef.log"),
                  CMD + metric_lines(range(50, 501, 50)))
        with open(os.path.join(pool, "queue", "q1.json"), "w") as f:
            json.dump({"id": "q1"}, f)
        self.repo = repo

    def test_frame_fits_width_and_truncates_long_desc(self):
        for width in (100, 120, 140):
            frame = training.build_frame(width, False, repo=self.repo)
            for line in frame.splitlines():
                self.assertLessEqual(len(line), width,
                                     f"line exceeds width {width}: {line!r}")
            self.assertIn("queue: 1 waiting", frame)
            self.assertIn("deadbeef", frame)
        # when the DESC column fits (width >= ~110), a long description is
        # truncated with an ellipsis rather than wrapped or misaligned
        for width in (120, 140):
            frame = training.build_frame(width, False, repo=self.repo)
            self.assertIn("…", frame)
            self.assertNotIn("x" * 200, frame)

    def test_frame_shows_preemption_count(self):
        write_log(os.path.join(self.repo, "pool", "logs", "deadbeef.log"),
                  CMD + metric_lines(range(50, 501, 50)) + PREEMPT + MCMD
                  + metric_lines([50, 100, 150], base=0.4))
        frame = training.build_frame(120, False, repo=self.repo)
        row = [l for l in frame.splitlines() if l.startswith("deadbeef")][0]
        self.assertIn(" a2 ", row)          # attempt 2
        self.assertIn(" 1 ", row)           # one preemption
        self.assertIn("150/1000", row)      # current attempt step, not 500

    def test_mean_trend_spark_semantics_exact(self):
        """Finding: footer must state exactly which samples feed each field.
        MEAN/TREND use the last WINDOW=10 samples; SPARK uses the last
        spark_w samples (width-dependent) — and the footer says both numbers."""
        # 30 samples with strictly decreasing NLL so different windows give
        # different means (guards against accidentally averaging all samples).
        n = 30
        lines = [f"step {(i + 1) * 50} ({(i + 1) * 6.5:.1f}s): "
                 f"train_nll={1.0 - i * 0.01:.4f} train_brier=0.02\n" for i in range(n)]
        write_log(os.path.join(self.repo, "pool", "logs", "deadbeef.log"),
                  CMD + "".join(lines))
        info = training.parse_log(os.path.join(self.repo, "pool", "logs", "deadbeef.log"))
        nlls = [s[2] for s in info["samples"]]
        self.assertEqual(len(nlls), n)

        for width in (100, 140):
            spark_w, _ = training.layout_widths(width)
            frame = training.build_frame(width, False, repo=self.repo)
            row = next(l for l in frame.splitlines() if l.startswith("deadbeef"))

            expected_mean = sum(nlls[-training.WINDOW:]) / training.WINDOW
            self.assertIn(f"{expected_mean:.4f}", row,
                          f"MEAN must be the mean of the last {training.WINDOW} samples")
            wrong_mean = sum(nlls) / len(nlls)   # mean over ALL samples — must NOT appear
            self.assertNotEqual(f"{expected_mean:.4f}", f"{wrong_mean:.4f}")
            self.assertNotIn(f"{wrong_mean:.4f}", row)

            expected_spark = training.sparkline(nlls, spark_w)
            self.assertEqual(len(expected_spark), min(spark_w, n))
            self.assertIn(expected_spark, row,
                          f"SPARK must show the last {spark_w} samples at width {width}")

            # footer states both window sizes exactly
            self.assertIn(f"MEAN/TREND = last {training.WINDOW} ", frame)
            self.assertIn(f"SPARK = last {spark_w} ", frame)


class TopologyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = self.tmp.name
        os.makedirs(os.path.join(self.repo, "swarm"))
        os.makedirs(os.path.join(self.repo, "pool", "queue"))
        os.makedirs(os.path.join(self.repo, "pool", "claimed"))
        self.now = time.time()

    def write_roster(self, agents, groups=None):
        roster = {"updated_at": "2026-12-21T12:00:00Z", "manager": "/root",
                  "groups": groups or {"experiments": {"label": "EXP", "description": "d"}},
                  "agents": agents}
        with open(os.path.join(self.repo, "swarm", "roster.json"), "w") as f:
            json.dump(roster, f)
        return roster

    def write_census(self, agents, age_s=60):
        census = {"captured_at": time.strftime("%Y-%m-%dT%H:%M:%S.000Z",
                                               time.gmtime(self.now - age_s)),
                  "source": "tools.agents.list",
                  "agents": [{"name": n, "status": s} for n, s in agents]}
        with open(os.path.join(self.repo, "pool", "agent-census.json"), "w") as f:
            json.dump(census, f)
        return census

    def load(self):
        roster = topology.load_roster(os.path.join(self.repo, "swarm", "roster.json"))
        census = topology.load_census(os.path.join(self.repo, "pool", "agent-census.json"),
                                      self.now)
        return roster, census

    def test_census_stale_threshold(self):
        self.write_roster({})
        self.write_census([], age_s=14 * 60)
        _, census = self.load()
        self.assertTrue(census["ok"])
        self.assertFalse(census["stale"])
        self.write_census([], age_s=16 * 60)
        _, census = self.load()
        self.assertTrue(census["stale"])

    def test_census_unparseable_timestamp_is_stale(self):
        self.write_roster({})
        with open(os.path.join(self.repo, "pool", "agent-census.json"), "w") as f:
            json.dump({"captured_at": "not-a-date", "agents": []}, f)
        _, census = self.load()
        self.assertTrue(census["ok"])
        self.assertTrue(census["stale"])
        self.assertIsNone(census["age_s"])

    def test_census_missing(self):
        self.write_roster({})
        _, census = self.load()
        self.assertFalse(census["ok"])

    def test_unclassified_and_no_census(self):
        """Census-only agents are UNCLASSIFIED; roster-only enabled agents
        are 'no_census'; retired+idle roster agents stay retired (no conflict)."""
        self.write_roster({
            "loopA": {"group": "experiments", "enabled": True, "disposition": "active"},
            "loopB": {"group": "experiments", "enabled": True, "disposition": "active"},
            "loopOld": {"group": "experiments", "enabled": False, "disposition": "complete"},
        })
        self.write_census([("loopA", "running"), ("loopOld", "idle"),
                           ("rogue-1", "running")])
        roster, census = self.load()
        groups, unclassified, conflicts = topology.classify_agents(roster, census)
        exp = groups["experiments"]
        self.assertEqual([n for n, _ in exp["running"]], ["loopA"])
        self.assertEqual(exp["no_census"], ["loopB"])
        self.assertEqual([n for n, _ in exp["retired"]], ["loopOld"])
        self.assertEqual(unclassified, [("rogue-1", "running")])
        self.assertEqual(conflicts, [])

    def test_state_conflict_retired_but_census_running(self):
        """A roster-retired agent that is actually RUNNING must surface as a
        STATE CONFLICT by name — never hidden inside a collapsed retired line."""
        self.write_roster({
            "loopA": {"group": "experiments", "enabled": True, "disposition": "active"},
            "loopOld": {"group": "experiments", "enabled": False, "disposition": "complete"},
            "loopOlder": {"group": "experiments", "enabled": False, "disposition": "complete"},
        })
        self.write_census([("loopA", "running"), ("loopOld", "running"),
                           ("loopOlder", "idle")])
        roster, census = self.load()
        groups, unclassified, conflicts = topology.classify_agents(roster, census)
        # conflict detected with full context
        self.assertEqual(conflicts, [("loopOld", "running", "complete", "experiments")])
        exp = groups["experiments"]
        # NOT hidden in the retired bucket; the idle retired agent stays retired
        self.assertEqual([n for n, _ in exp["retired"]], ["loopOlder"])
        self.assertEqual([n for n, _ in exp["running"]], ["loopA"])

        frame = topology.build_frame(120, False, now=self.now, repo=self.repo)
        self.assertIn("STATE CONFLICT", frame)
        conflict_section = frame.split("⚠ STATE CONFLICT —", 1)[1]
        self.assertIn("loopOld", conflict_section)         # always by name
        self.assertIn("roster: complete", conflict_section)
        # the retired line must not contain the conflicted agent
        retired_lines = [l for l in frame.splitlines() if "retired/complete" in l
                         and "STATE CONFLICT" not in l and "[" not in l]
        for line in retired_lines:
            self.assertNotIn("loopOld ", line + " ")
        # group header carries a conflict marker
        self.assertIn("⚠1 STATE CONFLICT", frame)
        # compact mode preserves the conflict warning even at a tiny height
        small = topology.build_frame(80, False, now=self.now, repo=self.repo, height=10)
        self.assertIn("STATE CONFLICT", small)
        self.assertIn("loopOld", small)

    def test_findings_file_mapping(self):
        files = ["/r/kernel-findings.md", "/r/metrics-findings.md",
                 "/r/perf-findings.md", "/r/perf-training-findings.md",
                 "/r/perf-inference-findings.md"]
        self.assertEqual(topology.findings_file_for("reviewer-kernels", files),
                         "/r/kernel-findings.md")            # singular match
        self.assertEqual(topology.findings_file_for("reviewer-metrics", files),
                         "/r/metrics-findings.md")           # exact
        self.assertEqual(topology.findings_file_for("reviewer-perf-training", files),
                         "/r/perf-training-findings.md")     # exact beats substring
        self.assertEqual(topology.findings_file_for("reviewer-perf", files),
                         "/r/perf-findings.md")              # exact beats shorter-substring
        self.assertIsNone(topology.findings_file_for("reviewer-unknown", files))
        self.assertIsNone(topology.findings_file_for("reviewer-x", []))

    def test_parse_iso_epoch(self):
        self.assertIsNone(topology.parse_iso_epoch(None))
        self.assertIsNone(topology.parse_iso_epoch("garbage"))
        epoch = topology.parse_iso_epoch("2026-12-21T12:30:24.174Z")
        self.assertIsNotNone(epoch)
        self.assertEqual(topology.parse_iso_epoch("2026-12-21T12:30:24Z"), epoch - 0.174)

    def test_missing_files_no_crash(self):
        """Empty repo (no roster/census/reviews/pool files) still renders."""
        frame = topology.build_frame(120, False, now=self.now, repo=self.repo)
        self.assertIn("MISSING", frame)
        self.assertIn("UNCLASSIFIED", frame)

    def test_frame_width_and_stale_banner(self):
        agents = {f"loop{i}": {"group": "experiments", "enabled": True,
                               "disposition": "active"} for i in range(12)}
        agents["loopR"] = {"group": "experiments", "enabled": True, "disposition": "active"}
        self.write_roster(agents)
        # 12 idle + 1 running; census 20 minutes old → STALE
        self.write_census([(f"loop{i}", "idle") for i in range(12)]
                          + [("loopR", "running")], age_s=20 * 60)
        for width in (100, 120, 140):
            frame = topology.build_frame(width, False, now=self.now, repo=self.repo)
            for line in frame.splitlines():
                self.assertLessEqual(len(line), width,
                                     f"line exceeds width {width}: {line!r}")
        frame = topology.build_frame(120, False, now=self.now, repo=self.repo)
        self.assertIn("STALE", frame)
        self.assertIn("running?", frame)               # stale suffix on statuses
        self.assertIn("(+8 more idle, collapsed)", frame)  # 12 idle → 4 shown + 8
        self.assertIn("loopR", frame)                  # running agent always visible

    def test_unclassified_always_visible_and_pool_overlay(self):
        self.write_roster({"loopA": {"group": "experiments", "enabled": True,
                                     "disposition": "active"}})
        self.write_census([("loopA", "running"), ("rogue-9", "idle")])
        os.makedirs(os.path.join(self.repo, "pool", "claimed", "modal-1"))
        with open(os.path.join(self.repo, "pool", "claimed", "modal-1", "abc12345.json"), "w") as f:
            json.dump({"id": "abc12345"}, f)
        with open(os.path.join(self.repo, "pool", "queue", "q1.json"), "w") as f:
            json.dump({"id": "q1"}, f)
        frame = topology.build_frame(120, False, now=self.now, repo=self.repo)
        self.assertIn("rogue-9", frame)
        self.assertIn("UNCLASSIFIED", frame)
        self.assertIn("pool/queue: 1 waiting", frame)
        self.assertIn("modal-1", frame)
        self.assertIn("abc12345", frame)


    # --- height-aware compact rendering (finding 3) ------------------------------

    def _setup_big_repo(self, census_age_s=20 * 60):
        build_big_repo(self.repo, self.now, census_age_s)

    def test_compact_height_40x100_preserves_critical(self):
        self._setup_big_repo()
        full_lines = topology.build_frame(100, False, now=self.now,
                                          repo=self.repo).splitlines()
        self.assertGreater(len(full_lines), 40)
        # The warnings sit BELOW row 40 in the full frame — a naive top-40
        # slice would silently lose them.
        idx_unclass = next(i for i, l in enumerate(full_lines)
                           if l.startswith("⚠ UNCLASSIFIED"))
        idx_conflict = next(i for i, l in enumerate(full_lines)
                            if l.startswith("⚠ STATE CONFLICT"))
        self.assertGreaterEqual(idx_unclass, 40)
        self.assertGreaterEqual(idx_conflict, 40)

        frame = topology.build_frame(100, False, now=self.now, repo=self.repo, height=40)
        lines = frame.splitlines()
        self.assertLessEqual(len(lines), 40, "compact frame must fit the height")
        for needle in ("REX DASHBOARD", "MANAGER (/root)",            # top chain
                       "run1", "run2", "rev0", "rev7",                 # every running agent
                       "pool/queue: 3 waiting", "modal-1", "aaa11111", # live queue/workers
                       "UNCLASSIFIED", "rogue-1",                      # unclassified warning
                       "STATE CONFLICT", "old00",                      # state-conflict warning
                       "STALE",                                        # census staleness
                       "legend"):                                      # short legend
            self.assertIn(needle, frame, f"critical content missing at height=40: {needle}")
        for line in lines:
            self.assertLessEqual(len(line), 100)

    def test_compact_height_24x80_preserves_critical(self):
        self._setup_big_repo()
        frame = topology.build_frame(80, False, now=self.now, repo=self.repo, height=24)
        lines = frame.splitlines()
        self.assertLessEqual(len(lines), 24, "compact frame must fit 24 rows")
        for needle in ("REX DASHBOARD", "run1", "run2", "rev0", "rev7",
                       "pool/queue: 3 waiting", "modal-1", "aaa11111",
                       "UNCLASSIFIED", "rogue-1", "STATE CONFLICT", "old00",
                       "STALE", "legend"):
            self.assertIn(needle, frame, f"critical content missing at 24x80: {needle}")
        for line in lines:
            self.assertLessEqual(len(line), 80)

    def test_compact_overflow_warns_instead_of_slicing(self):
        self._setup_big_repo()
        frame = topology.build_frame(80, False, now=self.now, repo=self.repo, height=5)
        # Critical content alone exceeds 5 rows: the frame must say so loudly
        # and still contain every critical line — never a silent slice.
        self.assertIn("HEIGHT OVERFLOW", frame)
        for needle in ("REX DASHBOARD", "run1", "rev7", "pool/queue: 3 waiting",
                       "UNCLASSIFIED", "rogue-1", "STATE CONFLICT", "old00", "legend"):
            self.assertIn(needle, frame, f"critical content lost at height=5: {needle}")

    def test_height_none_zero_or_large_renders_full_frame(self):
        self._setup_big_repo()
        full = topology.build_frame(100, False, now=self.now, repo=self.repo)
        tall = topology.build_frame(100, False, now=self.now, repo=self.repo, height=1000)
        zero = topology.build_frame(100, False, now=self.now, repo=self.repo, height=0)
        self.assertEqual(full, tall)
        self.assertEqual(full, zero)
        self.assertGreater(len(full.splitlines()), 40)


class WriteFrameTests(unittest.TestCase):
    """Live-deployment scrollback finding: continuous TTY output must NOT
    append a trailing newline (an exact-height frame would scroll one old
    title into scrollback per cycle); --once and non-TTY streams keep it."""

    FRAME24 = "\n".join(f"row{i:02d}" for i in range(24))  # exactly 24 lines

    def check_module(self, mod):
        # continuous TTY: CLR + frame, no trailing newline, exact height
        buf = io.StringIO()
        mod.write_frame(buf, self.FRAME24, color_on=True, once=False)
        out = buf.getvalue()
        self.assertEqual(out, mod.CLR + self.FRAME24)
        self.assertFalse(out.endswith("\n"),
                         "continuous TTY frame must not end with a scrolling newline")
        self.assertEqual(out.count("\n"), 23,
                         "24-row frame must emit exactly 23 line feeds (no scroll)")
        # --once keeps the trailing newline on TTY and non-TTY
        for color_on in (True, False):
            buf = io.StringIO()
            mod.write_frame(buf, self.FRAME24, color_on=color_on, once=True)
            self.assertEqual(buf.getvalue(), self.FRAME24 + "\n")
        # continuous non-TTY stream keeps the newline and emits no CLR
        buf = io.StringIO()
        mod.write_frame(buf, self.FRAME24, color_on=False, once=False)
        self.assertEqual(buf.getvalue(), self.FRAME24 + "\n")

    def test_training_write_frame(self):
        self.check_module(training)

    def test_topology_write_frame(self):
        self.check_module(topology)


@unittest.skipUnless(HAVE_PTY, "pty/termios unavailable on this platform")
class PtyScrollTests(unittest.TestCase):
    """End-to-end regression test for the scrollback finding: run each monitor
    in a real pseudo-terminal sized to EXACTLY the frame height and prove the
    continuous byte stream never appends a scrolling newline."""

    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    def run_in_pty(self, script, args, rows, cols, repo, duration=1.6):
        pid, fd = pty.fork()
        if pid == 0:  # child: set the exact window size, then exec the monitor
            try:
                fcntl.ioctl(0, termios.TIOCSWINSZ,
                            struct.pack("HHHH", rows, cols, 0, 0))
                env = dict(os.environ)
                env["M5_MONITOR_REPO"] = repo
                os.execvpe("python3", ["python3", script] + args, env)
            except BaseException:
                os._exit(127)
        out = b""
        deadline = time.time() + duration
        while time.time() < deadline:
            r, _, _ = select.select([fd], [], [], 0.1)
            if fd in r:
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                out += chunk
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        status = None
        end = time.time() + 5
        while time.time() < end:  # drain + reap with a hard timeout
            r, _, _ = select.select([fd], [], [], 0.1)
            if fd in r:
                try:
                    chunk = os.read(fd, 65536)
                    if chunk:
                        out += chunk
                except OSError:
                    pass
            try:
                done, sts = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                break
            if done == pid:
                status = sts
                break
        if status is None:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                _, status = os.waitpid(pid, 0)
            except ChildProcessError:
                status = -1
        os.close(fd)
        return out, status

    def assert_no_scrolling_newline(self, out, clr, rows):
        clr_b = clr.encode()
        self.assertNotIn(b"Traceback", out)
        self.assertGreaterEqual(out.count(clr_b), 3, "expected several refresh cycles")
        parts = out.split(clr_b)
        self.assertEqual(parts[0], b"", "stream must start with CLR")
        complete = parts[1:-1]  # frames followed by another CLR = complete cycles
        self.assertGreaterEqual(len(complete), 2)
        for seg in complete:
            self.assertFalse(seg.endswith(b"\n"),
                             "continuous TTY frame must not end with a scrolling newline")
            self.assertEqual(seg.count(b"\n"), rows - 1,
                             "exact-height frame must emit exactly rows-1 line feeds")

    def test_topology_continuous_tty_exact_height_no_scroll(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        now = time.time()
        build_big_repo(tmp, now)
        probe = topology.build_frame(80, False, now=now, repo=tmp)
        rows = len(probe.splitlines())
        # precondition: with the terminal exactly `rows` tall, the frame is
        # EXACTLY `rows` lines (the scroll condition from the live finding)
        exact = topology.build_frame(80, False, now=now, repo=tmp, height=rows)
        self.assertEqual(len(exact.splitlines()), rows)
        out, status = self.run_in_pty(
            os.path.join(self.SCRIPT_DIR, "topology.py"),
            ["--refresh", "0.2", "--width", "80"], rows, 80, tmp)
        self.assertEqual(status, 0, "monitor must exit cleanly on SIGTERM")
        self.assert_no_scrolling_newline(out, topology.CLR, rows)

    def test_training_continuous_tty_exact_height_no_scroll(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        build_training_repo(tmp)
        now = time.time()
        probe = training.build_frame(80, False, now=now, repo=tmp)
        rows = len(probe.splitlines())
        self.assertGreater(rows, 1)
        out, status = self.run_in_pty(
            os.path.join(self.SCRIPT_DIR, "training.py"),
            ["--refresh", "0.2", "--width", "80"], rows, 80, tmp)
        self.assertEqual(status, 0, "monitor must exit cleanly on SIGTERM")
        self.assert_no_scrolling_newline(out, training.CLR, rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
