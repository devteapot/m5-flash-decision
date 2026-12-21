#!/usr/bin/env python3
"""test_hygiene.py — stdlib unittest coverage for tools/hygiene.py.

Run from anywhere:
    python3 tools/test_hygiene.py -v
or:
    python3 -m unittest discover -s tools -p 'test_hygiene.py' -v

All tests use temporary directories — they never touch real pool state.
Git-dependent integration tests are skipped when git is unavailable.
"""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hygiene  # noqa: E402

GIT = shutil.which("git")

PORCELAIN_SAMPLE = """worktree /home/carlid/dev/m5-flash-decision
HEAD 237cfbf9d4a1
branch refs/heads/autoresearch/dec20

worktree /home/carlid/dev/m5-loop8
HEAD f398d4a0b1c2
branch refs/heads/loop8/jev

worktree /home/carlid/dev/m5-loop8g
HEAD fa987bc0d1e2
detached

worktree /home/carlid/dev/m5-old
HEAD 1234567890ab
branch refs/heads/old
prunable gitdir file points to non-existent location
"""


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def make_census(captured_at, running=()):
    return {
        "captured_at": captured_at,
        "source": "tools.agents.list",
        "agents": ([{"name": n, "status": "running"} for n in running] +
                   [{"name": "loop8", "status": "idle"}]),
    }


class ParseWorktreeListTests(unittest.TestCase):
    def test_parses_branch_detached_and_prunable(self):
        entries = hygiene.parse_worktree_list_porcelain(PORCELAIN_SAMPLE)
        self.assertEqual(len(entries), 4)
        main, loop8, loop8g, old = entries
        self.assertEqual(main["path"], "/home/carlid/dev/m5-flash-decision")
        self.assertEqual(main["branch"], "refs/heads/autoresearch/dec20")
        self.assertFalse(main["detached"])
        self.assertEqual(loop8["head"], "f398d4a0b1c2")
        self.assertTrue(loop8g["detached"])
        self.assertIsNone(loop8g["branch"])
        self.assertTrue(old["prunable"])

    def test_empty_output(self):
        self.assertEqual(hygiene.parse_worktree_list_porcelain(""), [])


class PathHelperTests(unittest.TestCase):
    def test_is_nested(self):
        main = "/home/carlid/dev/m5-flash-decision"
        self.assertTrue(hygiene.is_nested(main + "/m5-loop8", main))
        self.assertTrue(hygiene.is_nested(main + "/a/b/c", main))
        self.assertFalse(hygiene.is_nested(main, main))
        self.assertFalse(hygiene.is_nested("/home/carlid/dev/m5-loop8", main))
        # prefix of the name is not nesting
        self.assertFalse(hygiene.is_nested(main + "-other/x", main))

    def test_propose_destination(self):
        self.assertEqual(
            hygiene.propose_destination(
                "/home/carlid/dev/m5-flash-decision",
                "/home/carlid/dev/m5-flash-decision/m5-loop8"),
            "/home/carlid/dev/m5-loop8")

    def test_family_key_strips_variant_letters(self):
        self.assertEqual(hygiene.family_key("/x/m5-loop8"), "loop8")
        self.assertEqual(hygiene.family_key("/x/m5-loop8g"), "loop8")
        self.assertEqual(hygiene.family_key("/x/m5-loop13b"), "loop13")
        self.assertEqual(hygiene.family_key("/x/m5-w2a"), "w2")
        self.assertEqual(hygiene.family_key("/x/random"), "random")
        self.assertEqual(hygiene.worktree_suffix("/x/m5-loop8g"), "loop8g")
        self.assertEqual(hygiene.worktree_suffix("/x/other"), "other")


class PathMentionTests(unittest.TestCase):
    def test_exact_mention_matches(self):
        text = '{"worktree": "/home/carlid/dev/m5-loop12", "id": "abc"}'
        self.assertTrue(
            hygiene._path_mentioned(text, "/home/carlid/dev/m5-loop12"))

    def test_prefix_of_longer_path_does_not_match(self):
        text = '{"worktree": "/home/carlid/dev/m5-loop12"}'
        self.assertFalse(
            hygiene._path_mentioned(text, "/home/carlid/dev/m5-loop1"))

    def test_parent_path_does_not_match_child(self):
        text = '{"worktree": "/home/carlid/dev/repo/m5-loop13"}'
        self.assertFalse(
            hygiene._path_mentioned(text, "/home/carlid/dev/repo"))
        self.assertTrue(
            hygiene._path_mentioned(text, "/home/carlid/dev/repo/m5-loop13"))

    def test_mention_inside_desc_counts(self):
        text = '{"desc": "rerun of /home/carlid/dev/m5-loop8 after crash"}'
        self.assertTrue(
            hygiene._path_mentioned(text, "/home/carlid/dev/m5-loop8"))


class PoolReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = self.tmp.name

    def test_queue_and_claimed_references(self):
        wt = os.path.join(self.repo, "m5-loop8")
        write_json(os.path.join(self.repo, "pool", "queue", "aaa.json"),
                   {"id": "aaa", "worktree": wt})
        write_json(os.path.join(self.repo, "pool", "claimed", "w1", "bbb.json"),
                   {"id": "bbb", "worktree": "/elsewhere",
                    "desc": "paired with " + wt})
        refs = hygiene.pool_references(self.repo, [wt, "/elsewhere"])
        self.assertEqual([r["id"] for r in refs[wt]], ["aaa", "bbb"])
        self.assertEqual([r["id"] for r in refs["/elsewhere"]], ["bbb"])
        self.assertEqual(refs[wt][0]["file"], os.path.join("pool", "queue",
                                                           "aaa.json"))

    def test_done_history_is_not_scanned(self):
        wt = os.path.join(self.repo, "m5-loop8")
        write_json(os.path.join(self.repo, "pool", "done", "old.json"),
                   {"id": "old", "worktree": wt})
        refs = hygiene.pool_references(self.repo, [wt])
        self.assertEqual(refs[wt], [])

    def test_missing_pool_dir_and_invalid_json_do_not_crash(self):
        wt = os.path.join(self.repo, "m5-loop8")
        # no pool dir at all
        refs = hygiene.pool_references(self.repo, [wt])
        self.assertEqual(refs[wt], [])
        # invalid JSON file is skipped without crashing
        qdir = os.path.join(self.repo, "pool", "queue")
        os.makedirs(qdir)
        with open(os.path.join(qdir, "broken.json"), "w") as f:
            f.write("{not json")
        refs = hygiene.pool_references(self.repo, [wt])
        self.assertEqual(refs[wt], [])


class DaemonPidTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = self.tmp.name
        self.pidfile = os.path.join(self.repo, "pool", "daemon.pid")

    def test_absent(self):
        st = hygiene.daemon_pid_status(self.repo)
        self.assertFalse(st["present"])
        self.assertEqual(st["status"], "absent")

    def test_alive(self):
        os.makedirs(os.path.dirname(self.pidfile), exist_ok=True)
        with open(self.pidfile, "w") as f:
            f.write("4242\n")
        st = hygiene.daemon_pid_status(self.repo, pid_alive=lambda pid: True)
        self.assertEqual(st["status"], "ok")
        self.assertEqual(st["pid"], 4242)
        self.assertTrue(st["alive"])

    def test_stale_dead_pid(self):
        os.makedirs(os.path.dirname(self.pidfile), exist_ok=True)
        with open(self.pidfile, "w") as f:
            f.write("4242")
        st = hygiene.daemon_pid_status(self.repo, pid_alive=lambda pid: False)
        self.assertEqual(st["status"], "stale")
        self.assertFalse(st["alive"])

    def test_stale_unparseable(self):
        os.makedirs(os.path.dirname(self.pidfile), exist_ok=True)
        with open(self.pidfile, "w") as f:
            f.write("not-a-pid")
        st = hygiene.daemon_pid_status(self.repo)
        self.assertEqual(st["status"], "stale")

    def test_real_probe_current_process(self):
        os.makedirs(os.path.dirname(self.pidfile), exist_ok=True)
        with open(self.pidfile, "w") as f:
            f.write(str(os.getpid()))
        st = hygiene.daemon_pid_status(self.repo)
        self.assertEqual(st["status"], "ok")


class CensusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = self.tmp.name
        self.path = os.path.join(self.repo, "pool", "agent-census.json")

    def test_missing(self):
        st = hygiene.census_status(self.repo)
        self.assertFalse(st["present"])
        self.assertFalse(st["fresh"])

    def test_invalid_json(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            f.write("{oops")
        st = hygiene.census_status(self.repo)
        self.assertTrue(st["present"])
        self.assertFalse(st["fresh"])
        self.assertIn("invalid JSON", st["error"])

    def test_fresh_with_running_agents(self):
        now = time.time()
        captured = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(now))
        write_json(self.path, make_census(captured, running=["loop9", "loop13"]))
        st = hygiene.census_status(self.repo, now=now)
        self.assertTrue(st["present"])
        self.assertTrue(st["fresh"])
        self.assertEqual(st["running_agents"], ["loop13", "loop9"])

    def test_stale_by_captured_at_and_mtime(self):
        now = time.time()
        old = now - 3600
        captured = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(old))
        write_json(self.path, make_census(captured))
        os.utime(self.path, (old, old))
        st = hygiene.census_status(self.repo, now=now)
        self.assertTrue(st["present"])
        self.assertFalse(st["fresh"])
        self.assertGreater(st["age_seconds"], 3500)

    def test_stale_mtime_even_with_fresh_captured_at(self):
        """Conservative: the older of mtime/captured_at bounds freshness."""
        now = time.time()
        captured = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(now))
        write_json(self.path, make_census(captured))
        old = now - 3600
        os.utime(self.path, (old, old))
        st = hygiene.census_status(self.repo, now=now)
        self.assertFalse(st["fresh"])


class AssessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # main repo is <tmp>/main; nested worktree <tmp>/main/m5-loop8
        self.main = os.path.join(self.tmp.name, "main")
        self.wt_path = os.path.join(self.main, "m5-loop8")
        os.makedirs(self.wt_path)
        self.wt = {"path": self.wt_path, "branch": "refs/heads/loop8/jev",
                   "head": "f398d4a", "detached": False}
        self.fresh_census = {"present": True, "fresh": True,
                             "running_agents": ["loop9"]}

    def assess(self, **kw):
        args = dict(refs=[], census=self.fresh_census, dirty=False)
        args.update(kw)
        return hygiene.assess_nested_worktree(self.main, self.wt, **args)

    def test_safe_when_all_checks_pass(self):
        a = self.assess()
        self.assertTrue(a["safe"], a["blocked_reasons"])
        self.assertEqual(a["proposed_destination"],
                         os.path.join(self.tmp.name, "m5-loop8"))

    def test_blocked_by_pool_refs(self):
        a = self.assess(refs=[{"file": "pool/queue/x.json", "id": "x"}])
        self.assertFalse(a["safe"])
        self.assertTrue(any("pool job" in r for r in a["blocked_reasons"]))

    def test_blocked_by_missing_census(self):
        a = self.assess(census={"present": False, "fresh": False})
        self.assertFalse(a["safe"])
        self.assertTrue(any("census missing" in r
                            for r in a["blocked_reasons"]))

    def test_blocked_by_stale_census(self):
        a = self.assess(census={"present": True, "fresh": False,
                                "running_agents": []})
        self.assertFalse(a["safe"])
        self.assertTrue(any("census stale" in r for r in a["blocked_reasons"]))

    def test_blocked_by_running_family_agent(self):
        # loop8g variant is blocked when the loop8 family agent runs
        wt = dict(self.wt, path=os.path.join(self.main, "m5-loop8g"))
        os.makedirs(wt["path"])
        a = hygiene.assess_nested_worktree(
            self.main, wt, [],
            {"present": True, "fresh": True, "running_agents": ["loop8"]},
            False)
        self.assertFalse(a["safe"])
        self.assertTrue(any("loop8" in r for r in a["blocked_reasons"]))

    def test_blocked_by_dirty_or_unknown_git_state(self):
        a = self.assess(dirty=True)
        self.assertFalse(a["safe"])
        self.assertTrue(any("uncommitted" in r for r in a["blocked_reasons"]))
        a = self.assess(dirty=None)
        self.assertFalse(a["safe"])
        self.assertTrue(any("unknown" in r for r in a["blocked_reasons"]))

    def test_blocked_by_existing_destination(self):
        os.makedirs(os.path.join(self.tmp.name, "m5-loop8"))
        a = self.assess()
        self.assertFalse(a["safe"])
        self.assertTrue(any("destination exists" in r
                            for r in a["blocked_reasons"]))

    def test_blocked_when_path_missing(self):
        shutil.rmtree(self.wt_path)
        a = self.assess(dirty=None)
        self.assertFalse(a["safe"])
        self.assertTrue(any("missing on disk" in r
                            for r in a["blocked_reasons"]))


@unittest.skipUnless(GIT, "git not available")
class ScanIntegrationTests(unittest.TestCase):
    """End-to-end scan() against a real temporary git repo."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = os.path.join(self.tmp.name, "main")
        os.makedirs(self.repo)
        self.git("init", "-q")
        self.git("-c", "user.email=t@t", "-c", "user.name=t",
                 "commit", "-q", "--allow-empty", "-m", "init")

    def git(self, *args, cwd=None):
        proc = subprocess.run([GIT, "-C", cwd or self.repo] + list(args),
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout

    def add_nested_worktree(self, name="m5-loop8", branch="loop8/jev"):
        path = os.path.join(self.repo, name)
        self.git("worktree", "add", "-q", "-b", branch, path)
        return path

    def write_fresh_census(self, running=()):
        captured = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())
        write_json(os.path.join(self.repo, "pool", "agent-census.json"),
                   make_census(captured, running=running))

    def test_clean_repo_no_findings_and_exit_zero(self):
        report = hygiene.scan(self.repo)
        self.assertIsNone(report["error"])
        self.assertEqual(report["nested_worktrees"], [])
        self.assertEqual(report["findings"], [])
        self.assertEqual(report["daemon_pid"]["status"], "absent")
        self.assertFalse(report["census"]["present"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = hygiene.main(["--repo", self.repo, "--once", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())["repo"], self.repo)

    def test_nested_worktree_blocked_then_safe_then_blocked(self):
        path = self.add_nested_worktree()
        # no census -> blocked (cannot verify inactivity)
        report = hygiene.scan(self.repo)
        self.assertEqual(len(report["nested_worktrees"]), 1)
        self.assertEqual(report["safe_to_move"], [])
        self.assertIn(path, [b["path"] for b in report["blocked_to_move"]])
        self.assertTrue(report["findings"])

        # fresh census, no refs, clean git state -> safe
        self.write_fresh_census()
        report = hygiene.scan(self.repo)
        self.assertEqual(report["safe_to_move"], [path],
                         report["nested_worktrees"][0]["blocked_reasons"])

        # a current queue reference blocks it again
        write_json(os.path.join(self.repo, "pool", "queue", "j1.json"),
                   {"id": "j1", "worktree": path})
        report = hygiene.scan(self.repo)
        self.assertEqual(report["safe_to_move"], [])
        self.assertIn("pool/queue/j1.json",
                      report["nested_worktrees"][0]["blocked_reasons"][0])

        # removing the queue file makes it safe again
        os.unlink(os.path.join(self.repo, "pool", "queue", "j1.json"))
        report = hygiene.scan(self.repo)
        self.assertEqual(report["safe_to_move"], [path])

    def test_dirty_nested_worktree_is_blocked(self):
        path = self.add_nested_worktree()
        self.write_fresh_census()
        with open(os.path.join(path, "untracked.txt"), "w") as f:
            f.write("work in progress")
        report = hygiene.scan(self.repo)
        self.assertEqual(report["safe_to_move"], [])
        reasons = report["nested_worktrees"][0]["blocked_reasons"]
        self.assertTrue(any("uncommitted" in r for r in reasons), reasons)

    def test_running_family_agent_blocks_variant(self):
        path = self.add_nested_worktree("m5-loop8g", "loop8g/jev")
        self.write_fresh_census(running=["loop8"])
        report = hygiene.scan(self.repo)
        self.assertEqual(report["safe_to_move"], [])
        reasons = report["nested_worktrees"][0]["blocked_reasons"]
        self.assertTrue(any("loop8" in r for r in reasons), reasons)

    def test_missing_registered_path_reported(self):
        path = self.add_nested_worktree()
        # simulate a stale registration: remove the dir behind git's back
        shutil.rmtree(path)
        report = hygiene.scan(self.repo)
        self.assertIn(path, report["missing_worktree_paths"])
        self.assertTrue(any("missing" in f for f in report["findings"]))

    def test_main_exit_codes(self):
        self.add_nested_worktree()
        with contextlib.redirect_stdout(io.StringIO()):
            rc = hygiene.main(["--repo", self.repo, "--json"])
        self.assertEqual(rc, 1)  # findings present
        not_a_repo = os.path.join(self.tmp.name, "nope")
        os.makedirs(not_a_repo)
        with contextlib.redirect_stderr(io.StringIO()):
            rc = hygiene.main(["--repo", not_a_repo])
        self.assertEqual(rc, 2)  # scan error


if __name__ == "__main__":
    unittest.main()
