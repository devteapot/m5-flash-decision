#!/usr/bin/env python3
"""test_pool.py — stdlib unittest coverage for pool/pool.py provider resolution.

Run from the repo root:
    python3 pool/test_pool.py -v

All tests run against an ISOLATED TEMPORARY POOL: the module's POOL_DIR /
QUEUE / CLAIMED / DONE / LOGS / DAEMON_PID globals are pointed at a temp
directory, and the runners are FAKE (pool.subprocess is replaced with a
recording stub). They never touch real queue state and never invoke Colab or
Modal. Worker labels are treated as claims about intent only; actual-provider
verification parses runner-log markers, never labels.
"""

import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pool  # noqa: E402  (pool/pool.py)

POOL_GLOBALS = ("POOL_DIR", "QUEUE", "CLAIMED", "DONE", "LOGS", "DAEMON_PID")

# Realistic runner-log bodies. Markers mirror what colab_run.py / modal_run.py
# actually print; each marker is unique to one runner.
COLAB_LOG = ("creating Colab session 's' (GPU T4)...\n"
             "running on Colab session 's'...\n"
             "extracted repo to /content/m5-flash-decision\n"
             "val_nll: 1.5\n"
             "=== REMOTE EXIT: 0 ===\n")
MODAL_LOG = ("[modal] workdir: /root/work\n"
             "[modal] command: ./train\n"
             "running on Modal (first run builds the CUDA image)\n"
             "val_nll: 1.5\n"
             "REMOTE_EXIT_CODE=0\n")


class _FakeCompleted:
    def __init__(self, returncode=0, stdout=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


class FakeRunners:
    """Recording stand-in for pool.subprocess.

    Separates the git rev-parse call from the runner (bash -c) call, records
    every runner command string, and writes a realistic provider-marker log so
    tests can assert which runner was dispatched AND cross-check
    detect_actual_provider against the dispatched runner.
    """

    def __init__(self):
        self.calls = []        # every subprocess.run argv
        self.runner_cmds = []  # just the bash -c runner command strings

    def install(self):
        return mock.patch.object(pool, "subprocess",
                                 types.SimpleNamespace(run=self._run))

    def _run(self, cmd, *args, **kwargs):
        self.calls.append(cmd)
        if isinstance(cmd, list) and cmd and cmd[0] == "git":
            return _FakeCompleted(0, "abc1234\n")
        if isinstance(cmd, list) and len(cmd) >= 3 and cmd[0] == "bash":
            cmdstr = cmd[2]
            self.runner_cmds.append(cmdstr)
            m = re.search(r">\s*([^\s\"]+\.log)", cmdstr)
            if m:
                path = m.group(1)
                body = (COLAB_LOG if "colab_run.py" in cmdstr
                        else MODAL_LOG if "modal_run.py" in cmdstr else "")
                if body:
                    with open(path, "w") as f:
                        f.write(body)
            return _FakeCompleted(0, "")
        return _FakeCompleted(0, "")

    def last_runner(self):
        return self.runner_cmds[-1] if self.runner_cmds else ""


def make_job(jid, provider, worktree, **over):
    job = {
        "id": jid,
        "worktree": worktree,
        "provider": provider,
        "gpu": "T4",
        "time_budget": 60,
        "extra": "",
        "desc": f"test {jid}",
        "submitted": time.time(),
    }
    job.update(over)
    return job


class IsolatedPoolTestCase(unittest.TestCase):
    """Point pool's state globals at an isolated temp dir; restore after."""

    def setUp(self):
        self._saved = {g: getattr(pool, g) for g in POOL_GLOBALS}
        self.tmp = tempfile.mkdtemp(prefix="pool-test-")
        pool.POOL_DIR = self.tmp
        pool.QUEUE = os.path.join(self.tmp, "queue")
        pool.CLAIMED = os.path.join(self.tmp, "claimed")
        pool.DONE = os.path.join(self.tmp, "done")
        pool.LOGS = os.path.join(self.tmp, "logs")
        pool.DAEMON_PID = os.path.join(self.tmp, "daemon.pid")
        pool.ensure_dirs()

    def tearDown(self):
        for g, v in self._saved.items():
            setattr(pool, g, v)
        shutil.rmtree(self.tmp, ignore_errors=True)

    # -- helpers ---------------------------------------------------------
    def write_queued(self, job):
        path = os.path.join(pool.QUEUE, job["id"] + ".json")
        with open(path, "w") as f:
            json.dump(job, f)
        return path

    def run_worker_until(self, worker_id, provider, done_id, timeout=10.0):
        """Run worker_loop in a thread until done_id lands in DONE, then stop."""
        stop = threading.Event()
        t = threading.Thread(target=pool.worker_loop,
                             args=(worker_id, provider, stop), daemon=True)
        t.start()
        deadline = time.time() + timeout
        target = os.path.join(pool.DONE, done_id + ".json")
        while time.time() < deadline and not os.path.exists(target):
            time.sleep(0.02)
        stop.set()
        t.join(timeout=5.0)
        return os.path.exists(target)


class ResolveProviderTests(unittest.TestCase):
    """Unit tests for the pure resolution function (no pool state)."""

    def test_any_on_colab_worker_resolves_colab(self):
        self.assertEqual(pool.resolve_provider("any", "colab"), "colab")

    def test_any_on_modal_worker_resolves_modal(self):
        self.assertEqual(pool.resolve_provider("any", "modal"), "modal")

    def test_explicit_colab_stays_pinned(self):
        self.assertEqual(pool.resolve_provider("colab", "colab"), "colab")

    def test_explicit_modal_stays_pinned(self):
        self.assertEqual(pool.resolve_provider("modal", "modal"), "modal")

    def test_explicit_colab_on_modal_worker_fails_closed(self):
        with self.assertRaises(ValueError):
            pool.resolve_provider("colab", "modal")

    def test_explicit_modal_on_colab_worker_fails_closed(self):
        with self.assertRaises(ValueError):
            pool.resolve_provider("modal", "colab")

    def test_invalid_job_provider_fails_closed(self):
        for bad in ("bogus", "", "colab1", "anyy", "MODAL "):
            with self.assertRaises(ValueError, msg=f"provider={bad!r}"):
                pool.resolve_provider(bad, "colab")

    def test_any_on_any_worker_unresolved_fails_closed(self):
        with self.assertRaises(ValueError):
            pool.resolve_provider("any", "any")

    def test_any_on_missing_worker_unresolved_fails_closed(self):
        with self.assertRaises(ValueError):
            pool.resolve_provider("any", None)

    def test_none_job_provider_treated_as_any(self):
        self.assertEqual(pool.resolve_provider(None, "modal"), "modal")

    def test_case_and_whitespace_normalized(self):
        self.assertEqual(pool.resolve_provider(" Any ", " COLAB "), "colab")
        self.assertEqual(pool.resolve_provider("MODAL", "modal"), "modal")


class RunJobDispatchTests(IsolatedPoolTestCase):
    """run_job must dispatch to the runner matching the RESOLVED provider."""

    def _dispatch(self, job, worker_id, worker_provider):
        fake = FakeRunners()
        with fake.install():
            result = pool.run_job(job, worker_id, worker_provider)
        return fake, result

    def test_any_on_colab_worker_runs_colab_not_modal(self):
        job = make_job("anycolab", "any", self.tmp)
        fake, result = self._dispatch(job, "colab-1", "colab")
        cmd = fake.last_runner()
        self.assertIn("colab_run.py", cmd)
        self.assertNotIn("modal_run.py", cmd)
        # end-to-end: the dispatched runner's own markers detect as colab
        self.assertEqual(pool.detect_actual_provider(result["log"]), "colab")

    def test_any_on_modal_worker_runs_modal_not_colab(self):
        job = make_job("anymodal", "any", self.tmp)
        fake, result = self._dispatch(job, "modal-1", "modal")
        cmd = fake.last_runner()
        self.assertIn("modal_run.py", cmd)
        self.assertNotIn("colab_run.py", cmd)
        self.assertEqual(pool.detect_actual_provider(result["log"]), "modal")

    def test_explicit_modal_pinned_to_modal(self):
        job = make_job("exmodal", "modal", self.tmp)
        fake, result = self._dispatch(job, "modal-1", "modal")
        self.assertIn("modal_run.py", fake.last_runner())
        self.assertNotIn("colab_run.py", fake.last_runner())
        self.assertEqual(pool.detect_actual_provider(result["log"]), "modal")

    def test_explicit_colab_pinned_to_colab(self):
        job = make_job("excolab", "colab", self.tmp)
        fake, result = self._dispatch(job, "colab-1", "colab")
        self.assertIn("colab_run.py", fake.last_runner())
        self.assertNotIn("modal_run.py", fake.last_runner())
        self.assertEqual(pool.detect_actual_provider(result["log"]), "colab")

    def test_invalid_provider_fails_closed_before_runner(self):
        job = make_job("badprov", "bogus", self.tmp)
        fake = FakeRunners()
        with fake.install():
            with self.assertRaises(ValueError):
                pool.run_job(job, "colab-1", "colab")
        # fail closed: no runner was ever submitted
        self.assertEqual(fake.runner_cmds, [])

    def test_any_on_unresolved_worker_fails_closed_before_runner(self):
        job = make_job("anyunres", "any", self.tmp)
        fake = FakeRunners()
        with fake.install():
            with self.assertRaises(ValueError):
                pool.run_job(job, "w-any", "any")
        self.assertEqual(fake.runner_cmds, [])

    def test_explicit_mismatch_fails_closed_before_runner(self):
        # a modal-pinned job must never run on a colab worker
        job = make_job("mismatch", "modal", self.tmp)
        fake = FakeRunners()
        with fake.install():
            with self.assertRaises(ValueError):
                pool.run_job(job, "colab-1", "colab")
        self.assertEqual(fake.runner_cmds, [])
        self.assertNotIn("modal_run.py", " ".join(fake.runner_cmds))


class SubmitValidationTests(IsolatedPoolTestCase):
    def test_submit_rejects_invalid_provider(self):
        args = types.SimpleNamespace(
            worktree=self.tmp, desc="x", provider="bogus", gpu="T4",
            time_budget=60, extra="")
        with self.assertRaises(SystemExit):
            pool.submit(args)
        # nothing entered the queue
        self.assertEqual([f for f in os.listdir(pool.QUEUE)
                          if f.endswith(".json")], [])

    def test_submit_accepts_valid_providers(self):
        for prov in ("any", "colab", "modal"):
            args = types.SimpleNamespace(
                worktree=self.tmp, desc="x", provider=prov, gpu="T4",
                time_budget=60, extra="")
            pool.submit(args)
        self.assertEqual(len([f for f in os.listdir(pool.QUEUE)
                              if f.endswith(".json")]), 3)


class WorkerLoopClaimTests(IsolatedPoolTestCase):
    """Claiming must preserve other workers' active claims and respect pins."""

    def test_active_claims_of_other_workers_preserved(self):
        # colab-1 holds an active claim (a job it is currently running)
        other_dir = os.path.join(pool.CLAIMED, "colab-1")
        os.makedirs(other_dir, exist_ok=True)
        active = make_job("active123", "colab", self.tmp)
        active_path = os.path.join(other_dir, "active123.json")
        with open(active_path, "w") as f:
            json.dump(active, f)
        with open(active_path) as f:
            before = f.read()

        # a modal-pinned job arrives on the queue; a modal worker claims it
        queued = make_job("newjob456", "modal", self.tmp)
        self.write_queued(queued)

        fake = FakeRunners()
        with fake.install():
            finished = self.run_worker_until("modal-1", "modal", "newjob456")
        self.assertTrue(finished, "modal worker did not complete the job")

        # the other worker's active claim is byte-for-byte untouched
        self.assertTrue(os.path.exists(active_path))
        with open(active_path) as f:
            self.assertEqual(f.read(), before)
        # the queued job was consumed from QUEUE and recorded in DONE
        self.assertFalse(os.path.exists(
            os.path.join(pool.QUEUE, "newjob456.json")))
        self.assertTrue(os.path.exists(
            os.path.join(pool.DONE, "newjob456.json")))
        # and it ran on modal
        self.assertIn("modal_run.py", fake.last_runner())

    def test_colab_worker_does_not_claim_modal_pinned_job(self):
        queued = make_job("modalonly", "modal", self.tmp)
        qpath = self.write_queued(queued)
        fake = FakeRunners()
        stop = threading.Event()
        with fake.install():
            t = threading.Thread(target=pool.worker_loop,
                                 args=("colab-1", "colab", stop), daemon=True)
            t.start()
            time.sleep(1.0)  # let the colab worker scan the queue
            stop.set()
            t.join(timeout=5.0)
        # modal-pinned job is still queued, unclaimed, no runner invoked
        self.assertTrue(os.path.exists(qpath))
        self.assertEqual(fake.runner_cmds, [])

    def test_modal_worker_does_not_claim_colab_pinned_job(self):
        queued = make_job("colabonly", "colab", self.tmp)
        qpath = self.write_queued(queued)
        fake = FakeRunners()
        stop = threading.Event()
        with fake.install():
            t = threading.Thread(target=pool.worker_loop,
                                 args=("modal-1", "modal", stop), daemon=True)
            t.start()
            time.sleep(1.0)
            stop.set()
            t.join(timeout=5.0)
        self.assertTrue(os.path.exists(qpath))
        self.assertEqual(fake.runner_cmds, [])

    def test_any_job_runs_on_claiming_workers_actual_provider(self):
        # an 'any' job claimed by a colab worker runs on colab (regression:
        # previously run_job keyed off the job's 'any' label and fell through
        # to the modal branch)
        queued = make_job("anyjob1", "any", self.tmp)
        self.write_queued(queued)
        fake = FakeRunners()
        with fake.install():
            finished = self.run_worker_until("colab-1", "colab", "anyjob1")
        self.assertTrue(finished)
        self.assertIn("colab_run.py", fake.last_runner())
        self.assertNotIn("modal_run.py", fake.last_runner())


class DetectActualProviderTests(IsolatedPoolTestCase):
    """Actual-provider evidence comes from runner-log markers, not labels."""

    def _write_log(self, name, body):
        path = os.path.join(self.tmp, name)
        with open(path, "w") as f:
            f.write(body)
        return path

    def test_colab_markers_detect_colab(self):
        self.assertEqual(
            pool.detect_actual_provider(self._write_log("a.log", COLAB_LOG)),
            "colab")

    def test_modal_markers_detect_modal(self):
        self.assertEqual(
            pool.detect_actual_provider(self._write_log("b.log", MODAL_LOG)),
            "modal")

    def test_conflicting_markers_fail_closed(self):
        both = COLAB_LOG + "\n" + MODAL_LOG
        self.assertIsNone(
            pool.detect_actual_provider(self._write_log("c.log", both)))

    def test_absent_markers_fail_closed(self):
        plain = "val_nll: 1.5\nnum_steps: 10\nsome random output\n"
        self.assertIsNone(
            pool.detect_actual_provider(self._write_log("d.log", plain)))

    def test_empty_log_fails_closed(self):
        self.assertIsNone(
            pool.detect_actual_provider(self._write_log("e.log", "")))

    def test_missing_log_fails_closed(self):
        self.assertIsNone(
            pool.detect_actual_provider(os.path.join(self.tmp, "nope.log")))

    def test_worker_label_is_not_evidence(self):
        # A log with ONLY modal markers must detect as modal even if the job
        # record claims a colab worker label; the label is ignored.
        path = self._write_log("f.log", MODAL_LOG)
        job = make_job("lbl", "any", self.tmp)
        job["worker"] = "colab-1"  # misleading label
        self.assertEqual(pool.detect_actual_provider(path), "modal")
        # and a colab-marker log detects colab even under a modal label
        path2 = self._write_log("g.log", COLAB_LOG)
        job["worker"] = "modal-1"
        self.assertEqual(pool.detect_actual_provider(path2), "colab")


if __name__ == "__main__":
    unittest.main(verbosity=2)
