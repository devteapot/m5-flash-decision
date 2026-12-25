"""Hermetic regression tests for total-job deadlines and eval checkpoint identity.

Only temporary files and short-lived local Python processes are used. No Modal,
Colab, pool daemon, provider, network, GPU, training, eval, or OD path is called.
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parent.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def process_state(pid):
    """Return None when gone, or the Linux process state (Z is reaped-pending)."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return text.rsplit(")", 1)[1].split()[0]


def assert_not_running(test, pid):
    state = "not-observed"
    for _ in range(40):
        state = process_state(pid)
        if state is None or state == "Z":
            break
        time.sleep(0.05)
    try:
        test.assertIn(state, (None, "Z"), f"process {pid} still running: {state}")
    finally:
        if state not in (None, "Z"):
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass


class FailClosedTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        shutil.copy(REPO / "modal_run.py", self.tmp / "modal_run.py")
        (self.tmp / "pool").mkdir()
        shutil.copy(REPO / "pool" / "pool.py", self.tmp / "pool" / "pool.py")
        self.modal = load_module("failclosed_modal", self.tmp / "modal_run.py")
        self.pool = load_module("failclosed_pool", self.tmp / "pool" / "pool.py")

    def tearDown(self):
        self._tmp.cleanup()

    def expect_rejected(self, fn, *args):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                fn(*args)

    def checkpoint(self, payload=b"exact-step-4000-final"):
        path = self.tmp / "checkpoint.bin"
        path.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    def eval_argv(self, sha=None):
        argv = ["--infer", "--eval-only", "--time-budget", "600",
                "--num-examples", "0", "--split", "val"]
        if sha is not None:
            argv += ["--expect-checkpoint-sha256", sha]
        return argv

    def test_budget_validation_is_finite_positive_integer(self):
        parser = self.modal.build_parser()
        for bad in ("0", "-1", "1.5", "1.0000000000000000001", "nan", "inf", "-inf"):
            with self.subTest(runner="modal", bad=bad):
                args = parser.parse_args([f"--time-budget={bad}"])
                self.expect_rejected(self.modal.validate_args, parser, args)
        for argv in ([], ["--build-only"], ["--infer"]):
            with self.subTest(runner="modal", missing=argv):
                args = parser.parse_args(argv)
                self.expect_rejected(self.modal.validate_args, parser, args)
        args = parser.parse_args(["--fetch-checkpoint", str(self.tmp / "x")])
        self.modal.validate_args(parser, args)

        pool_parser = self.pool.build_parser()
        for bad in ("0", "-1", "1.5", "1.0000000000000000001", "nan", "inf", "-inf"):
            with self.subTest(runner="pool", bad=bad):
                self.expect_rejected(pool_parser.parse_args, [
                    "submit", "--worktree", str(self.tmp), "--desc", "cpu",
                    f"--time-budget={bad}",
                ])
        args = pool_parser.parse_args([
            "submit", "--worktree", str(self.tmp), "--desc", "cpu",
            "--time-budget", "1200",
        ])
        self.assertEqual(args.time_budget, 1200)
        self.assertIsInstance(args.time_budget, float)  # historical job JSON form
        self.assertEqual(self.pool.positive_integer_budget(1200.0), 1200)
        huge = "9007199254740993"
        args = parser.parse_args(["--time-budget", huge])
        self.expect_rejected(self.modal.validate_args, parser, args)
        with self.assertRaises(ValueError):
            self.pool.positive_integer_budget(huge)
        args = parser.parse_args(["--time-budget", "86401"])
        self.expect_rejected(self.modal.validate_args, parser, args)
        args = parser.parse_args(["--time-budget", "86400", "--build-only"])
        self.modal.validate_args(parser, args)
        self.assertEqual(args.time_budget, 86400)
        with self.assertRaises(ValueError):
            self.pool.positive_integer_budget(True)

    def test_modal_cap_is_rejected_before_queue_or_process(self):
        for provider in ("modal", "any"):
            with self.subTest(provider=provider):
                with self.assertRaises(ValueError):
                    self.pool.provider_budget(provider, 100000)
        self.assertEqual(self.pool.provider_budget("colab", 100000), 100000)
        args = self.pool.build_parser().parse_args([
            "submit", "--worktree", str(self.tmp), "--desc", "cpu",
            "--provider", "modal", "--time-budget", "100000",
        ])
        with mock.patch.object(self.pool, "ensure_dirs") as ensure:
            with self.assertRaises(ValueError):
                self.pool.submit(args)
            ensure.assert_not_called()
        job = {"id": "cap001", "worktree": str(self.tmp), "provider": "modal",
               "gpu": "L4", "time_budget": 100000.0, "extra": "",
               "desc": "over-cap CPU fixture"}
        with mock.patch.object(self.pool.subprocess, "run") as run, \
                mock.patch.object(self.pool.subprocess, "Popen") as popen:
            with self.assertRaises(ValueError):
                self.pool.run_job(job, "cpu-test")
            run.assert_not_called()
            popen.assert_not_called()

    def test_pool_invalid_budget_stops_before_any_process(self):
        job = {"id": "bad01", "worktree": str(self.tmp), "provider": "modal",
               "gpu": "L4", "time_budget": float("nan"), "extra": "",
               "desc": "invalid CPU fixture"}
        with mock.patch.object(self.pool.subprocess, "run") as run, \
                mock.patch.object(self.pool.subprocess, "Popen") as popen:
            with self.assertRaises(ValueError):
                self.pool.run_job(job, "cpu-test")
            run.assert_not_called()
            popen.assert_not_called()

    def test_eval_checkpoint_missing_symlink_and_sha_mismatch_fail_closed(self):
        parser = self.modal.build_parser()
        expected = hashlib.sha256(b"exact-step-4000-final").hexdigest()
        args = parser.parse_args(self.eval_argv(expected))
        self.expect_rejected(self.modal.validate_args, parser, args)

        (self.tmp / "real.bin").write_bytes(b"exact-step-4000-final")
        (self.tmp / "checkpoint.bin").symlink_to(self.tmp / "real.bin")
        args = parser.parse_args(self.eval_argv(expected))
        self.expect_rejected(self.modal.validate_args, parser, args)

        (self.tmp / "checkpoint.bin").unlink()
        self.checkpoint()
        args = parser.parse_args(self.eval_argv())
        self.expect_rejected(self.modal.validate_args, parser, args)
        args = parser.parse_args(self.eval_argv("NOT-A-SHA"))
        self.expect_rejected(self.modal.validate_args, parser, args)
        args = parser.parse_args(self.eval_argv("0" * 64))
        self.expect_rejected(self.modal.validate_args, parser, args)

        args = parser.parse_args(self.eval_argv(expected))
        self.modal.validate_args(parser, args)
        command = self.modal.build_command(args)
        self.assertIn("--checkpoint checkpoint.bin", command)
        self.assertNotIn("latest/checkpoint.bin", command)
        infer_command = command.split("./build/infer", 1)[1]
        self.assertNotIn("--time-budget", infer_command)  # infer.cpp is unchanged

        # Identity is recomputed after validation, not trusted as a one-time flag.
        (self.tmp / "checkpoint.bin").write_bytes(b"changed-after-validation")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.modal.build_command(args)
        self.checkpoint()
        source = self.modal.render_app_source(
            args, self.modal.build_command(args), "cpu-tag", False,
            deadline_wall=time.time() + 600)
        compile(source, "failclosed_eval_app.py", "exec")
        self.assertIn("timeout=BUDGET", source)
        self.assertIn("BUDGET = 600", source)
        self.assertIn("DEADLINE = ", source)
        self.assertIn(f"EXPECT_CHECKPOINT_SHA256 = '{expected}'", source)
        self.assertIn("actual_sha != EXPECT_CHECKPOINT_SHA256", source)
        self.assertNotIn("timeout=9000", source)

    def test_plain_infer_also_requires_a_local_regular_file(self):
        parser = self.modal.build_parser()
        argv = ["--infer", "--time-budget", "600"]
        args = parser.parse_args(argv)
        self.expect_rejected(self.modal.validate_args, parser, args)
        self.checkpoint(b"plain-infer")
        args = parser.parse_args(argv)
        self.modal.validate_args(parser, args)
        self.assertIn("--checkpoint checkpoint.bin", self.modal.build_command(args))

    def test_remote_and_download_deadline_guards_are_present(self):
        source = self.modal.APP_TEMPLATE
        self.assertIn("timeout=BUDGET", source)
        self.assertIn("DEADLINE - time.time()", source)
        self.assertIn('"timeout", "-s", "KILL"', source)
        self.assertIn("threading.Timer(remaining, expire)", source)
        self.assertIn("watchdog.cancel()", source)
        self.assertIn("remaining > BUDGET", source)
        self.assertIn('getattr(os, "O_NOFOLLOW", 0)', source)
        self.assertNotIn("timeout=9000", source)
        local_source = (REPO / "modal_run.py").read_text()
        self.assertIn("start_new_session=True", local_source)
        self.assertIn("proc.wait(timeout=remaining)", local_source)
        self.assertIn("proc.communicate(timeout=remaining)", local_source)
        self.assertIn("deadline=deadline", local_source)

        with mock.patch.object(self.modal, "_run_volume_get",
                               return_value=subprocess.CompletedProcess(
                                   ["modal"], 1, "", "stop")) as get:
            ok = self.modal.fetch_from_volume(
                "unused", "unused/checkpoint.bin", str(self.tmp / "out.bin"),
                deadline=time.monotonic() + 30)
        self.assertFalse(ok)
        self.assertEqual(get.call_count, 1)
        self.assertIsNotNone(get.call_args.args[1])

        with mock.patch.object(self.modal.subprocess, "Popen") as popen:
            with self.assertRaises(subprocess.TimeoutExpired):
                self.modal._run_volume_get(
                    ["modal", "volume", "get"], time.monotonic() - 1)
            popen.assert_not_called()

    def test_volume_get_deadline_kills_process_group(self):
        child_pid_path = self.tmp / "volume-child.pid"
        script = (
            "import subprocess,sys,time,pathlib; "
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); "
            f"pathlib.Path({str(child_pid_path)!r}).write_text(str(p.pid)); "
            "print('volume-ready',flush=True); time.sleep(30)"
        )
        with self.assertRaises(subprocess.TimeoutExpired):
            self.modal._run_volume_get(
                [sys.executable, "-c", script], time.monotonic() + 2)
        self.assertTrue(child_pid_path.exists())
        assert_not_running(self, int(child_pid_path.read_text()))


    def test_pool_deadline_environment_shortens_but_never_extends(self):
        keys = (self.modal.POOL_DEADLINE_MONOTONIC_ENV,
                self.modal.POOL_DEADLINE_WALL_ENV)
        with mock.patch.dict(os.environ, {}, clear=False):
            for key in keys:
                os.environ.pop(key, None)
            own_mono, own_wall = self.modal.job_deadlines(600)
            self.assertGreater(own_mono, time.monotonic() + 590)
            self.assertGreater(own_wall, time.time() + 590)

            earlier_mono = time.monotonic() + 5
            earlier_wall = time.time() + 5
            with mock.patch.dict(os.environ, {
                    keys[0]: repr(earlier_mono), keys[1]: repr(earlier_wall)}):
                mono, wall = self.modal.job_deadlines(600)
                remaining_mono = mono - time.monotonic()
                remaining_wall = wall - time.time()
                self.assertGreater(remaining_mono, 0)
                self.assertLessEqual(remaining_mono, 5.1)
                self.assertAlmostEqual(remaining_mono, remaining_wall, delta=0.1)
            # Even inconsistent timestamps produce one earliest shared duration.
            with mock.patch.dict(os.environ, {
                    keys[0]: repr(time.monotonic() + 5),
                    keys[1]: repr(time.time() + 10000)}):
                mono, wall = self.modal.job_deadlines(600)
                self.assertLessEqual(mono - time.monotonic(), 5.1)
                self.assertLessEqual(wall - time.time(), 5.1)
            with mock.patch.dict(os.environ, {
                    keys[0]: repr(time.monotonic() + 10000),
                    keys[1]: repr(time.time() + 10000)}):
                limited_mono, limited_wall = self.modal.job_deadlines(600)
                self.assertLessEqual(limited_mono, time.monotonic() + 601)
                self.assertLessEqual(limited_wall, time.time() + 601)
            with mock.patch.dict(os.environ, {
                    keys[0]: "not-a-time", keys[1]: repr(time.time() + 5)}):
                with self.assertRaises(ValueError):
                    self.modal.job_deadlines(600)
            with mock.patch.dict(os.environ, {keys[0]: repr(time.monotonic() + 5)}):
                with self.assertRaises(ValueError):
                    self.modal.job_deadlines(600)

    def test_expired_pool_deadline_stops_before_modal_popen(self):
        argv = ["modal_run.py", "--time-budget", "600", "--max-steps", "1"]
        with mock.patch.dict(os.environ, {
                self.modal.POOL_DEADLINE_MONOTONIC_ENV: repr(time.monotonic() - 1),
                self.modal.POOL_DEADLINE_WALL_ENV: repr(time.time() - 1)}), \
                mock.patch.object(sys, "argv", argv), \
                mock.patch.object(self.modal.subprocess, "Popen") as popen, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                self.modal.main()
            self.assertEqual(caught.exception.code, 124)
            popen.assert_not_called()

    def test_remote_watchdog_kills_a_hung_impl_in_a_subprocess(self):
        parser = self.modal.build_parser()
        args = parser.parse_args(["--time-budget", "5", "--max-steps", "1"])
        self.modal.validate_args(parser, args)
        source = self.modal.render_app_source(
            args, self.modal.build_command(args), "watchdog-tag", False,
            deadline_wall=time.time() + 5)
        app_path = self.tmp / "watchdog_app.py"
        app_path.write_text(source)
        helper = r'''
import sys, time, types
path = sys.argv[1]
class App:
    def function(self, *args, **kwargs):
        return lambda function: function
    def local_entrypoint(self):
        return lambda function: function
class Image:
    @classmethod
    def from_registry(cls, *args, **kwargs):
        return cls()
    def apt_install(self, *args, **kwargs):
        return self
modal = types.ModuleType("modal")
modal.App = lambda name: App()
modal.Image = Image
modal.Volume = types.SimpleNamespace(
    from_name=lambda name, create_if_missing: types.SimpleNamespace(commit=lambda: None))
sys.modules["modal"] = modal
namespace = {"__name__": "watchdog_test"}
with open(path) as handle:
    exec(compile(handle.read(), path, "exec"), namespace)
def hang(*args):
    time.sleep(30)
namespace["_run_experiment_impl"] = hang
rc = namespace["run_experiment"]("", b"", False, False, "tag")
print(f"wrapper_return={rc}", flush=True)
sys.exit(rc)
'''
        started = time.monotonic()
        result = subprocess.run(
            [sys.executable, "-c", helper, str(app_path)],
            capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 124, result.stdout + result.stderr)
        self.assertLess(time.monotonic() - started, 12)
        self.assertIn("modal_remote_timeout: absolute deadline exhausted", result.stdout)
        self.assertNotIn("wrapper_return", result.stdout)

    def test_expired_local_deadline_stops_before_modal_popen(self):
        with mock.patch.object(self.modal.subprocess, "Popen") as popen, \
                contextlib.redirect_stdout(io.StringIO()):
            rc, output, timed_out = self.modal.run_modal_process(
                "unused", time.monotonic() - 1,
                argv=[sys.executable, "-c", "print('must-not-run')"])
            self.assertEqual((rc, output, timed_out), (124, "", True))
            popen.assert_not_called()

    def test_modal_local_deadline_returns_124_and_kills_group(self):
        child_pid_path = self.tmp / "modal-child.pid"
        script = (
            "import subprocess,sys,time,pathlib; "
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); "
            f"pathlib.Path({str(child_pid_path)!r}).write_text(str(p.pid)); "
            "print('ready',flush=True); time.sleep(30)"
        )
        started = time.monotonic()
        rc, output, timed_out = self.modal.run_modal_process(
            "unused", started + 2,
            argv=[sys.executable, "-c", script])
        elapsed = time.monotonic() - started
        self.assertEqual(rc, 124)
        self.assertTrue(timed_out)
        self.assertLess(elapsed, 5)
        self.assertIn("ready", output)
        self.assertTrue(child_pid_path.exists())
        assert_not_running(self, int(child_pid_path.read_text()))

        rc, output, timed_out = self.modal.run_modal_process(
            "unused", time.monotonic() + 5,
            argv=[sys.executable, "-c", "print('completed')"])
        self.assertEqual((rc, timed_out), (0, False))
        self.assertIn("completed", output)

    def test_pool_run_job_enforces_deadline_and_records_timeout(self):
        wt = self.tmp / "wt"
        wt.mkdir()
        child_pid_path = self.tmp / "pool-child.pid"
        (wt / "modal_run.py").write_text(
            "import subprocess,sys,time,pathlib\n"
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])\n"
            f"pathlib.Path({str(child_pid_path)!r}).write_text(str(p.pid))\n"
            "print('pool-ready',flush=True)\n"
            "time.sleep(30)\n"
        )
        job = {"id": "timeout01", "worktree": str(wt), "provider": "modal",
               "gpu": "L4", "time_budget": 3, "extra": "",
               "desc": "hermetic local timeout"}
        started = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.pool.run_job(job, "cpu-test")
        elapsed = time.monotonic() - started
        self.assertEqual(result["local_exit"], 124)
        self.assertTrue(result["timed_out"])
        self.assertEqual(result["timeout_seconds"], 3)
        self.assertLess(elapsed, 7)
        done = json.loads((self.tmp / "pool" / "done" / "timeout01.json").read_text())
        self.assertEqual(done["local_exit"], 124)
        self.assertTrue(done["timed_out"])
        self.assertIn("pool-ready", (self.tmp / "pool" / "logs" / "timeout01.log").read_text())
        assert_not_running(self, int(child_pid_path.read_text()))

    def test_pool_run_job_success_has_explicit_non_timeout_fields(self):
        wt = self.tmp / "wt-success"
        wt.mkdir()
        (wt / "modal_run.py").write_text(
            "import os\n"
            "print('val_nll: 1.25')\nprint('REMOTE_EXIT_CODE=0')\n"
            "print('deadline_env', os.environ.get('M5_POOL_DEADLINE_MONOTONIC'), "
            "os.environ.get('M5_POOL_DEADLINE_WALL'))\n")
        job = {"id": "success01", "worktree": str(wt), "provider": "modal",
               "gpu": "L4", "time_budget": 5, "extra": "",
               "desc": "hermetic local success"}
        with contextlib.redirect_stdout(io.StringIO()):
            result = self.pool.run_job(job, "cpu-test")
        self.assertEqual(result["local_exit"], 0)
        self.assertFalse(result["timed_out"])
        self.assertEqual(result["timeout_seconds"], 5)
        self.assertEqual(result["metrics"]["val_nll"], 1.25)
        self.assertEqual(result["metrics"]["exit_code"], 0)
        log_text = (self.tmp / "pool" / "logs" / "success01.log").read_text()
        self.assertIn("deadline_env", log_text)
        self.assertNotIn("deadline_env None None", log_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
