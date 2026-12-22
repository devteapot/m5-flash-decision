#!/usr/bin/env python3
"""test_colab_run_infer_delegation.py - colab_run.py --infer -> tools/infer_probe_run.py.

Lead directive: pool run_job executes `cd <wt> && python3 colab_run.py ... <extra>`
under its existing flock; --infer must delegate to the sampled runner. Tests:
  1. exact argv mapping (pool-style argv incl --time-budget consumed, exec-timeout
     forwarded as BOTH exec-timeout and remote-timeout),
  2. --keep-session forwarding + defaults,
  3. delegation errors propagate (not swallowed),
  4. FULL-CHAIN failure injection incl upload cleanup: real infer_probe_run with a
     fake colab_run helper module whose upload_tarball raises after ensure_session
     -> the runner's finally must still issue the session stop and the error must
     propagate through colab_run.main.
"""
import importlib.util
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_mod(name, relpath):
    spec = importlib.util.spec_from_file_location(name, os.path.join(WT, relpath))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m  # register so plain `import <name>` resolves to it
    spec.loader.exec_module(m)
    return m


class ColabRunInferDelegationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.colab = load_mod("colab_run_under_test", "colab_run.py")

    def _argv(self, *extra):
        # pool run_job style: gpu/session/exec-timeout/time-budget always present
        return ["colab_run.py", "--gpu", "T4", "--session", "pool-test1",
                "--exec-timeout", "2400", "--time-budget", "600"] + list(extra)

    def test_delegation_arg_mapping(self):
        fake = types.ModuleType("infer_probe_run")
        fake.main = mock.Mock(return_value=7)
        argv = self._argv("--infer", "--checkpoint", "/tmp/ck.bin", "--split", "val",
                          "--num-examples", "0", "--seq-len", "512",
                          "--data-dir", "probe/t512/data", "--seed", "42")
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.dict(sys.modules, {"infer_probe_run": fake}):
            rc = self.colab.main()
        self.assertEqual(rc, 7)  # runner rc propagated
        fake.main.assert_called_once()
        fwd = fake.main.call_args[0][0]
        self.assertEqual(fwd, ["--data-dir", "probe/t512/data",
                               "--checkpoint", "/tmp/ck.bin",
                               "--split", "val",
                               "--num-examples", "0",
                               "--seq-len", "512",
                               "--seed", "42",
                               "--session", "pool-test1",
                               "--gpu", "T4",
                               "--auth", "adc",
                               "--d-model", "128",
                               "--n-heads", "4",
                               "--n-layers", "4",
                               "--d-ff", "512",
                               "--exec-timeout", "2400",
                               "--remote-timeout", "2100"])
        self.assertNotIn("--time-budget", fwd)   # consumed by colab_run, not forwarded
        self.assertNotIn("--keep-session", fwd)

    def test_keep_session_forwarded_and_defaults(self):
        fake = types.ModuleType("infer_probe_run")
        fake.main = mock.Mock(return_value=0)
        argv = self._argv("--infer", "--keep-session")
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.dict(sys.modules, {"infer_probe_run": fake}):
            self.colab.main()
        fwd = fake.main.call_args[0][0]
        self.assertIn("--keep-session", fwd)
        self.assertEqual(fwd[fwd.index("--checkpoint") + 1], "checkpoint.bin")
        self.assertEqual(fwd[fwd.index("--split") + 1], "val")
        self.assertEqual(fwd[fwd.index("--data-dir") + 1], "data")
        self.assertEqual(fwd[fwd.index("--num-examples") + 1], "0")
        self.assertEqual(fwd[fwd.index("--seq-len") + 1], "256")

    def test_delegation_error_propagates(self):
        fake = types.ModuleType("infer_probe_run")
        fake.main = mock.Mock(side_effect=RuntimeError("boom"))
        with mock.patch.object(sys, "argv", self._argv("--infer")), \
             mock.patch.dict(sys.modules, {"infer_probe_run": fake}):
            with self.assertRaises(RuntimeError):
                self.colab.main()

    def test_build_only_infer_mutually_exclusive(self):
        with mock.patch.object(sys, "argv", self._argv("--infer", "--build-only")):
            with self.assertRaises(SystemExit):
                self.colab.main()

    def test_full_chain_upload_failure_still_stops_session(self):
        """Real infer_probe_run + fake colab_run helpers: upload raises after
        ensure_session -> finally must still stop the session; error propagates
        through colab_run.main (delegation does not swallow); no exec attempted."""
        fake_colab = types.ModuleType("colab_run")
        fake_colab.REPO_ROOT = WT
        fake_colab.REMOTE_WORKDIR = "/content/w"
        fake_colab.REMOTE_TARBALL = "/content/r.tar.gz"
        fake_colab.FILE_PATHS = []
        fake_colab.ensure_session = mock.Mock()
        fake_colab.upload_tarball = mock.Mock(side_effect=RuntimeError("net down"))
        calls = []

        def fake_run_colab(auth, argv, timeout=120):
            calls.append(list(argv))
            return mock.Mock(returncode=0, stdout="", stderr="")

        fake_colab.run_colab = mock.Mock(side_effect=fake_run_colab)
        with mock.patch.dict(sys.modules, {"colab_run": fake_colab}):
            load_mod("infer_probe_run", "tools/infer_probe_run.py")
            with tempfile.TemporaryDirectory() as d:
                data = os.path.join(d, "data")
                os.makedirs(data)
                with open(os.path.join(data, "val_tokens.bin"), "wb") as f:
                    f.write(b"\0" * 16)
                with open(os.path.join(data, "meta.json"), "w") as f:
                    f.write("{}")
                ckpt = os.path.join(d, "ck.bin")
                with open(ckpt, "wb") as f:
                    f.write(b"M5CKPT1" + b"\0" * 8)
                argv = self._argv("--infer", "--checkpoint", ckpt, "--split", "val",
                                  "--num-examples", "0", "--seq-len", "256",
                                  "--data-dir", data)
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch("sys.stderr", new_callable=io.StringIO), \
                     mock.patch("sys.stdout", new_callable=io.StringIO):
                    with self.assertRaises(RuntimeError):
                        self.colab.main()
                fake_colab.ensure_session.assert_called_once()
                self.assertTrue(any(c[0] == "stop" for c in calls), calls)
                self.assertFalse(any(c[0] == "exec" for c in calls), calls)


    def test_dims_forwarded(self):
        fake = types.ModuleType("infer_probe_run")
        fake.main = mock.Mock(return_value=0)
        argv = self._argv("--infer", "--d-model", "256", "--n-heads", "8",
                          "--n-layers", "6", "--d-ff", "1024")
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.dict(sys.modules, {"infer_probe_run": fake}):
            self.colab.main()
        fwd = fake.main.call_args[0][0]
        self.assertEqual(fwd[fwd.index("--d-model") + 1], "256")
        self.assertEqual(fwd[fwd.index("--n-heads") + 1], "8")
        self.assertEqual(fwd[fwd.index("--n-layers") + 1], "6")
        self.assertEqual(fwd[fwd.index("--d-ff") + 1], "1024")

    def test_training_only_args_rejected(self):
        for extra in (["--lr", "0.1"], ["--max-steps", "5"],
                      ["--batch-size", "32"], ["--train-args=--foo"]):
            with mock.patch.object(sys, "argv", self._argv("--infer") + extra):
                with self.assertRaises(SystemExit):
                    self.colab.main()

    def test_gpu_cpu_rejected(self):
        with mock.patch.object(sys, "argv", self._argv("--infer", "--gpu", "cpu")):
            with self.assertRaises(SystemExit):
                self.colab.main()

    def test_main_guard_propagates_runner_rc(self):
        # D2: the __main__ guard must sys.exit(main()) so pool records real local_exit
        import runpy
        fake = types.ModuleType("infer_probe_run")
        fake.main = mock.Mock(return_value=3)
        with mock.patch.object(sys, "argv", self._argv("--infer")), \
             mock.patch.dict(sys.modules, {"infer_probe_run": fake}):
            with self.assertRaises(SystemExit) as cm:
                runpy.run_path(os.path.join(WT, "colab_run.py"), run_name="__main__")
        self.assertEqual(cm.exception.code, 3)

    def test_train_path_l1_cleanup_only_created(self):
        # L1 also applied to the pre-existing train path in colab_run.py
        with open(os.path.join(WT, "colab_run.py")) as f:
            src = f.read()
        self.assertIn("created = ensure_session(auth, session, args.gpu)", src)
        self.assertIn("if created and not args.keep_session:", src)

if __name__ == "__main__":
    unittest.main()
