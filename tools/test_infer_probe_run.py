#!/usr/bin/env python3
"""test_infer_probe_run.py - stdlib tests for tools/infer_probe_run.py (no GPU/network)."""
import importlib.util, io, os, subprocess, sys, tarfile, tempfile, unittest
from unittest import mock

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_runner():
    spec = importlib.util.spec_from_file_location("infer_probe_run", os.path.join(WT, "tools", "infer_probe_run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

class InferProbeRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_runner()

    def test_build_infer_cmd_inference_only(self):
        cmd = self.mod.build_infer_cmd(512, "val", 16)
        self.assertIn("./build/infer", cmd)
        self.assertNotIn("./build/train", cmd)
        for frag in ("--checkpoint checkpoint.bin", "--strict-seq-len", "--seq-len 512",
                     "--split val", "--num-examples 16", "cmake --build"):
            self.assertIn(frag, cmd)

    def test_split_charset_fail_closed(self):
        for good in ("odreal", "val", "t512-data"):
            self.assertTrue(self.mod.SPLIT_RE.fullmatch(good), good)
        for bad in ("val; rm -rf /", "a b", "", "x$(id)", "a'b", "a/b"):
            self.assertIsNone(self.mod.SPLIT_RE.fullmatch(bad), bad)

    def test_parse_smi_csv(self):
        m = self.mod.parse_smi_csv
        self.assertEqual(m("743\n"), [743.0])
        self.assertEqual(m("743.4\n812\n"), [743.4, 812.0])
        self.assertEqual(m("memory.used [MiB]\n743\n"), [743.0])
        self.assertEqual(m(""), [])
        self.assertEqual(m("garbage\n\n"), [])

    def _mk(self, d):
        data = os.path.join(d, "data"); os.makedirs(data)
        with open(os.path.join(data, "meta.json"), "w") as f: f.write("{}")
        with open(os.path.join(data, "val_tokens.bin"), "wb") as f: f.write(b"\x00" * 8)
        ckpt = os.path.join(d, "ckpt.bin")
        with open(ckpt, "wb") as f: f.write(b"\x01" * 16)
        return data, ckpt

    def test_pack_tarball_contents(self):
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            dest = os.path.join(d, "out.tar.gz")
            n = self.mod.pack_tarball(dest, data, ckpt)
            self.assertGreaterEqual(n, 3)
            with tarfile.open(dest) as t:
                names = t.getnames()
            for want in ("checkpoint.bin", "data/meta.json", "data/val_tokens.bin",
                         "src/infer.cpp", "CMakeLists.txt", "prepare.py"):
                self.assertIn(want, names)
            self.assertFalse(any(n.startswith("/") or ".." in n.split("/") for n in names))

    def test_pack_tarball_missing_checkpoint_fails_fast(self):
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "data"); os.makedirs(data)
            with self.assertRaises(FileNotFoundError):
                self.mod.pack_tarball(os.path.join(d, "o.tar.gz"), data, os.path.join(d, "nope.bin"))

    def test_runner_template_samples_smi(self):
        tpl = self.mod.RUNNER_TEMPLATE
        for frag in ("nvidia_smi_peak_mb", "--query-gpu=memory.used", "threading.Thread",
                     "stop.wait", "=== REMOTE EXIT"):
            self.assertIn(frag, tpl)

    def test_dry_run_no_session(self):
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            argv = ["infer_probe_run.py", "--data-dir", data, "--checkpoint", ckpt,
                    "--split", "val", "--seq-len", "512", "--session", "probe-dry", "--dry-run"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(self.mod.colab_run, "ensure_session") as es, \
                 mock.patch.object(self.mod.colab_run, "run_colab") as rc, \
                 mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                code = self.mod.main()
                self.assertEqual(code, 0)
                es.assert_not_called(); rc.assert_not_called()
                text = out.getvalue()
                self.assertIn("DRY-RUN", text)
                self.assertIn("./build/infer", text)
                self.assertIn("checkpoint.bin", text)

    def test_main_rejects_bad_args(self):
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            base = [sys.executable, os.path.join(WT, "tools", "infer_probe_run.py"),
                    "--data-dir", data, "--checkpoint", ckpt, "--session", "s", "--dry-run",
                    "--split", "val", "--seq-len", "512"]
            for extra in (["--split", "a;bad"], ["--seq-len", "0"]):
                r = subprocess.run(base + extra, capture_output=True, text=True, timeout=60)
                self.assertNotEqual(r.returncode, 0, extra)

    def _run_template_local(self, run_cmd, remote_timeout=30, with_smi=False, timeout=90,
                            smi_fail=False):
        """Execute RUNNER_TEMPLATE on host with a fake toolchain (+ optional fake
        nvidia-smi) to functionally test sampler / timeout / exit-code paths."""
        with tempfile.TemporaryDirectory() as d:
            bindir = os.path.join(d, "bin"); os.makedirs(bindir)
            for tool in ("cmake", "g++", "make"):
                p = os.path.join(bindir, tool)
                with open(p, "w") as f:
                    f.write("#!/bin/sh\nexit 0\n")
                os.chmod(p, 0o755)
            if with_smi:
                p = os.path.join(bindir, "nvidia-smi")
                with open(p, "w") as f:
                    f.write("#!/bin/sh\nexit 1\n" if smi_fail else "#!/bin/sh\necho 743\n")
                os.chmod(p, 0o755)
            payload = os.path.join(d, "payload.txt")
            with open(payload, "w") as f:
                f.write("x\n")
            tar = os.path.join(d, "r.tar.gz")
            with tarfile.open(tar, "w:gz") as t:
                t.add(payload, arcname="payload.txt")
            runner = os.path.join(d, "runner.py")
            with open(runner, "w") as f:
                f.write(self.mod.RUNNER_TEMPLATE.format(
                    workdir=os.path.join(d, "w"), tarball=tar, run_cmd=run_cmd,
                    smi_interval=0.1, remote_timeout=remote_timeout))
            env = dict(os.environ)
            env["PATH"] = bindir + ":/usr/bin:/bin"  # host has no real nvidia-smi
            return subprocess.run([sys.executable, runner], capture_output=True,
                                  text=True, timeout=timeout, env=env, cwd=d)

    def test_template_fake_smi_peak_with_sample_counts(self):
        r = self._run_template_local("sleep 1", with_smi=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("nvidia_smi_peak_mb: 743.0", r.stdout)
        self.assertRegex(r.stdout, r"samples=[1-9]\d*")
        self.assertIn("=== REMOTE EXIT: 0 ===", r.stdout)

    def test_template_final_sample_not_dropped(self):
        # review fix: instant command -> only the post-wait synchronous sample
        # can succeed; join must not drop it
        r = self._run_template_local("true", with_smi=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("nvidia_smi_peak_mb: 743.0", r.stdout)
        self.assertRegex(r.stdout, r"samples=[1-9]\d*")

    def test_template_remote_timeout_self_terminates(self):
        # review fix: VM job self-kills at remote timeout (no orphan billing)
        r = self._run_template_local("sleep 30", remote_timeout=1, with_smi=True, timeout=60)
        self.assertEqual(r.returncode, 124, r.stdout + r.stderr)
        self.assertIn("=== REMOTE EXIT: 124 ===", r.stdout)

    def test_template_has_remote_timeout_wrapper(self):
        tpl = self.mod.RUNNER_TEMPLATE
        self.assertIn('["timeout", "-k", "30", str(REMOTE_TIMEOUT), "bash", "-c", RUN_CMD]', tpl)
        self.assertIn("{remote_timeout!r}", tpl)

    def test_main_finally_stops_session_on_local_timeout(self):
        # review fix: local exec timeout must still stop the session (try/finally)
        calls = []
        def fake_run_colab(auth, argv, timeout=120):
            calls.append(list(argv))
            if argv[0] == "exec":
                raise subprocess.TimeoutExpired(argv, timeout)
            return mock.Mock(returncode=0, stdout="", stderr="")
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            argv = ["infer_probe_run.py", "--data-dir", data, "--checkpoint", ckpt,
                    "--split", "val", "--seq-len", "256", "--session", "s",
                    "--exec-timeout", "45", "--remote-timeout", "30"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(self.mod.colab_run, "ensure_session", return_value=True), \
                 mock.patch.object(self.mod.colab_run, "upload_tarball"), \
                 mock.patch.object(self.mod.colab_run, "run_colab", side_effect=fake_run_colab), \
                 mock.patch("sys.stderr", new_callable=io.StringIO):
                code = self.mod.main()
            self.assertEqual(code, 124)
            self.assertTrue(any(c[0] == "stop" for c in calls), calls)

    def test_main_finally_stops_session_on_error(self):
        calls = []
        def fake_run_colab(auth, argv, timeout=120):
            calls.append(list(argv))
            if argv[0] == "exec":
                raise RuntimeError("boom")
            return mock.Mock(returncode=0, stdout="", stderr="")
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            argv = ["infer_probe_run.py", "--data-dir", data, "--checkpoint", ckpt,
                    "--split", "val", "--seq-len", "256", "--session", "s"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(self.mod.colab_run, "ensure_session", return_value=True), \
                 mock.patch.object(self.mod.colab_run, "upload_tarball"), \
                 mock.patch.object(self.mod.colab_run, "run_colab", side_effect=fake_run_colab), \
                 mock.patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(RuntimeError):
                    self.mod.main()
            self.assertTrue(any(c[0] == "stop" for c in calls), calls)

    def test_main_rejects_bad_remote_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            argv = ["infer_probe_run.py", "--data-dir", data, "--checkpoint", ckpt,
                    "--split", "val", "--seq-len", "256", "--session", "s",
                    "--remote-timeout", "5", "--dry-run"]
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    self.mod.main()

    def test_main_upload_failure_still_stops_session(self):
        # residual fix (reviewer ce279e00): upload_tarball now runs INSIDE the
        # try, so a failure after session creation must still reach the finally
        # stop; the error must surface (no exec attempted)
        calls = []
        def fake_run_colab(auth, argv, timeout=120):
            calls.append(list(argv))
            return mock.Mock(returncode=0, stdout="", stderr="")
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            argv = ["infer_probe_run.py", "--data-dir", data, "--checkpoint", ckpt,
                    "--split", "val", "--seq-len", "256", "--session", "s"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(self.mod.colab_run, "ensure_session", return_value=True), \
                 mock.patch.object(self.mod.colab_run, "upload_tarball",
                                   side_effect=RuntimeError("net down")), \
                 mock.patch.object(self.mod.colab_run, "run_colab", side_effect=fake_run_colab), \
                 mock.patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(RuntimeError):
                    self.mod.main()
            self.assertTrue(any(c[0] == "stop" for c in calls), calls)
            self.assertFalse(any(c[0] == "exec" for c in calls), calls)

    def test_build_infer_cmd_dims_forwarded(self):
        cmd = self.mod.build_infer_cmd(512, "val", 16, 42, 256, 8, 6, 1024)
        self.assertIn("--d-model 256", cmd)
        self.assertIn("--n-heads 8", cmd)
        self.assertIn("--n-layers 6", cmd)
        self.assertIn("--d-ff 1024", cmd)

    def test_bad_gpu_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            argv = ["infer_probe_run.py", "--data-dir", data, "--checkpoint", ckpt,
                    "--split", "val", "--seq-len", "256", "--session", "s",
                    "--gpu", "cpu", "--dry-run"]
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    self.mod.main()

    def test_remote_timeout_must_be_below_exec(self):
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            argv = ["infer_probe_run.py", "--data-dir", data, "--checkpoint", ckpt,
                    "--split", "val", "--seq-len", "256", "--session", "s",
                    "--exec-timeout", "100", "--remote-timeout", "100", "--dry-run"]
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    self.mod.main()

    def test_timeout_partial_stdout_emitted(self):
        # D5: partial remote output must survive a local exec timeout
        calls = []
        def fake_run_colab(auth, argv, timeout=120):
            calls.append(list(argv))
            if argv[0] == "exec":
                raise subprocess.TimeoutExpired(argv, timeout,
                                                output=b"infer_nll: 0.5\n")
            return mock.Mock(returncode=0, stdout="", stderr="")
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            argv = ["infer_probe_run.py", "--data-dir", data, "--checkpoint", ckpt,
                    "--split", "val", "--seq-len", "256", "--session", "s",
                    "--exec-timeout", "45", "--remote-timeout", "30"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(self.mod.colab_run, "ensure_session", return_value=True), \
                 mock.patch.object(self.mod.colab_run, "upload_tarball"), \
                 mock.patch.object(self.mod.colab_run, "run_colab", side_effect=fake_run_colab), \
                 mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
                 mock.patch("sys.stderr", new_callable=io.StringIO):
                code = self.mod.main()
            self.assertEqual(code, 124)
            self.assertIn("infer_nll: 0.5", out.getvalue())
            self.assertTrue(any(c[0] == "stop" for c in calls), calls)

    def test_template_no_smi_samples_exits_3(self):
        # deterministic failing-nvidia-smi stub (not host-PATH dependent)
        r = self._run_template_local("true", with_smi=True, smi_fail=True)
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("no nvidia-smi samples", r.stderr)

    def test_template_stop_join_before_final_sample(self):
        # lead fix: sampler must be stopped+joined BEFORE the final sample
        # (no concurrent nvidia-smi calls / counter races), final sample kept
        tpl = self.mod.RUNNER_TEMPLATE
        i_wait = tpl.index("rc = proc.wait()")
        i_stop = tpl.index("stop.set()")
        i_join = tpl.index("t.join()")
        i_final = tpl.index("# final sample (single-threaded, after join)")
        self.assertLess(i_wait, i_stop)
        self.assertLess(i_stop, i_join)
        self.assertLess(i_join, i_final)

    def test_template_rejects_unsafe_tar_member(self):
        with tempfile.TemporaryDirectory() as d:
            bindir = os.path.join(d, "bin"); os.makedirs(bindir)
            for tool in ("cmake", "g++", "make"):
                p = os.path.join(bindir, tool)
                with open(p, "w") as f:
                    f.write("#!/bin/sh\nexit 0\n")
                os.chmod(p, 0o755)
            src = os.path.join(d, "src.txt")
            with open(src, "w") as f:
                f.write("x")
            tar = os.path.join(d, "evil.tar.gz")
            with tarfile.open(tar, "w:gz") as t:
                t.add(src, arcname="../pwned.txt")  # parent traversal member
            runner = os.path.join(d, "runner.py")
            with open(runner, "w") as f:
                f.write(self.mod.RUNNER_TEMPLATE.format(
                    workdir=os.path.join(d, "w"), tarball=tar, run_cmd="true",
                    smi_interval=0.1, remote_timeout=30))
            env = dict(os.environ)
            env["PATH"] = bindir + ":/usr/bin:/bin"
            r = subprocess.run([sys.executable, runner], capture_output=True,
                               text=True, timeout=60, env=env, cwd=d)
            self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("unsafe tar member", r.stdout + r.stderr)
            self.assertFalse(os.path.exists(os.path.join(d, "pwned.txt")),
                             "traversal member must not be extracted")

    def test_preexisting_session_not_stopped_on_success(self):
        # L1: a session that already existed must NOT be stopped by this run
        calls = []
        def fake_run_colab(auth, argv, timeout=120):
            calls.append(list(argv))
            return mock.Mock(returncode=0, stdout="", stderr="")
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            argv = ["infer_probe_run.py", "--data-dir", data, "--checkpoint", ckpt,
                    "--split", "val", "--seq-len", "256", "--session", "s",
                    "--exec-timeout", "45", "--remote-timeout", "30"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(self.mod.colab_run, "ensure_session", return_value=False), \
                 mock.patch.object(self.mod.colab_run, "upload_tarball"), \
                 mock.patch.object(self.mod.colab_run, "run_colab", side_effect=fake_run_colab), \
                 mock.patch("sys.stdout", new_callable=io.StringIO), \
                 mock.patch("sys.stderr", new_callable=io.StringIO):
                code = self.mod.main()
            self.assertEqual(code, 0)
            self.assertTrue(any(c[0] == "exec" for c in calls), calls)
            self.assertFalse(any(c[0] == "stop" for c in calls), calls)

    def test_preexisting_session_not_stopped_on_upload_failure(self):
        # L1 + residual: upload fails on a PRE-EXISTING session -> error propagates
        # but no stop (this run did not create it)
        calls = []
        def fake_run_colab(auth, argv, timeout=120):
            calls.append(list(argv))
            return mock.Mock(returncode=0, stdout="", stderr="")
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            argv = ["infer_probe_run.py", "--data-dir", data, "--checkpoint", ckpt,
                    "--split", "val", "--seq-len", "256", "--session", "s",
                    "--exec-timeout", "45", "--remote-timeout", "30"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(self.mod.colab_run, "ensure_session", return_value=False), \
                 mock.patch.object(self.mod.colab_run, "upload_tarball",
                                   side_effect=RuntimeError("net down")), \
                 mock.patch.object(self.mod.colab_run, "run_colab", side_effect=fake_run_colab), \
                 mock.patch("sys.stdout", new_callable=io.StringIO), \
                 mock.patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(RuntimeError):
                    self.mod.main()
            self.assertFalse(any(c[0] == "stop" for c in calls), calls)

if __name__ == "__main__":
    unittest.main()
