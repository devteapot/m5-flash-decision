#!/usr/bin/env python3
"""tools/test_causal_attn_probe_run.py — hermetic CPU tests for the opt-in
test-only WS-A causal-attention device probe Colab path (seat
pod-nl1-causal-probe, base ddd784b71e9df6d966daf806d75df11712793a11).

No GPU, no CUDA compiler required, no provider, no colab CLI, no OD/PMC/
external data, no pool submit. Run from the repo root:
    python3 tools/test_causal_attn_probe_run.py -v

Covers:
  1. Parser/dispatch: the base colab_run.py (git show ddd784b:colab_run.py)
     rejects --causal-attn-probe; the new parser accepts it (default off);
     main() dispatches to the delegate ONLY when the flag is present, before
     validate_args, and default argv never reaches the delegate.
  2. Default-runner-unchanged proofs against the BASE colab_run.py:
     FILE_PATHS, RUNNER_TEMPLATE, build_run_command across an argv matrix,
     make_tarball namelists, and validate_args accept/reject behavior are
     identical.
  3. Probe delegate validation: T4/sm75 only, time budget required, all
     train/infer/other-mode flags rejected, --train-args rejected.
  4. Exact build/run argv: cmake configure for sm_75, build of the existing
     causal_attn_device_probe target, run of ./build/causal_attn_device_probe;
     no shell anywhere; the rendered VM runner is valid Python.
  5. No-data/no-checkpoint probe tarball: exactly FILE_PATHS even when data/
     and checkpoint.bin exist locally; fail-closed on a missing ship-list
     file.
  6. VM runner executed hermetically with stub build tools: extraction,
     toolchain fail-closed, exact step argv order, marker streaming, and
     step-failure abort.
  7. Delegate main() with a mocked colab CLI: marker-present success, missing
     marker fail-closed (incl. host-sim marker not counting), build/run
     failure nonzero, single-attempt upload (no retry), session stop on every
     path (unless --keep-session), validation error before any colab call.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
BASE = "ddd784b71e9df6d966daf806d75df11712793a11"
DELEGATE_PATH = REPO / "tools" / "causal_attn_probe_run.py"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _run(argv, **kw):
    return subprocess.run(argv, capture_output=True, text=True, timeout=300,
                          **kw)


class ParserDispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new = load_module("cap_colab_new", REPO / "colab_run.py")
        with tempfile.TemporaryDirectory(prefix="cap-base-") as tmp:
            base_src = subprocess.run(
                ["git", "-C", str(REPO), "show", f"{BASE}:colab_run.py"],
                capture_output=True, text=True, timeout=60)
            assert base_src.returncode == 0, base_src.stderr
            base_path = Path(tmp) / "colab_run_base.py"
            base_path.write_text(base_src.stdout)
            cls.base = load_module("cap_colab_base", base_path)

    def test_flag_is_new_and_opt_in(self):
        with self.assertRaises(SystemExit):
            self.base.build_parser().parse_args(["--causal-attn-probe"])
        args = self.new.build_parser().parse_args(
            ["--gpu", "T4", "--time-budget", "60"])
        self.assertFalse(args.causal_attn_probe)
        args = self.new.build_parser().parse_args(
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "60"])
        self.assertTrue(args.causal_attn_probe)

    def test_dispatch_is_flag_gated_and_precedes_validate_args(self):
        fake = types.ModuleType("causal_attn_probe_run")
        captured = {}

        def fake_main(args):
            captured["args"] = args
            return 37

        fake.main = fake_main
        # flag present -> delegate dispatched (even where validate_args would
        # reject, e.g. --gpu cpu: the delegate owns probe-mode validation)
        for argv in (["colab_run.py", "--causal-attn-probe", "--gpu", "T4",
                      "--time-budget", "60"],
                     ["colab_run.py", "--causal-attn-probe", "--gpu", "cpu",
                      "--time-budget", "60"]):
            with self.subTest(argv=argv):
                captured.clear()
                with mock.patch.object(sys, "argv", argv), \
                        mock.patch.dict(sys.modules,
                                        {"causal_attn_probe_run": fake}):
                    with self.assertRaises(SystemExit) as ctx:
                        self.new.main()
                    self.assertEqual(ctx.exception.code, 37)
                    self.assertTrue(captured["args"].causal_attn_probe)
        # default argv (no flag) never reaches the delegate
        captured.clear()
        argv_default = ["colab_run.py", "--gpu", "cpu", "--time-budget", "60"]
        with mock.patch.object(sys, "argv", argv_default), \
                mock.patch.dict(sys.modules, {"causal_attn_probe_run": fake}):
            with self.assertRaises(SystemExit) as ctx:
                self.new.main()
            self.assertEqual(ctx.exception.code, 2)
            self.assertEqual(captured, {})

    def test_combined_fullcorpus_dispatch_and_build_order(self):
        fake_stage = types.ModuleType("nl1_fullcorpus_stage_run")
        fake_causal = types.ModuleType("causal_attn_probe_run")
        captured = {"stage": 0, "causal": 0}

        def stage_main(args):
            captured["stage"] += 1
            return 38

        def causal_main(args):
            captured["causal"] += 1
            return 37

        fake_stage.main = stage_main
        fake_causal.main = causal_main
        argv = ["colab_run.py", "--lm-full-corpus-stage", "/tmp/pack",
                "--causal-attn-probe", "--gpu", "T4", "--time-budget", "60",
                "--max-steps", "50", "--train-args",
                "--lm-mode 1 --lm-sanity-probe 1"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.dict(sys.modules, {"nl1_fullcorpus_stage_run": fake_stage,
                                               "causal_attn_probe_run": fake_causal}):
            with self.assertRaises(SystemExit) as ctx:
                self.new.main()
        self.assertEqual(ctx.exception.code, 38)
        self.assertEqual(captured, {"stage": 1, "causal": 0})

        args = self.new.build_parser().parse_args(argv[1:])
        command = self.new.build_run_command(args)
        self.assertIn("cmake --build build --target causal_attn_device_probe", command)
        self.assertLess(command.index("./build/causal_attn_device_probe"),
                        command.index("./build/train"))
        standalone = self.new.build_parser().parse_args(
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "60"])
        self.assertNotIn("causal_attn_device_probe",
                         self.new.build_run_command(standalone))


class DefaultRunnerUnchangedTest(unittest.TestCase):
    """Default colab_run.py behavior is identical to the base commit."""

    @classmethod
    def setUpClass(cls):
        cls.new = load_module("cap_colab_new2", REPO / "colab_run.py")
        with tempfile.TemporaryDirectory(prefix="cap-base2-") as tmp:
            base_src = subprocess.run(
                ["git", "-C", str(REPO), "show", f"{BASE}:colab_run.py"],
                capture_output=True, text=True, timeout=60)
            assert base_src.returncode == 0, base_src.stderr
            base_path = Path(tmp) / "colab_run_base.py"
            base_path.write_text(base_src.stdout)
            cls.base = load_module("cap_colab_base2", base_path)
        cls.base.REPO_ROOT = str(REPO)

    def _parse(self, module, argv):
        return module.build_parser().parse_args(argv)

    def test_file_paths_and_template_identical(self):
        # FILE_PATHS gained exactly the pod-eval-colab lm-gold-eval ship-list
        # bug fix (src/lm_emit.h + src/lm_gold_eval.cpp, mirroring the
        # modal_run.py SEND_FILES fix at 9700b8d: model.cu has included
        # lm_emit.h since 2619cac, so remote builds at >=2619cac would
        # otherwise fail); nothing else may differ.
        self.assertEqual(set(self.new.FILE_PATHS) - set(self.base.FILE_PATHS),
                         {"src/lm_emit.h", "src/lm_gold_eval.cpp"})
        self.assertEqual(set(self.base.FILE_PATHS) - set(self.new.FILE_PATHS),
                         set())
        self.assertEqual(self.base.RUNNER_TEMPLATE, self.new.RUNNER_TEMPLATE)
        self.assertEqual(self.base.REMOTE_WORKDIR, self.new.REMOTE_WORKDIR)
        self.assertEqual(self.base.REMOTE_TARBALL, self.new.REMOTE_TARBALL)

    def test_build_run_command_identical_across_argv_matrix(self):
        matrix = [
            ["--gpu", "T4", "--time-budget", "7200", "--max-steps", "38400",
             "--seed", "42"],
            ["--gpu", "T4", "--time-budget", "600", "--build-only"],
            ["--gpu", "L4", "--time-budget", "600", "--infer", "--split",
             "odreal", "--num-examples", "0", "--seq-len", "1024"],
            ["--gpu", "T4", "--time-budget", "600", "--infer", "--eval-only",
             "--strict-seq-len", "--role-row-fallback", "--a1-pool",
             "--compute-dtype", "bf16"],
            ["--gpu", "T4", "--time-budget", "600", "--strict-seq-len",
             "--a1-pool", "--compute-dtype", "fp32", "--train-args",
             "--foo bar", "--max-steps", "50"],
            ["--gpu", "A100", "--time-budget", "300", "--batch-size", "8",
             "--seq-len", "128", "--d-model", "64", "--n-heads", "2",
             "--n-layers", "2", "--d-ff", "256", "--lr", "1e-3"],
        ]
        for argv in matrix:
            with self.subTest(argv=argv):
                a_base = self._parse(self.base, argv)
                a_new = self._parse(self.new, argv)
                self.assertEqual(self.base.build_run_command(a_base),
                                 self.new.build_run_command(a_new))

    def test_make_tarball_namelists_identical(self):
        with tempfile.TemporaryDirectory(prefix="cap-tar-") as tmp:
            t_base = Path(tmp) / "base.tar.gz"
            t_new = Path(tmp) / "new.tar.gz"
            self.base.make_tarball(str(t_base))
            self.new.make_tarball(str(t_new))
            with tarfile.open(t_base) as tf:
                names_base = sorted(tf.getnames())
            with tarfile.open(t_new) as tf:
                names_new = sorted(tf.getnames())
            # only the intended lm-gold-eval ship-list fix files may differ
            # (see test_file_paths_and_template_identical)
            self.assertEqual(set(names_new) - set(names_base),
                             {"src/lm_emit.h", "src/lm_gold_eval.cpp"})
            self.assertEqual(set(names_base) - set(names_new), set())

    def test_validate_args_behavior_identical(self):
        cases = [
            ["--gpu", "T4", "--time-budget", "600"],
            ["--gpu", "T4"],                      # no time budget
            ["--gpu", "cpu", "--time-budget", "600"],
            ["--gpu", "T4", "--time-budget", "0"],
            ["--gpu", "T4", "--time-budget", "-5"],
            ["--gpu", "T4", "--build-only"],
            ["--gpu", "T4", "--build-only", "--checkpoint-out", "x"],
            ["--gpu", "T4", "--time-budget", "600", "--infer",
             "--build-only"],
            ["--gpu", "T4", "--time-budget", "600", "--infer"],
            ["--gpu", "T4", "--time-budget", "600", "--eval-only"],
            ["--gpu", "T4", "--time-budget", "600", "--role-row-fallback"],
            ["--gpu", "T4", "--time-budget", "600", "--infer",
             "--checkpoint-out", "x"],
            ["--gpu", "T4", "--time-budget", "600", "--compute-dtype", "bf16",
             "--train-args", "--compute-dtype fp32"],
        ]

        def verdict(module, argv):
            parser = module.build_parser()
            args = parser.parse_args(argv)
            try:
                module.validate_args(parser, args)
                return (True, 0)
            except SystemExit as e:
                return (False, e.code)

        for argv in cases:
            with self.subTest(argv=argv):
                self.assertEqual(verdict(self.base, argv),
                                 verdict(self.new, argv))


class ProbeDelegateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.colab_run = load_module("cap_colab_d", REPO / "colab_run.py")
        cls.delegate = load_module("cap_delegate_d", DELEGATE_PATH)

    def _args(self, argv):
        return self.colab_run.build_parser().parse_args(argv)

    def test_probe_mode_validation(self):
        d = self.delegate
        ok = ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600"]
        self.assertIsNone(d.validate_probe_args(self._args(ok)))
        bad_cases = [
            ["--causal-attn-probe", "--gpu", "L4", "--time-budget", "600"],
            ["--causal-attn-probe", "--gpu", "T4"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "0"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--infer"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--build-only"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--train-args", "--rm -rf /"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--checkpoint-out", "y"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--eval-only"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--strict-seq-len"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--a1-pool"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--role-row-fallback"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--compute-dtype", "bf16"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--lm-device-probe"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--probe-out", "/tmp/x"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--lm-full-corpus-stage", "/tmp/x"],
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--stage-manifest-only", "/tmp/y"],
        ]
        for argv in bad_cases:
            with self.subTest(argv=argv):
                self.assertIsNotNone(d.validate_probe_args(self._args(argv)))

    def test_build_steps_are_exact_argv_no_shell(self):
        steps = self.delegate.probe_build_steps(8)
        self.assertEqual(len(steps), 3)
        for step in steps:
            self.assertIsInstance(step, list)
            joined = " ".join(step)
            self.assertNotIn("bash", joined)
            self.assertNotIn(";", joined)
            self.assertNotIn("&&", joined)
            self.assertNotIn("|", joined)
            self.assertNotIn("$(", joined)
        self.assertEqual(steps[0], ["cmake", "-B", "build", "-S", ".",
                                    "-DCMAKE_BUILD_TYPE=Release",
                                    "-DCMAKE_CUDA_ARCHITECTURES=75"])
        self.assertEqual(steps[1], ["cmake", "--build", "build", "--target",
                                    "causal_attn_device_probe", "-j", "8"])
        self.assertEqual(steps[2], ["./build/causal_attn_device_probe"])

    def test_vm_runner_source_has_no_shell(self):
        src = self.delegate.build_vm_runner_source()
        self.assertNotIn("shell=True", src)
        self.assertNotIn("bash -c", src)
        self.assertNotIn("os.system", src)
        self.assertIn("subprocess.run(step", src)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=75", src)
        self.assertIn("causal_attn_device_probe", src)
        self.assertIn(self.delegate.VM_JOBS_TOKEN, src)
        compile(src, "probe_vm_runner.py", "exec")  # valid python

    def test_probe_tarball_no_data_no_checkpoint_fail_closed(self):
        """Probe tarball == FILE_PATHS exactly, even with data/+checkpoint
        present locally; missing ship-list file fails closed."""
        d = self.delegate
        with tempfile.TemporaryDirectory(prefix="cap-probe-tar-") as tmp:
            root = Path(tmp) / "repo"
            for rel in self.colab_run.FILE_PATHS:
                src = REPO / rel
                self.assertTrue(src.is_file(), f"missing {rel}")
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            # decoys that must NOT be shipped
            (root / "data").mkdir()
            (root / "data" / "evil.bin").write_bytes(b"od-pmc-data")
            (root / "checkpoint.bin").write_bytes(b"quarantined")
            (root / "quarantined_artifact.bin").write_bytes(b"q")
            out = Path(tmp) / "probe.tar.gz"
            with mock.patch.object(d, "REPO_ROOT", str(root)):
                n = d.make_probe_tarball(str(out))
                self.assertEqual(n, len(self.colab_run.FILE_PATHS))
                with tarfile.open(out) as tf:
                    names = sorted(tf.getnames())
                self.assertEqual(names, sorted(self.colab_run.FILE_PATHS))
                self.assertFalse(any(x.startswith("data/") for x in names))
                self.assertNotIn("checkpoint.bin", names)
                self.assertNotIn("quarantined_artifact.bin", names)
                # fail-closed on a missing ship-list file
                (root / "src" / "model.cu").unlink()
                with self.assertRaises(SystemExit):
                    d.make_probe_tarball(str(Path(tmp) / "probe2.tar.gz"))


class VMRunnerExecutionTest(unittest.TestCase):
    """Execute the rendered VM runner hermetically with stub build tools."""

    @classmethod
    def setUpClass(cls):
        cls.colab_run = load_module("cap_colab_v", REPO / "colab_run.py")
        cls.delegate = load_module("cap_delegate_v", DELEGATE_PATH)

    def _render(self, workdir, tarball):
        # patch the colab_run module object the DELEGATE actually imported
        with mock.patch.object(self.delegate.colab_run, "REMOTE_WORKDIR",
                               str(workdir)), \
                mock.patch.object(self.delegate.colab_run, "REMOTE_TARBALL",
                                  str(tarball)):
            return self.delegate.build_vm_runner_source()

    def _stub_tools(self, bindir, log_path, probe_src_path):
        """Stub cmake/nvcc/g++/make; the cmake --build stub installs the
        probe binary script at build/causal_attn_device_probe."""
        bindir.mkdir(parents=True, exist_ok=True)
        common = ("#!/bin/bash\n"
                  f"echo \"$(basename $0) $@\" >> {log_path}\n")
        for tool in ("g++", "make"):
            p = bindir / tool
            p.write_text(common + "exit 0\n")
            p.chmod(0o755)
        nvcc = bindir / "nvcc"
        nvcc.write_text(common +
                        "echo 'Cuda compilation tools, release 12.9, V12.9.86'\n"
                        "exit 0\n")
        nvcc.chmod(0o755)
        cmake = bindir / "cmake"
        cmake.write_text(
            common +
            "if [[ \"$*\" == *\"--build\"* ]]; then\n"
            "  mkdir -p build\n"
            f"  cp {probe_src_path} build/causal_attn_device_probe\n"
            "  chmod +x build/causal_attn_device_probe\n"
            "fi\n"
            "exit 0\n")
        cmake.chmod(0o755)

    def _execute(self, tmp, probe_script, with_nvcc=True):
        """Render + run the VM runner with stub tools; returns (rc, stdout,
        argv_log_lines)."""
        workdir = Path(tmp) / "workdir"
        tarball = Path(tmp) / "probe.tar.gz"
        self.delegate.make_probe_tarball(str(tarball))
        runner = Path(tmp) / "runner.py"
        runner.write_text(self._render(workdir, tarball))
        probe_src = Path(tmp) / "probe_bin.sh"
        probe_src.write_text("#!/bin/bash\n" + probe_script)
        probe_src.chmod(0o755)
        bindir = Path(tmp) / "bin"
        log = Path(tmp) / "argv.log"
        self._stub_tools(bindir, log, probe_src)
        if not with_nvcc:
            (bindir / "nvcc").unlink()
        env = dict(os.environ)
        env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
        r = _run([sys.executable, str(runner)], env=env, cwd=str(tmp))
        lines = log.read_text().splitlines() if log.exists() else []
        return r.returncode, r.stdout + r.stderr, lines

    def test_runner_success_streams_marker_and_exact_argv(self):
        with tempfile.TemporaryDirectory(prefix="cap-vm-ok-") as tmp:
            rc, out, log = self._execute(
                tmp,
                "echo 'causal_attn_device_probe: DEVICE mode'\n"
                "echo 'CAUSAL_ATTN_DEVICE_PROBE_OK checks=45028'\n")
            self.assertEqual(rc, 0, out)
            self.assertIn("CAUSAL_ATTN_DEVICE_PROBE_OK checks=45028", out)
            self.assertIn("extracted probe package to", out)
            # extracted tarball contents present in the workdir
            self.assertTrue((Path(tmp) / "workdir" / "CMakeLists.txt").is_file())
            self.assertTrue((Path(tmp) / "workdir" / "src" / "model.cu").is_file())
            # exact step argv order: nvcc --version probe, configure, build
            # (the run step executes the stub binary, which does not log)
            self.assertEqual(len(log), 3, log)
            self.assertIn("nvcc --version", log[0])
            self.assertIn("cmake -B build -S . -DCMAKE_BUILD_TYPE=Release "
                          "-DCMAKE_CUDA_ARCHITECTURES=75", log[1])
            self.assertIn("cmake --build build --target "
                          "causal_attn_device_probe -j", log[2])
            jobs = log[2].rsplit("-j", 1)[1].strip()
            self.assertTrue(jobs.isdigit() and int(jobs) >= 1, log[2])

    def test_runner_probe_failure_aborts_nonzero(self):
        with tempfile.TemporaryDirectory(prefix="cap-vm-fail-") as tmp:
            rc, out, log = self._execute(
                tmp,
                "echo 'CAUSAL_ATTN_PROBE_FAIL: future mass nonzero' >&2\n"
                "exit 1\n")
            self.assertEqual(rc, 1, out)
            self.assertIn("=== PROBE STEP FAILED rc=1", out)
            self.assertNotIn("CAUSAL_ATTN_DEVICE_PROBE_OK", out)

    def test_runner_configure_failure_aborts_before_build(self):
        with tempfile.TemporaryDirectory(prefix="cap-vm-cfg-") as tmp:
            # cmake stub that fails on the configure step
            workdir = Path(tmp) / "workdir"
            tarball = Path(tmp) / "probe.tar.gz"
            self.delegate.make_probe_tarball(str(tarball))
            runner = Path(tmp) / "runner.py"
            runner.write_text(self._render(workdir, tarball))
            bindir = Path(tmp) / "bin"
            bindir.mkdir()
            log = Path(tmp) / "argv.log"
            for tool in ("nvcc", "g++", "make"):
                p = bindir / tool
                p.write_text("#!/bin/bash\nexit 0\n")
                p.chmod(0o755)
            cmake = bindir / "cmake"
            cmake.write_text(
                "#!/bin/bash\n"
                f"echo \"cmake $@\" >> {log}\n"
                "exit 3\n")
            cmake.chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
            r = _run([sys.executable, str(runner)], env=env, cwd=str(tmp))
            self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
            self.assertIn("=== PROBE STEP FAILED rc=3", r.stdout + r.stderr)
            lines = log.read_text().splitlines()
            self.assertEqual(len(lines), 1, lines)  # build never ran

    def test_runner_toolchain_missing_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="cap-vm-tool-") as tmp:
            # no nvcc stub and no real nvcc on PATH -> toolchain error
            rc, out, log = self._execute(tmp, "exit 0\n", with_nvcc=False)
            self.assertEqual(rc, 1, out)
            self.assertIn("PROBE_TOOLCHAIN_ERROR=nvcc", out)


class DelegateMainTest(unittest.TestCase):
    """Delegate main() with a mocked colab CLI (hermetic, no provider)."""

    @classmethod
    def setUpClass(cls):
        cls.colab_run = load_module("cap_colab_m", REPO / "colab_run.py")
        cls.delegate = load_module("cap_delegate_m", DELEGATE_PATH)

    def _args(self, *extra):
        return self.colab_run.build_parser().parse_args(
            ["--causal-attn-probe", "--gpu", "T4", "--time-budget", "600",
             "--session", "cap-test", *extra])

    class _FakeColab:
        def __init__(self, exec_rc=0, exec_stdout="", upload_rc=0):
            self.calls = []
            self.exec_rc = exec_rc
            self.exec_stdout = exec_stdout
            self.upload_rc = upload_rc

        def __call__(self, auth, argv, timeout=120):
            self.calls.append(list(argv))
            rc, stdout = 0, ""
            if argv[0] == "status":
                stdout = "session active"
            elif argv[0] == "upload":
                rc = self.upload_rc
            elif argv[0] == "exec":
                rc, stdout = self.exec_rc, self.exec_stdout
            elif argv[0] == "stop":
                stdout = "stopped"
            return types.SimpleNamespace(returncode=rc, stdout=stdout,
                                         stderr="")

    def _run_main(self, args, fake):
        buf = io.StringIO()
        with mock.patch.object(self.delegate.colab_run, "run_colab", fake), \
                contextlib.redirect_stdout(buf), \
                contextlib.redirect_stderr(buf):
            rc = self.delegate.main(args)
        return rc, buf.getvalue()

    def _kinds(self, fake):
        return [c[0] for c in fake.calls]

    def test_success_requires_and_streams_marker_then_stops_session(self):
        fake = self._FakeColab(
            exec_rc=0,
            exec_stdout="causal_attn_device_probe: DEVICE mode\n"
                        "CAUSAL_ATTN_DEVICE_PROBE_OK checks=45028\n")
        rc, out = self._run_main(self._args(), fake)
        self.assertEqual(rc, 0, out)
        self.assertIn("CAUSAL_ATTN_PROBE_RUN_OK", out)
        self.assertEqual(self._kinds(fake),
                         ["status", "upload", "exec", "stop"])
        # single-attempt upload: exactly one upload call, no retry
        self.assertEqual(self._kinds(fake).count("upload"), 1)

    def test_missing_marker_fails_closed_even_on_rc0(self):
        for stdout in ("CAUSAL_ATTN_PROBE_HOST_SIM_OK checks=45028\n",
                       "remote run exited 0 with no marker at all\n"):
            with self.subTest(stdout=stdout):
                fake = self._FakeColab(exec_rc=0, exec_stdout=stdout)
                rc, out = self._run_main(self._args(), fake)
                self.assertEqual(rc, 1, out)
                self.assertIn("fail closed", out)
                self.assertEqual(self._kinds(fake),
                                 ["status", "upload", "exec", "stop"])

    def test_build_or_run_failure_returns_nonzero_and_stops(self):
        fake = self._FakeColab(
            exec_rc=3,
            exec_stdout="=== PROBE STEP FAILED rc=3: cmake --build ... ===\n")
        rc, out = self._run_main(self._args(), fake)
        self.assertEqual(rc, 3, out)
        self.assertEqual(self._kinds(fake), ["status", "upload", "exec",
                                             "stop"])

    def test_upload_failure_single_attempt_no_retry(self):
        fake = self._FakeColab(upload_rc=1)
        rc, out = self._run_main(self._args(), fake)
        self.assertEqual(rc, 1, out)
        kinds = self._kinds(fake)
        self.assertEqual(kinds.count("upload"), 1, kinds)  # no retry
        self.assertNotIn("exec", kinds)
        self.assertEqual(kinds[-1], "stop")  # session still stopped

    def test_keep_session_skips_stop(self):
        fake = self._FakeColab(
            exec_rc=0,
            exec_stdout="CAUSAL_ATTN_DEVICE_PROBE_OK checks=45028\n")
        rc, out = self._run_main(self._args("--keep-session"), fake)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("stop", self._kinds(fake))

    def test_validation_error_before_any_colab_call(self):
        args = self.colab_run.build_parser().parse_args(
            ["--causal-attn-probe", "--gpu", "L4", "--time-budget", "600"])
        fake = self._FakeColab()
        rc, out = self._run_main(args, fake)
        self.assertEqual(rc, 2, out)
        self.assertEqual(fake.calls, [])

    def test_tmpdir_cleaned_up(self):
        before = set(Path(tempfile.gettempdir()).glob("causal_probe_run_*"))
        fake = self._FakeColab(
            exec_rc=0,
            exec_stdout="CAUSAL_ATTN_DEVICE_PROBE_OK checks=1\n")
        rc, _ = self._run_main(self._args(), fake)
        self.assertEqual(rc, 0)
        after = set(Path(tempfile.gettempdir()).glob("causal_probe_run_*"))
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
