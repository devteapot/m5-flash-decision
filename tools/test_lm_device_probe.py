#!/usr/bin/env python3
"""tools/test_lm_device_probe.py — hermetic CPU tests for the test-only NL1 LM
device probe package (seat pod-nl1-lm-probe-prep, base 142a908...).

No GPU, no CUDA compiler required, no provider, no colab CLI, no OD/PMC/
external data. Run from the repo root:
    python3 tools/test_lm_device_probe.py -v

Covers:
  1. Host-sim builds of the REAL probe host TU (tools/lm_device_probe_host.cpp
     with -DLM_PROBE_HOST_SIM: the device phase replaced by the pinned host
     simulation of the device reduction orders — NOT device execution) under
     g++, clang++, and ASan+UBSan: full harness run (fixture -> artifact ->
     read-back -> lm_head::reference -> compare -> markers), determinism
     (identical artifact SHA256 across runs and compilers), the --sim-tamper
     fail-closed proof, and usage exit codes.
  2. Device-mode argv/fail paths of the same host TU linked with a test stub
     device entry (no CUDA): LM_PROBE_MODE=device, --sim-tamper rejected,
     nonzero exit on device-phase failure and on comparison failure, and the
     device LM_DEVICE_PROBE_PASS marker never printed spuriously.
  3. Probe ship-list coverage: every quoted include of the probe tarball set
     (colab_run.FILE_PATHS + PROBE_FILE_PATHS) resolves inside the set.
  4. Default-runner-unchanged proofs against the BASE colab_run.py (loaded
     from git show 142a908...:colab_run.py): FILE_PATHS, RUNNER_TEMPLATE,
     build_run_command across an argv matrix, make_tarball namelists, and
     validate_args accept/reject behavior are identical; the base parser
     rejects --lm-device-probe; default tarballs contain no probe files;
     default main() never reaches the delegate (flag-gated dispatch).
  5. Probe delegate behavior: probe-mode validation, exact argv build steps
     (no shell), VM runner source (no shell=True / bash -c), marker parsing,
     artifact verification (size/sha256/0600), and probe tarball contents.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
BASE = "142a908282753beca60e74be446b4606c334c748"
HOST_SRC = REPO / "tools" / "lm_device_probe_host.cpp"
PROBE_CU = REPO / "tools" / "lm_device_probe.cu"
COMMON_H = REPO / "tools" / "lm_device_probe_common.h"

CASE_NAMES = ["varied_p41", "chunk_plus1_p33", "chunk_exact_p32", "minimal_p1"]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _cxx():
    return os.environ.get("CXX", "g++")


def _run(argv, **kw):
    return subprocess.run(argv, capture_output=True, text=True, timeout=300, **kw)


def _build_sim(out: Path, prefix, extra=()):
    cmd = list(prefix) + ["-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
                          "-I", str(REPO), "-DLM_PROBE_HOST_SIM",
                          *extra, str(HOST_SRC), "-o", str(out)]
    return _run(cmd)


class HostSimBuildRunTest(unittest.TestCase):
    """Full harness on CPU via the pinned host simulation (NOT device exec)."""

    def _builds(self):
        cxx = _cxx()
        builds = [("plain-" + Path(cxx).name, [cxx], ())]
        clang = shutil.which("clang++")
        if clang and Path(clang).name != Path(cxx).name:
            builds.append(("plain-clang++", [clang], ()))
        san_cxx = clang or cxx
        builds.append(("asan-ubsan-" + Path(san_cxx).name, [san_cxx],
                       ("-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                        "-fno-sanitize-recover=all", "-g")))
        return builds

    def test_host_sim_full_harness(self):
        shas = {}
        for tag, prefix, extra in self._builds():
            with self.subTest(build=tag), tempfile.TemporaryDirectory(
                    prefix="lm-probe-sim-") as tmp:
                exe = Path(tmp) / "probe_sim"
                built = _build_sim(exe, prefix, extra)
                self.assertEqual(built.returncode, 0,
                                 tag + ": " + built.stdout + built.stderr)
                env = dict(os.environ)
                if extra:
                    env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
                    env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
                art = Path(tmp) / "out" / "results.bin"
                run = _run([str(exe), "--artifact", str(art)], env=env)
                self.assertEqual(run.returncode, 0,
                                 tag + ": " + run.stdout + run.stderr)
                self.assertIn("LM_PROBE_MODE=host_sim", run.stdout)
                self.assertIn("NOT device execution", run.stdout)
                self.assertIn("LM_DEVICE_PROBE_HOST_SIM_PASS", run.stdout)
                self.assertNotIn("LM_DEVICE_PROBE_PASS ", run.stdout)
                for name in CASE_NAMES:
                    self.assertIn(f"name={name} ", run.stdout)
                    self.assertIn(f"name={name} ", run.stdout)
                self.assertIn("status=PASS", run.stdout)
                self.assertIn("LM_PROBE_ARTIFACT ", run.stdout)
                self.assertTrue(art.is_file())
                self.assertGreater(art.stat().st_size, 0)
                shas[tag] = hashlib.sha256(art.read_bytes()).hexdigest()
                # determinism: a second run yields the identical artifact
                art2 = Path(tmp) / "out" / "results2.bin"
                run2 = _run([str(exe), "--artifact", str(art2)], env=env)
                self.assertEqual(run2.returncode, 0)
                self.assertEqual(shas[tag],
                                 hashlib.sha256(art2.read_bytes()).hexdigest())
                # fail-closed proof: deliberate perturbation must fail nonzero
                bad = _run([str(exe), "--artifact", str(Path(tmp) / "t.bin"),
                            "--sim-tamper"], env=env)
                self.assertEqual(bad.returncode, 1, bad.stdout + bad.stderr)
                self.assertIn("LM_DEVICE_PROBE_FAIL", bad.stdout)
                self.assertNotIn("LM_DEVICE_PROBE_HOST_SIM_PASS", bad.stdout)
                # usage exit codes
                self.assertEqual(_run([str(exe)]).returncode, 2)
                self.assertEqual(_run([str(exe), "--bogus"]).returncode, 2)
        # cross-compiler determinism: identical artifact bytes everywhere
        self.assertEqual(len(set(shas.values())), 1,
                         f"artifact SHA256 differs across builds: {shas}")


class DeviceModeArgvTest(unittest.TestCase):
    """Device-mode argv/fail paths of the host TU + a stub device entry."""

    STUB_FAIL = (
        '#include "tools/lm_device_probe_common.h"\n'
        "namespace lm_probe {\n"
        "bool run_device_case(const CaseInputs&, DeviceOutputs&, std::string* err) {\n"
        "    if (err) *err = \"stub device failure\";\n"
        "    return false;\n"
        "}\n"
        "}  // namespace lm_probe\n")
    STUB_ZERO = (
        '#include "tools/lm_device_probe_common.h"\n'
        "namespace lm_probe {\n"
        "bool run_device_case(const CaseInputs& in, DeviceOutputs& out, std::string*) {\n"
        "    out.loss_sum = 0.0f;\n"
        "    out.predicted = in.P;\n"
        "    out.dW.assign((size_t)in.d * in.V, 0.0f);\n"
        "    out.dH.assign((size_t)in.B * in.T * in.d, 0.0f);\n"
        "    return true;\n"
        "}\n"
        "}  // namespace lm_probe\n")

    def _build_device_mode(self, tmp: Path, stub_src: str) -> Path:
        tmp.mkdir(parents=True, exist_ok=True)
        stub = tmp / "stub.cpp"
        stub.write_text(stub_src)
        exe = tmp / "probe_device_mode"
        cmd = [_cxx(), "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
               "-I", str(REPO), "-I", str(tmp), str(HOST_SRC), str(stub),
               "-o", str(exe)]
        built = _run(cmd)
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        return exe

    def test_device_mode_argv_and_fail_paths(self):
        with tempfile.TemporaryDirectory(prefix="lm-probe-dev-") as tmpd:
            tmp = Path(tmpd)
            exe_fail = self._build_device_mode(tmp / "a", self.STUB_FAIL)
            exe_zero = self._build_device_mode(tmp / "b", self.STUB_ZERO)
            # mode line + --sim-tamper rejected in device mode + usage codes
            r = _run([str(exe_fail), "--artifact", str(tmp / "x.bin")])
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("LM_PROBE_MODE=device", r.stdout)
            self.assertIn("LM_DEVICE_PROBE_FAIL", r.stdout)
            self.assertIn("phase=device", r.stdout)
            self.assertNotIn("LM_DEVICE_PROBE_PASS", r.stdout)
            self.assertEqual(_run([str(exe_fail), "--sim-tamper"]).returncode, 2)
            self.assertEqual(_run([str(exe_fail)]).returncode, 2)
            self.assertEqual(_run([str(exe_fail), "--bogus"]).returncode, 2)
            # stub "succeeds" with zeroed outputs -> comparison must fail closed
            r = _run([str(exe_zero), "--artifact", str(tmp / "z.bin")])
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("LM_PROBE_MODE=device", r.stdout)
            self.assertIn("LM_DEVICE_PROBE_FAIL", r.stdout)
            self.assertNotIn("LM_DEVICE_PROBE_PASS ", r.stdout)
            self.assertTrue((tmp / "z.bin").is_file())  # artifact still written


class ProbeShipListTest(unittest.TestCase):
    """Every quoted include of the probe tarball set resolves inside it."""

    def _check(self, shipped, label):
        shipped_set = set(shipped)
        missing = []
        for rel in shipped:
            path = REPO / rel
            if not path.exists() or path.suffix not in (".cpp", ".cu", ".h"):
                continue
            for m in re.finditer(r'#include\s+"([^"]+)"', path.read_text()):
                inc = m.group(1)
                candidates = [path.parent / inc, REPO / inc, REPO / "src" / inc]
                resolved = next((c for c in candidates if c.exists()), None)
                if resolved is None:
                    continue  # system or generated header
                rel_resolved = resolved.relative_to(REPO).as_posix()
                if rel_resolved not in shipped_set:
                    missing.append(f"{rel} includes {inc} -> {rel_resolved} "
                                   f"not in ship list")
        self.assertEqual(missing, [], f"{label} ship-list gaps: {missing}")

    def test_probe_tarball_covers_quoted_includes(self):
        colab_run = load_module("probe_colab", REPO / "colab_run.py")
        delegate = load_module("probe_delegate",
                               REPO / "tools" / "lm_device_probe_run.py")
        shipped = list(colab_run.FILE_PATHS) + list(delegate.PROBE_FILE_PATHS)
        for rel in delegate.PROBE_FILE_PATHS:
            self.assertTrue((REPO / rel).is_file(), f"missing {rel}")
        self._check(shipped, "probe tarball")


class DefaultRunnerUnchangedTest(unittest.TestCase):
    """Default colab_run.py behavior is identical to the base commit."""

    @classmethod
    def setUpClass(cls):
        cls.new = load_module("probe_colab_new", REPO / "colab_run.py")
        with tempfile.TemporaryDirectory(prefix="lm-probe-base-") as tmp:
            base_src = subprocess.run(
                ["git", "-C", str(REPO), "show", f"{BASE}:colab_run.py"],
                capture_output=True, text=True, timeout=60)
            assert base_src.returncode == 0, base_src.stderr
            base_path = Path(tmp) / "colab_run_base.py"
            base_path.write_text(base_src.stdout)
            cls.base = load_module("probe_colab_base", base_path)
        # make_tarball reads REPO_ROOT from the module global; point the base
        # copy at the same repo so namelists are comparable.
        cls.base.REPO_ROOT = str(REPO)

    def _parse(self, module, argv):
        return module.build_parser().parse_args(argv)

    def test_file_paths_and_template_identical(self):
        # FILE_PATHS gained exactly four files since BASE 142a908, all
        # intended: src/causal_mask.h + tools/causal_attn_device_probe.cu
        # (WS-A causal probe path, ddd784b/a1be8ea era — this pin was not
        # updated then, so the suite was already red at 9700b8d) and
        # src/lm_emit.h + src/lm_gold_eval.cpp (pod-eval-colab lm-gold-eval
        # ship-list bug fix, mirroring the modal_run.py SEND_FILES fix at
        # 9700b8d: model.cu has included lm_emit.h since 2619cac). Nothing
        # else may differ.
        self.assertEqual(set(self.new.FILE_PATHS) - set(self.base.FILE_PATHS),
                         {"src/causal_mask.h", "src/lm_emit.h",
                          "src/lm_gold_eval.cpp",
                          "tools/causal_attn_device_probe.cu"})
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

    def test_make_tarball_namelists_identical_and_probe_free(self):
        delegate = load_module("probe_delegate2",
                               REPO / "tools" / "lm_device_probe_run.py")
        with tempfile.TemporaryDirectory(prefix="lm-probe-tar-") as tmp:
            t_base = Path(tmp) / "base.tar.gz"
            t_new = Path(tmp) / "new.tar.gz"
            t_probe = Path(tmp) / "probe.tar.gz"
            self.base.make_tarball(str(t_base))
            self.new.make_tarball(str(t_new))
            delegate.make_probe_tarball(str(t_probe))
            with tarfile.open(t_base) as tf:
                names_base = sorted(tf.getnames())
            with tarfile.open(t_new) as tf:
                names_new = sorted(tf.getnames())
            with tarfile.open(t_probe) as tf:
                names_probe = sorted(tf.getnames())
            self.assertEqual(set(names_new) - set(names_base),
                             {"src/causal_mask.h", "src/lm_emit.h",
                              "src/lm_gold_eval.cpp",
                              "tools/causal_attn_device_probe.cu"})
            self.assertEqual(set(names_base) - set(names_new), set())
            # default tarballs ship no probe-only sources and no probe artifact
            for name in names_new:
                self.assertNotIn("lm_device_probe", name)
                self.assertNotIn("lm_fixture_builder", name)
            # probe tarball == FILE_PATHS + PROBE_FILE_PATHS exactly (no data/)
            expected = sorted(list(self.new.FILE_PATHS) +
                              list(delegate.PROBE_FILE_PATHS))
            self.assertEqual(names_probe, expected)
            self.assertFalse(any(n.startswith("data/") for n in names_probe))
            self.assertNotIn("checkpoint.bin", names_probe)

    def test_validate_args_behavior_identical(self):
        cases = [
            (["--gpu", "T4", "--time-budget", "600"], True),
            (["--gpu", "T4"], False),                      # no time budget
            (["--gpu", "cpu", "--time-budget", "600"], False),
            (["--gpu", "T4", "--time-budget", "0"], False),
            (["--gpu", "T4", "--time-budget", "-5"], False),
            (["--gpu", "T4", "--build-only"], True),
            (["--gpu", "T4", "--build-only", "--checkpoint-out", "x"], False),
            (["--gpu", "T4", "--time-budget", "600", "--infer",
              "--build-only"], False),
            (["--gpu", "T4", "--time-budget", "600", "--infer"], False),
            (["--gpu", "T4", "--time-budget", "600", "--eval-only"], False),
            (["--gpu", "T4", "--time-budget", "600", "--role-row-fallback"],
             False),
            (["--gpu", "T4", "--time-budget", "600", "--infer",
              "--checkpoint-out", "x"], False),
            (["--gpu", "T4", "--time-budget", "600", "--compute-dtype", "bf16",
              "--train-args", "--compute-dtype fp32"], False),
        ]

        def verdict(module, argv):
            parser = module.build_parser()
            args = parser.parse_args(argv)
            try:
                module.validate_args(parser, args)
                return (True, 0)
            except SystemExit as e:
                return (False, e.code)

        for argv, _expected in cases:
            with self.subTest(argv=argv):
                self.assertEqual(verdict(self.base, argv),
                                 verdict(self.new, argv))

    def test_probe_flag_is_new_and_opt_in(self):
        # base parser rejects the flag; new parser accepts it, default False
        with self.assertRaises(SystemExit):
            self.base.build_parser().parse_args(["--lm-device-probe"])
        args = self.new.build_parser().parse_args(
            ["--gpu", "T4", "--time-budget", "60"])
        self.assertFalse(args.lm_device_probe)
        self.assertIsNone(args.probe_out)
        args = self.new.build_parser().parse_args(
            ["--lm-device-probe", "--gpu", "T4", "--time-budget", "60",
             "--probe-out", "/tmp/x"])
        self.assertTrue(args.lm_device_probe)
        self.assertEqual(args.probe_out, "/tmp/x")

    def test_dispatch_is_flag_gated(self):
        delegate = load_module("probe_delegate3",
                               REPO / "tools" / "lm_device_probe_run.py")
        fake = types.ModuleType("lm_device_probe_run")
        captured = {}

        def fake_main(args):
            captured["args"] = args
            return 37

        fake.main = fake_main
        argv_probe = ["colab_run.py", "--lm-device-probe", "--gpu", "T4",
                      "--time-budget", "60", "--probe-out", "/tmp/x"]
        with mock.patch.object(sys, "argv", argv_probe), \
                mock.patch.dict(sys.modules, {"lm_device_probe_run": fake}):
            with self.assertRaises(SystemExit) as ctx:
                self.new.main()
            self.assertEqual(ctx.exception.code, 37)
            self.assertTrue(captured["args"].lm_device_probe)
        # default argv never reaches the delegate (validate_args rejects first)
        captured.clear()
        argv_default = ["colab_run.py", "--gpu", "cpu", "--time-budget", "60"]
        with mock.patch.object(sys, "argv", argv_default), \
                mock.patch.dict(sys.modules, {"lm_device_probe_run": fake}):
            with self.assertRaises(SystemExit) as ctx:
                self.new.main()
            self.assertEqual(ctx.exception.code, 2)
            self.assertEqual(captured, {})
        self.assertTrue(hasattr(delegate, "main"))


class ProbeDelegateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.colab_run = load_module("probe_colab_d", REPO / "colab_run.py")
        cls.delegate = load_module("probe_delegate_d",
                                   REPO / "tools" / "lm_device_probe_run.py")

    def _args(self, argv):
        return self.colab_run.build_parser().parse_args(argv)

    def test_probe_mode_validation(self):
        d = self.delegate
        ok = ["--lm-device-probe", "--gpu", "T4", "--time-budget", "600",
              "--probe-out", "/tmp/x"]
        self.assertIsNone(d.validate_probe_args(self._args(ok)))
        bad_cases = [
            ["--lm-device-probe", "--gpu", "L4", "--time-budget", "600",
             "--probe-out", "/tmp/x"],                       # non-T4
            ["--lm-device-probe", "--gpu", "T4",
             "--probe-out", "/tmp/x"],                        # no budget
            ["--lm-device-probe", "--gpu", "T4", "--time-budget", "600"],
                                                               # no probe-out
            ["--lm-device-probe", "--gpu", "T4", "--time-budget", "600",
             "--probe-out", "/tmp/x", "--infer"],             # infer flag
            ["--lm-device-probe", "--gpu", "T4", "--time-budget", "600",
             "--probe-out", "/tmp/x", "--build-only"],
            ["--lm-device-probe", "--gpu", "T4", "--time-budget", "600",
             "--probe-out", "/tmp/x", "--train-args", "--rm -rf /"],
            ["--lm-device-probe", "--gpu", "T4", "--time-budget", "600",
             "--probe-out", "/tmp/x", "--checkpoint-out", "y"],
            ["--lm-device-probe", "--gpu", "T4", "--time-budget", "600",
             "--probe-out", "/tmp/x", "--eval-only"],
            ["--lm-device-probe", "--gpu", "T4", "--time-budget", "0",
             "--probe-out", "/tmp/x"],
        ]
        for argv in bad_cases:
            with self.subTest(argv=argv):
                self.assertIsNotNone(d.validate_probe_args(self._args(argv)))

    def test_build_steps_are_exact_argv_no_shell(self):
        steps = self.delegate.probe_build_steps()
        self.assertEqual(len(steps), 6)
        for step in steps:
            self.assertIsInstance(step, list)
            joined = " ".join(step)
            self.assertNotIn("bash", joined)
            self.assertNotIn(";", joined)
            self.assertNotIn("&&", joined)
            self.assertNotIn("|", joined)
            self.assertNotIn("$(", joined)
        # production flags + separable compilation on the CUDA TUs
        for step in steps[:2]:
            self.assertIn("-O3", step)
            self.assertIn("--use_fast_math", step)
            self.assertIn("-dc", step)
            self.assertIn("-arch=sm_75", step)
        self.assertIn("src/model.cu", steps[0])
        self.assertIn("tools/lm_device_probe.cu", steps[1])
        self.assertIn("-dlink", steps[3])
        self.assertEqual(steps[5], ["./probe_build/lm_device_probe",
                                    "--artifact",
                                    "probe_build/lm_device_probe_results.bin"])
        # host reference TU: plain g++, no fast math
        self.assertEqual(steps[2][0], "g++")
        self.assertNotIn("--use_fast_math", steps[2])

    def test_vm_runner_source_has_no_shell(self):
        src = self.delegate.build_vm_runner_source()
        self.assertNotIn("shell=True", src)
        self.assertNotIn("bash -c", src)
        self.assertNotIn("os.system", src)
        self.assertIn("LM_PROBE_ARTIFACT_SIZE=", src)
        self.assertIn("LM_PROBE_ARTIFACT_SHA256=", src)
        self.assertIn("subprocess.run(step", src)
        compile(src, "probe_vm_runner.py", "exec")  # valid python

    def test_marker_parsing(self):
        d = self.delegate
        sample = (
            "noise line\n"
            "LM_PROBE_CASE name=varied_p41 ... status=PASS\n"
            "LM_DEVICE_PROBE_PASS cases=4 ...\n"
            "LM_PROBE_ARTIFACT_NAME=lm_device_probe_results.bin\n"
            "LM_PROBE_ARTIFACT_SIZE=52276\n"
            "LM_PROBE_ARTIFACT_SHA256=" + "a" * 64 + "\n")
        m = d.parse_probe_markers(sample)
        self.assertTrue(d.markers_complete(m))
        self.assertEqual(m["size"], 52276)
        self.assertEqual(m["sha256"], "a" * 64)
        self.assertFalse(d.markers_complete(d.parse_probe_markers("no markers")))
        bad = d.parse_probe_markers("LM_PROBE_ARTIFACT_SIZE=notanint\n")
        self.assertFalse(d.markers_complete(bad))
        wrong_name = dict(m, name="other.bin")
        self.assertFalse(d.markers_complete(wrong_name))

    def test_verify_probe_artifact(self):
        d = self.delegate
        with tempfile.TemporaryDirectory(prefix="lm-probe-verify-") as tmp:
            path = Path(tmp) / "art.bin"
            data = b"probe-artifact-bytes" * 100
            path.write_bytes(data)
            os.chmod(path, 0o600)
            sha = hashlib.sha256(data).hexdigest()
            self.assertTrue(d.verify_probe_artifact(str(path), len(data), sha))
            # corrupted content
            self.assertFalse(d.verify_probe_artifact(str(path), len(data),
                                                     "0" * 64))
            self.assertFalse(d.verify_probe_artifact(str(path), len(data) + 1,
                                                     sha))
            # wrong permission mode fails verification
            os.chmod(path, 0o644)
            self.assertFalse(d.verify_probe_artifact(str(path), len(data), sha))
            os.chmod(path, 0o600)
            self.assertTrue(d.verify_probe_artifact(str(path), len(data), sha))


if __name__ == "__main__":
    unittest.main()
