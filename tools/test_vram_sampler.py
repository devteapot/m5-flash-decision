#!/usr/bin/env python3
"""CPU-only tests for the lead pre-GPU guard 304b13ab VRAM instrumentation.

Covers, without any GPU/CUDA/device/provider call:
  1. modal_run.py --vram-external-sampler flag: default off, parseable.
  2. wrap_with_vram_sampler(): structure (fail-fast, ~5 Hz sample loop,
     VRAM_SAMPLE/VRAM_SAMPLER_SUMMARY markers, exit-code propagation).
  3. Local bash execution of the wrapped command with a hermetic PATH:
     fail-fast exit 3 when nvidia-smi is absent; sample series + summary +
     exact exit-code propagation when a shim nvidia-smi is present.
  4. src/train.cpp --vram-sample-every parse contract, compiled for real
     with g++ via the same include-the-driver harness pattern as
     tools/test_active_path.py (main renamed, create_model stubbed; the
     driver main is never called, so no GPU is needed), plus source-level
     checks that the per-step sampling and summary prints are wired.

Run from the repo root: python3 tools/test_vram_sampler.py
"""

import importlib.util
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRAIN_HARNESS = r'''
#include <cstdio>
#include <string>
#include <vector>
#define main train_driver_main
#include "src/train.cpp"
#undef main
Model* create_model() { return nullptr; }  // stub; driver main is never called

static int failures = 0;
static void expect_throw(const char* name, std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    TrainArgs a;
    try {
        parse_args((int)argv.size(), argv.data(), a);
        std::printf("FAIL: %s did not throw\n", name);
        failures++;
    } catch (const std::exception& e) {
        std::printf("ok: %s threw: %s\n", name, e.what());
    }
}
static void expect_ok(const char* name, std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    TrainArgs a;
    try {
        parse_args((int)argv.size(), argv.data(), a);
    } catch (const std::exception& e) {
        std::printf("FAIL: %s threw unexpectedly: %s\n", name, e.what());
        failures++;
    }
}
int main() {
    {
        TrainArgs a;
        if (a.vram_sample_every != 0) {
            std::printf("FAIL: default vram_sample_every must be 0 (off)\n");
            failures++;
        } else {
            std::printf("ok: default vram_sample_every=0 (incumbent off)\n");
        }
    }
    expect_ok("canonical still parses",
              {"train", "--time-budget", "240", "--max-steps", "128",
               "--seed", "42", "--compute-dtype", "bf16"});
    expect_throw("negative vram-sample-every rejected",
                 {"train", "--time-budget", "240", "--vram-sample-every", "-1"});
    expect_throw("missing vram-sample-every value rejected",
                 {"train", "--time-budget", "240", "--vram-sample-every"});
    expect_throw("unknown arg still rejected",
                 {"train", "--time-budget", "240", "--bogus"});
    {
        std::vector<std::string> args = {"train", "--time-budget", "240",
                                         "--vram-sample-every", "1",
                                         "--compute-dtype", "bf16"};
        std::vector<char*> argv;
        for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        TrainArgs a;
        parse_args((int)argv.size(), argv.data(), a);
        if (a.vram_sample_every != 1 ||
            a.compute_dtype != ComputeDtype::BF16 || a.time_budget_sec != 240.0) {
            std::printf("FAIL: vram-sample-every/dtype/budget not stored\n");
            failures++;
        } else {
            std::printf("ok: --vram-sample-every 1 stored with bf16 + 240s budget\n");
        }
    }
    if (failures == 0) std::printf("VRAM_PARSE_CONTRACT_OK\n");
    return failures ? 1 : 0;
}
'''


class TestVramSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modal = load_module("modal_under_test_vram", REPO / "modal_run.py")

    def test_flag_default_off_and_parseable(self):
        parser = self.modal.build_parser()
        self.assertFalse(parser.parse_args([]).vram_external_sampler)
        self.assertTrue(
            parser.parse_args(["--vram-external-sampler"]).vram_external_sampler)

    def test_wrapper_structure(self):
        wrapped = self.modal.wrap_with_vram_sampler("echo hi")
        for marker in ("command -v nvidia-smi", "VRAM_SAMPLER_ERROR no-nvidia-smi",
                       "exit 3", "--query-gpu=memory.used", "VRAM_SAMPLE t=",
                       "sleep 0.2", "tee -a vram_samples.log",
                       "VRAM_SAMPLER_SUMMARY samples=", "exit $rc",
                       "( echo hi )"):
            self.assertIn(marker, wrapped)
        # The wrapped command must run inside a subshell so its exit code is
        # captured before the sampler teardown.
        self.assertIn("( echo hi ); rc=$?", wrapped)

    def _hermetic_path(self, root: Path, with_shim: bool) -> dict:
        """PATH containing only symlinks to the core tools the wrapper uses."""
        bindir = root / "bin"
        bindir.mkdir(exist_ok=True)
        for tool in ("bash", "rm", "date", "tee", "sleep", "wc"):
            src = shutil.which(tool)
            self.assertIsNotNone(src, f"{tool} not found")
            os.symlink(src, bindir / tool)
        if with_shim:
            shim = bindir / "nvidia-smi"
            shim.write_text("#!/bin/bash\necho 4321\n")
            shim.chmod(0o755)
        env = dict(os.environ)
        env["PATH"] = str(bindir)
        return env

    def test_wrapped_command_fail_fast_without_nvidia_smi(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env = self._hermetic_path(root, with_shim=False)
            wrapped = self.modal.wrap_with_vram_sampler("echo should-not-run")
            run = subprocess.run(["bash", "-c", wrapped], cwd=root, env=env,
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 3, run.stdout + run.stderr)
            self.assertIn("VRAM_SAMPLER_ERROR no-nvidia-smi", run.stdout)
            self.assertNotIn("should-not-run", run.stdout)

    def test_wrapped_command_samples_and_propagates_exit_code(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env = self._hermetic_path(root, with_shim=True)
            wrapped = self.modal.wrap_with_vram_sampler(
                "sleep 1; echo hello-from-train; exit 7")
            run = subprocess.run(["bash", "-c", wrapped], cwd=root, env=env,
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 7, run.stdout + run.stderr)
            self.assertIn("hello-from-train", run.stdout)
            samples = [ln for ln in run.stdout.splitlines()
                       if ln.startswith("VRAM_SAMPLE ")]
            self.assertGreaterEqual(len(samples), 2, run.stdout)
            for ln in samples:
                self.assertIn("used_mb=4321", ln)
            self.assertIn("VRAM_SAMPLER_SUMMARY samples=", run.stdout)
            log = root / "vram_samples.log"
            self.assertTrue(log.is_file())
            self.assertEqual(len(log.read_text().splitlines()), len(samples))

    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_train_parse_contract_behavioral(self):
        with tempfile.TemporaryDirectory() as td:
            cpp = Path(td) / "harness.cpp"
            cpp.write_text(TRAIN_HARNESS)
            exe = Path(td) / "harness"
            comp = subprocess.run(
                ["g++", "-std=c++17", "-I", str(REPO), "-o", str(exe), str(cpp)],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True,
                                 timeout=60)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("VRAM_PARSE_CONTRACT_OK", run.stdout)

    def test_train_source_sampling_wired(self):
        src = (REPO / "src" / "train.cpp").read_text()
        for marker in ("--vram-sample-every", "vram_sample_every",
                       "vram_sample ", "max_over_time_mb", "vram_samples:",
                       "vram_max_over_time_mb:", "sample_vram(\"after_init\")",
                       "sample_vram(\"final_eval\")",
                       "sample_vram(\"latency_bench\")", "sample_vram(\"end\")",
                       "step_idx % args.vram_sample_every"):
            self.assertIn(marker, src)
        # Incumbent end-snapshot field must be preserved unchanged.
        self.assertIn('std::printf("peak_vram_mb:     %.1f\\n", peak_mb);', src)


if __name__ == "__main__":
    unittest.main()
