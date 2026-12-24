#!/usr/bin/env python3
"""CPU-only adversarial tests for the opt-in decision-trainer early stop."""

import contextlib
import hashlib
import io
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))
import modal_run  # noqa: E402
import test_periodic_checkpoint as periodic  # noqa: E402


PARSER_HARNESS = r'''
#include <cstdio>
#include <string>
#include <vector>
#define main train_driver_main
#include "src/train.cpp"
#undef main
Model* create_model() { return nullptr; }
static int failures = 0;
static void check(bool condition, const char* message) {
    if (!condition) { std::printf("FAIL: %s\n", message); failures++; }
}
static TrainArgs parse(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& value : args) argv.push_back(const_cast<char*>(value.c_str()));
    TrainArgs parsed;
    parse_args((int)argv.size(), argv.data(), parsed);
    return parsed;
}
static void expect_throw(const char* name, std::vector<std::string> args) {
    try { (void)parse(args); std::printf("FAIL: %s did not throw\n", name); failures++; }
    catch (const std::exception&) { std::printf("ok: %s rejected\n", name); }
}
static std::vector<std::string> valid() {
    return {"train", "--time-budget", "60", "--max-steps", "4000",
        "--val-every", "250", "--best-output", "checkpoint.bin",
        "--init-from", "data/init_checkpoint.bin",
        "--save-at", "3000,4000", "--save-dir", "periodic",
        "--early-stop-patience", "2", "--early-stop-min-step", "3000"};
}
int main() {
    TrainArgs defaults = parse({"train", "--time-budget", "60"});
    check(!early_stop_enabled(defaults), "early stop must be default-off");
    check(next_nonimprove_streak(false, 0) == 1 &&
          next_nonimprove_streak(false, 1) == 2 &&
          next_nonimprove_streak(true, 2) == 0,
          "improvement/tie/nonimprovement streak transition is wrong");
    TrainArgs args = parse(valid());
    check(early_stop_enabled(args) && args.early_stop_patience == 2 &&
          args.early_stop_min_step == 3000, "valid early-stop args were not stored");
    check(early_stop_reason(args, 2750, 2).empty(),
          "patience stopped before min-step");
    check(early_stop_reason(args, 3000, 1).empty(),
          "patience stopped below threshold");
    check(early_stop_reason(args, 3000, 2) == "patience",
          "patience did not stop at min-step");
    check(early_stop_reason(args, 4000, 2) == "max_steps",
          "max_steps did not have unambiguous priority");
    check(missed_periodic_save_steps(args, 3000).empty(),
          "valid early stop reported unreachable future saves");
    TrainArgs legacy = parse({"train", "--time-budget", "60", "--max-steps", "4000",
        "--save-at", "3000,4000", "--save-dir", "periodic"});
    check(missed_periodic_save_steps(legacy, 3000) == std::vector<int>{4000},
          "legacy missed-save behavior changed");
    auto replace = [](std::vector<std::string> values, const std::string& needle,
                      const std::string& replacement) {
        for (auto& value : values) if (value == needle) value = replacement;
        return values;
    };
    auto erased = [](std::vector<std::string> values, const std::string& needle) {
        std::vector<std::string> out;
        for (const auto& value : values) if (value != needle) out.push_back(value);
        return out;
    };
    expect_throw("patience without min-step", erased(valid(), "--early-stop-min-step"));
    expect_throw("min-step without patience", erased(valid(), "--early-stop-patience"));
    expect_throw("zero patience", replace(valid(), "2", "0"));
    expect_throw("negative patience", replace(valid(), "2", "-1"));
    expect_throw("min above max", replace(valid(), "3000", "4001"));
    expect_throw("min not validation", replace(valid(), "3000", "3001"));
    expect_throw("patience above validation count", replace(valid(), "2", "17"));
    expect_throw("duplicate patience", [] { auto v = valid(); v.insert(v.end(), {"--early-stop-patience", "2"}); return v; }());
    expect_throw("duplicate min-step", [] { auto v = valid(); v.insert(v.end(), {"--early-stop-min-step", "3000"}); return v; }());
    expect_throw("missing min save", replace(valid(), "3000,4000", "4000"));
    expect_throw("missing max save", replace(valid(), "3000,4000", "3000"));
    expect_throw("best equals init", replace(valid(), "checkpoint.bin", "data/init_checkpoint.bin"));
    auto no_max = valid();
    for (auto it = no_max.begin(); it != no_max.end();) {
        if (*it == "--max-steps") { it = no_max.erase(it, it + 2); } else { ++it; }
    }
    expect_throw("missing max-steps", no_max);
    auto no_val = valid();
    for (auto it = no_val.begin(); it != no_val.end();) {
        if (*it == "--val-every") { it = no_val.erase(it, it + 2); } else { ++it; }
    }
    expect_throw("missing val-every", no_val);
    auto no_best = valid();
    for (auto it = no_best.begin(); it != no_best.end();) {
        if (*it == "--best-output") { it = no_best.erase(it, it + 2); } else { ++it; }
    }
    expect_throw("missing best-output", no_best);
    if (!failures) std::printf("EARLY_STOP_PARSER_OK\n");
    return failures ? 1 : 0;
}
'''


class EarlyStopParserTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_parser_and_state_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "parser.cpp"
            executable = Path(temporary) / "parser"
            source.write_text(PARSER_HARNESS)
            compiled = subprocess.run(
                ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                 "-I", str(REPO), str(source), "-o", str(executable)],
                capture_output=True, text=True, timeout=180)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            result = subprocess.run([str(executable)], capture_output=True,
                                    text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("EARLY_STOP_PARSER_OK", result.stdout)


@unittest.skipUnless(shutil.which("g++"), "g++ not available")
class HostEarlyStopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="early-stop-host-")
        cls.root = Path(cls._tmp.name)
        cls.old_umask = os.umask(0o077)
        cls.data = cls.root / "data"
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        fixture = subprocess.run(
            [sys.executable, str(REPO / "evals/od-adapter/synthetic_realnl_train_fixture.py"),
             "--out", str(cls.data)], cwd=REPO, env=env,
            capture_output=True, text=True, timeout=120)
        if fixture.returncode:
            raise RuntimeError(fixture.stdout + fixture.stderr)
        source = cls.root / "host.cpp"
        cls.driver = cls.root / "host"
        driver_source = periodic.HOST_DRIVER.replace(
            "        (void)option_roles_detail::decode_checkpoint(\n"
            "            bytes, param_init::checkpoint_context_from_layout(config, param_init::compute_layout(config)));",
            "        const auto payload = option_roles_detail::decode_checkpoint(\n"
            "            bytes, param_init::checkpoint_context_from_layout(config, param_init::compute_layout(config)));\n"
            "        float restored = 0.0f;\n"
            "        std::memcpy(&restored, payload.data, sizeof(restored));\n"
            "        train_digest = static_cast<uint64_t>(restored);")
        if driver_source == periodic.HOST_DRIVER:
            raise RuntimeError("failed to instrument fake best-restore digest")
        source.write_text(driver_source)
        compiled = subprocess.run(
            ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-I", str(REPO), str(source), "-o", str(cls.driver)],
            capture_output=True, text=True, timeout=180)
        if compiled.returncode:
            raise RuntimeError(compiled.stdout + compiled.stderr)

    @classmethod
    def tearDownClass(cls):
        os.umask(cls.old_umask)
        cls._tmp.cleanup()

    def run_driver(self, name, *args):
        case = self.root / name
        case.mkdir()
        return subprocess.run(
            [str(self.driver), "--data", str(self.data), *map(str, args)],
            cwd=case, capture_output=True, text=True, timeout=120)

    def early_args(self, patience):
        return ("--time-budget", 60, "--max-steps", 4, "--batch-size", 1,
                "--seq-len", 1024, "--eval-every", 1, "--eval-batches", 1,
                "--val-every", 1, "--val-batches", 1,
                "--best-output", "best.bin", "--output", "final.bin",
                "--save-at", "2,4", "--save-dir", "periodic",
                "--early-stop-patience", patience, "--early-stop-min-step", 2)

    def test_patience_stop_preserves_init_best_and_blocks_next_batch(self):
        result = self.run_driver("patience", *self.early_args(2))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("val_step 0", result.stdout)
        self.assertIn("early_stop: reason=patience step=2", result.stdout)
        self.assertIn("stop_reason:      patience", result.stdout)
        self.assertRegex(result.stdout, r"num_steps:\s+2\b")
        self.assertRegex(result.stdout, r"best_step:\s+0\b")
        self.assertEqual(result.stdout.count("FAKE_TRAIN_BATCH"), 2, result.stdout)
        case = self.root / "patience"
        self.assertTrue((case / "periodic/step2.bin").is_file())
        self.assertFalse((case / "periodic/step4.bin").exists())
        self.assertNotIn("missed-step error", result.stderr)
        self.assertEqual((case / "best.bin").read_bytes(), (case / "final.bin").read_bytes())

    def test_max_steps_stop_has_priority_and_preserves_all_due_saves(self):
        result = self.run_driver("maximum", *self.early_args(4))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("early_stop: reason=max_steps step=4", result.stdout)
        self.assertEqual(result.stdout.count("FAKE_TRAIN_BATCH"), 4, result.stdout)
        case = self.root / "maximum"
        self.assertTrue((case / "periodic/step2.bin").is_file())
        self.assertTrue((case / "periodic/step4.bin").is_file())

    def test_warm_start_step_zero_best_is_byte_identical_to_init(self):
        initial = self.run_driver("init-source", "--time-budget", 60,
                                  "--max-steps", 1, "--batch-size", 1,
                                  "--seq-len", 1024, "--eval-batches", 1,
                                  "--output", "init.bin")
        self.assertEqual(initial.returncode, 0, initial.stdout + initial.stderr)
        init = self.root / "init-source/init.bin"
        args = list(self.early_args(2))
        args.extend(("--init-from", str(init)))
        result = self.run_driver("warm-start", *args)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertRegex(result.stdout, r"best_step:\s+0\b")
        self.assertEqual((self.root / "warm-start/best.bin").read_bytes(), init.read_bytes())


class EarlyStopRunnerTest(unittest.TestCase):
    TRAIN_ARGS = ("--eval-batches 0 --muon-lr 0.00125 --lr-final 0.00003 "
                  "--muon-lr-final 0.000125 --lr-warmup 500 --val-every 250 "
                  "--val-batches 0 --best-output checkpoint.bin "
                  "--init-from data/init_checkpoint.bin "
                  "--save-at 3000,4000 --save-dir periodic "
                  "--early-stop-patience 2 --early-stop-min-step 3000")

    def test_spec_validation_and_rejections(self):
        self.assertIsNone(modal_run.early_stop_spec(""))
        spec = modal_run.early_stop_spec(self.TRAIN_ARGS)
        self.assertEqual(spec, {"patience": 2, "min_step": 3000, "val_every": 250})
        for invalid in (
                "--early-stop-patience 2 --val-every 250",
                "--early-stop-min-step 3000 --val-every 250",
                "--early-stop-patience 0 --early-stop-min-step 3000 --val-every 250",
                "--early-stop-patience -1 --early-stop-min-step 3000 --val-every 250",
                "--early-stop-patience 2 --early-stop-patience 2 --early-stop-min-step 3000 --val-every 250"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                modal_run.early_stop_spec(invalid)
        with tempfile.TemporaryDirectory() as temporary:
            parser = modal_run.build_parser()
            args = parser.parse_args(
                ["--time-budget", "1800", "--max-steps", "4000", "--keep",
                 "--periodic-out", str(Path(temporary) / "out"),
                 "--train-args", self.TRAIN_ARGS])
            modal_run.validate_args(parser, args)
            self.assertEqual(args.early_stop_spec["max_steps"], 4000)
            rendered = modal_run.render_app_source(
                args, modal_run.build_command(args), "run123", True)
            self.assertIn("EARLY_STOP_SPEC =", rendered)
            self.assertIn("MAX_STEPS = 4000", rendered)
            compile(rendered, "early_stop_app.py", "exec")

    def remote_helper(self):
        helper = periodic.RunnerPeriodicTest(
            methodName="test_spec_validation_render_and_legacy_parse_path")
        self.addCleanup(helper.doCleanups)
        helper.setUp()
        self.addCleanup(helper.tearDown)
        return helper

    def marker(self, step, payload, run_tag="run123"):
        sha = hashlib.sha256(payload).hexdigest()
        return (f"periodic_checkpoint step={step} path=periodic/step{step}.bin "
                f"bytes={len(payload)} sha256={sha}",
                f"PERIODIC_CHECKPOINT_VOLUME step={step} "
                f"path={run_tag}/periodic/step{step}.bin bytes={len(payload)} sha256={sha}")

    def test_remote_patience_stop_requires_only_reached_saves(self):
        helper = self.remote_helper()
        payload = b"step3000"
        trainer, volume = self.marker(3000, payload)
        lines = [trainer,
                 "early_stop: reason=patience step=3000 best_step=0 best_val_nll=1.000000 nonimprove_streak=2",
                 "num_steps:        3000"]
        result, output, _, _ = helper.execute_remote(
            {"periodic/step3000.bin": payload, "checkpoint.bin": b"final"},
            helper.command_for(lines), train_args=self.TRAIN_ARGS)
        self.assertEqual(result, 0, output)
        self.assertIn("PERIODIC_CHECKPOINT_VOLUME_PASS files=1", output)
        self.assertNotIn("PERIODIC_CHECKPOINT_VOLUME_ERROR", output)

    def test_remote_rejects_post_stop_artifact_and_marker(self):
        helper = self.remote_helper()
        first = b"step3000"
        second = b"step4000"
        trainer3000, _ = self.marker(3000, first)
        trainer4000, _ = self.marker(4000, second)
        lines = [trainer3000, trainer4000,
                 "early_stop: reason=patience step=3000 best_step=0 best_val_nll=1.000000 nonimprove_streak=2",
                 "num_steps:        3000"]
        result, output, _, _ = helper.execute_remote(
            {"periodic/step3000.bin": first, "periodic/step4000.bin": second,
             "checkpoint.bin": b"final"},
            helper.command_for(lines), train_args=self.TRAIN_ARGS)
        self.assertNotEqual(result, 0, output)
        self.assertIn("extra trainer marker step=4000", output)
        self.assertIn("extra periodic file: periodic/step4000.bin", output)

    def test_local_chain_filters_and_validates_stop(self):
        spec = modal_run.periodic_save_spec(self.TRAIN_ARGS)
        early = modal_run.early_stop_spec(self.TRAIN_ARGS)
        early["max_steps"] = 4000
        payload = b"step3000"
        trainer, volume = self.marker(3000, payload)
        total = len(payload)
        output = "\n".join([
            trainer, volume,
            f"PERIODIC_CHECKPOINT_VOLUME_COMMIT files=1 bytes={total}",
            f"PERIODIC_CHECKPOINT_VOLUME_PASS files=1 bytes={total}",
            "early_stop: reason=patience step=3000 best_step=0 best_val_nll=1.000000 nonimprove_streak=2",
            "num_steps:        3000", ""])
        records, errors = modal_run.periodic_preservation_plan(
            output, spec, "run123", early)
        self.assertEqual(errors, [])
        self.assertEqual([record["step"] for record in records], [3000])
        self.assertEqual(modal_run.periodic_volume_records(
            output, spec, "run123", early)[0]["step"], 3000)
        with self.assertRaises(RuntimeError):
            modal_run.periodic_spec_for_output(
                output.replace("early_stop: reason=patience", "early_stop: reason=max_steps"),
                spec, early)


if __name__ == "__main__":
    unittest.main(verbosity=2)
