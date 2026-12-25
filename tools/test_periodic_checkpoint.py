#!/usr/bin/env python3
"""Fast CPU-only adversarial tests for opt-in periodic checkpoints.

These tests execute host parser/save/readback paths and mocked remote/local
preservation. They do not claim GPU, end-to-end Modal, or real Volume validation.
"""

import contextlib
import gzip
import hashlib
import io
import os
from pathlib import Path
import pickle
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
BASE_HEAD = "8eb29045e63912a27d68b9fca7755e4f8d5bef0a"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import modal_run  # noqa: E402


TRAIN_HARNESS = r'''
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#define main train_driver_main
#include "src/train.cpp"
#undef main
Model* create_model() { return nullptr; }

static int failures = 0;
static void check(bool condition, const char* message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message);
        failures++;
    }
}
static TrainArgs parse(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& value : args) argv.push_back(const_cast<char*>(value.c_str()));
    TrainArgs parsed;
    parse_args((int)argv.size(), argv.data(), parsed);
    return parsed;
}
static void expect_parse_throw(const char* name, std::vector<std::string> args) {
    try {
        (void)parse(args);
        std::printf("FAIL: %s did not throw\n", name);
        failures++;
    } catch (const std::exception&) {
        std::printf("ok: %s rejected\n", name);
    }
}
template <typename Function>
static void expect_throw(const char* name, Function&& fn) {
    try {
        fn();
        std::printf("FAIL: %s did not throw\n", name);
        failures++;
    } catch (const std::exception&) {
        std::printf("ok: %s rejected\n", name);
    }
}
static option_roles_detail::CheckpointContext make_context(uint64_t num_params) {
    option_roles_detail::CheckpointContext context;
    context.vocab_size = 128;
    context.num_params = num_params;
    context.role_image_sha256 = std::string(64, 'a');
    context.vocab_sha256 = std::string(64, 'b');
    return context;
}
static std::vector<uint8_t> checkpoint_bytes(
        const option_roles_detail::CheckpointContext& context, float value) {
    std::vector<float> params((size_t)context.num_params, value);
    const size_t payload_bytes = option_roles_detail::checked_checkpoint_payload_size(
        context.num_params);
    return option_roles_detail::encode_checkpoint(context, params.data(), payload_bytes);
}
static void write_vector(const std::string& path, const std::vector<uint8_t>& bytes) {
    write_bytes(path, bytes.data(), bytes.size());
}
static void write_raw(const std::string& path, const uint8_t* data, size_t size) {
    FILE* file = std::fopen(path.c_str(), "wb");
    if (!file) throw std::runtime_error("test payload open failed");
    if (size && std::fwrite(data, 1, size, file) != size) {
        std::fclose(file);
        throw std::runtime_error("test payload write failed");
    }
    if (std::fclose(file) != 0) throw std::runtime_error("test payload close failed");
}
static void check_mode(const std::string& path, int expected) {
    struct stat info {};
    check(lstat(path.c_str(), &info) == 0 &&
          (info.st_mode & 0777) == static_cast<unsigned int>(expected),
          "file mode mismatch");
}

int main() {
    TrainArgs defaults = parse({"train", "--time-budget", "60"});
    check(defaults.periodic_save_steps.empty() && defaults.periodic_save_dir.empty(),
          "periodic save must be default-off");
    check(!should_periodic_save(defaults, 3000), "default-off scheduled a save");
    check(missed_periodic_save_steps(defaults, 0).empty(),
          "default-off reported missed saves");

    TrainArgs args = parse({"train", "--time-budget", "60", "--max-steps", "4000",
        "--val-every", "250", "--best-output", "checkpoint.bin",
        "--init-from", "data/init_checkpoint.bin",
        "--save-at", "3000,4000", "--save-dir", "periodic"});
    check(args.periodic_save_steps == std::vector<int>({3000, 4000}),
          "periodic steps were not parsed");
    check(args.periodic_save_dir == "periodic", "periodic directory was not parsed");
    check(!should_periodic_save(args, 2999) && should_periodic_save(args, 3000) &&
          should_periodic_save(args, 4000) && !should_periodic_save(args, 4001),
          "periodic schedule membership is wrong");
    check(periodic_checkpoint_path(args, 3000) == "periodic/step3000.bin",
          "periodic path format is wrong");
    TrainArgs equals_args = parse({"train", "--time-budget", "60", "--max-steps", "4000",
        "--save-at=3000,4000", "--save-dir=periodic_eq"});
    check(equals_args.periodic_save_steps == args.periodic_save_steps &&
          equals_args.periodic_save_dir == "periodic_eq",
          "equals-form periodic arguments were not parsed");

    expect_parse_throw("save-at without directory",
        {"train", "--time-budget", "60", "--max-steps", "4000", "--save-at", "3000"});
    expect_parse_throw("directory without save-at",
        {"train", "--time-budget", "60", "--max-steps", "4000", "--save-dir", "periodic"});
    expect_parse_throw("duplicate steps",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--save-at", "3000,3000", "--save-dir", "periodic"});
    expect_parse_throw("unsorted steps",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--save-at", "4000,3000", "--save-dir", "periodic"});
    expect_parse_throw("zero step",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--save-at", "0", "--save-dir", "periodic"});
    expect_parse_throw("negative step",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--save-at", "-1", "--save-dir", "periodic"});
    expect_parse_throw("trailing comma",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--save-at", "3000,", "--save-dir", "periodic"});
    expect_parse_throw("nonnumeric step",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--save-at", "3000,x", "--save-dir", "periodic"});
    expect_parse_throw("step beyond run",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--save-at", "4001", "--save-dir", "periodic"});
    expect_parse_throw("save without max-steps",
        {"train", "--time-budget", "60", "--save-at", "3000", "--save-dir", "periodic"});
    expect_parse_throw("duplicate save-at",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--save-at", "3000", "--save-at", "4000", "--save-dir", "periodic"});
    expect_parse_throw("duplicate save-dir including empty first value",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--save-at", "3000", "--save-dir", "", "--save-dir", "periodic"});
    for (const std::string& directory : {std::string("/tmp"), std::string("../periodic"),
                                        std::string("a/b"), std::string("data"),
                                        std::string("."), std::string(".."),
                                        std::string(".git"), std::string(".ssh"),
                                        std::string(".hidden"), std::string("_private"),
                                        std::string("-private")}) {
        expect_parse_throw("unsafe save directory",
            {"train", "--time-budget", "60", "--max-steps", "4000",
             "--save-at", "3000", "--save-dir", directory});
    }
    expect_parse_throw("output collision",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--output", "periodic/step3000.bin",
         "--save-at", "3000", "--save-dir", "periodic"});
    expect_parse_throw("normalized output collision",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--output", "./periodic/step3000.bin",
         "--save-at", "3000", "--save-dir", "periodic"});
    expect_parse_throw("absolute output collision",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--output", (std::filesystem::current_path() / "periodic/step3000.bin").string(),
         "--save-at", "3000", "--save-dir", "periodic"});
    expect_parse_throw("best output collision",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--val-every", "1000", "--best-output", "periodic/step3000.bin",
         "--save-at", "3000", "--save-dir", "periodic"});
    expect_parse_throw("init collision",
        {"train", "--time-budget", "60", "--max-steps", "4000",
         "--init-from", "periodic/step3000.bin",
         "--save-at", "3000", "--save-dir", "periodic"});

    const auto context = make_context(3);
    const std::vector<uint8_t> expected_a = checkpoint_bytes(context, 1.0f);
    const std::vector<uint8_t> expected_b = checkpoint_bytes(context, 2.0f);
    check(expected_a.size() == 92 + 3 * sizeof(float),
          "small checkpoint header/payload size mismatch");
    const PeriodicSaveRecord first = save_periodic_checkpoint(
        args, 3000, [&](const std::string& path) { write_vector(path, expected_a); }, context);
    check(first.step == 3000 && first.path == "periodic/step3000.bin" &&
          first.bytes == expected_a.size() &&
          first.sha256 == option_roles_detail::sha256_hex(expected_a),
          "first periodic save record mismatch");
    check_mode("periodic", 0700);
    check_mode(first.path, 0600);
    check(read_bytes(first.path) == expected_a, "first periodic payload mismatch");

    const PeriodicSaveRecord second = save_periodic_checkpoint(
        args, 4000, [&](const std::string& path) { write_vector(path, expected_b); }, context);
    check(second.path == "periodic/step4000.bin" && second.bytes == expected_b.size() &&
          second.sha256 == option_roles_detail::sha256_hex(expected_b) &&
          second.sha256 != first.sha256,
          "second periodic save record mismatch");
    expect_throw("unscheduled save", [&] {
        (void)save_periodic_checkpoint(args, 2999,
            [&](const std::string& path) { write_vector(path, expected_a); }, context);
    });
    expect_throw("existing periodic output", [&] {
        (void)save_periodic_checkpoint(args, 3000,
            [&](const std::string& path) { write_vector(path, expected_b); }, context);
    });
    check(read_bytes(first.path) == expected_a, "existing output was overwritten");

    TrainArgs revalidate_args = parse({"train", "--time-budget", "60", "--max-steps", "4000",
        "--save-at", "1000,2000", "--save-dir", "revalidate"});
    (void)save_periodic_checkpoint(revalidate_args, 1000,
        [&](const std::string& path) { write_vector(path, expected_a); }, context);
    check(chmod("revalidate", 0755) == 0, "cannot change revalidation test mode");
    expect_throw("save-time directory revalidation", [&] {
        (void)save_periodic_checkpoint(revalidate_args, 2000,
            [&](const std::string& path) { write_vector(path, expected_a); }, context);
    });
    struct stat missing_info {};
    check(lstat("revalidate/step2000.bin", &missing_info) != 0,
          "save occurred after directory revalidation failed");
    check(chmod("revalidate", 0700) == 0, "cannot restore revalidation test mode");

    check(mkdir("wrong-mode", 0700) == 0 && chmod("wrong-mode", 0755) == 0,
          "cannot create wrong-mode fixture");
    expect_throw("startup wrong-mode directory", [] { ensure_private_directory("wrong-mode"); });
    check(mkdir("real-dir", 0700) == 0 && symlink("real-dir", "linked-dir") == 0,
          "cannot create symlink fixture");
    expect_throw("symlink save directory", [] { ensure_private_directory("linked-dir"); });

    TrainArgs short_args = parse({"train", "--time-budget", "60", "--max-steps", "4000",
        "--save-at", "1000", "--save-dir", "short"});
    expect_throw("short periodic write", [&] {
        (void)save_periodic_checkpoint(short_args, 1000, [&](const std::string& path) {
            write_raw(path, expected_a.data(), expected_a.size() - 1);
        }, context);
    });
    check(std::filesystem::file_size("short/step1000.bin") == expected_a.size() - 1,
          "short artifact was not preserved");
    check_mode("short/step1000.bin", 0600);
    expect_throw("short artifact cannot be retried", [&] {
        (void)save_periodic_checkpoint(short_args, 1000,
            [&](const std::string& path) { write_vector(path, expected_a); }, context);
    });
    check(std::filesystem::file_size("short/step1000.bin") == expected_a.size() - 1,
          "short artifact was overwritten by retry");

    TrainArgs header_args = parse({"train", "--time-budget", "60", "--max-steps", "4000",
        "--save-at", "1000", "--save-dir", "bad_header"});
    expect_throw("bad checkpoint header readback", [&] {
        (void)save_periodic_checkpoint(header_args, 1000, [&](const std::string& path) {
            auto bytes = expected_a;
            bytes[0] ^= 0xff;
            write_vector(path, bytes);
        }, context);
    });
    check(std::filesystem::file_size("bad_header/step1000.bin") == expected_a.size(),
          "bad-header artifact was not preserved");

    TrainArgs mode_args = parse({"train", "--time-budget", "60", "--max-steps", "4000",
        "--save-at", "1000", "--save-dir", "bad_file_mode"});
    expect_throw("bad checkpoint file mode readback", [&] {
        (void)save_periodic_checkpoint(mode_args, 1000, [&](const std::string& path) {
            write_vector(path, expected_a);
            if (chmod(path.c_str(), 0644) != 0) throw std::runtime_error("chmod failed");
        }, context);
    });
    check_mode("bad_file_mode/step1000.bin", 0644);

    TrainArgs failure_args = parse({"train", "--time-budget", "60", "--max-steps", "4000",
        "--save-at", "1000", "--save-dir", "failure"});
    expect_throw("injected save failure", [&] {
        (void)save_periodic_checkpoint(failure_args, 1000,
            [](const std::string&) -> void { throw std::runtime_error("injected"); }, context);
    });
    check(std::filesystem::file_size("failure/step1000.bin") == 0,
          "failed save reservation was not preserved");
    check_mode("failure/step1000.bin", 0600);
    expect_throw("failed reservation cannot be overwritten", [&] {
        (void)save_periodic_checkpoint(failure_args, 1000,
            [&](const std::string& path) { write_vector(path, expected_a); }, context);
    });
    expect_throw("checked write open failure", [] {
        const uint8_t byte = 1;
        write_bytes("absent-parent/file.bin", &byte, 1);
    });

    const auto production = make_context(3017856);
    const std::vector<uint8_t> production_bytes = checkpoint_bytes(production, 3.0f);
    check(production_bytes.size() == 12071516, "production checkpoint byte count mismatch");
    check(option_roles_detail::read_u64(production_bytes, 76) == 3017856,
          "production FP32 parameter count mismatch");
    check(option_roles_detail::read_u64(production_bytes, 84) == 12071424,
          "production payload byte count mismatch");
    TrainArgs production_args = parse({"train", "--time-budget", "60", "--max-steps", "4000",
        "--save-at", "1000", "--save-dir", "production"});
    const PeriodicSaveRecord production_record = save_periodic_checkpoint(
        production_args, 1000,
        [&](const std::string& path) { write_vector(path, production_bytes); }, production);
    check(production_record.bytes == 12071516 &&
          production_record.sha256 == option_roles_detail::sha256_hex(production_bytes),
          "production readback record mismatch");

    check(missed_periodic_save_steps(args, 2999) == std::vector<int>({3000, 4000}),
          "all missed steps were not reported");
    check(missed_periodic_save_steps(args, 3000) == std::vector<int>({4000}),
          "partial missed step set was not reported");
    check(missed_periodic_save_steps(args, 4000).empty(),
          "completed schedule reported missed steps");

    if (failures == 0) std::printf("PERIODIC_TRAIN_CPP_OK\n");
    return failures ? 1 : 0;
}
'''


class TrainerPeriodicTest(unittest.TestCase):
    def test_train_parser_save_readback_and_no_clobber_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "periodic_harness.cpp"
            executable = root / "periodic_harness"
            source.write_text(TRAIN_HARNESS)
            compiled = subprocess.run(
                ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                 "-I", str(REPO), "-o", str(executable), str(source)],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            run = subprocess.run([str(executable)], cwd=root, capture_output=True,
                                 text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PERIODIC_TRAIN_CPP_OK", run.stdout)

    def test_save_precedes_logging_validation_and_best_restore(self):
        source = (REPO / "src" / "train.cpp").read_text()
        loop = source.index("while (train_timer.elapsed()")
        step = source.index("step_idx++;", loop)
        save = source.index("if (!args.periodic_save_steps.empty()", step)
        log = source.index("if (args.eval_every_steps > 0", save)
        validation = source.index("if (args.val_every_steps > 0", log)
        restore = source.index("// Restore the selected parameters", validation)
        self.assertLess(step, save)
        self.assertLess(save, log)
        self.assertLess(log, validation)
        self.assertLess(validation, restore)

    def test_checked_write_and_startup_gates_are_wired(self):
        common = (REPO / "src" / "common.h").read_text()
        train = (REPO / "src" / "train.cpp").read_text()
        self.assertIn("std::fwrite(data, 1, size, f) != size", common)
        self.assertIn("if (std::fclose(f) != 0)", common)
        self.assertIn("#include <cctype>", train)
        self.assertIn("#include <stdexcept>", train)
        main_start = train.index("int main(int argc, char** argv)")
        startup = train.index("ensure_private_directory(args.periodic_save_dir)", main_start)
        parse_end = train.index("Timer total_timer;", startup)
        self.assertLess(startup, parse_end)
        self.assertLess(parse_end, train.index("// --- Load meta.json", parse_end))


HOST_DRIVER = r'''
#include "src/train.cpp"
#include "src/param_init.h"

namespace {
class FakeModel final : public Model {
    mutable uint64_t train_digest = 0;
public:
    void init(const ModelConfig& cfg, uint64_t seed) override {
        config = cfg;
        num_params = param_init::compute_layout(cfg).num_params;
        train_digest = seed;
        std::printf("FAKE_MODEL_INIT vocab=%d params=%d seed=%llu\n",
                    cfg.vocab_size, num_params, (unsigned long long)seed);
    }
    BatchResult train_batch(const uint16_t* tokens, const int32_t*, const int32_t* ks,
                            const float*, int batch, int seq_len) override {
        for (int b = 0; b < batch; b++) {
            const uint64_t token = tokens[(size_t)b * seq_len];
            train_digest = train_digest * 1315423911u + token + (uint64_t)ks[b];
        }
        std::printf("FAKE_TRAIN_BATCH token0=%u digest=%llu\n", tokens[0],
                    (unsigned long long)train_digest);
        BatchResult result;
        result.nll = 0.5f;
        result.brier = 0.25f;
        result.num_examples = batch;
        return result;
    }
    void eval_probs(const uint16_t*, const int32_t*, const int32_t* ks,
                    int batch, int, float* out) override {
        for (int b = 0; b < batch; b++)
            for (int k = 0; k < config.k_max; k++)
                out[(size_t)b * config.k_max + k] =
                    k < ks[b] ? 1.0f / (float)ks[b] : 0.0f;
    }
    void zero_grad() override {}
    void step(float) override {}
    void save(const std::string& path) const override {
        std::vector<float> params(num_params, 0.25f);
        params[0] = static_cast<float>(train_digest & 0x00ffffffULL);
        const size_t payload_bytes = option_roles_detail::checked_checkpoint_payload_size(
            num_params);
        const auto bytes = option_roles_detail::encode_checkpoint(
            param_init::checkpoint_context_from_layout(config, param_init::compute_layout(config)), params.data(), payload_bytes);
        if (path.find("/step") != std::string::npos &&
            std::getenv("PERIODIC_TEST_SHORT_WRITE")) {
            FILE* file = std::fopen(path.c_str(), "wb");
            if (!file) throw std::runtime_error("injected short-write open failure");
            const size_t short_size = bytes.size() - 1;
            if (std::fwrite(bytes.data(), 1, short_size, file) != short_size) {
                std::fclose(file);
                throw std::runtime_error("injected short-write failure");
            }
            if (std::fclose(file) != 0)
                throw std::runtime_error("injected short-write close failure");
            return;
        }
        write_bytes(path, bytes.data(), bytes.size());
    }
    void load(const std::string& path) override {
        const auto bytes = read_bytes(path);
        (void)option_roles_detail::decode_checkpoint(
            bytes, param_init::checkpoint_context_from_layout(config, param_init::compute_layout(config)));
    }
    std::string device_name() const override { return "host-fake"; }
    float peak_memory_mb() const override { return 0.0f; }
};
}  // namespace

Model* create_model() { return new FakeModel(); }
'''


@unittest.skipUnless(shutil.which("g++"), "g++ not available")
class HostTrainPeriodicTest(unittest.TestCase):
    """Run the real train main with a host FakeModel and synthetic fixture."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="periodic-host-")
        cls.root = Path(cls._tmp.name)
        cls.old_umask = os.umask(0o077)
        cls.data = cls.root / "data"
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        fixture = subprocess.run(
            [sys.executable, str(REPO / "evals" / "od-adapter" /
                                  "synthetic_realnl_train_fixture.py"),
             "--out", str(cls.data)],
            cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
        if fixture.returncode != 0:
            raise RuntimeError(fixture.stdout + fixture.stderr)
        source = cls.root / "host_driver.cpp"
        cls.driver = cls.root / "host_driver"
        source.write_text(HOST_DRIVER)
        compiled = subprocess.run(
            ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-I", str(REPO), str(source), "-o", str(cls.driver)],
            capture_output=True, text=True, timeout=180)
        if compiled.returncode != 0:
            raise RuntimeError(compiled.stdout + compiled.stderr)

    @classmethod
    def tearDownClass(cls):
        os.umask(cls.old_umask)
        cls._tmp.cleanup()

    def run_driver(self, name, *args, env=None):
        case = self.root / name
        case.mkdir(exist_ok=True)
        return subprocess.run(
            [str(self.driver), "--data", str(self.data), *map(str, args)],
            cwd=case, env=env, capture_output=True, text=True, timeout=120)

    def test_startup_wrong_mode_directory_rejected_before_model(self):
        case = self.root / "startup-wrong-mode"
        case.mkdir()
        (case / "periodic").mkdir(mode=0o755)
        os.chmod(case / "periodic", 0o755)
        result = self.run_driver(
            "startup-wrong-mode", "--time-budget", 60, "--max-steps", 2,
            "--batch-size", 1, "--seq-len", 1024, "--eval-batches", 1,
            "--save-at", 1, "--save-dir", "periodic", "--output", "final.bin")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("periodic save directory error", result.stderr)
        self.assertNotIn("FAKE_MODEL_INIT", result.stdout)
        self.assertEqual(stat.S_IMODE((case / "periodic").lstat().st_mode), 0o755)

    def test_missed_steps_still_evaluate_and_final_save_then_exit_nonzero(self):
        result = self.run_driver(
            "missed-steps", "--time-budget", "1e-12", "--max-steps", 2,
            "--batch-size", 1, "--seq-len", 1024, "--eval-batches", 1,
            "--save-at", "1,2", "--save-dir", "periodic", "--output", "final.bin")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("periodic checkpoint missed-step error", result.stderr)
        self.assertIn("scheduled step 1", result.stderr)
        self.assertIn("scheduled step 2", result.stderr)
        self.assertRegex(result.stdout, r"num_steps:\s+0\b")
        self.assertIn("evaluating on", result.stdout)
        self.assertIn("val_nll:", result.stdout)
        self.assertIn("saved checkpoint to final.bin", result.stdout)
        final = self.root / "missed-steps" / "final.bin"
        self.assertEqual(final.stat().st_size, 12071516)
        self.assertEqual(list((self.root / "missed-steps" / "periodic").iterdir()), [])

    def test_short_periodic_write_is_fatal_and_artifact_remains(self):
        env = os.environ.copy()
        env["PERIODIC_TEST_SHORT_WRITE"] = "1"
        result = self.run_driver(
            "short-write", "--time-budget", 60, "--max-steps", 1,
            "--batch-size", 1, "--seq-len", 1024, "--eval-batches", 1,
            "--save-at", 1, "--save-dir", "periodic", "--output", "final.bin",
            env=env)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("periodic checkpoint readback failed", result.stderr)
        self.assertNotIn("periodic_checkpoint step=", result.stdout)
        artifact = self.root / "short-write" / "periodic" / "step1.bin"
        self.assertEqual(artifact.stat().st_size, 12071515)
        self.assertEqual(stat.S_IMODE(artifact.lstat().st_mode), 0o600)

    def test_final_save_failure_returns_nonzero_after_metrics(self):
        result = self.run_driver(
            "final-save-failure", "--time-budget", 60, "--max-steps", 1,
            "--batch-size", 1, "--seq-len", 1024, "--eval-batches", 1,
            "--output", "absent-parent/final.bin")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("save error:", result.stderr)
        self.assertIn("val_nll:", result.stdout)
        self.assertRegex(result.stdout, r"num_steps:\s+1\b")
        self.assertNotIn("saved checkpoint to", result.stdout)

    def test_default_off_success_is_deterministic(self):
        common = ("--time-budget", 60, "--max-steps", 2,
                  "--batch-size", 1, "--seq-len", 1024,
                  "--eval-batches", 1, "--seed", 42, "--output", "final.bin")
        first = self.run_driver("default-off-a", *common)
        second = self.run_driver("default-off-b", *common)
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertNotIn("periodic_checkpoint", first.stdout + first.stderr)
        self.assertNotIn("missed-step", first.stdout + first.stderr)
        first_bytes = (self.root / "default-off-a" / "final.bin").read_bytes()
        second_bytes = (self.root / "default-off-b" / "final.bin").read_bytes()
        self.assertEqual(hashlib.sha256(first_bytes).hexdigest(),
                         hashlib.sha256(second_bytes).hexdigest())
        for prefix in ("val_nll:", "val_acc:", "num_steps:", "seed:", "train_examples:"):
            first_line = next(line for line in first.stdout.splitlines()
                              if line.startswith(prefix))
            second_line = next(line for line in second.stdout.splitlines()
                               if line.startswith(prefix))
            self.assertEqual(first_line, second_line)

    def test_default_off_matches_base_head_numerics_rng_and_bytes(self):
        baseline = self.root / "base-head"
        shutil.copytree(REPO / "src", baseline / "src")
        for relative in ("src/train.cpp", "src/common.h"):
            shown = subprocess.run(
                ["git", "show", f"{BASE_HEAD}:{relative}"], cwd=REPO,
                capture_output=True, check=True, timeout=30)
            (baseline / relative).write_bytes(shown.stdout)
        source = self.root / "base_host_driver.cpp"
        driver = self.root / "base_host_driver"
        source.write_text(HOST_DRIVER)
        compiled = subprocess.run(
            ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-I", str(baseline), str(source), "-o", str(driver)],
            capture_output=True, text=True, timeout=180)
        self.assertEqual(compiled.returncode, 0, compiled.stderr)

        common = ("--time-budget", 60, "--max-steps", 2,
                  "--batch-size", 1, "--seq-len", 1024,
                  "--eval-batches", 1, "--seed", 42, "--output", "final.bin")
        current = self.run_driver("default-off-current-ab", *common)
        base_case = self.root / "default-off-base-ab"
        base_case.mkdir()
        base = subprocess.run(
            [str(driver), "--data", str(self.data), *map(str, common)],
            cwd=base_case, capture_output=True, text=True, timeout=120)
        self.assertEqual(current.returncode, 0, current.stdout + current.stderr)
        self.assertEqual(base.returncode, 0, base.stdout + base.stderr)

        current_digests = [line for line in current.stdout.splitlines()
                           if line.startswith(("FAKE_MODEL_INIT", "FAKE_TRAIN_BATCH"))]
        base_digests = [line for line in base.stdout.splitlines()
                        if line.startswith(("FAKE_MODEL_INIT", "FAKE_TRAIN_BATCH"))]
        self.assertEqual(current_digests, base_digests)
        self.assertEqual(len(current_digests), 3)
        for prefix in ("val_nll:", "val_brier:", "val_kl:", "val_acc:", "val_ece:",
                       "num_steps:", "train_examples:", "seed:", "num_params_M:"):
            current_line = next(line for line in current.stdout.splitlines()
                                if line.startswith(prefix))
            base_line = next(line for line in base.stdout.splitlines()
                             if line.startswith(prefix))
            self.assertEqual(current_line, base_line)
        self.assertEqual((self.root / "default-off-current-ab" / "final.bin").read_bytes(),
                         (base_case / "final.bin").read_bytes())


class RunnerPeriodicTest(unittest.TestCase):
    def setUp(self):
        self.old_workdir = modal_run.REMOTE_WORKDIR
        self.old_volume_mount = modal_run.VOLUME_MOUNT
        self.old_umask = os.umask(0o077)

    def tearDown(self):
        modal_run.REMOTE_WORKDIR = self.old_workdir
        modal_run.VOLUME_MOUNT = self.old_volume_mount
        os.umask(self.old_umask)

    def args(self, output, train_args="--save-at 3000,4000 --save-dir periodic", **overrides):
        parser = modal_run.build_parser()
        argv = ["--time-budget", "1800", "--max-steps", "4000", "--keep",
                "--periodic-out", str(output), "--train-args", train_args]
        for key, value in overrides.items():
            argv.extend([key, str(value)])
        args = parser.parse_args(argv)
        modal_run.validate_args(parser, args)
        return args

    def marker_lines(self, files, spec, steps=None):
        selected = set(steps) if steps is not None else None
        lines = []
        for item in spec:
            if selected is not None and item["step"] not in selected:
                continue
            payload = files.get(item["relative"])
            if payload is None:
                continue
            lines.append(
                f"periodic_checkpoint step={item['step']} path={item['relative']} "
                f"bytes={len(payload)} sha256={hashlib.sha256(payload).hexdigest()}")
        return lines

    def command_for(self, lines, returncode=0):
        command = ("printf '%s\\n' " + " ".join(shlex.quote(line) for line in lines)
                   if lines else ":")
        return f"{command}; exit {returncode}"

    def execute_remote(self, files, command=None, run_tag="run123", setup=None,
                       train_args="--save-at 3000,4000 --save-dir periodic",
                       save_to_volume=True):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        workdir = root / "work"
        volume_dir = root / "volume"
        workdir.mkdir()
        volume_dir.mkdir()
        modal_run.REMOTE_WORKDIR = str(workdir)
        modal_run.VOLUME_MOUNT = str(volume_dir)
        if train_args:
            args = self.args(root / "out", train_args=train_args)
        else:
            parser = modal_run.build_parser()
            args = parser.parse_args(
                ["--time-budget", "1800", "--max-steps", "4000", "--keep"])
            modal_run.validate_args(parser, args)
        spec = args.periodic_spec
        if command is None:
            command = self.command_for(self.marker_lines(files, spec))
        source = modal_run.render_app_source(
            args, modal_run.build_command(args), run_tag, save_to_volume)
        compile(source, "remote_periodic_app.py", "exec")

        class FakeApp:
            def function(self, *args, **kwargs):
                return lambda function: function

            def local_entrypoint(self):
                return lambda function: function

        class FakeImage:
            @classmethod
            def from_registry(cls, *args, **kwargs):
                return cls()

            def apt_install(self, *args, **kwargs):
                return self

        class FakeVolume:
            def __init__(self):
                self.commits = 0

            def commit(self):
                self.commits += 1

        fake_volume = FakeVolume()
        fake_modal = types.ModuleType("modal")
        fake_modal.App = lambda name: FakeApp()
        fake_modal.Image = FakeImage
        fake_modal.Volume = types.SimpleNamespace(
            from_name=lambda name, create_if_missing: fake_volume)
        if setup:
            setup(root)
        namespace = {"__name__": "periodic_remote_test"}
        with mock.patch.dict(sys.modules, {"modal": fake_modal}):
            exec(source, namespace)
        real_run = subprocess.run
        real_popen = subprocess.Popen

        def fake_subprocess_run(argv, **kwargs):
            if argv == ["nvidia-smi"] or argv[-1] == "nvidia-smi":
                return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
            return real_run(argv, **kwargs)

        def fake_subprocess_popen(argv, **kwargs):
            return real_popen(argv, **kwargs)

        namespace["subprocess"] = types.SimpleNamespace(
            run=fake_subprocess_run, Popen=fake_subprocess_popen,
            PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT)
        blob = gzip.compress(pickle.dumps(files))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = namespace["run_experiment"](
                command, blob, False, save_to_volume, run_tag)
        return result, output.getvalue(), root, fake_volume

    def test_spec_validation_render_and_legacy_parse_path(self):
        self.assertEqual(modal_run.periodic_save_spec(""), [])
        # No periodic flag means no new shlex parse in the periodic parser.
        self.assertEqual(modal_run.periodic_save_spec("--eval-every 'unterminated"), [])
        expected = modal_run.periodic_save_spec(
            "--save-at 3000,4000 --save-dir periodic")
        self.assertEqual([item["step"] for item in expected], [3000, 4000])
        self.assertEqual([item["name"] for item in expected],
                         ["step3000.bin", "step4000.bin"])
        self.assertEqual(modal_run.periodic_save_spec(
            "--save-at=3000,4000 --save-dir=periodic"), expected)
        for invalid in ("--save-at 3000", "--save-dir periodic",
                        "--save-at 3000,3000 --save-dir periodic",
                        "--save-at 4000,3000 --save-dir periodic",
                        "--save-at 0 --save-dir periodic",
                        "--save-at 3000, --save-dir periodic",
                        "--save-at 3000 --save-dir ../periodic",
                        "--save-at 3000 --save-dir data",
                        "--save-at 3000 --save-dir .git",
                        "--save-at 3000 --save-dir .ssh",
                        "--save-at 3000 --save-dir .hidden",
                        "--save-at 3000 --save-dir _private",
                        "--save-at 3000 --save-dir periodic --save-dir other",
                        "--save-at '3000 --save-dir periodic"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                modal_run.periodic_save_spec(invalid)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "out"
            parser = modal_run.build_parser()
            malformed = parser.parse_args(
                ["--time-budget", "1800", "--max-steps", "4000", "--keep",
                 "--periodic-out", str(output), "--train-args",
                 "--save-at '3000 --save-dir periodic"])
            with contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                modal_run.validate_args(parser, malformed)
            legacy = parser.parse_args(
                ["--time-budget", "1800", "--max-steps", "4000",
                 "--train-args", "--eval-every 'unterminated"])
            with self.assertRaises(ValueError):
                modal_run.validate_args(parser, legacy)

            args = self.args(output)
            source = modal_run.render_app_source(
                args, modal_run.build_command(args), "run123", True)
            compile(source, "periodic_app.py", "exec")
            self.assertIn("step3000.bin", source)
            self.assertIn("step4000.bin", source)
            self.assertNotIn("__PERIODIC_FILES__", source)
            self.assertNotIn("__REMOTE_WORKDIR__", source)
            default_args = modal_run.build_parser().parse_args(
                ["--time-budget", "1800", "--max-steps", "4000"])
            modal_run.validate_args(modal_run.build_parser(), default_args)
            default_source = modal_run.render_app_source(
                default_args, modal_run.build_command(default_args), "run123", True)
            self.assertIn("PERIODIC_FILES = []", default_source)
            compile(default_source, "default_app.py", "exec")

    def test_runner_rejects_invalid_modes_and_symlinked_parents(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parser = modal_run.build_parser()
            invalid_argv = [
                ["--time-budget", "1800", "--max-steps", "4000", "--keep",
                 "--train-args", "--save-at 3000,4000 --save-dir periodic"],
                ["--time-budget", "1800", "--max-steps", "4000", "--keep",
                 "--periodic-out", str(root / "out"), "--train-args", ""],
                ["--time-budget", "1800", "--max-steps", "4000",
                 "--periodic-out", str(root / "out"),
                 "--train-args", "--save-at 3000,4000 --save-dir periodic"],
                ["--time-budget", "1800", "--max-steps", "4000", "--keep",
                 "--no-volume-save", "--periodic-out", str(root / "out"),
                 "--train-args", "--save-at 3000,4000 --save-dir periodic"],
                ["--time-budget", "1800", "--max-steps", "4000", "--keep",
                 "--periodic-out", "relative-out",
                 "--train-args", "--save-at 3000,4000 --save-dir periodic"],
                ["--time-budget", "1800", "--max-steps", "3000", "--keep",
                 "--periodic-out", str(root / "out"),
                 "--train-args", "--save-at 3000,4000 --save-dir periodic"],
                ["--infer", "--periodic-out", str(root / "out"),
                 "--train-args", "--save-at 3000,4000 --save-dir periodic"],
            ]
            for argv in invalid_argv:
                with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                    args = parser.parse_args(argv)
                    with self.assertRaises(SystemExit):
                        modal_run.validate_args(parser, args)
            existing = root / "existing"
            existing.mkdir()
            with contextlib.redirect_stderr(io.StringIO()):
                args = parser.parse_args(
                    ["--time-budget", "1800", "--max-steps", "4000", "--keep",
                     "--periodic-out", str(existing),
                     "--train-args", "--save-at 3000,4000 --save-dir periodic"])
                with self.assertRaises(SystemExit):
                    modal_run.validate_args(parser, args)

            real_parent = root / "real-parent"
            real_parent.mkdir()
            link_parent = root / "link-parent"
            link_parent.symlink_to(real_parent, target_is_directory=True)
            with contextlib.redirect_stderr(io.StringIO()):
                args = parser.parse_args(
                    ["--time-budget", "1800", "--max-steps", "4000", "--keep",
                     "--periodic-out", str(link_parent / "out"),
                     "--train-args", "--save-at 3000,4000 --save-dir periodic"])
                with self.assertRaises(SystemExit):
                    modal_run.validate_args(parser, args)
            self.assertFalse((real_parent / "out").exists())

    def test_remote_preserves_exact_periodic_files_and_final_separately(self):
        files = {
            "checkpoint.bin": b"final",
            "periodic/step3000.bin": b"three",
            "periodic/step4000.bin": b"four",
        }
        result, output, root, fake_volume = self.execute_remote(files)
        self.assertEqual(result, 0, output)
        self.assertGreaterEqual(fake_volume.commits, 2)
        for name, payload in (("step3000.bin", b"three"), ("step4000.bin", b"four")):
            path = root / "volume" / "run123" / "periodic" / name
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(stat.S_IMODE(path.lstat().st_mode), 0o600)
            sha = hashlib.sha256(payload).hexdigest()
            self.assertIn(f"path=run123/periodic/{name} bytes={len(payload)} sha256={sha}",
                          output)
        self.assertIn("PERIODIC_CHECKPOINT_VOLUME_COMMIT files=2 bytes=9", output)
        self.assertIn("PERIODIC_CHECKPOINT_VOLUME_PASS files=2 bytes=9", output)
        self.assertEqual((root / "volume" / "run123" / "periodic").stat().st_mode & 0o777,
                         0o700)
        self.assertEqual((root / "volume" / "run123" / "checkpoint.bin").read_bytes(),
                         b"final")
        self.assertEqual((root / "volume" / "latest" / "checkpoint.bin").read_bytes(),
                         b"final")
        self.assertFalse((root / "volume" / "latest" / "periodic").exists())

    def test_remote_no_final_valid_subset_is_committed_and_incomplete_fails(self):
        files = {"periodic/step3000.bin": b"three"}
        spec = modal_run.periodic_save_spec(
            "--save-at 3000,4000 --save-dir periodic")
        command = self.command_for(self.marker_lines(files, spec), returncode=7)
        result, output, root, fake_volume = self.execute_remote(files, command)
        self.assertEqual(result, 7, output)
        preserved = root / "volume" / "run123" / "periodic" / "step3000.bin"
        self.assertEqual(preserved.read_bytes(), b"three")
        self.assertFalse((preserved.parent / "step4000.bin").exists())
        self.assertEqual(fake_volume.commits, 1)
        self.assertIn("PERIODIC_CHECKPOINT_VOLUME_COMMIT files=1 bytes=5", output)
        self.assertIn("PERIODIC_CHECKPOINT_VOLUME_ERROR", output)
        self.assertNotIn("PERIODIC_CHECKPOINT_VOLUME_PASS", output)
        self.assertIn("CHECKPOINT_VOLUME_ERROR=checkpoint.bin not found", output)
        self.assertFalse((root / "volume" / "latest" / "checkpoint.bin").exists())

    def test_remote_sha_mismatch_preserves_other_valid_file_and_final_upload(self):
        files = {"checkpoint.bin": b"final", "periodic/step3000.bin": b"three",
                 "periodic/step4000.bin": b"four"}
        spec = modal_run.periodic_save_spec(
            "--save-at 3000,4000 --save-dir periodic")
        lines = self.marker_lines(files, spec)
        lines[0] = re.sub(r"sha256=[0-9a-f]{64}", "sha256=" + "0" * 64, lines[0])
        result, output, root, _ = self.execute_remote(files, self.command_for(lines))
        self.assertNotEqual(result, 0, output)
        self.assertIn("trainer/remote SHA256 mismatch step=3000", output)
        self.assertFalse((root / "volume" / "run123" / "periodic" /
                          "step3000.bin").exists())
        self.assertEqual((root / "volume" / "run123" / "periodic" /
                          "step4000.bin").read_bytes(), b"four")
        self.assertEqual((root / "volume" / "run123" / "checkpoint.bin").read_bytes(),
                         b"final")
        self.assertEqual((root / "volume" / "latest" / "checkpoint.bin").read_bytes(),
                         b"final")
        self.assertNotIn("PERIODIC_CHECKPOINT_VOLUME_PASS", output)

    def test_remote_rejects_bad_markers_but_preserves_other_valid_artifacts(self):
        base = {"checkpoint.bin": b"final", "periodic/step3000.bin": b"three",
                "periodic/step4000.bin": b"four"}
        spec = modal_run.periodic_save_spec(
            "--save-at 3000,4000 --save-dir periodic")
        lines = self.marker_lines(base, spec)
        cases = []

        cases.append(("missing-marker", base,
                      self.command_for(self.marker_lines(base, spec, steps={3000})),
                      None, {3000}, {4000}))
        cases.append(("duplicate-marker", base,
                      self.command_for([lines[0], lines[0], lines[1]]),
                      None, {4000}, {3000}))
        extra = ("periodic_checkpoint step=9999 path=periodic/extra.bin bytes=5 "
                 f"sha256={hashlib.sha256(b'extra').hexdigest()}")
        cases.append(("extra-marker", base, self.command_for(lines + [extra]),
                      None, {3000, 4000}, set()))
        wrong_path = list(lines)
        wrong_path[0] = wrong_path[0].replace(
            "path=periodic/step3000.bin", "path=periodic/other.bin")
        cases.append(("wrong-path", base, self.command_for(wrong_path),
                      None, {4000}, {3000}))
        wrong_size = list(lines)
        wrong_size[0] = wrong_size[0].replace("bytes=5", "bytes=6")
        cases.append(("wrong-size", base, self.command_for(wrong_size),
                      None, {4000}, {3000}))
        wrong_step = list(lines)
        wrong_step[0] = wrong_step[0].replace("step=3000", "step=9999", 1)
        cases.append(("wrong-step", base, self.command_for(wrong_step),
                      None, {4000}, {3000}))
        missing_file = dict(base)
        del missing_file["periodic/step4000.bin"]
        cases.append(("missing-file-with-marker", missing_file,
                      self.command_for(lines), None, {3000}, {4000}))
        extra_file = dict(base, **{"periodic/extra.bin": b"extra"})
        cases.append(("extra-file", extra_file, None, None, {3000, 4000}, set()))
        cases.append(("wrong-file-mode", base,
                      "chmod 0644 periodic/step3000.bin; " + self.command_for(lines),
                      None, {4000}, {3000}))
        cases.append(("wrong-directory-mode", base,
                      "chmod 0755 periodic; " + self.command_for(lines),
                      None, set(), {3000, 4000}))

        def collision(root):
            target = root / "volume" / "run123" / "periodic" / "step3000.bin"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"original")
            os.chmod(target, 0o600)

        cases.append(("collision", base, None, collision, {4000}, {3000}))
        for name, files, command, setup, preserved, absent in cases:
            with self.subTest(name=name):
                result, output, root, _ = self.execute_remote(files, command, setup=setup)
                self.assertNotEqual(result, 0, output)
                self.assertIn("PERIODIC_CHECKPOINT_VOLUME_ERROR", output)
                self.assertNotIn("PERIODIC_CHECKPOINT_VOLUME_PASS", output)
                # A periodic failure never suppresses the independent final upload.
                self.assertEqual((root / "volume" / "run123" /
                                  "checkpoint.bin").read_bytes(), b"final")
                self.assertEqual((root / "volume" / "latest" /
                                  "checkpoint.bin").read_bytes(), b"final")
                for step in preserved:
                    path = (root / "volume" / "run123" / "periodic" /
                            f"step{step}.bin")
                    self.assertTrue(path.is_file(), (name, step, output))
                for step in absent:
                    path = (root / "volume" / "run123" / "periodic" /
                            f"step{step}.bin")
                    if name == "collision" and step == 3000:
                        self.assertEqual(path.read_bytes(), b"original")
                    else:
                        self.assertFalse(path.exists(), (name, step, output))

    def test_remote_default_off_path_is_unchanged(self):
        result, output, root, fake_volume = self.execute_remote(
            {"checkpoint.bin": b"final"}, command=":", train_args="")
        self.assertEqual(result, 0, output)
        self.assertEqual(fake_volume.commits, 1)
        self.assertEqual((root / "volume" / "latest" / "checkpoint.bin").read_bytes(),
                         b"final")
        self.assertNotIn("PERIODIC_CHECKPOINT", output)
        self.assertIn("CHECKPOINT_VOLUME_PATH=run123/checkpoint.bin", output)

    def chain_output(self, spec, payloads, steps=None, partial=False):
        selected = list(spec) if steps is None else [
            item for item in spec if item["step"] in steps]
        files = {item["relative"]: payloads[item["name"]] for item in selected}
        trainer = self.marker_lines(files, spec, steps={item["step"] for item in selected})
        volume = []
        for item in selected:
            payload = payloads[item["name"]]
            volume.append(
                f"PERIODIC_CHECKPOINT_VOLUME step={item['step']} "
                f"path=run123/{item['relative']} bytes={len(payload)} "
                f"sha256={hashlib.sha256(payload).hexdigest()}")
        total = sum(len(payloads[item["name"]]) for item in selected)
        commit = f"PERIODIC_CHECKPOINT_VOLUME_COMMIT files={len(selected)} bytes={total}"
        if partial:
            return "\n".join(trainer + [
                "PERIODIC_CHECKPOINT_VOLUME_ERROR=incomplete scheduled set",
                commit] + volume) + "\n"
        passed = f"PERIODIC_CHECKPOINT_VOLUME_PASS files={len(spec)} bytes={total}"
        return "\n".join(trainer + [commit] + volume + [passed]) + "\n"

    def local_volume_fixture(self, root, payloads):
        volume = root / "volume"
        for name, payload in payloads.items():
            path = volume / "run123" / "periodic" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            os.chmod(path, 0o600)
        return volume

    def local_fake_run(self, volume, tamper=None):
        tamper = tamper or {}

        def fake_run(argv, **kwargs):
            self.assertEqual(argv[:3], ["modal", "volume", "get"])
            remote_path = argv[4]
            destination_dir = Path(argv[5])
            if remote_path.endswith("meta.json"):
                return subprocess.CompletedProcess(argv, 1, stdout="", stderr="")
            source = volume / remote_path
            if not source.is_file():
                return subprocess.CompletedProcess(argv, 1, stdout="", stderr="")
            destination = destination_dir / os.path.basename(remote_path)
            if remote_path in tamper:
                destination.write_bytes(tamper[remote_path])
            else:
                shutil.copyfile(source, destination)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        return fake_run

    def test_local_download_verifies_full_chain_and_modes(self):
        spec = modal_run.periodic_save_spec(
            "--save-at 3000,4000 --save-dir periodic")
        payloads = {"step3000.bin": b"three", "step4000.bin": b"four"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            volume = self.local_volume_fixture(root, payloads)
            output = self.chain_output(spec, payloads)
            args = self.args(root / "out")
            args.volume = "volume"
            with mock.patch.object(modal_run.subprocess, "run",
                                   self.local_fake_run(volume)):
                with contextlib.redirect_stdout(io.StringIO()) as captured:
                    completed = modal_run.download_periodic_checkpoints(
                        args, spec, "run123", output)
            self.assertEqual(len(completed), 2)
            self.assertEqual(captured.getvalue().count("PERIODIC_CHECKPOINT_DOWNLOAD_PASS"), 2)
            for name, payload in payloads.items():
                path = root / "out" / name
                self.assertEqual(path.read_bytes(), payload)
                self.assertEqual(stat.S_IMODE(path.lstat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((root / "out").lstat().st_mode), 0o700)

            lines = output.splitlines()
            trainer_index = next(i for i, line in enumerate(lines)
                                 if line.startswith("periodic_checkpoint step=3000"))
            volume_line = next(line for line in lines
                               if line.startswith("PERIODIC_CHECKPOINT_VOLUME step=3000"))
            negative = {
                "missing-trainer": "\n".join(
                    line for line in lines
                    if not line.startswith("periodic_checkpoint step=3000")) + "\n",
                "duplicate-trainer": "\n".join(
                    lines[:trainer_index + 1] + [lines[trainer_index]] +
                    lines[trainer_index + 1:]) + "\n",
                "extra-trainer": output +
                    "periodic_checkpoint step=9999 path=periodic/x.bin bytes=1 "
                    f"sha256={'0' * 64}\n",
                "duplicate-volume": output + volume_line + "\n",
                "wrong-volume-path": output.replace(
                    "path=run123/periodic/step3000.bin",
                    "path=run123/periodic/wrong.bin", 1),
                "missing-pass": "\n".join(
                    line for line in lines
                    if not line.startswith("PERIODIC_CHECKPOINT_VOLUME_PASS")) + "\n",
            }
            for name, candidate in negative.items():
                with self.subTest(name=name):
                    with self.assertRaises(RuntimeError):
                        modal_run.periodic_volume_records(candidate, spec, "run123")

    def test_local_mismatch_and_short_download_keep_other_valid_files(self):
        spec = modal_run.periodic_save_spec(
            "--save-at 3000,4000 --save-dir periodic")
        payloads = {"step3000.bin": b"three", "step4000.bin": b"four"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            volume = self.local_volume_fixture(root, payloads)
            output = self.chain_output(spec, payloads)
            mismatch_lines = []
            for line in output.splitlines():
                if line.startswith("PERIODIC_CHECKPOINT_VOLUME step=3000"):
                    line = re.sub(r"sha256=[0-9a-f]{64}", "sha256=" + "0" * 64, line)
                mismatch_lines.append(line)
            mismatch_output = "\n".join(mismatch_lines) + "\n"
            args = self.args(root / "mismatch")
            args.volume = "volume"
            with mock.patch.object(modal_run.subprocess, "run",
                                   self.local_fake_run(volume)):
                with contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(RuntimeError):
                        modal_run.download_periodic_checkpoints(
                            args, spec, "run123", mismatch_output)
            self.assertFalse((root / "mismatch" / "step3000.bin").exists())
            self.assertEqual((root / "mismatch" / "step4000.bin").read_bytes(), b"four")

            tamper = {"run123/periodic/step3000.bin": b"TTTTT"}
            args = self.args(root / "tampered")
            args.volume = "volume"
            with mock.patch.object(modal_run.subprocess, "run",
                                   self.local_fake_run(volume, tamper)):
                with contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(RuntimeError):
                        modal_run.download_periodic_checkpoints(
                            args, spec, "run123", output)
            # Failed downloads are not silently cleaned up; the other valid
            # artifact is still retrieved and verified.
            self.assertEqual((root / "tampered" / "step3000.bin").read_bytes(), b"TTTTT")
            self.assertEqual((root / "tampered" / "step4000.bin").read_bytes(), b"four")

    def test_local_valid_subset_downloads_before_incomplete_error(self):
        spec = modal_run.periodic_save_spec(
            "--save-at 3000,4000 --save-dir periodic")
        payloads = {"step3000.bin": b"three", "step4000.bin": b"four"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            volume = self.local_volume_fixture(root, payloads)
            output = self.chain_output(spec, payloads, steps={3000}, partial=True)
            args = self.args(root / "out")
            args.volume = "volume"
            with mock.patch.object(modal_run.subprocess, "run",
                                   self.local_fake_run(volume)):
                with contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(RuntimeError) as caught:
                        modal_run.download_periodic_checkpoints(
                            args, spec, "run123", output)
            self.assertIn("incomplete", str(caught.exception))
            self.assertEqual((root / "out" / "step3000.bin").read_bytes(), b"three")
            self.assertFalse((root / "out" / "step4000.bin").exists())

            existing = root / "existing"
            existing.mkdir()
            sentinel = existing / "sentinel"
            sentinel.write_bytes(b"preserved")
            existing_args = self.args(root / "unused")
            existing_args.periodic_out = str(existing)
            with self.assertRaises(RuntimeError):
                modal_run.download_periodic_checkpoints(
                    existing_args, spec, "run123", output)
            self.assertEqual(sentinel.read_bytes(), b"preserved")

    def run_mocked_main(self, argv, output, final_result=True, periodic_error=False):
        calls = []

        class FakeProc:
            def __init__(self):
                self.stdout = io.StringIO(output)
                self.returncode = 0

            def wait(self, timeout=None):
                return self.returncode

        def fake_final(*args, **kwargs):
            calls.append("final")
            return final_result

        def fake_periodic(*args, **kwargs):
            calls.append("periodic")
            if periodic_error:
                raise RuntimeError("injected periodic retrieval failure")
            return []

        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(modal_run.subprocess, "Popen", return_value=FakeProc()), \
                mock.patch.object(modal_run, "render_app_source", return_value="# fake\n"), \
                mock.patch.object(modal_run, "fetch_from_volume", side_effect=fake_final), \
                mock.patch.object(modal_run, "download_periodic_checkpoints",
                                  side_effect=fake_periodic), \
                mock.patch.object(sys, "argv", ["modal_run.py"] + argv), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as caught:
                modal_run.main()
        return caught.exception.code, calls, stdout.getvalue(), stderr.getvalue()

    def final_markers(self):
        payload = b"final"
        return (f"CHECKPOINT_VOLUME_PATH=run123/checkpoint.bin\n"
                f"CHECKPOINT_VOLUME_SIZE={len(payload)}\n"
                f"CHECKPOINT_VOLUME_SHA256={hashlib.sha256(payload).hexdigest()}\n")

    def test_local_main_final_then_periodic_and_no_early_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = str(Path(temporary) / "out")
            argv = ["--time-budget", "1800", "--max-steps", "4000", "--keep",
                    "--periodic-out", output, "--train-args",
                    "--save-at 3000,4000 --save-dir periodic"]
            code, calls, _, _ = self.run_mocked_main(argv, self.final_markers())
            self.assertEqual(code, 0)
            self.assertEqual(calls, ["final", "periodic"])

            code, calls, _, error = self.run_mocked_main(
                argv, self.final_markers(), periodic_error=True)
            self.assertEqual(code, 1)
            self.assertEqual(calls, ["final", "periodic"])
            self.assertIn("periodic checkpoint retrieval FAILED", error)

            code, calls, _, error = self.run_mocked_main(
                argv, self.final_markers(), final_result=False)
            self.assertEqual(code, 1)
            self.assertEqual(calls, ["final", "periodic"])
            self.assertIn("final checkpoint retrieval FAILED", error)

    def test_local_main_default_off_success_is_unchanged(self):
        argv = ["--time-budget", "1800", "--max-steps", "4000", "--keep"]
        code, calls, _, _ = self.run_mocked_main(argv, self.final_markers())
        self.assertEqual(code, 0)
        self.assertEqual(calls, ["final"])
        code, calls, _, _ = self.run_mocked_main(argv[:-1], "")
        self.assertEqual(code, 0)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
