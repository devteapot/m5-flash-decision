#!/usr/bin/env python3
"""Focused tests for the active-path remediation (turn 2): v2 infer source,
CMake infer target, runner file lists / CPU rejection, CLI budget validation,
and the legacy-scanner cleanliness goal.

Hermetic by construction: the runner modules are copied into a temp directory
and loaded from there, so their REPO_ROOT / POOL_DIR point at the temp copy.
Tests call pure parser and command-render functions on those copies and compile
host-side argument-parser tests. Pool run_job() appears only with its subprocess
module fully mocked to capture shell argv. Tests never call runner main(), submit(),
a train/infer driver main, an unmocked pool subprocess, or any provider/network/GPU
path. Real pool state is never touched.

Run from the repo root:
    python3 tools/test_active_path.py
"""

import contextlib
import importlib.util
import io
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cpp_function(source, signature):
    """Return one C++ function body for source-level boundary regressions."""
    start = source.index(signature)
    opening = source.index("{", start)
    depth = 0
    for index in range(opening, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start:index + 1]
    raise AssertionError(f"unterminated C++ function: {signature}")


def protocol_dtype_errors(interface, train_argv, train_declared,
                          train_eval_declared, eval_argv, eval_declared,
                          gpu_sm_major=None, gpu_sm_minor=None):
    """Reference fail-closed rules for a FUTURE decision-v2 protocol fixture.

    This is a test oracle for dtype argument consistency, not execution authority.
    Train-time eval shares the training dtype. Standalone infer declares its own
    dtype. Every protocol pins a GPU sm major, and either BF16 path requires sm_80.
    FP16 (pod-t4-fp16) requires sm_75+: on sm major 7 the minor must be pinned
    and >= 5 (fail closed when the minor is unknown).
    """
    if interface != "decision-v2":
        return [f"unsupported interface requiring a separate ruling: {interface}"]
    errors = []
    valid_dtypes = ("fp32", "bf16", "fp16")

    def dtype_indices(argv):
        return [index for index, token in enumerate(argv)
                if token == "--compute-dtype" or
                token.startswith("--compute-dtype=")]

    train_indices = dtype_indices(train_argv)
    if len(train_indices) != 1:
        errors.append("train requires exactly one explicit --compute-dtype")
    else:
        index = train_indices[0]
        if (train_argv[index] != "--compute-dtype" or
                index + 1 >= len(train_argv) or
                train_argv[index + 1] not in valid_dtypes):
            errors.append("train dtype must use a separate valid fp32|bf16|fp16 value")
        elif train_declared != train_argv[index + 1]:
            errors.append("train declaration does not match train argv")
    if train_declared not in valid_dtypes:
        errors.append("train dtype declaration is missing or invalid")
    if eval_declared not in valid_dtypes:
        errors.append("standalone infer dtype declaration is missing or invalid")
    eval_indices = dtype_indices(eval_argv)
    if len(eval_indices) != 1:
        errors.append("standalone infer requires exactly one explicit --compute-dtype")
    else:
        index = eval_indices[0]
        if (eval_argv[index] != "--compute-dtype" or
                index + 1 >= len(eval_argv) or
                eval_argv[index + 1] not in valid_dtypes):
            errors.append("standalone infer dtype must use a separate valid fp32|bf16|fp16 value")
        elif eval_declared != eval_argv[index + 1]:
            errors.append("standalone infer declaration does not match eval argv")
    if (not isinstance(gpu_sm_major, int) or
            isinstance(gpu_sm_major, bool)):
        errors.append("protocol must pin an integer GPU sm major")
    elif ((train_declared == "bf16" or eval_declared == "bf16") and
          gpu_sm_major < 8):
        errors.append("bf16 requires sm_80 or newer")
    elif train_declared == "fp16" or eval_declared == "fp16":
        if gpu_sm_major < 7:
            errors.append("fp16 requires sm_75 or newer")
        elif gpu_sm_major == 7:
            if (not isinstance(gpu_sm_minor, int) or
                    isinstance(gpu_sm_minor, bool)):
                errors.append("fp16 on sm major 7 must pin the integer sm minor "
                              "(sm_75+ required)")
            elif gpu_sm_minor < 5:
                errors.append("fp16 requires sm_75 or newer")
    if train_eval_declared != train_declared:
        errors.append("train-time eval must be explicit and match the single model dtype")
    return errors


def matched_protocol_dtype_errors(left, right):
    """Apply the single-protocol rules and compare matched-arm dtype pins."""
    errors = ([f"left: {error}" for error in protocol_dtype_errors(**left)] +
              [f"right: {error}" for error in protocol_dtype_errors(**right)])
    for field in ("interface", "train_declared", "train_eval_declared",
                  "eval_declared", "gpu_sm_major"):
        if left.get(field) != right.get(field):
            errors.append(f"matched arms differ in {field}")
    return errors


class ActivePathTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        # Hermetic copies of the runners (pool.py keeps its pool/ layout so
        # POOL_DIR resolves inside the temp dir).
        shutil.copy(REPO / "modal_run.py", self.tmp / "modal_run.py")
        shutil.copy(REPO / "colab_run.py", self.tmp / "colab_run.py")
        (self.tmp / "pool").mkdir()
        shutil.copy(REPO / "pool" / "pool.py", self.tmp / "pool" / "pool.py")
        self.modal = load_module("modal_under_test", self.tmp / "modal_run.py")
        self.colab = load_module("colab_under_test", self.tmp / "colab_run.py")
        self.pool = load_module("pool_under_test", self.tmp / "pool" / "pool.py")

    def tearDown(self):
        self._tmp.cleanup()

    def expect_rejected(self, fn, *args):
        """Assert fn(*args) raises SystemExit (argparse parser.error), quietly."""
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                fn(*args)

    # --- v2 infer source + CMake target -----------------------------------
    def test_infer_source_is_v2(self):
        src = (REPO / "src" / "infer.cpp").read_text()
        for marker in ("eval_probs", "load_meta", "Dataset", "create_model",
                       "MODEL_INTERFACE_JEV_V2", "infer_nll", "infer_acc"):
            self.assertIn(marker, src)
        for legacy in ("eval_batch", "num_seqs", "seq_mask", "model_cpu",
                       "action_names", "loss_action", "num_tokens_action"):
            self.assertNotIn(legacy, src)

    def test_infer_initial_batch_capacity_contract(self):
        """Source-level capacity contract; device allocation needs a GPU probe.

        Updated for lead-capacity-main-backport-v1: train.cpp gains an opt-in
        --init-batch N (default 32 = incumbent). The former
        assertNotIn("init_batch", train) pin is replaced by semantic assertions
        that the train-side opt-in (a) defaults to the incumbent 32, (b) wires
        through ModelConfig::init_batch, and (c) gates its capacity print on the
        non-default path so default-off output stays byte-identical. infer.cpp
        behavior is unchanged. Backported from fc7ca6c (probe-verified
        93.1% VRAM reduction at B=1, all val metrics bit-identical).
        """
        model_h = (REPO / "src" / "model.h").read_text()
        infer = (REPO / "src" / "infer.cpp").read_text()
        model = (REPO / "src" / "model.cu").read_text()
        train = (REPO / "src" / "train.cpp").read_text()
        self.assertIn("int init_batch = 32;", model_h)
        self.assertIn("cfg.init_batch = 1;", infer)
        self.assertIn("max_B_ = cfg.init_batch;", model)
        self.assertNotIn("max_B_ = 32;", model)
        # Train-side opt-in (lead-capacity-main-backport-v1): default 32 =
        # incumbent, wired through cfg.init_batch, print gated on non-default.
        self.assertIn("int init_batch = 32;", train)
        self.assertIn('a == "--init-batch"', train)
        self.assertIn("cfg.init_batch = args.init_batch;", train)
        self.assertIn("if (args.init_batch != 32)", train)
        self.assertIn("--init-batch must be >= 1", train)
        self.assertIn('std::printf("init_batch: %d\\n", cfg.init_batch);', infer)
        self.assertIn('if (B < 1 || T < 1) fail("batch/sequence capacity must be positive");',
                      model)
        self.assertIn("max_B_ = std::max(max_B_, B);", model)
        self.assertIn("max_T_ = std::max(max_T_, T);", model)
        old_bytes = 4 * 32 * 8 * 2304 * 2304 * 4
        new_bytes = 4 * 1 * 8 * 2304 * 2304 * 4
        self.assertEqual(old_bytes, 21743271936)
        self.assertEqual(old_bytes / (1024 ** 3), 20.25)
        self.assertEqual(new_bytes, 679477248)
        self.assertEqual(new_bytes / (1024 ** 2), 648.0)
        self.assertEqual(old_bytes, 32 * new_bytes)
        h4_floor_mib = 4 * 1 * 4 * 2304 * 2304 * 4 / (1024 * 1024)
        self.assertEqual(h4_floor_mib, 324.0)

    def test_cmake_builds_train_and_infer_cuda_only(self):
        cmake = (REPO / "CMakeLists.txt").read_text()
        self.assertIn("add_executable(train", cmake)
        self.assertIn("add_executable(infer", cmake)
        self.assertIn("target_link_libraries(infer", cmake)
        self.assertIn("add_library(model_impl STATIC src/model.cu)", cmake)
        self.assertIn("FATAL_ERROR", cmake)
        self.assertNotIn("model_cpu", cmake)

    # --- turn-8 active-code cleanup contracts (IC-9) -------------------------
    def test_train_cpp_requires_explicit_budget(self):
        src = (REPO / "src" / "train.cpp").read_text()
        self.assertNotRegex(src, r"time_budget_sec\s*=\s*300")   # no 300 s default
        self.assertIn("time_budget_set", src)                     # supply tracked
        self.assertIn("--time-budget is required", src)           # clear error
        self.assertIn("time_budget_sec <= 0", src)                # nonpositive rejected

    def test_model_h_v1_compat_removed(self):
        src = (REPO / "src" / "model.h").read_text()
        for legacy in ("loss_all", "loss_action", "num_tokens_all",
                       "num_tokens_action", "num_correct_action"):
            self.assertNotIn(legacy, src)
        self.assertNotRegex(src, r"\bnum_params\s*\(")            # method removed
        self.assertNotRegex(src, r"\b(?:float|int|double)\s+accuracy\b")  # v1 field
        self.assertNotIn("source compatibility", src)             # comment removed
        for kept in ("float nll", "float brier", "int num_examples",
                     "int num_params = 0"):                       # v2 semantics kept
            self.assertIn(kept, src)

    def test_model_cu_no_removed_api_refs(self):
        src = (REPO / "src" / "model.cu").read_text()
        self.assertNotRegex(src, r"\bnum_params\s*\(")
        for legacy in ("loss_all", "loss_action", "num_tokens_all",
                       "num_tokens_action", "num_correct_action"):
            self.assertNotIn(legacy, src)

    def test_ssm_scan_channel_parallel_launch_contract(self):
        src = (REPO / "src" / "model.cu").read_text()
        self.assertIn("inline constexpr int kSsmScanBlockThreads = 128;", src)
        self.assertIn("ssm_scan_launch_grid(B, d)", src)
        for signature in ("__global__ void ssm_scan_kernel(",
                          "__global__ void ssm_scan_backward_kernel("):
            body = cpp_function(src, signature)
            self.assertIn("blockIdx.y * blockDim.x + threadIdx.x", body)
            self.assertIn("if (ex >= B || i >= d) return;", body)
            self.assertNotIn("i += blockDim.x", body)
        self.assertIn("ssm_scan_kernel<<<ssm_scan_launch_grid(B, d)", src)
        self.assertIn("ssm_scan_backward_kernel<<<ssm_scan_launch_grid(B, d)", src)
        self.assertNotIn("ssm_scan_kernel<<<B, 128>>>", src)
        self.assertNotIn("ssm_scan_backward_kernel<<<B, 128>>>", src)

    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_train_parse_args_behavioral(self):
        """Compile a harness that includes src/train.cpp (main renamed) with a
        create_model() stub and run the parse_args contract for real — no GPU
        needed because the driver main is never called."""
        harness = r'''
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
    expect_throw("missing --time-budget", {"train"});
    expect_throw("zero budget", {"train", "--time-budget", "0"});
    expect_throw("negative budget", {"train", "--time-budget", "-5"});
    expect_throw("unknown arg still rejected",
                 {"train", "--time-budget", "7200", "--bogus"});
    expect_ok("canonical", {"train", "--time-budget", "7200",
                            "--max-steps", "38400", "--seed", "42"});
    expect_ok("strict seq-len", {"train", "--time-budget", "7200",
                                 "--strict-seq-len"});
    expect_throw("strict seq-len value rejected",
                 {"train", "--time-budget", "7200", "--strict-seq-len", "true"});
    {
        std::vector<std::string> args = {"train", "--time-budget", "7200",
                                         "--max-steps", "200", "--seed", "42"};
        std::vector<char*> argv;
        for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        TrainArgs a;
        parse_args((int)argv.size(), argv.data(), a);
        if (a.time_budget_sec != 7200.0 || !a.time_budget_set ||
            a.max_steps != 200 || a.seed != 42 || a.strict_seq_len) {
            std::printf("FAIL: canonical values not stored correctly\n");
            failures++;
        } else {
            std::printf("ok: canonical values stored (budget=%.1f set=%d steps=%d seed=%llu)\n",
                        a.time_budget_sec, (int)a.time_budget_set, a.max_steps,
                        (unsigned long long)a.seed);
        }
    }
    {
        std::vector<std::string> args = {"train", "--time-budget", "7200",
                                         "--strict-seq-len"};
        std::vector<char*> argv;
        for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        TrainArgs a;
        parse_args((int)argv.size(), argv.data(), a);
        if (!a.strict_seq_len) {
            std::printf("FAIL: --strict-seq-len was not stored\n");
            failures++;
        } else {
            std::printf("ok: --strict-seq-len stored true\n");
        }
    }
    {
        TrainArgs a;  // default-constructed: must NOT carry a 300 s default
        if (a.time_budget_sec == 300.0 || a.time_budget_set) {
            std::printf("FAIL: default TrainArgs still carries a budget default\n");
            failures++;
        } else {
            std::printf("ok: default TrainArgs has no budget default\n");
        }
    }
    if (failures == 0) std::printf("PARSE_CONTRACT_OK\n");
    return failures ? 1 : 0;
}
'''
        with tempfile.TemporaryDirectory() as td:
            cpp = Path(td) / "harness.cpp"
            cpp.write_text(harness)
            exe = Path(td) / "harness"
            comp = subprocess.run(
                ["g++", "-std=c++17", "-I", str(REPO), "-o", str(exe), str(cpp)],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True,
                                 timeout=60)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PARSE_CONTRACT_OK", run.stdout)

    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_train_schedule_and_model_selection_contract(self):
        harness = r'''
#include <cmath>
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
static bool same_float(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}
static TrainArgs parse(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    TrainArgs parsed;
    parse_args((int)argv.size(), argv.data(), parsed);
    return parsed;
}
static void expect_throw(const char* name, std::vector<std::string> args) {
    try {
        (void)parse(args);
        std::printf("FAIL: %s did not throw\n", name);
        failures++;
    } catch (const std::exception& e) {
        std::printf("ok: %s rejected: %s\n", name, e.what());
    }
}
int main() {
    const float initial = 0.0003f, final = 0.00003f;
    TrainArgs defaults;
    ModelConfig model_defaults;
    check(defaults.lr_final == -1.0f && defaults.muon_lr_final == -1.0f &&
          defaults.lr_warmup == 0 && defaults.val_every_steps == 0 &&
          defaults.best_output_path.empty(), "schedule/model-selection defaults must be off");
    check(model_defaults.muon_lr == 0.00125f, "incumbent Muon default changed");
    check(same_float(scheduled_lr(initial, -1.0f, 123, 1000, 0), initial),
          "default-off schedule is not bit-identical");
    check(same_float(scheduled_lr(initial, final, 0, 101, 0), initial),
          "cosine does not start at initial LR");
    check(same_float(scheduled_lr(initial, final, 100, 101, 0), final),
          "cosine does not end at exact final LR");
    check(std::fabs(scheduled_lr(initial, final, 50, 101, 0) - 0.000165f) < 1e-9f,
          "cosine midpoint is incorrect");
    check(std::fabs(scheduled_lr(initial, final, 0, 101, 10) - 0.00003f) < 1e-9f,
          "warmup first step is incorrect");
    check(same_float(scheduled_lr(initial, final, 9, 101, 10), initial),
          "warmup does not reach initial LR");
    check(same_float(scheduled_lr(initial, final, 10, 101, 10), initial),
          "decay does not start at initial LR after warmup");
    check(std::fabs(scheduled_lr(initial, final, 55, 101, 10) - 0.000165f) < 1e-9f,
          "post-warmup cosine midpoint is incorrect");
    check(same_float(scheduled_lr(initial, final, 100, 101, 10), final),
          "warmup schedule does not end at exact final LR");
    check(same_float(scheduled_lr(initial, -1.0f, 55, 101, 10), initial),
          "warmup-only schedule must preserve post-warmup LR");

    ModelConfig left, right;
    left.vocab_size = right.vocab_size = 128;
    left.option_roles.role_image_sha256 = right.option_roles.role_image_sha256 =
        std::string(64, 'a');
    left.vocab_sha256 = right.vocab_sha256 = std::string(64, 'b');
    left.muon_lr = 0.00125f;
    right.muon_lr = 0.000125f;
    check(option_roles_detail::checkpoint_identity_sha256(
              checkpoint_context_from_config(left, 123)) ==
          option_roles_detail::checkpoint_identity_sha256(
              checkpoint_context_from_config(right, 123)),
          "runtime Muon LR leaked into checkpoint identity");

    TrainArgs parsed = parse({"train", "--time-budget", "60", "--max-steps", "101",
        "--lr-final", "0.00003", "--muon-lr", "0.00125",
        "--muon-lr-final", "0.000125", "--lr-warmup", "10",
        "--val-every", "10", "--val-batches", "2",
        "--best-output", "best.bin"});
    check(parsed.lr_final == final && parsed.muon_lr_final == 0.000125f &&
          parsed.lr_warmup == 10 && parsed.val_every_steps == 10 &&
          parsed.val_batches == 2 && parsed.best_output_path == "best.bin",
          "schedule/model-selection arguments were not stored");
    expect_throw("schedule without max-steps",
                 {"train", "--time-budget", "60", "--lr-final", "0.00003"});
    expect_throw("warmup beyond run",
                 {"train", "--time-budget", "60", "--max-steps", "10",
                  "--lr-warmup", "10"});
    expect_throw("final LR above initial",
                 {"train", "--time-budget", "60", "--max-steps", "10",
                  "--lr-final", "0.001"});
    expect_throw("best output without periodic validation",
                 {"train", "--time-budget", "60", "--max-steps", "10",
                  "--best-output", "best.bin"});
    expect_throw("periodic validation beyond run",
                 {"train", "--time-budget", "60", "--max-steps", "10",
                  "--val-every", "11", "--best-output", "best.bin"});
    expect_throw("negative periodic batches",
                 {"train", "--time-budget", "60", "--val-batches", "-1"});
    expect_throw("zero initial LR",
                 {"train", "--time-budget", "60", "--lr", "0"});
    if (failures == 0) std::printf("TRAIN_SCHEDULE_CONTRACT_OK\n");
    return failures ? 1 : 0;
}
'''
        with tempfile.TemporaryDirectory() as td:
            cpp = Path(td) / "schedule_harness.cpp"
            cpp.write_text(harness)
            exe = Path(td) / "schedule_harness"
            comp = subprocess.run(
                ["g++", "-std=c++17", "-I", str(REPO), "-o", str(exe), str(cpp)],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True,
                                 timeout=60)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("TRAIN_SCHEDULE_CONTRACT_OK", run.stdout)

    # --- IC-17 Stage protocol integration (CPU-only characterization) --------
    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_compute_dtype_train_parse_behavioral(self):
        """Exercise the real train parser; never call the driver main or a GPU."""
        harness = r'''
#include <cstdio>
#include <string>
#include <vector>
#define main train_driver_main
#include "src/train.cpp"
#undef main
Model* create_model() { return nullptr; }

static int failures = 0;
static TrainArgs parse_train(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    TrainArgs parsed;
    parse_args((int)argv.size(), argv.data(), parsed);
    return parsed;
}
static void expect_throw(const char* name, std::vector<std::string> args) {
    try {
        (void)parse_train(args);
        std::printf("FAIL: %s did not throw\n", name);
        failures++;
    } catch (const std::exception& e) {
        std::printf("ok: %s rejected: %s\n", name, e.what());
    }
}
static bool same_args(const TrainArgs& a, const TrainArgs& b) {
    return a.data_dir == b.data_dir && a.output_path == b.output_path &&
           a.time_budget_sec == b.time_budget_sec &&
           a.time_budget_set == b.time_budget_set &&
           a.batch_size == b.batch_size && a.seq_len == b.seq_len &&
           a.strict_seq_len == b.strict_seq_len && a.lr == b.lr &&
           a.eval_every_steps == b.eval_every_steps &&
           a.eval_batches == b.eval_batches && a.d_model == b.d_model &&
           a.n_heads == b.n_heads && a.n_layers == b.n_layers &&
           a.d_ff == b.d_ff && a.brier_aux == b.brier_aux &&
           a.compute_dtype == b.compute_dtype && a.max_steps == b.max_steps &&
           a.seed == b.seed && a.fit_temperature == b.fit_temperature &&
           a.a1_pool == b.a1_pool && a.init_from == b.init_from;
}
int main() {
    TrainArgs defaults;
    ModelConfig model_defaults;
    MetaInfo meta;
    meta.vocab_size = 16384;
    meta.max_seq_len = 1024;
    meta.k_max = 8;
    if (defaults.compute_dtype != ComputeDtype::FP32 ||
        model_defaults.compute_dtype != ComputeDtype::FP32 ||
        model_config_from_meta(meta).compute_dtype != ComputeDtype::FP32) {
        std::printf("FAIL: FP32 defaults changed\n");
        failures++;
    }
    const std::vector<std::string> base = {
        "train", "--data", "data", "--output", "ckpt.bin",
        "--time-budget", "7200", "--batch-size", "1", "--seq-len", "1024",
        "--strict-seq-len", "--lr", "0.0003", "--eval-every", "50",
        "--eval-batches", "2", "--d-model", "128", "--n-heads", "4",
        "--n-layers", "4", "--d-ff", "512", "--brier-aux", "0",
        "--max-steps", "4000", "--seed", "42", "--fit-temperature",
        "--a1-pool", "--init-from", "init.bin"};
    std::vector<std::string> explicit_fp32 = base;
    explicit_fp32.insert(explicit_fp32.end(), {"--compute-dtype", "fp32"});
    if (!same_args(parse_train(base), parse_train(explicit_fp32))) {
        std::printf("FAIL: explicit fp32 is not parse-identical to default\n");
        failures++;
    }
    std::vector<std::string> explicit_bf16 = base;
    explicit_bf16.insert(explicit_bf16.end(), {"--compute-dtype", "bf16"});
    if (parse_train(explicit_bf16).compute_dtype != ComputeDtype::BF16) {
        std::printf("FAIL: explicit bf16 not stored\n");
        failures++;
    }
    std::vector<std::string> explicit_fp16 = base;
    explicit_fp16.insert(explicit_fp16.end(), {"--compute-dtype", "fp16"});
    if (parse_train(explicit_fp16).compute_dtype != ComputeDtype::FP16) {
        std::printf("FAIL: explicit fp16 not stored (pod-t4-fp16 sm75 path)\n");
        failures++;
    }
    std::vector<std::string> duplicate = base;
    duplicate.insert(duplicate.end(), {"--compute-dtype", "fp32",
                                      "--compute-dtype", "bf16"});
    if (parse_train(duplicate).compute_dtype != ComputeDtype::BF16) {
        std::printf("FAIL: duplicate characterization changed\n");
        failures++;
    }
    for (const std::string& bad : {std::string("BF16"), std::string("fp8"),
                                   std::string(""), std::string("bf16 ")}) {
        std::vector<std::string> args = base;
        args.insert(args.end(), {"--compute-dtype", bad});
        expect_throw("invalid dtype", args);
    }
    expect_throw("missing dtype value",
                 {"train", "--time-budget", "60", "--compute-dtype"});
    expect_throw("equals form is not train CLI syntax",
                 {"train", "--time-budget", "60", "--compute-dtype=bf16"});
    if (failures == 0)
        std::printf("TRAIN_DTYPE_PARSE_OK default=FP32 explicit_fp32=parse_identical "
                    "bf16=explicit fp16=explicit invalid=rejected duplicates=last_wins "
                    "meta_infer_default=FP32\n");
    return failures ? 1 : 0;
}
'''
        with tempfile.TemporaryDirectory() as td:
            cpp = Path(td) / "train_dtype_parse.cpp"
            exe = Path(td) / "train_dtype_parse"
            cpp.write_text(harness)
            comp = subprocess.run(
                ["g++", "-std=c++17", "-I", str(REPO), "-o", str(exe), str(cpp)],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True,
                                 timeout=60)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("TRAIN_DTYPE_PARSE_OK", run.stdout)

    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_compute_dtype_infer_parse_behavioral(self):
        """Exercise the real infer parser without calling its driver or a GPU."""
        harness = r'''
#include <cstdio>
#include <string>
#include <vector>
#define main infer_driver_main
#include "src/infer.cpp"
#undef main
Model* create_model() { return nullptr; }
static int failures = 0;
static InferArgs parse_infer(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    InferArgs parsed;
    parse_args((int)argv.size(), argv.data(), parsed);
    return parsed;
}
static void expect_reject(const char* name, std::vector<std::string> args) {
    try {
        (void)parse_infer(args);
        std::printf("FAIL: %s was accepted\n", name);
        failures++;
    } catch (const std::exception& e) {
        std::printf("ok: %s rejected: %s\n", name, e.what());
    }
}
int main() {
    if (parse_infer({"infer"}).compute_dtype != ComputeDtype::FP32 ||
        parse_infer({"infer", "--compute-dtype", "fp32"}).compute_dtype != ComputeDtype::FP32) {
        std::printf("FAIL: infer FP32 default or explicit value changed\n");
        failures++;
    }
    if (parse_infer({"infer", "--compute-dtype", "bf16"}).compute_dtype != ComputeDtype::BF16) {
        std::printf("FAIL: infer BF16 was not stored\n");
        failures++;
    }
    if (parse_infer({"infer", "--compute-dtype", "fp16"}).compute_dtype != ComputeDtype::FP16) {
        std::printf("FAIL: infer FP16 was not stored (pod-t4-fp16 sm75 path)\n");
        failures++;
    }
    InferArgs valid = parse_infer({"infer", "--data", "data", "--split", "val",
                                  "--num-examples", "0", "--eval-only",
                                  "--compute-dtype", "bf16"});
    if (!valid.eval_only || valid.num_examples != 0 ||
        valid.compute_dtype != ComputeDtype::BF16) failures++;
    expect_reject("infer equals flag", {"infer", "--compute-dtype=fp32"});
    expect_reject("infer invalid dtype", {"infer", "--compute-dtype", "fp8"});
    expect_reject("infer missing dtype", {"infer", "--compute-dtype"});
    if (failures == 0)
        std::printf("INFER_DTYPE_PARSE_OK default=FP32 explicit=fp32|bf16|fp16 invalid=rejected\n");
    return failures ? 1 : 0;
}
'''
        with tempfile.TemporaryDirectory() as td:
            cpp = Path(td) / "infer_dtype_parse.cpp"
            exe = Path(td) / "infer_dtype_parse"
            cpp.write_text(harness)
            comp = subprocess.run(
                ["g++", "-std=c++17", "-I", str(REPO), "-o", str(exe), str(cpp)],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True,
                                 timeout=60)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("INFER_DTYPE_PARSE_OK", run.stdout)

    def test_compute_dtype_source_dataflow_and_fp32_boundaries(self):
        """Source-level contracts only; this is not device execution evidence."""
        train = (REPO / "src" / "train.cpp").read_text()
        self.assertIn("cfg.compute_dtype = args.compute_dtype;", train)
        # Two create_model sites (LM path + decision path) since the LM-path
        # merge; the previous == 1 assertion was already failing at clean base
        # 8a17aeb (verified by running the base suite: same single failure).
        self.assertEqual(train.count("Model* model = create_model();"), 2)
        self.assertIn("model->init(cfg, args.seed);", train)
        final_eval = train.split("// --- Final evaluation", 1)[1]
        self.assertIn("evaluate(model, val_data", final_eval)
        self.assertIn("benchmark_latency_ms(model, val_data", final_eval)
        self.assertNotIn("create_model", final_eval)
        infer = (REPO / "src" / "infer.cpp").read_text()
        self.assertIn("cfg.compute_dtype = args.compute_dtype;", infer)
        self.assertIn("compute_dtype_name(cfg.compute_dtype)", infer)

        model = (REPO / "src" / "model.cu").read_text()
        # pod-t4-fp16: the capability check is the shared
        # compute_dtype_sm_supported rule (model.h) applied to the cached
        # device properties; per-dtype fail messages stay fail-closed.
        self.assertIn("compute_dtype_sm_supported(cfg.compute_dtype", model)
        self.assertIn('fail("compute-dtype bf16 requires sm_80 or newer")', model)
        self.assertIn('fail("compute-dtype fp16 requires sm_75 or newer")', model)
        self.assertIn(
            'fail("compute-dtype bf16 requires an NVCC build with WMMA headers")',
            model)
        self.assertIn(
            'fail("compute-dtype fp16 requires an NVCC build with WMMA headers")',
            model)
        fp32_kernels = (
            "attn_scores_kernel", "attn_out_kernel", "attn_dprobs_kernel",
            "attn_dv_kernel", "attn_dk_kernel", "attn_dq_kernel",
            "option_pool_kernel", "head_forward_kernel",
            "head_backward_dw_kernel", "head_backward_dh_kernel",
            "probit_pool_backward_kernel", "option_pool_backward_dw_kernel",
            "option_pool_backward_dh_kernel", "ns_gram_kernel",
            "ns_combine_kernel", "ns_update_kernel",
        )
        for name in fp32_kernels:
            with self.subTest(kernel=name):
                body = cpp_function(model, f"__global__ void {name}")
                self.assertNotIn("bf16", body.lower())
                self.assertNotIn("use_bf16", body)
        muon = cpp_function(model, "void muon_step_matrix")
        self.assertIn("matmul_kernel<<<", muon)
        self.assertNotIn("launch_matmul", muon)
        self.assertNotIn("bf16", muon.lower())

    def runner_command(self, mod, argv):
        parser = mod.build_parser()
        args = parser.parse_args(argv)
        mod.validate_args(parser, args)
        if mod is self.colab:
            return mod.build_run_command(args)
        return mod.build_command(args)

    def binary_argv(self, command, binary):
        marker = f"./build/{binary} "
        self.assertIn(marker, command)
        return shlex.split(command.split(marker, 1)[1])

    def test_compute_dtype_runner_forwarding_and_protocol_fixture(self):
        for mod in (self.colab, self.modal):
            for dtype in ("fp32", "bf16"):
                with self.subTest(runner=mod.__name__, dtype=dtype):
                    command = self.runner_command(mod, [
                        "--time-budget", "1800", "--max-steps", "4000",
                        "--batch-size", "1", "--seq-len", "1024",
                        "--strict-seq-len", "--seed", "42",
                        "--train-args", f"--compute-dtype {dtype}",
                    ])
                    train_argv = self.binary_argv(command, "train")
                    self.assertEqual(train_argv.count("--compute-dtype"), 1)
                    errors = protocol_dtype_errors(
                        "decision-v2", train_argv, dtype, dtype,
                        ["infer", "--eval-only", "--compute-dtype", dtype],
                        dtype, gpu_sm_major=8)
                    self.assertEqual(errors, [])

    def test_compute_dtype_runner_direct_flag_and_legacy_rejection(self):
        for mod in (self.colab, self.modal):
            (self.tmp / "checkpoint.bin").write_bytes(b"CPU fixture")
            for mode in ("train", "infer"):
                with self.subTest(runner=mod.__name__, mode=mode):
                    argv = (["--time-budget", "60", "--compute-dtype", "bf16"]
                            if mode == "train" else
                            ["--infer", "--time-budget", "600", "--num-examples", "1",
                             "--compute-dtype", "bf16"])
                    command = self.runner_command(mod, argv)
                    binary_argv = self.binary_argv(command, mode)
                    self.assertEqual(binary_argv.count("--compute-dtype"), 1)
                    index = binary_argv.index("--compute-dtype")
                    self.assertEqual(binary_argv[index + 1], "bf16")
            with self.subTest(runner=mod.__name__, mode="legacy-infer-rejected"):
                self.expect_rejected(self.runner_command, mod, [
                    "--infer", "--time-budget", "600", "--num-examples", "0",
                    "--eval-only", "--train-args", "--compute-dtype bf16",
                ])
            with self.subTest(runner=mod.__name__, mode="duplicate-train-rejected"):
                self.expect_rejected(self.runner_command, mod, [
                    "--time-budget", "60", "--compute-dtype", "fp32",
                    "--train-args", "--compute-dtype bf16",
                ])

    def test_compute_dtype_pool_transport_characterization(self):
        """Characterize the stale worktree pool with all processes mocked.

        Lead ruling 1f0cb8bd classifies this copy as a historical defect. This
        test is not a verdict on the fixed executing pool 5242bcb4.
        """
        class FakeSubprocess:
            def __init__(self):
                self.calls = []

            def run(self, argv, **kwargs):
                self.calls.append(list(argv))
                if argv[0] == "git":
                    return type("Result", (), {"stdout": "deadbeef\n"})()
                if argv[0] == "bash":
                    return type("Result", (), {"returncode": 0})()
                raise AssertionError(f"unexpected real process attempt: {argv}")

        def captured_runner_argv(provider, command):
            outer = shlex.split(command)
            inner = (outer[outer.index("-c") + 1]
                     if provider == "colab" else command)
            tokens = shlex.split(inner)
            runner = tokens.index(f"{provider}_run.py")
            argv = tokens[runner + 1:]
            if ">" in argv:
                argv = argv[:argv.index(">")]
            return argv

        for provider in ("modal", "colab"):
            with self.subTest(provider=provider):
                fake = FakeSubprocess()
                original = self.pool.subprocess
                self.pool.subprocess = fake
                job = {
                    "id": f"cpu-{provider}",
                    "worktree": str(self.tmp),
                    "provider": provider,
                    "gpu": "T4",
                    "time_budget": 1800,
                    "extra": ("--train-args \"--eval-every 50 "
                              "--compute-dtype bf16\""),
                    "desc": "CPU transport fixture",
                }
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.pool.run_job(job, "cpu-fixture")
                finally:
                    self.pool.subprocess = original
                self.assertEqual(len(fake.calls), 2)
                command = fake.calls[1][2]
                argv = captured_runner_argv(provider, command)
                mod = self.colab if provider == "colab" else self.modal
                parser = mod.build_parser()
                if provider == "colab":
                    # This stale worktree flock string splits nested quotes.
                    # Ruling 1f0cb8bd classifies it as a historical defect already
                    # fixed in executing pool 5242bcb4, not a current production
                    # verdict or a passing Stage-2 integration path.
                    self.expect_rejected(parser.parse_args, argv)
                else:
                    args = parser.parse_args(argv)
                    self.assertEqual(
                        args.train_args,
                        "--eval-every 50 --compute-dtype bf16")

    def test_compute_dtype_protocol_fail_closed_fixtures(self):
        base = dict(
            interface="decision-v2",
            train_argv=["train", "--compute-dtype", "bf16"],
            train_declared="bf16",
            train_eval_declared="bf16",
            eval_argv=["infer", "--eval-only", "--compute-dtype", "fp32"],
            eval_declared="fp32",
            gpu_sm_major=8,
        )
        self.assertEqual(protocol_dtype_errors(**base), [])
        fp32_t4 = dict(base)
        fp32_t4.update(train_argv=["train", "--compute-dtype", "fp32"],
                       train_declared="fp32", train_eval_declared="fp32",
                       gpu_sm_major=7)
        self.assertEqual(protocol_dtype_errors(**fp32_t4), [])
        standalone_bf16 = dict(base)
        standalone_bf16.update(
            eval_argv=["infer", "--eval-only", "--compute-dtype", "bf16"],
            eval_declared="bf16")
        self.assertEqual(protocol_dtype_errors(**standalone_bf16), [])
        self.assertEqual(matched_protocol_dtype_errors(base, dict(base)), [])
        mismatched = dict(base)
        mismatched.update(train_argv=["train", "--compute-dtype", "fp32"],
                          train_declared="fp32", train_eval_declared="fp32")
        self.assertTrue(any("train_declared" in error for error in
                            matched_protocol_dtype_errors(base, mismatched)))
        cases = [
            ("duplicate", {"train_argv": ["train", "--compute-dtype", "fp32",
                                           "--compute-dtype", "bf16"]},
             "exactly one"),
            ("equals", {"train_argv": ["train", "--compute-dtype=bf16"]},
             "separate valid"),
            ("invalid", {"train_argv": ["train", "--compute-dtype", "fp8"]},
             "separate valid"),
            ("missing declaration", {"train_declared": None},
             "missing or invalid"),
            ("declaration mismatch", {"train_declared": "fp32"},
             "does not match"),
            ("missing train-eval declaration", {"train_eval_declared": None},
             "train-time eval"),
            ("split train-eval rejected", {"train_eval_declared": "fp32"},
             "train-time eval"),
            ("eval missing flag", {"eval_argv": ["infer", "--eval-only"]},
             "exactly one"),
            ("eval declaration mismatch", {"eval_declared": "bf16"},
             "does not match"),
            ("fp32 GPU missing", {"train_argv": ["train", "--compute-dtype", "fp32"],
                                  "train_declared": "fp32",
                                  "train_eval_declared": "fp32",
                                  "gpu_sm_major": None},
             "pin an integer GPU sm major"),
            ("bf16 GPU missing", {"gpu_sm_major": None},
             "pin an integer GPU sm major"),
            ("bf16 on T4 sm75", {"gpu_sm_major": 7}, "sm_80"),
            ("fp16 on sm70", {"train_argv": ["train", "--compute-dtype", "fp16"],
                              "train_declared": "fp16",
                              "train_eval_declared": "fp16",
                              "eval_argv": ["infer", "--eval-only",
                                            "--compute-dtype", "fp16"],
                              "eval_declared": "fp16",
                              "gpu_sm_major": 7, "gpu_sm_minor": 0},
             "sm_75"),
            ("fp16 sm major 7 minor unpinned", {"train_argv": ["train",
                                                               "--compute-dtype",
                                                               "fp16"],
                                                "train_declared": "fp16",
                                                "train_eval_declared": "fp16",
                                                "eval_argv": ["infer", "--eval-only",
                                                              "--compute-dtype",
                                                              "fp16"],
                                                "eval_declared": "fp16",
                                                "gpu_sm_major": 7},
             "pin the integer sm minor"),
            ("rawlm unsupported", {"interface": "rawlm-v1"},
             "unsupported interface"),
        ]
        for name, changes, expected in cases:
            with self.subTest(case=name):
                fixture = dict(base)
                fixture.update(changes)
                errors = protocol_dtype_errors(**fixture)
                self.assertTrue(any(expected in error for error in errors),
                                (name, errors))
        # fp16 on sm_75 (Colab T4) is a valid protocol fixture (pod-t4-fp16).
        fp16_t4 = dict(base)
        fp16_t4.update(train_argv=["train", "--compute-dtype", "fp16"],
                       train_declared="fp16", train_eval_declared="fp16",
                       eval_argv=["infer", "--eval-only", "--compute-dtype", "fp16"],
                       eval_declared="fp16",
                       gpu_sm_major=7, gpu_sm_minor=5)
        self.assertEqual(protocol_dtype_errors(**fp16_t4), [])
        fp16_sm80 = dict(fp16_t4)
        fp16_sm80.update(gpu_sm_major=8, gpu_sm_minor=0)
        self.assertEqual(protocol_dtype_errors(**fp16_sm80), [])
        # Omitting the train dtype remains an error even when infer is explicit.
        new_protocol_missing_flag = dict(base)
        new_protocol_missing_flag.update(
            train_argv=["train", "--eval-every", "50"],
            train_declared="fp32", train_eval_declared="fp32")
        self.assertTrue(any("exactly one" in error for error in
                            protocol_dtype_errors(**new_protocol_missing_flag)))

    # --- runner file lists --------------------------------------------------
    def test_runner_file_lists_clean(self):
        for mod, attr in ((self.modal, "SEND_FILES"), (self.colab, "FILE_PATHS")):
            files = getattr(mod, attr)
            self.assertNotIn("src/model_cpu.cpp", files)
            for needed in ("CMakeLists.txt", "src/model.cu", "src/train.cpp",
                           "src/infer.cpp", "src/common.h", "src/option_roles.h",
                           "src/model.h", "tools/ssm_scan_parallel_test.cu"):
                self.assertIn(needed, files)

    def test_send_lists_cover_local_includes(self):
        """Packaging regression test (gem4-port wave blocker 932c5492/4d261181):
        every local #include reached from a shipped source must itself be in
        BOTH runner send lists, or the remote build fails with a missing
        header. Catches new-header omissions like src/param_init.h."""
        import re
        include_re = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
        for mod, attr in ((self.modal, "SEND_FILES"), (self.colab, "FILE_PATHS")):
            files = set(getattr(mod, attr))
            shipped_srcs = [f for f in files if f.endswith((".h", ".cu", ".cpp"))]
            self.assertTrue(shipped_srcs, f"{attr}: no shipped sources")
            seen = set()
            stack = list(shipped_srcs)
            while stack:
                rel = stack.pop()
                if rel in seen:
                    continue
                seen.add(rel)
                text = (REPO / rel).read_text()
                for inc in include_re.findall(text):
                    # Resolve relative to the including file's directory,
                    # then to the repo root (both patterns exist in src/).
                    cands = [str((Path(rel).parent / inc)), inc]
                    resolved = next((c for c in cands if (REPO / c).exists()), None)
                    if resolved is None:
                        continue  # system/SDK header, not shipped
                    self.assertIn(resolved, files,
                                 f"{attr}: {rel} includes {inc} -> {resolved} "
                                 f"which is NOT in the send list (remote build "
                                 f"would fail)")
                    stack.append(resolved)

    def test_colab_tarball_contains_file_paths(self):
        """Tarball-contents proof: colab make_tarball must pack every
        FILE_PATHS entry (and data/ when present) — the exact artifact the
        remote VM builds from."""
        import tarfile
        real_colab = load_module("colab_real_repo", REPO / "colab_run.py")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "repo.tar.gz"
            real_colab.make_tarball(str(dest))
            with tarfile.open(dest) as tar:
                names = set(tar.getnames())
            for rel in real_colab.FILE_PATHS:
                self.assertIn(rel, names,
                             f"colab tarball missing {rel} (remote build "
                             f"would fail)")
            data_dir = REPO / "data"
            if data_dir.is_dir():
                for f in sorted(data_dir.iterdir()):
                    if f.is_file():
                        self.assertIn(f"data/{f.name}", names)

    # --- modal CLI budget behavior ------------------------------------------
    def test_modal_bare_training_rejected(self):
        p = self.modal.build_parser()
        args = p.parse_args([])
        self.expect_rejected(self.modal.validate_args, p, args)

    def test_modal_build_only_infer_fetch_need_no_budget(self):
        p = self.modal.build_parser()
        for argv in (["--build-only"], ["--ssm-scan-test"], ["--infer"],
                     ["--fetch-checkpoint", str(self.tmp / "ck.bin")]):
            args = p.parse_args(argv)
            self.modal.validate_args(p, args)  # must not raise

    def test_modal_ssm_scan_test_command_and_mode_isolation(self):
        p = self.modal.build_parser()
        args = p.parse_args(["--gpu", "L4", "--ssm-scan-test"])
        self.modal.validate_args(p, args)
        cmd = self.modal.build_command(args)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89", cmd)
        self.assertIn("--target ssm_scan_parallel_test", cmd)
        self.assertIn("./build/ssm_scan_parallel_test", cmd)
        self.assertNotIn("./build/train", cmd)
        self.assertNotIn("./build/infer", cmd)
        src = self.modal.render_app_source(args, cmd, "testtag", False)
        compile(src, "generated_modal_ssm_test.py", "exec")
        self.assertEqual(self.rendered_ckpt_rel(src), "ckpt_rel = None")
        for argv in (["--ssm-scan-test", "--infer"],
                     ["--ssm-scan-test", "--build-only"],
                     ["--ssm-scan-test", "--keep"]):
            args = p.parse_args(argv)
            self.expect_rejected(self.modal.validate_args, p, args)

    def test_modal_canonical_training_args_pass(self):
        p = self.modal.build_parser()
        args = p.parse_args(["--time-budget", "7200", "--max-steps", "38400",
                             "--seed", "42"])
        self.modal.validate_args(p, args)
        cmd = self.modal.build_command(args)
        self.assertIn("./build/train", cmd)
        self.assertIn("--time-budget 7200", cmd)
        self.assertIn("--max-steps 38400", cmd)

    def test_runner_cuda_architecture_matches_gpu(self):
        for mod, builder in ((self.modal, "build_command"),
                             (self.colab, "build_run_command")):
            for gpu, arch in (("T4", "75"), ("L4", "89"),
                              ("A100", "80"), ("H100", "90")):
                with self.subTest(runner=mod.__name__, gpu=gpu):
                    args = mod.build_parser().parse_args(
                        ["--gpu", gpu, "--build-only"])
                    cmd = getattr(mod, builder)(args)
                    self.assertIn(f"-DCMAKE_CUDA_ARCHITECTURES={arch}", cmd)

    def test_modal_nonpositive_budget_rejected(self):
        p = self.modal.build_parser()
        for bad in ("0", "-5"):
            args = p.parse_args(["--time-budget", bad])
            self.expect_rejected(self.modal.validate_args, p, args)

    def test_modal_infer_command_is_v2(self):
        p = self.modal.build_parser()
        args = p.parse_args(["--infer", "--num-examples", "8"])
        self.modal.validate_args(p, args)
        # no local checkpoint in the temp REPO_ROOT -> volume fallback
        cmd = self.modal.build_command(args)
        self.assertIn("./build/infer", cmd)
        self.assertNotIn("./build/train", cmd)
        self.assertIn("--num-examples 8", cmd)
        self.assertIn("latest/checkpoint.bin", cmd)
        self.assertNotIn("eval_batch", cmd)
        # with a local checkpoint present -> shipped as checkpoint.bin
        (self.tmp / "checkpoint.bin").write_bytes(b"fake")
        cmd = self.modal.build_command(args)
        self.assertIn("--checkpoint checkpoint.bin", cmd)

    def test_modal_generated_script_compiles(self):
        p = self.modal.build_parser()
        args = p.parse_args(["--infer", "--num-examples", "4"])
        self.modal.validate_args(p, args)
        cmd = self.modal.build_command(args)
        src = self.modal.render_app_source(args, cmd, "testtag", False)
        compile(src, "generated_modal_app.py", "exec")  # raises on syntax error
        for placeholder in ("__SEND_FILES__", "__COMMAND__", "__CHECKPOINT_FILE__",
                            "__GPU__", "__RUN_TAG__", "__VOLUME_NAME__"):
            self.assertNotIn(placeholder, src)
        self.assertNotIn("model_cpu", src)

    # --- regression: checkpoint shipping must be infer-only (mode isolation) --
    def rendered_ckpt_rel(self, src):
        """Extract the substituted checkpoint-shipping assignment line."""
        for line in src.splitlines():
            if line.strip().startswith("ckpt_rel ="):
                return line.strip()
        self.fail("rendered app source has no ckpt_rel assignment")

    def render(self, argv):
        """Parse+validate fixture argv and render the app source (all modes)."""
        p = self.modal.build_parser()
        args = p.parse_args(argv)
        self.modal.validate_args(p, args)
        cmd = self.modal.build_command(args)
        src = self.modal.render_app_source(args, cmd, "testtag", False)
        compile(src, "generated_modal_app.py", "exec")  # every mode must compile
        return args, cmd, src

    def test_render_ships_checkpoint_only_for_infer(self):
        # Regression scenario: a local checkpoint.bin EXISTS in REPO_ROOT
        # (the 4.3MB file). Non-infer modes must still render no shipping.
        (self.tmp / "checkpoint.bin").write_bytes(b"fake-checkpoint")

        _args, cmd, src = self.render(["--build-only"])
        self.assertEqual(self.rendered_ckpt_rel(src), "ckpt_rel = None")
        self.assertNotIn("./build/train", cmd)
        self.assertNotIn("./build/infer", cmd)

        _args, cmd, src = self.render(["--time-budget", "7200",
                                       "--max-steps", "38400", "--seed", "42"])
        self.assertEqual(self.rendered_ckpt_rel(src), "ckpt_rel = None")
        self.assertIn("./build/train", cmd)
        self.assertIn("--time-budget 7200", cmd)

        # fetch mode never renders in main(), but a direct render must be safe
        p = self.modal.build_parser()
        args = p.parse_args(["--fetch-checkpoint", str(self.tmp / "dl.bin")])
        self.modal.validate_args(p, args)
        src = self.modal.render_app_source(args, "true", "testtag", False)
        compile(src, "generated_modal_app.py", "exec")
        self.assertEqual(self.rendered_ckpt_rel(src), "ckpt_rel = None")

        # infer WITH a local checkpoint: the shipping path is active
        _args, cmd, src = self.render(["--infer", "--num-examples", "4"])
        self.assertEqual(self.rendered_ckpt_rel(src), "ckpt_rel = 'checkpoint.bin'")
        self.assertIn("--checkpoint checkpoint.bin", cmd)
        self.assertIn("./build/infer", cmd)

    def test_render_infer_without_local_checkpoint_falls_back_to_volume(self):
        # No checkpoint.bin in the temp REPO_ROOT: infer must ship nothing and
        # the command must point at the volume's latest checkpoint instead.
        self.assertFalse((self.tmp / "checkpoint.bin").exists())
        _args, cmd, src = self.render(["--infer", "--num-examples", "4"])
        self.assertEqual(self.rendered_ckpt_rel(src), "ckpt_rel = None")
        self.assertIn("latest/checkpoint.bin", cmd)
        self.assertIn(self.modal.VOLUME_MOUNT, cmd)
        self.assertIn("./build/infer", cmd)

    # --- colab CLI behavior ---------------------------------------------------
    def test_colab_cpu_rejected(self):
        p = self.colab.build_parser()
        for gpu in ("cpu", "none", ""):
            args = p.parse_args(["--gpu", gpu, "--time-budget", "7200"])
            self.expect_rejected(self.colab.validate_args, p, args)

    def test_colab_budget_validation(self):
        p = self.colab.build_parser()
        args = p.parse_args(["--gpu", "T4"])  # bare training
        self.expect_rejected(self.colab.validate_args, p, args)
        args = p.parse_args(["--build-only"])  # no budget needed
        self.colab.validate_args(p, args)
        args = p.parse_args(["--gpu", "T4", "--time-budget", "7200",
                             "--max-steps", "38400"])
        self.colab.validate_args(p, args)
        cmd = self.colab.build_run_command(args)
        self.assertIn("--time-budget 7200", cmd)
        self.assertIn("--max-steps 38400", cmd)

    def test_colab_runner_template_compiles(self):
        src = self.colab.RUNNER_TEMPLATE.format(
            workdir="/content/x", tarball="/content/x.tar.gz", run_cmd="true")
        compile(src, "colab_runner.py", "exec")

    def test_ensure_session_rejects_cpu_before_any_cli_call(self):
        """Defense in depth: ensure_session itself must refuse cpu/none/empty
        BEFORE any status/create call, even when the session already exists
        (the old code checked status first, letting a direct caller bypass the
        refusal). Normal GPU behavior must be unchanged."""
        calls = []

        class _Resp:
            def __init__(self, returncode, stdout=""):
                self.returncode = returncode
                self.stdout = stdout
                self.stderr = ""

        original = self.colab.run_colab
        try:
            # mock: the session already exists (status returns 0)
            def fake_existing(auth, args, timeout=120):
                calls.append(list(args))
                return _Resp(0, "session exists")

            self.colab.run_colab = fake_existing
            with contextlib.redirect_stdout(io.StringIO()):
                for gpu in ("cpu", "none", ""):
                    with self.assertRaises(SystemExit):
                        self.colab.ensure_session("adc", "existing-session", gpu)
            # rejected before ANY status/create call reached the CLI
            self.assertEqual(calls, [])

            # normal GPU behavior unchanged: existing session -> False after
            # exactly one status call, no create call
            with contextlib.redirect_stdout(io.StringIO()):
                result = self.colab.ensure_session("adc", "existing-session", "T4")
            self.assertFalse(result)
            self.assertEqual(calls, [["status", "-s", "existing-session"]])

            # new GPU session: status (miss) then create with --gpu
            calls.clear()

            def fake_new(auth, args, timeout=120):
                calls.append(list(args))
                return _Resp(0 if args[0] == "new" else 1, "ok")

            self.colab.run_colab = fake_new
            with contextlib.redirect_stdout(io.StringIO()):
                result = self.colab.ensure_session("adc", "new-session", "T4")
            self.assertTrue(result)
            self.assertEqual(calls[0], ["status", "-s", "new-session"])
            self.assertEqual(calls[1], ["new", "-s", "new-session", "--gpu", "T4"])
        finally:
            self.colab.run_colab = original

    # --- pool CLI behavior (parse-only; no state writes) ----------------------
    def test_pool_submit_requires_budget(self):
        p = self.pool.build_parser()
        self.expect_rejected(p.parse_args,
                             ["submit", "--worktree", "/tmp/x", "--desc", "t"])
        args = p.parse_args(["submit", "--worktree", "/tmp/x", "--desc", "t",
                             "--time-budget", "7200",
                             "--extra", "--max-steps 38400 --seed 42"])
        self.assertEqual(args.time_budget, 7200.0)
        self.assertEqual(args.extra, "--max-steps 38400 --seed 42")

    def test_pool_import_and_parse_write_no_state(self):
        # setUp already imported the temp-copy module; a parse must not write
        # queue state either (dirs are created lazily inside command functions,
        # which these tests never call).
        p = self.pool.build_parser()
        p.parse_args(["submit", "--worktree", "/tmp/x", "--desc", "t",
                      "--time-budget", "7200"])
        for d in ("queue", "claimed", "done", "logs"):
            self.assertFalse((self.tmp / "pool" / d).exists(),
                             f"unexpected pool state dir created: {d}")

    def test_pool_status_displays_v2_metrics(self):
        self.pool.ensure_dirs()  # temp copy only
        done = self.tmp / "pool" / "done"
        (done / "abc12345.json").write_text(json.dumps({
            "id": "abc12345", "worker": "modal-1", "desc": "fixture",
            "commit": "deadbeef",
            "metrics": {"val_nll": 0.712889, "val_acc": 0.94, "num_steps": 38400},
        }))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.pool.cmd_status(None)
        out = buf.getvalue()
        self.assertIn("val_nll=0.712889", out)
        self.assertIn("val_acc=0.94", out)

    # --- scanner goal ----------------------------------------------------------
    def test_scanner_clean_on_main_tracked_path(self):
        proc = subprocess.run(
            [sys.executable, str(REPO / "tools" / "legacy_scan.py"),
             "--once", "--json", "--root", str(REPO)],
            capture_output=True, text=True, timeout=120)
        report = json.loads(proc.stdout)
        self.assertEqual(proc.returncode, 0,
                         f"scanner findings: {report['findings']}")
        self.assertEqual(report["findings"], [])
        self.assertTrue(report["clean"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
