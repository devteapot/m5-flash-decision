#!/usr/bin/env python3
"""CPU-only tests for the lead-capacity-go-v1 --init-batch opt-in (train.cpp).

Covers, without any GPU/CUDA/device/provider call:
  1. TrainArgs.init_batch default = 32 (incumbent), parse contract for
     --init-batch N (opt-in), invalid values (0, negative, missing, non-int).
  2. cfg.init_batch wiring: args.init_batch -> ModelConfig::init_batch before
     model->init; opt-in capacity print gated on args.init_batch != 32 so
     default-off stdout stays byte-identical.
  3. ensure_capacity growth: source-level proof that actual B > initial
     capacity triggers reallocation (max_B_ = std::max(max_B_, B)).
  4. validate_capacity rejects B < 1 (fail-closed on invalid init_batch).
  5. Allocation table derived from src/model.cu allocate_buffers() formulas:
     predicted B=32 vs B=1 memory by buffer class for D448/H14/L10/F1792/T1024
     and D640/H20, FP32. Score-buffer subtotal matches the assignment's
     7168 MiB (B=32) vs 224 MiB (B=1) for D448.
  6. Default-off identity: init_batch is absent from checkpoint_context and
     param layout (runtime-only, same pattern as infer-side init_batch=1);
     no change to RNG draw order, parameter layout, or checkpoint encoding.

Run from the repo root: python3 tools/test_init_batch.py
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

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
    // 1. Default is the incumbent 32.
    {
        TrainArgs a;
        if (a.init_batch != 32) {
            std::printf("FAIL: default init_batch must be 32, got %d\n", a.init_batch);
            failures++;
        } else {
            std::printf("ok: default init_batch=32 (incumbent)\n");
        }
    }
    // 2. Canonical invocation without --init-batch still parses (default-off).
    expect_ok("canonical no-init-batch parses",
              {"train", "--time-budget", "240", "--max-steps", "128",
               "--seed", "42", "--compute-dtype", "fp32"});
    // 3. Opt-in values parse and store correctly.
    {
        std::vector<std::string> args = {"train", "--time-budget", "240",
                                         "--init-batch", "1", "--max-steps", "128"};
        std::vector<char*> argv;
        for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        TrainArgs a;
        parse_args((int)argv.size(), argv.data(), a);
        if (a.init_batch != 1) {
            std::printf("FAIL: --init-batch 1 stored %d\n", a.init_batch);
            failures++;
        } else {
            std::printf("ok: --init-batch 1 stored\n");
        }
    }
    {
        std::vector<std::string> args = {"train", "--time-budget", "240",
                                         "--init-batch", "16"};
        std::vector<char*> argv;
        for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        TrainArgs a;
        parse_args((int)argv.size(), argv.data(), a);
        if (a.init_batch != 16) {
            std::printf("FAIL: --init-batch 16 stored %d\n", a.init_batch);
            failures++;
        } else {
            std::printf("ok: --init-batch 16 stored\n");
        }
    }
    // 4. Invalid values rejected (fail-closed).
    expect_throw("init-batch 0 rejected",
                 {"train", "--time-budget", "240", "--init-batch", "0"});
    expect_throw("init-batch -1 rejected",
                 {"train", "--time-budget", "240", "--init-batch", "-1"});
    expect_throw("init-batch -100 rejected",
                 {"train", "--time-budget", "240", "--init-batch", "-100"});
    expect_throw("missing init-batch value rejected",
                 {"train", "--time-budget", "240", "--init-batch"});
    expect_throw("non-integer init-batch rejected",
                 {"train", "--time-budget", "240", "--init-batch", "abc"});
    // Note: std::stoi("1.5") parses leading 1 (same lenient behavior as
    // --batch-size, --max-steps, all incumbent int args). Not a regression.
    // 5. Unknown arg still rejected (parser not weakened).
    expect_throw("unknown arg still rejected",
                 {"train", "--time-budget", "240", "--bogus"});
    if (failures == 0) std::printf("INIT_BATCH_PARSE_CONTRACT_OK\n");
    return failures ? 1 : 0;
}
'''


class TestInitBatchParseContract(unittest.TestCase):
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
            self.assertIn("INIT_BATCH_PARSE_CONTRACT_OK", run.stdout)

    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_train_parse_contract_asan_ubsan(self):
        with tempfile.TemporaryDirectory() as td:
            cpp = Path(td) / "harness.cpp"
            cpp.write_text(TRAIN_HARNESS)
            exe = Path(td) / "harness_asan"
            comp = subprocess.run(
                ["g++", "-std=c++17", "-fsanitize=address,undefined",
                 "-fno-omit-frame-pointer", "-fno-sanitize-recover=all",
                 "-I", str(REPO), "-o", str(exe), str(cpp)],
                capture_output=True, text=True, timeout=300)
            if comp.returncode != 0 and ("libasan" in comp.stderr or
                                          "libubsan" in comp.stderr):
                self.skipTest("ASan/UBSan runtime unavailable")
            self.assertEqual(comp.returncode, 0, comp.stderr)
            env = dict(os.environ)
            env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
            env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            run = subprocess.run([str(exe)], capture_output=True, text=True,
                                 timeout=60, env=env)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("INIT_BATCH_PARSE_CONTRACT_OK", run.stdout)


class TestInitBatchSourceContract(unittest.TestCase):
    """Source-level checks: wiring, growth, identity, print gating."""

    def setUp(self):
        self.train = (REPO / "src" / "train.cpp").read_text()
        self.model_h = (REPO / "src" / "model.h").read_text()
        self.model_cu = (REPO / "src" / "model.cu").read_text()

    def test_train_args_field_and_default(self):
        self.assertIn("int init_batch = 32;", self.train)

    def test_parser_entry(self):
        self.assertIn('a == "--init-batch"', self.train)
        self.assertIn("args.init_batch = std::stoi(next())", self.train)

    def test_validation_fail_closed(self):
        self.assertIn("--init-batch must be >= 1", self.train)
        self.assertIn("if (args.init_batch < 1)", self.train)

    def test_cfg_wiring_before_init(self):
        # cfg.init_batch must be set before model->init(cfg, ...).
        wire = self.train.find("cfg.init_batch = args.init_batch;")
        init = self.train.find("model->init(cfg, args.seed);")
        self.assertGreater(wire, 0)
        self.assertGreater(init, 0)
        self.assertLess(wire, init, "cfg.init_batch must be set before model->init")

    def test_opt_in_print_gated(self):
        # Print only on non-default path; default-off stdout byte-identical.
        self.assertIn("if (args.init_batch != 32)", self.train)
        gate = self.train.find("if (args.init_batch != 32)")
        printf = self.train.find("init_batch: %d (opt-in", gate)
        self.assertGreater(printf, gate)

    def test_model_h_default_unchanged(self):
        self.assertIn("int init_batch = 32;", self.model_h)

    def test_model_cu_uses_cfg_init_batch(self):
        self.assertIn("max_B_ = cfg.init_batch;", self.model_cu)
        self.assertNotIn("max_B_ = 32;", self.model_cu)

    def test_ensure_capacity_grows_beyond_initial(self):
        # Actual B > initial capacity must trigger reallocation.
        self.assertIn("max_B_ = std::max(max_B_, B);", self.model_cu)
        self.assertIn("max_T_ = std::max(max_T_, T);", self.model_cu)
        self.assertIn("if (B <= max_B_ && T <= max_T_) return;", self.model_cu)
        # Growth path revalidates and reallocates.
        self.assertIn("validate_capacity(max_B_, max_T_);", self.model_cu)

    def test_validate_capacity_rejects_below_1(self):
        self.assertIn('if (B < 1 || T < 1) fail("batch/sequence capacity must be positive");',
                      self.model_cu)

    def test_init_batch_absent_from_checkpoint_identity(self):
        # Runtime-only: init_batch must NOT appear in checkpoint_context_from_config
        # or compute_layout (same pattern as infer-side init_batch=1 and a1_pool).
        model_h = self.model_h
        # Find the checkpoint_context_from_config function body.
        ctx_start = model_h.find("checkpoint_context_from_config")
        self.assertGreater(ctx_start, 0)
        # Search a window after the function start for init_batch.
        window = model_h[ctx_start:ctx_start + 3000]
        self.assertNotIn("init_batch", window,
                         "init_batch must not leak into checkpoint identity")

    def test_init_batch_absent_from_param_layout(self):
        param_init = (REPO / "src" / "param_init.h").read_text()
        self.assertNotIn("init_batch", param_init,
                         "init_batch must not affect parameter layout")

    def test_no_rng_draw_order_change(self):
        # init_batch is a capacity reservation, not a compute parameter.
        # It must not appear in any seed/fill/RNG code path in model.cu.
        # Check that init_batch only appears in the constructor capacity line.
        import re
        matches = [m.start() for m in re.finditer(r"init_batch", self.model_cu)]
        # Should appear exactly once: max_B_ = cfg.init_batch;
        self.assertEqual(len(matches), 1,
                         f"init_batch should appear exactly once in model.cu, found {len(matches)}")


class TestAllocationTable(unittest.TestCase):
    """Predicted B=32 vs B=1 memory by buffer class, derived from source.

    Formulas transcribed from src/model.cu allocate_buffers() at HEAD 1de4333.
    FP32 (4 bytes/float), int32 (4 bytes), uint16 (2 bytes).
    SSM_R=32 (src/param_init.h:40), DW_ROWS_PER_BLOCK=8 (src/model.cu:96).
    """

    SSM_R = 32
    DW_ROWS = 8
    FLOAT, INT, UINT16 = 4, 4, 2
    MiB = 1024 * 1024

    def _alloc(self, d, H, L, ff, T, k_max, B):
        bt = B * T
        scores = B * H * T * T
        chunks = (bt + self.DW_ROWS - 1) // self.DW_ROWS
        classes = {}

        # Class A: bt*d float buffers
        fwd_bt_d = 11   # x, ln1, q, k, v_act, attn_out, proj, xmid, ln2, mlp_out, lnfinal
        bwd_bt_d = 14   # g_lnfinal, g_x, g_ln2, g_ln2_b, g_xmid_ln, g_xmid, g_attn_out,
                        # g_q, g_k, g_v, g_ln1, g_ln1_b, g_xin_ln, x_final
        ssm_bt_d = 6    # ssm_dpre, ssm_b, ssm_c, ssm_ddpre, ssm_db, ssm_dc
        ssm_h = L       # d_ssm_h_[l] per layer
        saved_bt_d = 8 * L  # saved_xin, ln1, q, k, v, attn_out, xmid, ln2 per layer
        classes["A_bt_d_fwd"] = fwd_bt_d * bt * d * self.FLOAT
        classes["A_bt_d_bwd"] = bwd_bt_d * bt * d * self.FLOAT
        classes["A_bt_d_ssm"] = ssm_bt_d * bt * d * self.FLOAT
        classes["A_bt_d_ssm_h"] = ssm_h * bt * d * self.FLOAT
        classes["A_bt_d_saved"] = saved_bt_d * bt * d * self.FLOAT

        # Class B: bt*ff float buffers
        fwd_bt_ff = 4   # gate_pre, gate_act, up_out, mlp_h
        bwd_bt_ff = 4   # g_mlp_h, g_gate_act, g_up_out, g_gate_pre
        saved_bt_ff = 2 * L  # saved_gate_pre, saved_up_out per layer
        classes["B_bt_ff_fwd"] = fwd_bt_ff * bt * ff * self.FLOAT
        classes["B_bt_ff_bwd"] = bwd_bt_ff * bt * ff * self.FLOAT
        classes["B_bt_ff_saved"] = saved_bt_ff * bt * ff * self.FLOAT

        # Class C: B*H*T*T float (attention scores)
        classes["C_scores"] = 4 * scores * self.FLOAT  # scores, probs, g_probs, g_scores

        # Class D: bt*SSM_R float
        classes["D_ssm_r"] = 3 * bt * self.SSM_R * self.FLOAT  # z, dz, dzb

        # Class E: B*d float
        classes["E_b_d"] = 2 * B * d * self.FLOAT  # ssm_apart, ssm_dpart

        # Class F: B*k_max float
        classes["F_b_kmax"] = 6 * B * k_max * self.FLOAT

        # Class G: B-sized
        classes["G_b_float"] = 2 * B * self.FLOAT   # ex_nll, ex_brier
        classes["G_b_int"] = 5 * B * self.INT       # decide_pos, found, lens, ks, pool_ok

        # Class H: bt uint16
        classes["H_tokens"] = 1 * bt * self.UINT16

        # Class I: B*k_max*d float
        classes["I_option_pool"] = 1 * B * k_max * d * self.FLOAT

        # Class J: B*k_max*3 int
        classes["J_pool_info"] = 1 * B * k_max * 3 * self.INT

        # Class K: dw_partials
        classes["K_dw_partials"] = 1 * chunks * d * self.FLOAT

        return classes

    def _total(self, classes):
        return sum(classes.values())

    def test_d448_score_buffer_subtotal_matches_assignment(self):
        """Assignment: 4 score buffers = 7168 MiB at B=32, 224 MiB at B=1."""
        d, H, L, ff, T, k_max = 448, 14, 10, 1792, 1024, 8
        b32 = self._alloc(d, H, L, ff, T, k_max, 32)
        b1 = self._alloc(d, H, L, ff, T, k_max, 1)
        self.assertEqual(b32["C_scores"] / self.MiB, 7168.0)
        self.assertEqual(b1["C_scores"] / self.MiB, 224.0)
        self.assertEqual((b32["C_scores"] - b1["C_scores"]) / self.MiB, 6944.0)

    def test_d448_total_activation_scratch(self):
        d, H, L, ff, T, k_max = 448, 14, 10, 1792, 1024, 8
        b32 = self._alloc(d, H, L, ff, T, k_max, 32)
        b1 = self._alloc(d, H, L, ff, T, k_max, 1)
        total32 = self._total(b32) / self.MiB
        total1 = self._total(b1) / self.MiB
        # Derived from source: ~20236 MiB at B=32, ~632 MiB at B=1.
        self.assertAlmostEqual(total32, 20235.6, delta=1.0)
        self.assertAlmostEqual(total1, 632.4, delta=1.0)
        # B=1 must be dramatically smaller (the entire point of the opt-in).
        self.assertLess(total1, total32 / 30)

    def test_d448_every_b_dependent_class_shrinks_32x(self):
        """All B*T and B*H*T*T classes shrink by exactly 32x from B=32 to B=1."""
        d, H, L, ff, T, k_max = 448, 14, 10, 1792, 1024, 8
        b32 = self._alloc(d, H, L, ff, T, k_max, 32)
        b1 = self._alloc(d, H, L, ff, T, k_max, 1)
        # Classes that scale linearly with B (bt = B*T, scores = B*H*T*T):
        bt_classes = ["A_bt_d_fwd", "A_bt_d_bwd", "A_bt_d_ssm", "A_bt_d_ssm_h",
                      "A_bt_d_saved", "B_bt_ff_fwd", "B_bt_ff_bwd", "B_bt_ff_saved",
                      "C_scores", "D_ssm_r", "H_tokens"]
        for cls in bt_classes:
            self.assertEqual(b32[cls], 32 * b1[cls],
                             f"{cls} should shrink exactly 32x")

    def test_d640_score_buffer_larger_than_d448(self):
        """Assignment: D640/H20 has an even larger score-buffer reservation."""
        # D448/H14 scores at B=32:
        d448_scores_32 = 4 * 32 * 14 * 1024 * 1024 * 4
        # D640/H20 scores at B=32:
        d640_scores_32 = 4 * 32 * 20 * 1024 * 1024 * 4
        self.assertGreater(d640_scores_32, d448_scores_32)
        self.assertEqual(d640_scores_32 / self.MiB, 10240.0)
        self.assertEqual(d448_scores_32 / self.MiB, 7168.0)

    def test_b_independent_buffers_unchanged(self):
        """Params, grads, optimizer state, Muon scratch do NOT depend on B."""
        # These are allocated in the constructor before allocate_buffers()
        # and in the Muon/NS scratch section sized by d/ff only, not B.
        model_cu = (REPO / "src" / "model.cu").read_text()
        # d_params_, d_grads_, d_m_, d_v_ sized by num_params (B-independent).
        self.assertIn("allocate_buffer(d_params_, num_params);", model_cu)
        self.assertIn("allocate_buffer(d_grads_, num_params);", model_cu)
        self.assertIn("allocate_buffer(d_m_, num_params);", model_cu)
        self.assertIn("allocate_buffer(d_v_, num_params);", model_cu)
        # Muon/NS scratch sized by max_rc/max_r (d and ff only, no B).
        self.assertIn("int max_rc = std::max(d * d, std::max(d * ff, ff * d));",
                      model_cu)


if __name__ == "__main__":
    unittest.main()
