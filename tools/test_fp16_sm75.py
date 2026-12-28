#!/usr/bin/env python3
"""CPU-only host test suite for the pod-t4-fp16 sm_75 FP16 WMMA path.

Run from the assigned worktree:
    python3 tools/test_fp16_sm75.py -v

No CUDA compiler, device, training process, or job is used. The suite:
  1. builds and runs tools/fp16_sm75_cpu_test.cpp (conversion boundaries vs
     an independent arithmetic reference and - on F16C hosts - the hardware
     _cvtss_sh; GEMM mapping/padding; the predeclared FP16-vs-FP32 tolerance
     gate; dtype parse/name/capability rules),
  2. Clang CUDA host syntax passes on src/model.cu (FP32 branch and the
     __NVCC__ branch with minimal local WMMA/FP16 declarations - NOT an NVCC
     build, SASS inspection, or device validation),
  3. preprocess checks that the FP16 kernel is ACTIVE at __CUDA_ARCH__=750
     (sm_75, Colab T4) and traps below sm_75, while the BF16 kernel still
     traps at sm_75 (unchanged),
  4. source isolation vs the probe base 8a17aeb: the FP32-critical kernels
     and checkpoint-identity functions are byte-identical (default-off
     bit-identity by construction),
  5. a host harness over the real src/train.cpp parse_args proving the
     --ab-mode 2 dtype-ABAB validation (fail-closed on wrong dtype, missing
     speed flags, wrong lm-mode, out-of-range mode) and --ab-mode 1
     regression.
"""

import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
BASE = "8a17aeb13da26c0a971c346a070e5e36c357debc"  # proven LM+speed lineage
BF16_STUBS = REPO / "tools/bf16_stage0/include"
FP16_STUBS = REPO / "tools/fp16_sm75/include"


def run(command, *, timeout=120, check=False):
    proc = subprocess.run(command, cwd=REPO, capture_output=True, text=True,
                          timeout=timeout)
    if check and proc.returncode != 0:
        raise AssertionError(f"command failed: {command}\n{proc.stdout}{proc.stderr}")
    return proc


def git_show(path):
    return run(["git", "show", f"{BASE}:{path}"], check=True).stdout


def extract_block(text, signature):
    start = text.index(signature)
    opening = text.index("{", start + len(signature))
    depth = 0
    for index in range(opening, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1]
    raise AssertionError(f"unterminated block: {signature}")


def segment(text, start_marker, end_marker):
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    return text[start:end]


def load_gem4_constants():
    module_path = REPO / "tools/test_gem4_readout.py"
    spec = importlib.util.spec_from_file_location("fp16_sm75_gem4_constants",
                                                  module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestHostReferenceSuite(unittest.TestCase):
    def build_and_run(self, extra_flags, expect_marker):
        source = REPO / "tools/fp16_sm75_cpu_test.cpp"
        candidates = []
        if os.environ.get("CXX"):
            candidates.append(os.environ["CXX"])
        candidates.extend(["g++", "clang++"])
        errors = []
        with tempfile.TemporaryDirectory(prefix="fp16-sm75-host-") as tmp:
            executable = Path(tmp) / "fp16_sm75_cpu_test"
            compiled = None
            for cxx in dict.fromkeys(candidates):
                if not shutil.which(cxx):
                    continue
                command = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra",
                           "-Werror", "-ffp-contract=off", *extra_flags,
                           "-I", str(REPO), str(source), "-o", str(executable)]
                proc = run(command, timeout=300)
                if proc.returncode == 0:
                    compiled = cxx
                    break
                errors.append(f"{cxx}: {proc.stdout}{proc.stderr}")
            self.assertIsNotNone(compiled,
                                 "host build unavailable:\n" + "\n".join(errors))
            proc = subprocess.run([str(executable)], cwd=REPO, capture_output=True,
                                  text=True, timeout=300)
            print(proc.stdout, flush=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn(expect_marker, proc.stdout)
            self.assertIn("cuda_executed=false", proc.stdout)

    def test_host_reference_suite_plain(self):
        self.build_and_run([], "FP16_SM75_CPU_TEST_OK")

    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_host_reference_suite_f16c_hardware(self):
        cpuinfo = Path("/proc/cpuinfo")
        if not cpuinfo.is_file() or "f16c" not in cpuinfo.read_text():
            self.skipTest("host CPU lacks F16C")
        proc = subprocess.run(["g++", "-mf16c", "-x", "c++", "-", "-o",
                               "/dev/null"], input="int main(){return 0;}",
                              capture_output=True, text=True, timeout=60,
                              cwd=REPO)
        if proc.returncode != 0:
            self.skipTest("g++ -mf16c unsupported")
        self.build_and_run(["-mf16c", "-DHAVE_F16C"],
                           "f16c_hardware_crosscheck=true")


class TestCudaHostSyntax(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("clang++"):
            raise unittest.SkipTest("clang++ not available")
        module = load_gem4_constants()
        # The shared stub (tools/test_gem4_readout.py) now carries the
        # device-property / intrinsic declarations this pass needs.
        cls.runtime_stub = module.CLANG_CUDA_RUNTIME_STUB
        cls.prefix = module.CLANG_CUDA_PREFIX

    def syntax_pass(self, root, *, nvcc_branch):
        root = Path(root)
        (root / "cuda_runtime.h").write_text(self.runtime_stub)
        prefix = root / "prefix.h"
        prefix.write_text(self.prefix)
        command = [shutil.which("clang++"), "-x", "cuda", "--cuda-host-only",
                   "-nocudainc", "-nocudalib", "-std=c++17", "-D__CUDACC__=1"]
        if nvcc_branch:
            command.append("-D__NVCC__=1")
        command.extend(["-I", str(root)])
        if nvcc_branch:
            command.extend(["-I", str(BF16_STUBS), "-I", str(FP16_STUBS)])
        command.extend(["-I", str(REPO), "-include", str(prefix), "-fsyntax-only",
                        str(REPO / "src/model.cu")])
        proc = run(command, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(proc.stderr, "")

    def test_fp32_clang_host_syntax_preserved(self):
        with tempfile.TemporaryDirectory(prefix="fp16-sm75-fp32-syntax-") as tmp:
            self.syntax_pass(tmp, nvcc_branch=False)

    def test_nvcc_branch_syntax_with_local_wmma_declarations(self):
        with tempfile.TemporaryDirectory(prefix="fp16-sm75-nvcc-syntax-") as tmp:
            self.syntax_pass(tmp, nvcc_branch=True)

    def preprocess_at_arch(self, root, arch):
        root = Path(root)
        (root / "cuda_runtime.h").write_text(self.runtime_stub)
        prefix = root / "prefix.h"
        prefix.write_text(self.prefix)
        command = [shutil.which("clang++"), "-x", "cuda", "--cuda-host-only",
                   "-nocudainc", "-nocudalib", "-std=c++17", "-D__CUDACC__=1",
                   "-D__NVCC__=1", f"-D__CUDA_ARCH__={arch}", "-I", str(root),
                   "-I", str(BF16_STUBS), "-I", str(FP16_STUBS), "-I", str(REPO),
                   "-include", str(prefix), "-E", str(REPO / "src/model.cu")]
        proc = run(command, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(proc.stderr, "")
        return proc.stdout

    def test_sm75_fp16_kernel_active_bf16_still_traps(self):
        with tempfile.TemporaryDirectory(prefix="fp16-sm75-preprocess-") as tmp:
            out = self.preprocess_at_arch(tmp, 750)
            fp16_kernel = extract_block(out, "void matmul_fp16_kernel(")
            self.assertIn("mma_sync", fp16_kernel,
                          "fp16 WMMA must be ACTIVE at sm_75 (T4)")
            self.assertNotIn("trap();", fp16_kernel)
            bf16_kernel = extract_block(out, "void matmul_bf16_kernel(")
            self.assertIn("trap();", bf16_kernel,
                          "bf16 WMMA must still trap at sm_75 (unchanged)")
            self.assertNotIn("mma_sync", bf16_kernel)

    def test_sm70_fp16_kernel_traps(self):
        with tempfile.TemporaryDirectory(prefix="fp16-sm70-preprocess-") as tmp:
            out = self.preprocess_at_arch(tmp, 700)
            fp16_kernel = extract_block(out, "void matmul_fp16_kernel(")
            self.assertIn("trap();", fp16_kernel,
                          "fp16 WMMA must trap below sm_75")
            self.assertNotIn("mma_sync", fp16_kernel)


class TestSourceIsolation(unittest.TestCase):
    def test_fp32_critical_functions_byte_identical_to_base(self):
        current_cu = (REPO / "src/model.cu").read_text()
        base_cu = git_show("src/model.cu")
        for signature in [
            "__global__ void matmul_kernel(",
            "__global__ void matmul_backward_a_kernel(",
            "__global__ void matmul_backward_b_accum_kernel(",
            "void step(float lr) override {",
            "void muon_step_matrix(",
            "void save(const std::string& path) const override {",
            "void load(const std::string& path) override {",
        ]:
            self.assertEqual(extract_block(current_cu, signature),
                             extract_block(base_cu, signature), signature)
        # Newton-Schulz still bypasses the dtype wrappers and stays FP32.
        ns = extract_block(current_cu, "void muon_step_matrix(")
        self.assertEqual(ns.count("matmul_kernel<<<"), 2)
        self.assertNotIn("launch_matmul", ns)

        current_h = (REPO / "src/model.h").read_text()
        base_h = git_show("src/model.h")
        for signature in [
            "inline option_roles_detail::CheckpointContext checkpoint_context_from_config(",
            "inline option_roles_detail::CheckpointContext checkpoint_context_from_meta(",
        ]:
            self.assertEqual(extract_block(current_h, signature),
                             extract_block(base_h, signature), signature)

        current_train = (REPO / "src/train.cpp").read_text()
        base_train = git_show("src/train.cpp")
        # The normal (non-AB) LM training loop must be untouched; the markers
        # bracket it exactly (the AB invocation precedes the while loop).
        markers = ("    while (train_timer.elapsed() < args.time_budget_sec &&",
                   "    const double training_seconds = train_timer.elapsed();")
        self.assertEqual(segment(current_train, *markers),
                         segment(base_train, *markers))

    def test_dispatch_counts_and_fp32_default_preserved(self):
        text = (REPO / "src/model.cu").read_text()
        base_text = git_show("src/model.cu")
        # FP32 default dispatch unchanged: same kernels, same passed grid/block,
        # and the same launch-site counts as the probe base (the LM path adds
        # its own matmul_kernel sites; they must be unchanged too).
        for token in ("matmul_kernel<<<", "matmul_backward_a_kernel<<<",
                      "matmul_backward_b_accum_kernel<<<"):
            self.assertEqual(text.count(token), base_text.count(token), token)
        self.assertIn("matmul_kernel<<<grid, block>>>(A, B, C, m, k, n);", text)
        self.assertIn("matmul_backward_a_kernel<<<grid, block>>>(dC, B, dA, m, k, n);",
                      text)
        self.assertIn("matmul_backward_b_accum_kernel<<<grid, block>>>(A, dC, dB, m, k, n);",
                      text)
        # BF16 path unchanged in count; FP16 path added with the same shape.
        self.assertEqual(text.count("matmul_bf16_kernel<Bf16GemmKind::"), 3)
        self.assertEqual(text.count("matmul_fp16_kernel<Bf16GemmKind::"), 3)
        self.assertIn("__CUDA_ARCH__ < 800", text)   # bf16 gate unchanged
        self.assertIn("__CUDA_ARCH__ < 750", text)   # new fp16 gate
        self.assertIn("compute-dtype bf16 requires sm_80 or newer", text)
        self.assertIn("compute-dtype fp16 requires sm_75 or newer", text)
        # The runtime selector is the live config dtype (AB-toggleable); every
        # launch_matmul call site passes it (38 sed hits minus the rewritten
        # init `if` line = 37 call sites, verified equal here).
        self.assertNotIn("use_bf16_", text)
        import re as _re
        call_sites = len(_re.findall(
            r"(?m)^\s+launch_matmul_(?:forward|backward_a|backward_b)\(", text))
        self.assertEqual(text.count("config.compute_dtype)"), call_sites)

    def test_no_fp8_or_governance_additions(self):
        diff = run(["git", "diff", "--unified=0", BASE, "--", "src/model.cu",
                    "src/model.h", "src/train.cpp", "src/infer.cpp",
                    "colab_run.py", "modal_run.py"], check=True).stdout
        added = "\n".join(line for line in diff.splitlines()
                          if line.startswith("+") and not line.startswith("+++"))
        self.assertNotRegex(added.lower(), r"fp8|qmma|__nv_fp8")
        self.assertNotRegex(added.lower(), r"go.json|sha256sums|provider_go")


class TestAbMode2ArgValidation(unittest.TestCase):
    """Host harness over the real src/train.cpp parse_args (no GPU, no driver)."""

    HARNESS = r'''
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
static void expect_ok(const char* name, std::vector<std::string> args) {
    try {
        (void)parse_train(args);
        std::printf("ok: %s accepted\n", name);
    } catch (const std::exception& e) {
        std::printf("FAIL: %s rejected: %s\n", name, e.what());
        failures++;
    }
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
static std::vector<std::string> mode2_base() {
    return {"train", "--data", "data", "--time-budget", "600",
            "--lr", "0.0003", "--seed", "101", "--lm-mode", "1",
            "--compute-dtype", "fp32",
            "--lm-head-tiled", "1", "--attn-softmax-par", "1",
            "--embed-bwd-csr", "1",
            "--ab-mode", "2", "--ab-blocks", "3", "--ab-warmup", "5",
            "--ab-measured", "5"};
}
int main() {
    // Valid mode-2 dtype ABAB argv parses and stores ab_mode 2.
    try {
        TrainArgs a = parse_train(mode2_base());
        if (a.ab_mode != 2 || a.compute_dtype != ComputeDtype::FP32 ||
            a.lm_head_tiled != 1 || a.attn_softmax_par != 1 ||
            a.embed_bwd_csr != 1) {
            std::printf("FAIL: mode-2 argv fields not stored\n");
            failures++;
        } else {
            std::printf("ok: mode-2 valid argv stored\n");
        }
    } catch (const std::exception& e) {
        std::printf("FAIL: mode-2 valid argv rejected: %s\n", e.what());
        failures++;
    }
    // Fail-closed rejections.
    {
        auto a = mode2_base();
        for (size_t i = 0; i + 1 < a.size(); i++)
            if (a[i] == "--compute-dtype") a[i + 1] = "bf16";
        expect_throw("mode-2 with bf16 arm-A dtype", a);
    }
    {
        auto a = mode2_base();
        for (size_t i = 0; i + 1 < a.size(); i++)
            if (a[i] == "--lm-head-tiled") a[i + 1] = "0";
        expect_throw("mode-2 with lm-head-tiled 0", a);
    }
    {
        // Drop --embed-bwd-csr and its value entirely.
        std::vector<std::string> a;
        const auto base = mode2_base();
        for (size_t i = 0; i < base.size(); i++) {
            if (base[i] == "--embed-bwd-csr") { i++; continue; }
            a.push_back(base[i]);
        }
        expect_throw("mode-2 with embed-bwd-csr missing", a);
    }
    {
        auto a = mode2_base();
        for (size_t i = 0; i + 1 < a.size(); i++)
            if (a[i] == "--lm-mode") a[i + 1] = "0";
        expect_throw("mode-2 with lm-mode 0", a);
    }
    {
        auto a = mode2_base();
        for (size_t i = 0; i + 1 < a.size(); i++)
            if (a[i] == "--ab-mode") a[i + 1] = "3";
        expect_throw("mode-3 out of range", a);
    }
    {
        auto a = mode2_base();
        a.insert(a.end(), {"--max-steps", "10"});
        expect_throw("mode-2 with max-steps", a);
    }
    {
        auto a = mode2_base();
        for (size_t i = 0; i + 1 < a.size(); i++)
            if (a[i] == "--ab-blocks") a[i + 1] = "2";
        expect_throw("mode-2 with ab-blocks 2", a);
    }
    // Regression: mode 1 unchanged (no speed flags required in argv).
    expect_ok("mode-1 regression", {"train", "--data", "data", "--time-budget",
                                    "600", "--lr", "0.0003", "--lm-mode", "1",
                                    "--ab-mode", "1", "--ab-blocks", "3",
                                    "--ab-warmup", "20", "--ab-measured", "50"});
    // Regression: mode 0 default path unchanged.
    expect_ok("mode-0 default regression", {"train", "--data", "data",
                                            "--time-budget", "600", "--lr",
                                            "0.0003"});
    if (failures == 0)
        std::printf("AB_MODE2_ARG_VALIDATION_OK failures=0\n");
    return failures ? 1 : 0;
}
'''

    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_ab_mode2_arg_validation(self):
        with tempfile.TemporaryDirectory() as td:
            cpp = Path(td) / "ab_mode2_args.cpp"
            exe = Path(td) / "ab_mode2_args"
            cpp.write_text(self.HARNESS)
            comp = subprocess.run(
                ["g++", "-std=c++17", "-I", str(REPO), "-o", str(exe), str(cpp)],
                capture_output=True, text=True, timeout=300, cwd=REPO)
            self.assertEqual(comp.returncode, 0, comp.stderr)
            proc = subprocess.run([str(exe)], capture_output=True, text=True,
                                  timeout=60, cwd=REPO)
            print(proc.stdout, flush=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("AB_MODE2_ARG_VALIDATION_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
