#!/usr/bin/env python3
"""CPU-only Stage 0 model tests; no CUDA compiler, device, training, or jobs.

Run from the assigned worktree:
    python3 tools/bf16_stage0/run_model_tests.py -v

The sanitizer test executes the host conversion/layout/checkpoint/GEMM references.
The Clang tests are syntax-only. The NVCC-branch pass uses minimal local WMMA
 declarations and is NOT an NVCC build, SASS inspection, or device validation.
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

REPO = Path(__file__).resolve().parents[2]
BASE = "88ce68521db2c60346a045fc7cc9e22a4d2d7467"
DATA = Path("/home/carlid/dev/m5-rig/wt-archive/pod-oov-arm1-ev/arm1-package/data_control")
INIT = DATA / "init_checkpoint.bin"
IDENTITY = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874"
INIT_SHA = "3bcea5cf23a5ebd23ab4d527be64649c39e90a4366aa2f37d6461dff0f36c329"


def run(command, *, timeout=60, check=False):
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


class TestSanitizedHostReferences(unittest.TestCase):
    def test_layout_identity_conversion_padding_with_asan_ubsan(self):
        source = REPO / "tools/bf16_stage0/model_cpu_test.cpp"
        candidates = []
        if os.environ.get("CXX"):
            candidates.append(os.environ["CXX"])
        candidates.extend(["g++", "clang++"])
        errors = []
        with tempfile.TemporaryDirectory(prefix="bf16-stage0-model-") as tmp:
            executable = Path(tmp) / "model_cpu_test"
            compiled = None
            used = None
            for cxx in dict.fromkeys(candidates):
                if not shutil.which(cxx):
                    continue
                command = [cxx, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra",
                           "-Werror", "-ffp-contract=off", "-fsanitize=address,undefined",
                           "-fno-omit-frame-pointer", "-fno-sanitize-recover=all",
                           "-I", str(REPO), str(source), "-o", str(executable)]
                proc = run(command)
                if proc.returncode == 0:
                    compiled = proc
                    used = cxx
                    break
                errors.append(f"{cxx}: {proc.stdout}{proc.stderr}")
            self.assertIsNotNone(compiled,
                                 "ASan/UBSan build unavailable:\n" + "\n".join(errors))
            env = dict(os.environ)
            env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
            env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            proc = subprocess.run([str(executable), str(DATA), str(INIT)], cwd=REPO,
                                  capture_output=True, text=True, timeout=60, env=env)
            print(f"sanitizer compiler: {used}", flush=True)
            print(proc.stdout, flush=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("BF16_STAGE0_MODEL_CPU_OK", proc.stdout)
            self.assertIn("checks=860214", proc.stdout)
            self.assertIn(IDENTITY, proc.stdout)
            self.assertIn(INIT_SHA, proc.stdout)
            self.assertIn("params=3017856", proc.stdout)
            self.assertIn("aggregate_only=true cuda_executed=false", proc.stdout)


class TestCudaHostSyntax(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("clang++"):
            raise unittest.SkipTest("clang++ not available")
        module_path = REPO / "tools/test_gem4_readout.py"
        spec = importlib.util.spec_from_file_location("bf16_stage0_gem4_constants", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.runtime_stub = module.CLANG_CUDA_RUNTIME_STUB + r'''
struct cudaDeviceProp { int major = 0; int minor = 0; };
extern "C" {
cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);
__device__ void __syncwarp();
__device__ void trap();
__device__ uint32_t __float_as_uint(float) noexcept;
__device__ float __uint_as_float(uint32_t) noexcept;
}
'''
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
            command.extend(["-I", str(REPO / "tools/bf16_stage0/include")])
        command.extend(["-I", str(REPO), "-include", str(prefix), "-fsyntax-only",
                        str(REPO / "src/model.cu")])
        proc = run(command)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(proc.stderr, "")

    def test_fp32_clang_host_syntax_preserved(self):
        with tempfile.TemporaryDirectory(prefix="bf16-stage0-fp32-syntax-") as tmp:
            self.syntax_pass(tmp, nvcc_branch=False)

    def test_nvcc_branch_syntax_with_local_wmma_declarations(self):
        with tempfile.TemporaryDirectory(prefix="bf16-stage0-nvcc-syntax-") as tmp:
            self.syntax_pass(tmp, nvcc_branch=True)

    def test_sm75_trap_branch_preprocessed(self):
        with tempfile.TemporaryDirectory(prefix="bf16-stage0-sm75-preprocess-") as tmp:
            root = Path(tmp)
            (root / "cuda_runtime.h").write_text(self.runtime_stub)
            prefix = root / "prefix.h"
            prefix.write_text(self.prefix)
            command = [shutil.which("clang++"), "-x", "cuda", "--cuda-host-only",
                       "-nocudainc", "-nocudalib", "-std=c++17", "-D__CUDACC__=1",
                       "-D__NVCC__=1", "-D__CUDA_ARCH__=750", "-I", str(root),
                       "-I", str(REPO / "tools/bf16_stage0/include"), "-I", str(REPO),
                       "-include", str(prefix), "-E", str(REPO / "src/model.cu")]
            proc = run(command)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(proc.stderr, "")
            kernel = extract_block(proc.stdout, "void matmul_bf16_kernel(")
            self.assertIn("trap();", kernel)
            self.assertNotIn("mma_sync", kernel)
            self.assertNotIn("load_matrix_sync", kernel)
            self.assertNotIn("store_matrix_sync", kernel)


class TestSourceIsolation(unittest.TestCase):
    def test_fp32_optimizer_checkpoint_and_data_order_match_base(self):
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
        markers = ("    Rng rng(args.seed + 1);",
                   "    double training_seconds = train_timer.elapsed();")
        self.assertEqual(segment(current_train, *markers), segment(base_train, *markers))

    def test_dispatch_counts_guards_and_no_fp8_additions(self):
        text = (REPO / "src/model.cu").read_text()
        for wrapper, expected in [("launch_matmul_forward", 15),
                                  ("launch_matmul_backward_a", 11),
                                  ("launch_matmul_backward_b", 11)]:
            calls = len(re.findall(rf"(?m)^\s+{wrapper}\(", text))
            self.assertEqual(calls, expected, wrapper)
        self.assertEqual(text.count("matmul_kernel<<<"), 3)  # selector + two NS
        self.assertEqual(text.count("matmul_backward_a_kernel<<<"), 1)
        self.assertEqual(text.count("matmul_backward_b_accum_kernel<<<"), 1)
        self.assertEqual(text.count("matmul_bf16_kernel<Bf16GemmKind::"), 3)
        self.assertIn("nvcuda::wmma::fragment<nvcuda::wmma::accumulator", text)
        self.assertEqual(text.count("__shared__ __align__(16)"), 3)
        self.assertIn("__CUDA_ARCH__ < 800", text)
        self.assertIn("cudaGetDeviceProperties", text)
        self.assertIn("compute-dtype bf16 requires sm_80 or newer", text)
        diff = run(["git", "diff", "--unified=0", "--", "src/model.cu", "src/model.h",
                    "src/train.cpp"], check=True).stdout
        added = "\n".join(line for line in diff.splitlines()
                          if line.startswith("+") and not line.startswith("+++"))
        self.assertNotRegex(added.lower(), r"fp8|qmma|__nv_fp8")

    def test_allowlist_head_detachment_and_excluded_files(self):
        self.assertEqual(run(["git", "rev-parse", "HEAD"], check=True).stdout.strip(), BASE)
        self.assertNotEqual(run(["git", "symbolic-ref", "-q", "HEAD"]).returncode, 0)
        worktrees = run(["git", "worktree", "list", "--porcelain"], check=True).stdout
        self.assertEqual(worktrees.count(f"worktree {REPO}\n"), 1)
        self.assertEqual(run(["git", "diff", "--check"]).returncode, 0)

        allowed_modify = {"src/model.cu", "src/model.h", "src/train.cpp"}
        status = run(["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
                     check=True).stdout
        modified = set()
        for entry in status.split("\0"):
            if not entry:
                continue
            code, path = entry[:2], entry[3:]
            self.assertNotIn("D", code, f"deletion outside allowlist: {path}")
            if code == "??":
                self.assertTrue(path == "tools/bf16_matched_driver.py" or
                                path.startswith("tools/bf16_stage0/"), path)
            else:
                self.assertIn(path, allowed_modify, path)
                modified.add(path)
        self.assertEqual(modified, allowed_modify)

        excluded = ["CMakeLists.txt", "src/infer.cpp", "src/common.h",
                    "src/option_roles.h", "src/param_init.h", "src/warm_start.h",
                    "modal_run.py", "colab_run.py", "prepare.py"]
        for path in excluded:
            proc = run(["git", "diff", "--quiet", BASE, "--", path])
            self.assertEqual(proc.returncode, 0, f"excluded file changed: {path}")


if __name__ == "__main__":
    unittest.main()
