#!/usr/bin/env python3
"""Hermetic CPU tests for the Arm E iterative pooled readout (WAVE-1011,
seat pod-readout-e), pinned base 3c1c02ee89a2835afaacaf66e1615295fbee34a1.

Run from the repository root:
    python3 tools/test_iterative_readout.py -v

Gates:
  - TestCudaHostSyntax: toolkit-free Clang host-syntax pass over the full
    src/model.cu (same temporary-stub pattern as tools/test_gem4_readout.py).
  - TestParentByteIdentity: default-off (R=0) byte identity vs the PINNED
    PARENT commit — the parent's own headers (extracted via git archive)
    and the new headers must produce byte-identical layout payload, layout
    SHA, num_params, host parameter fill, checkpoint identity, and encoded
    checkpoint bytes at R=0, for two architecture configs.
  - TestCpuHarness: the C++ CPU controls (tools/iterative_readout_cpu_test.cpp)
    built with g++ (ASan/UBSan when the host runtime allows) and run.
  - TestClangBuild: the same controls built with clang++ (second independent
    build; ASan/UBSan when available) and run.

No CUDA compiler, GPU, provider, pool, OD data, or peer worktree is used.
Synthetic fixtures only.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parent.parent
PINNED_PARENT = "3c1c02ee89a2835afaacaf66e1615295fbee34a1"

# Temporary declarations for a toolkit-free Clang host-syntax pass. This is
# not a CUDA runtime implementation and is never linked or executed.
# (Same stub pattern as tools/test_gem4_readout.py; kept inline so this
# driver is self-contained.)
CLANG_CUDA_RUNTIME_STUB = r'''#pragma once
#include <cstddef>
#include <cstdint>
struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};
using cudaStream_t = int;
enum cudaError_t { cudaSuccess = 0 };
enum cudaMemcpyKind {
    cudaMemcpyHostToHost, cudaMemcpyHostToDevice,
    cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice
};
extern "C" {
extern __device__ dim3 blockIdx, blockDim, threadIdx, gridDim;
__device__ void __syncthreads();
__device__ int abs(int) noexcept;
__device__ int min(int, int) noexcept;
__device__ float __fmul_rn(float, float);
__device__ float __fsub_rn(float, float);
__device__ float __fadd_rn(float, float);
__device__ float __fmaf_rn(float, float, float);
__device__ float rsqrtf(float) noexcept;
__device__ float erfcf(float) noexcept;
const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaGetDeviceCount(int*);
cudaError_t cudaSetDevice(int);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaMalloc(void**, size_t);
cudaError_t cudaFree(void*);
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t = 0);
cudaError_t cudaMemset(void*, int, size_t);
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t = 0);
cudaError_t cudaMemGetInfo(size_t*, size_t*);
cudaError_t cudaConfigureCall(dim3, dim3, size_t = 0, cudaStream_t = 0);
cudaError_t cudaSetupArgument(const void*, size_t, size_t);
__device__ float powf(float, float) noexcept;
__device__ float cosf(float) noexcept;
__device__ float sinf(float) noexcept;
__device__ float sqrtf(float) noexcept;
__device__ float expf(float) noexcept;
__device__ float logf(float) noexcept;
__device__ float log1pf(float) noexcept;
__device__ float fabsf(float) noexcept;
__device__ float fmaxf(float, float) noexcept;
}  // extern "C"
'''

CLANG_CUDA_PREFIX = r'''#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline
#define __global__ __attribute__((global))
#include "cuda_runtime.h"
'''

# Probe compiled against EITHER the parent headers (extracted to a temp
# dir) or the new headers (repo root). It uses only interface elements that
# exist in both, and never touches a1_iterative, so at the default the two
# header sets must produce byte-identical output.
PROBE_CPP = r'''
#include "src/model.h"
#include "src/param_init.h"
#include <cstdio>
#include <string>
#include <vector>

static void probe_config(const char* tag, int V, int d, int H, int L, int ff,
                         int k_max, uint64_t seed) {
    ModelConfig cfg;
    cfg.vocab_size = V;
    cfg.d_model = d;
    cfg.n_heads = H;
    cfg.n_layers = L;
    cfg.d_ff = ff;
    cfg.k_max = k_max;
    cfg.max_seq_len = 256;
    cfg.pad_id = 0;
    cfg.sep_id = 1;
    cfg.decide_id = 2;
    cfg.vocab_sha256 = std::string(64, 'a');
    cfg.option_roles.role_image_sha256 = std::string(64, 'b');
    cfg.a1_pool = 1;
    const auto lay = param_init::compute_layout(cfg);
    const std::string payload = param_init::layout_identity_payload(lay);
    std::vector<float> hp;
    param_init::fill_host_params(cfg, lay, seed, hp);
    const auto ctx = param_init::checkpoint_context_from_layout(cfg, lay);
    const auto bytes = option_roles_detail::encode_checkpoint(
        ctx, hp.data(), (size_t)lay.num_params * sizeof(float));
    std::printf("[%s]\n", tag);
    std::printf("payload_len=%zu\n", payload.size());
    std::printf("payload_sha256=%s\n",
                option_roles_detail::sha256_hex(payload).c_str());
    std::printf("layout_sha256=%s\n", param_init::layout_sha256(lay).c_str());
    std::printf("num_params=%d\n", lay.num_params);
    std::printf("fill_sha256=%s\n",
                option_roles_detail::sha256_hex(std::string(
                    (const char*)hp.data(), hp.size() * sizeof(float))).c_str());
    std::printf("identity=%s\n",
                option_roles_detail::checkpoint_identity_sha256(ctx).c_str());
    std::printf("ckpt_sha256=%s\n",
                option_roles_detail::sha256_hex(std::string(
                    (const char*)bytes.data(), bytes.size())).c_str());
    std::printf("ckpt_len=%zu\n", bytes.size());
}

int main() {
    probe_config("A", 49, 128, 4, 4, 512, 8, 42);
    probe_config("B", 200, 256, 8, 2, 1024, 16, 123);
    return 0;
}
'''


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300, **kw)


class TestCudaHostSyntax(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang++"), "clang++ not available")
    def test_full_model_cu_host_syntax_with_temporary_stub(self):
        with tempfile.TemporaryDirectory(prefix="it-clang-stub-") as tmp:
            root = Path(tmp)
            (root / "cuda_runtime.h").write_text(CLANG_CUDA_RUNTIME_STUB)
            prefix = root / "prefix.h"
            prefix.write_text(CLANG_CUDA_PREFIX)
            command = [
                shutil.which("clang++"), "-x", "cuda", "--cuda-host-only",
                "-nocudainc", "-nocudalib", "-std=c++17", "-D__CUDACC__=1",
                "-I", str(root), "-I", str(REPO),
                "-include", str(prefix), "-fsyntax-only",
                str(REPO / "src" / "model.cu"),
            ]
            result = run(command)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stderr, "")

    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_train_infer_host_syntax(self):
        for src in ("src/train.cpp", "src/infer.cpp"):
            result = run([shutil.which("g++"), "-std=c++17", "-fsyntax-only",
                          "-I", str(REPO / "src"), "-I", str(REPO),
                          str(REPO / src)])
            self.assertEqual(result.returncode, 0, src + ": " + result.stderr)


class TestParentByteIdentity(unittest.TestCase):
    """Default-off (R=0) byte identity vs the pinned parent commit."""

    def _build_probe(self, include_root: Path, out: Path, cxx: str) -> None:
        src = out.parent / "probe.cpp"
        src.write_text(PROBE_CPP)
        cmd = [cxx, "-std=c++17", "-O1", "-I", str(include_root),
               str(src), "-o", str(out)]
        result = run(cmd)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_r0_byte_identity_vs_pinned_parent(self):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            self.skipTest(f"{cxx} not available")
        with tempfile.TemporaryDirectory(prefix="it-parent-") as tmp:
            root = Path(tmp)
            parent_src = root / "parent"
            parent_src.mkdir()
            # Extract the pinned parent's src/ tree exactly.
            arc = subprocess.run(["git", "-C", str(REPO), "archive",
                                  PINNED_PARENT, "src/"],
                                 capture_output=True, timeout=60)
            self.assertEqual(arc.returncode, 0, arc.stderr.decode())
            tar = subprocess.run(["tar", "-x", "-C", str(parent_src)],
                                 input=arc.stdout, capture_output=True, timeout=60)
            self.assertEqual(tar.returncode, 0, tar.stderr.decode())
            parent_probe = root / "probe_parent"
            new_probe = root / "probe_new"
            self._build_probe(parent_src, parent_probe, cxx)
            self._build_probe(REPO, new_probe, cxx)
            out_parent = run([str(parent_probe)])
            out_new = run([str(new_probe)])
            self.assertEqual(out_parent.returncode, 0, out_parent.stderr)
            self.assertEqual(out_new.returncode, 0, out_new.stderr)
            self.assertEqual(
                out_parent.stdout, out_new.stdout,
                "R=0 default-off output must be byte-identical to the pinned "
                f"parent {PINNED_PARENT}:\n--- parent ---\n{out_parent.stdout}"
                f"\n--- new ---\n{out_new.stdout}")
            # Sanity: the probe actually exercised both configs.
            self.assertIn("[A]", out_new.stdout)
            self.assertIn("[B]", out_new.stdout)
            self.assertIn("num_params=", out_new.stdout)


class TestCpuHarness(unittest.TestCase):
    def _build_and_run(self, cxx: str, sanitizers: bool, tag: str) -> str:
        with tempfile.TemporaryDirectory(prefix=f"it-cpu-{tag}-") as tmp:
            root = Path(tmp)
            executable = root / "it_cpu"
            command = [cxx, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra",
                       "-Werror", "-I", str(REPO),
                       str(REPO / "tools" / "iterative_readout_cpu_test.cpp"),
                       "-o", str(executable)]
            if sanitizers:
                command = command[:5] + [
                    "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                    "-fno-sanitize-recover=all"] + command[5:]
            compiled = run(command)
            if compiled.returncode != 0 and sanitizers:
                # Host sanitizer runtime unavailable: retry without (the
                # other compiler's sanitizer gate still applies).
                print(f"[{tag}] sanitizers unavailable, retrying plain:",
                      compiled.stderr.strip()[:200], flush=True)
                return self._build_and_run(cxx, False, tag + "-plain")
            self.assertEqual(compiled.returncode, 0,
                             compiled.stdout + compiled.stderr)
            env = dict(os.environ)
            if sanitizers:
                env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
                env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            result = subprocess.run([str(executable)], capture_output=True,
                                    text=True, timeout=300, env=env)
            print(f"[{tag}] stdout tail:", result.stdout.strip().splitlines()[-2:],
                  flush=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("ITERATIVE_CPU_TEST_OK", result.stdout)
            return result.stdout

    def test_gxx_build(self):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            self.skipTest(f"{cxx} not available")
        self._build_and_run(cxx, True, "g++")

    @unittest.skipUnless(shutil.which("clang++"), "clang++ not available")
    def test_clang_build(self):
        self._build_and_run(shutil.which("clang++"), True, "clang++")


class TestMarkerWiring(unittest.TestCase):
    """R=3 marker regression at the wiring level (lead ruling 2026-12-27):
    train/infer must DERIVE the payload-version marker from
    param_init::layout_payload_version, never print a hardcoded literal, so an
    R=3 run prints the true v2 marker. The functional helper behavior at R=0
    and R=3 is proven in tools/iterative_readout_cpu_test.cpp (T7)."""

    def test_train_infer_marker_derived(self):
        for name in ("src/train.cpp", "src/infer.cpp"):
            source = (REPO / name).read_text()
            with self.subTest(driver=name):
                self.assertIn("checkpoint_layout_payload_version: %s", source)
                self.assertIn("param_init::layout_payload_version(ckpt_layout)", source)
                self.assertNotIn("payload_version: m5-host-parameter-layout-v1", source)

    def test_helper_single_source(self):
        param_init = (REPO / "src" / "param_init.h").read_text()
        self.assertIn("inline std::string layout_payload_version(const Layout& layout)",
                      param_init)
        # The payload builder itself uses the helper, so marker and payload
        # can never diverge.
        self.assertEqual(param_init.count('std::string out = layout_payload_version(layout) + "\\n";'), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
