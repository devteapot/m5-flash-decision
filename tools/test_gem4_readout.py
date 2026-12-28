#!/usr/bin/env python3
"""Hermetic CPU tests for the generalized span-scoped Gem4 readout lane.

Run from the repository root:
    python3 tools/test_gem4_readout.py -v

The C++ harness is built with ASan/UBSan when the host compiler supports them.
No CUDA compiler, GPU, provider, pool, frozen dataset, or peer worktree is used.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parent.parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


prepare = load_module("gem4_test_prepare", REPO / "prepare.py")
phase1 = load_module("gem4_test_phase1", REPO / "tasks" / "phase1" / "gen.py")

V162_VOCAB_SHA = "6694770a6dc46ea67fb407b25598acbf9bf65e2e48755c7da209eda9d036ab9a"
V180_VOCAB_SHA = "50ac3558ab206b32ce888828980cfb2cf04277d6d7212fe4c011b28a507677dc"
V162_ROLE_SHA = "95b408ac11581e3bce3416ae2b1f02c5f29ce1d3ef87d9073e809e9bbd4066e4"
V180_ROLE_SHA = "c37cc58c197fb514d0b9d0527e0c4a6afc3d0435327a984a56b36399ebadf03b"
V180_K16_ROLE_SHA = "e7c4090a2181cf10c766aec75659dfe81a25c345e8049d1764f2fe9a977a12a7"
V180_K17_ROLE_SHA = "e0dae8c1afa44e02c83d01faedd6bfa5e50f0da148ff4ec86332434fd4cb57b5"

# Temporary declarations for a toolkit-free Clang host-syntax pass. This is
# not a CUDA runtime implementation and is never linked or executed.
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
__device__ int isnan(float) noexcept;
}  // extern "C"
// Device-property query declarations (needed since the LM-path merge added
// isnan uses and pod-t4-fp16 made the init-time capability query
// unconditional; both were missing from this stub).
struct cudaDeviceProp { int major = 0; int minor = 0; };
extern "C" {
cudaError_t cudaGetDeviceProperties(cudaDeviceProp*, int);
__device__ void __syncwarp();
__device__ void trap();
__device__ uint32_t __float_as_uint(float) noexcept;
__device__ float __uint_as_float(uint32_t) noexcept;
}
'''

CLANG_CUDA_PREFIX = r'''#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline
#define __global__ __attribute__((global))
#include "cuda_runtime.h"
'''


def base_meta(vocab: dict, with_roles: bool = True, *, k_max: int = 8) -> dict:
    meta = {
        "vocab_size": len(vocab),
        "max_seq_len": 256,
        "k_max": k_max,
        "num_train": 0,
        "num_val": 0,
        "pad_token": vocab["[PAD]"],
        "unk_token": vocab["[UNK]"],
        "cls_token": vocab["[CLS]"],
        "sep_token": vocab["[SEP]"],
        "decide_token": vocab["[DECIDE]"],
    }
    if with_roles:
        meta["option_roles"] = phase1.build_option_roles(vocab, k_max)
    return meta


def refresh_fingerprint(meta: dict) -> None:
    roles = meta["option_roles"]
    roles.pop("role_image_sha256", None)
    canonical = json.dumps(roles, sort_keys=True, separators=(",", ":"))
    roles["role_image_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_fixture(root: Path, vocab: dict, meta: dict, *,
                  vocab_text: str | None = None, meta_text: str | None = None,
                  write_vocab: bool = True) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if write_vocab:
        (root / "vocab.json").write_text(vocab_text if vocab_text is not None else json.dumps(vocab))
    (root / "meta.json").write_text(meta_text if meta_text is not None else json.dumps(meta, indent=2))


def build_fixtures(root: Path) -> None:
    v162 = prepare.build_vocab()
    v180 = phase1.build_vocab()
    assert hashlib.sha256(json.dumps(v162).encode()).hexdigest() == V162_VOCAB_SHA
    assert hashlib.sha256(json.dumps(v180).encode()).hexdigest() == V180_VOCAB_SHA

    # Exact pinned legacy V162 metadata (no option_roles) and explicit V180.
    write_fixture(root / "v162", v162, base_meta(v162, with_roles=False))
    write_fixture(root / "v180", v180, base_meta(v180))
    write_fixture(root / "v180_k16", v180, base_meta(v180, k_max=16))
    write_fixture(root / "v180_k17", v180, base_meta(v180, k_max=17))

    # Semantic content is unchanged; object order and whitespace are not.
    reversed_vocab = dict(reversed(list(v180.items())))
    reversed_meta = base_meta(v180)
    reversed_meta["option_roles"] = dict(reversed(list(reversed_meta["option_roles"].items())))
    reversed_meta = dict(reversed(list(reversed_meta.items())))
    write_fixture(
        root / "v180_reordered", reversed_vocab, reversed_meta,
        vocab_text=json.dumps(reversed_vocab, indent=3),
        meta_text=json.dumps(reversed_meta, indent=5),
    )

    # Consistent token-ID permutation across vocab, root IDs, and role image.
    permutation = [(old * 73 + 19) % len(v180) for old in range(len(v180))]
    assert sorted(permutation) == list(range(len(v180)))
    permuted_vocab = {token: permutation[old] for token, old in v180.items()}
    permuted_meta = base_meta(permuted_vocab)
    write_fixture(root / "v180_permuted", permuted_vocab, permuted_meta)
    (root / "permutation.txt").write_text("\n".join(map(str, permutation)) + "\n")

    bad_root = root / "bad"
    bad_names: list[str] = []

    def bad(name: str, mutate, *, refresh: bool = False, raw: bool = False,
            write_vocab: bool = True, vocab_text: str | None = None) -> None:
        meta = base_meta(v180)
        vocab = copy.deepcopy(v180)
        mutate(meta, vocab)
        if refresh and "option_roles" in meta:
            refresh_fingerprint(meta)
        meta_text = None
        if raw:
            meta_text = json.dumps(meta, indent=2).replace(
                '"vocab_size": 180,', '"vocab_size": 180,\n  "vocab_size": 180,', 1
            )
        write_fixture(bad_root / name, vocab, meta, meta_text=meta_text,
                      write_vocab=write_vocab, vocab_text=vocab_text)
        bad_names.append(name)

    bad("missing_roles", lambda m, v: m.pop("option_roles"))
    bad("wrong_type", lambda m, v: m["option_roles"].__setitem__("numeric_value_ids", "7..118"))
    bad("duplicate_numeric", lambda m, v: m["option_roles"]["numeric_value_ids"].insert(
        1, m["option_roles"]["numeric_value_ids"][0]), refresh=True)
    bad("out_of_range", lambda m, v: m["option_roles"]["numeric_value_ids"].__setitem__(0, 180),
        refresh=True)

    def inconsistent_permutation(m, v):
        ids = m["option_roles"]["option_number_ids"]
        ids["1"], ids["2"] = ids["2"], ids["1"]
        m["option_roles"]["option_number_values"] = {
            str(token_id): int(number) for number, token_id in ids.items()
        }
    bad("inconsistent_permutation", inconsistent_permutation, refresh=True)
    bad("bad_fingerprint", lambda m, v: m["option_roles"].__setitem__(
        "role_image_sha256", "0" * 64))
    bad("root_sep_mismatch", lambda m, v: m.__setitem__("sep_token", m["decide_token"]))

    def noncanonical_number(m, v):
        ids = m["option_roles"]["option_number_ids"]
        ids["01"] = ids.pop("1")
    bad("noncanonical_number", noncanonical_number, refresh=True)

    def plus_comma(m, v):
        ids = m["option_roles"]["numeric_value_ids"]
        ids.extend([5, 6])
        ids.sort()
    bad("numeric_plus_comma", plus_comma, refresh=True)
    bad("duplicate_json_key", lambda m, v: None, raw=True)

    def missing_number(m, v):
        roles = m["option_roles"]
        token_id = roles["option_number_ids"].pop("8")
        roles["option_number_values"].pop(str(token_id))
    bad("missing_number", missing_number, refresh=True)
    bad("unknown_field", lambda m, v: m["option_roles"].__setitem__("unexpected", 1), refresh=True)
    bad("wrong_kmax", lambda m, v: m.__setitem__("k_max", 7))

    def wrong_inverse(m, v):
        m["option_roles"]["option_number_values"]["20"] = 2
    bad("wrong_option_inverse", wrong_inverse, refresh=True)

    def duplicate_option_id(m, v):
        roles = m["option_roles"]
        roles["option_number_ids"]["2"] = roles["option_number_ids"]["1"]
        roles["option_number_values"] = {
            str(token_id): int(number)
            for number, token_id in roles["option_number_ids"].items()
        }
    bad("duplicate_option_id", duplicate_option_id, refresh=True)
    bad("missing_vocab", lambda m, v: None, write_vocab=False)

    # Missing roles are accepted only for the exact pinned V162 vocab bytes,
    # not for a reformatted or otherwise different legacy-looking vocab.
    legacy_meta = base_meta(v162, with_roles=False)
    write_fixture(bad_root / "v162_reformatted_missing_roles", v162, legacy_meta,
                  vocab_text=json.dumps(v162, indent=2))
    bad_names.append("v162_reformatted_missing_roles")

    (root / "bad_manifest.txt").write_text("\n".join(sorted(bad_names)) + "\n")


class TestGeneratorContract(unittest.TestCase):
    def test_role_tables_and_fail_closed_validation(self):
        v162 = prepare.build_vocab()
        v180 = phase1.build_vocab()
        r162 = phase1.build_option_roles(v162)
        r180 = phase1.build_option_roles(v180)
        self.assertEqual(r162["role_image_sha256"], V162_ROLE_SHA)
        self.assertEqual(r180["role_image_sha256"], V180_ROLE_SHA)
        self.assertEqual(r162["numeric_value_ids"], list(range(5, 117)))
        self.assertEqual(r180["numeric_value_ids"], list(range(7, 119)))
        self.assertNotIn(5, r180["numeric_value_ids"])
        self.assertNotIn(6, r180["numeric_value_ids"])
        self.assertEqual(
            [r180["option_number_ids"][str(k)] for k in range(1, 9)],
            [20, 31, 42, 53, 64, 75, 86, 97],
        )
        overlap = set(r180["numeric_value_ids"]) & set(r180["option_number_ids"].values())
        self.assertEqual(len(overlap), 8)
        self.assertTrue(phase1.validate_option_roles(r180, v180))

        mutations = []
        missing = copy.deepcopy(r180)
        missing.pop("colon_ids")
        mutations.append(missing)
        wrong_type = copy.deepcopy(r180)
        wrong_type["option_number_values"] = []
        mutations.append(wrong_type)
        duplicate = copy.deepcopy(r180)
        duplicate["numeric_value_ids"].insert(1, duplicate["numeric_value_ids"][0])
        mutations.append(duplicate)
        out_of_range = copy.deepcopy(r180)
        out_of_range["option_keyword_ids"] = [180]
        mutations.append(out_of_range)
        noncanonical = copy.deepcopy(r180)
        noncanonical["option_number_ids"]["01"] = noncanonical["option_number_ids"].pop("1")
        mutations.append(noncanonical)
        plus_comma = copy.deepcopy(r180)
        plus_comma["numeric_value_ids"] = sorted(plus_comma["numeric_value_ids"] + [5, 6])
        mutations.append(plus_comma)
        stale = copy.deepcopy(r180)
        stale["role_image_sha256"] = "0" * 64
        mutations.append(stale)
        for index, roles in enumerate(mutations):
            with self.subTest(mutation=index):
                with self.assertRaises(RuntimeError):
                    phase1.validate_option_roles(roles, v180)

    def test_k16_role_tables_and_runtime_bound(self):
        vocab = phase1.build_vocab()
        for k_max, expected_sha in (
            (16, V180_K16_ROLE_SHA),
            (17, V180_K17_ROLE_SHA),
        ):
            with self.subTest(k_max=k_max):
                roles = phase1.build_option_roles(vocab, k_max)
                self.assertEqual(roles["role_image_sha256"], expected_sha)
                self.assertEqual(len(roles["option_number_ids"]), k_max)
                self.assertTrue(phase1.validate_option_roles(roles, vocab, k_max))

        roles16 = phase1.build_option_roles(vocab, 16)
        self.assertEqual(
            [roles16["option_number_ids"][str(k)] for k in range(1, 17)],
            [20, 31, 42, 53, 64, 75, 86, 97, 108, 21, 22, 23, 24, 25, 26, 27],
        )
        model_h = (REPO / "src" / "model.h").read_text()
        model_cu = (REPO / "src" / "model.cu").read_text()
        self.assertIn("inline constexpr int kOptionPoolMaxK = 16;", model_h)
        for array in ("s_start", "s_end", "s_count"):
            self.assertIn(f"__shared__ int {array}[kOptionPoolMaxK];", model_cu)
        self.assertIn("if (n >= k_max || n >= kOptionPoolMaxK) { ok = 0; continue; }",
                      model_cu)
        self.assertIn("if (k_max > kOptionPoolMaxK) fail(", model_cu)
        self.assertIn('model diagnostic: %s_pool_ok=%d/%d\\n', model_cu)
        self.assertNotIn("__shared__ int s_start[8];", model_cu)

    def test_a1_pool_arm_wiring(self):
        """O-arm (od-readout): --a1-pool runtime flag wiring invariants."""
        model_h = (REPO / "src" / "model.h").read_text()
        model_cu = (REPO / "src" / "model.cu").read_text()
        train_cpp = (REPO / "src" / "train.cpp").read_text()
        infer_cpp = (REPO / "src" / "infer.cpp").read_text()
        modal = (REPO / "modal_run.py").read_text()
        colab = (REPO / "colab_run.py").read_text()
        # Config field exists, defaults to 0, and is explicitly NOT checkpoint-bound.
        self.assertIn("int a1_pool = 0;", model_h)
        self.assertIn("NOT", model_h)
        # Kernel signature carries the mode + decide id; launch sites pass them.
        self.assertIn("int a1_mode, int decide_id,", model_cu)
        self.assertIn("device_roles_, a1_pool_, config.decide_id,", model_cu)
        self.assertIn("device_roles_, a1_pool_, B, T, d, k_max);", model_cu)
        # Init validates and stores the flag.
        self.assertIn('if (cfg.a1_pool != 0 && cfg.a1_pool != 1)', model_cu)
        self.assertIn("a1_pool_ = cfg.a1_pool;", model_cu)
        # A1 detection branch exists and fails closed on missing second SEP /
        # missing final [DECIDE] / K mismatch.
        self.assertIn("if (a1_mode) {", model_cu)
        self.assertIn("if (ok && n != ks[b]) ok = 0;", model_cu)
        self.assertIn("(int)tok[len - 1] != decide_id", model_cu)
        # Forward pool and backward scatter honor the mode.
        self.assertIn("if (a1_mode || option_role_numeric_token(roles, (int)tok[t]))",
                      model_cu)
        # CLI flags in both binaries.
        self.assertIn('"--a1-pool"', train_cpp)
        self.assertIn('"--a1-pool"', infer_cpp)
        self.assertIn("cfg.a1_pool = args.a1_pool ? 1 : 0;", train_cpp)
        self.assertIn("cfg.a1_pool = args.a1_pool ? 1 : 0;", infer_cpp)
        # Runners forward the flag for both train and infer.
        self.assertIn('"--a1-pool", action="store_true"', modal)
        self.assertIn('"--a1-pool", action="store_true"', colab)
        self.assertIn('("--a1-pool " if args.a1_pool else "")', modal)
        self.assertIn('("--a1-pool " if args.a1_pool else "")', colab)
        self.assertIn('(" --a1-pool" if args.a1_pool else "")', modal)
        # The flag must not enter the checkpoint-bound role image.
        roles_h = (REPO / "src" / "option_roles.h").read_text()
        self.assertNotIn("a1_pool", roles_h)

    def test_phase1_write_meta_emits_valid_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            vocab = phase1.build_vocab()
            phase1.write_meta(tmp, vocab, (0, 0, 0), (42, 123, 456), phase1.Flags())
            meta = json.loads((Path(tmp) / "meta.json").read_text())
            self.assertTrue(phase1.validate_option_roles(meta["option_roles"], vocab))
            self.assertEqual(meta["option_roles"]["role_image_sha256"], V180_ROLE_SHA)

    def test_phase2_emits_same_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, str(REPO / "tasks" / "phase2" / "gen.py"),
                 "--train", "1", "--val", "1", "--cal", "1", "--out", tmp],
                capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            meta = json.loads((Path(tmp) / "meta.json").read_text())
            vocab = json.loads((Path(tmp) / "vocab.json").read_text())
            expected = phase1.build_option_roles(vocab)
            self.assertEqual(meta["option_roles"], expected)
            self.assertTrue(phase1.validate_option_roles(meta["option_roles"], vocab))


class TestCudaHostSyntax(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang++"), "clang++ not available")
    def test_full_model_cu_host_syntax_with_temporary_stub(self):
        with tempfile.TemporaryDirectory(prefix="gem4-clang-stub-") as tmp:
            root = Path(tmp)
            (root / "cuda_runtime.h").write_text(CLANG_CUDA_RUNTIME_STUB)
            prefix = root / "prefix.h"
            prefix.write_text(CLANG_CUDA_PREFIX)
            command = [
                shutil.which("clang++"), "-x", "cuda", "--cuda-host-only",
                "-nocudainc", "-nocudalib", "-std=c++17", "-D__CUDACC__=1",
                "-I", str(root), "-I", str(REPO),
                "-include", str(prefix), "-fsyntax-only", str(REPO / "src" / "model.cu"),
            ]
            print("Clang host-syntax command:", " ".join(command), flush=True)
            result = subprocess.run(command, capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stderr, "")


class TestCpuHarness(unittest.TestCase):
    def test_cpp_cpu_controls(self):
        with tempfile.TemporaryDirectory(prefix="gem4-readout-test-") as tmp:
            root = Path(tmp)
            fixtures = root / "fixtures"
            build_fixtures(fixtures)
            executable = root / "gem4_readout_cpu_test"
            command = [
                os.environ.get("CXX", "g++"), "-std=c++17", "-O1", "-g",
                "-Wall", "-Wextra", "-Werror", "-I", str(REPO),
                str(REPO / "tools" / "gem4_readout_cpu_test.cpp"),
                "-o", str(executable),
            ]
            sanitized_command = command[:5] + [
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                "-fno-sanitize-recover=all",
            ] + command[5:]
            print("CPU build command:", " ".join(sanitized_command), flush=True)
            compiled = subprocess.run(sanitized_command, capture_output=True,
                                      text=True, timeout=180)
            sanitizers = True
            if compiled.returncode != 0 and (
                "libasan" in compiled.stderr or "libubsan" in compiled.stderr
            ):
                sanitizers = False
                print("CPU sanitizers unavailable; retrying without them:",
                      compiled.stderr.strip(), flush=True)
                print("CPU fallback build command:", " ".join(command), flush=True)
                compiled = subprocess.run(command, capture_output=True,
                                          text=True, timeout=180)
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            env = dict(os.environ)
            if sanitizers:
                env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
                env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            run = subprocess.run([str(executable), str(fixtures)], capture_output=True,
                                 text=True, timeout=180, env=env)
            print(run.stdout, end="", flush=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("GEM4_CPU_TEST_OK", run.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
