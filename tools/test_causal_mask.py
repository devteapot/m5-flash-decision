#!/usr/bin/env python3
"""Driver for the Workstream A LM-only causal attention mask proof suite
(seat pod-nl1-causal-fix; lead remediation plan
private/lead-nl1-remediation-v1/PLAN.md; hold ruling
private/lead-nl1-objective-audit-v1/HOLD-RULING.md; base
0932206eb8e0ae6aa24674b9c5761d0e634cadc5).

Hermetic by construction: no GPU, provider, pool, dataset, checkpoint, or OD
data is used. What it runs:

  1. tools/causal_mask_cpu_test.cpp — the host proof suite (shared mask
     src/causal_mask.h; default-off exhaustive equivalence + bit-identity,
     causal spec, forward/backward future-perturbation invariance for
     full/sliding windows, next-label positions, train/eval configurations,
     padding, len<2, lead-control reproduction, executable SSM audit), built
     with g++ and clang++ (plain and ASan+UBSan) and run.
  2. tools/causal_attn_device_probe.cu in HOST-SIM mode
     (-DCAUSAL_PROBE_HOST_SIM) — the integration device probe's case logic
     executed on the host (NOT device execution), same build variants.
  3. Source-wiring checks on src/model.cu (shared mask call in
     attn_scores_kernel, causal argument at BOTH launch sites derived from
     lm_path, LM entries pass lm_path=true, visible-pair arithmetic
     byte-identical to the base HEAD).
  4. Ship-list checks (src/causal_mask.h and tools/causal_attn_device_probe.cu
     in BOTH modal_run.py SEND_FILES and colab_run.py FILE_PATHS; CMake probe
     target present).
  5. The future-leak control: the SAME control run against the base HEAD
     source (git show 0932206e...:src/model.cu) must report LEAK (current code
     fails the control) and against the fixed working tree must report PASS.
  6. nvcc sm75/sm89 compile checks (model.cu compile; probe device-mode
     compile + device-link against model.cu, which validates the extern
     kernel signatures). Skipped with a printed note when no nvcc is
     available; set NVCC (and optionally NVCC_CCBIN for the host compiler)
     to point at a toolkit.

Run from the repo root: python3 tools/test_causal_mask.py
"""

import math
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CPU_TEST = REPO / "tools" / "causal_mask_cpu_test.cpp"
PROBE = REPO / "tools" / "causal_attn_device_probe.cu"
BASE_HEAD = "0932206eb8e0ae6aa24674b9c5761d0e634cadc5"
# Verbatim incumbent mask condition at the base HEAD (the audited leaky
# expression; lead control future_leak_control.py pins the same string).
INCUMBENT_CONDITION = (
    "if (t1 >= len || t2 >= len || (window >= 0 && abs(t1 - t2) > window))"
)


def _builds():
    cxx = os.environ.get("CXX", "g++")
    builds = [("plain-" + Path(cxx).name, [cxx], False)]
    clang = shutil.which("clang++")
    if clang and Path(clang).name != Path(cxx).name:
        builds.append(("plain-clang++", [clang], False))
    san_cxx = clang or cxx
    builds.append(("asan-ubsan-" + Path(san_cxx).name,
                   [san_cxx, "-fsanitize=address,undefined",
                    "-fno-omit-frame-pointer", "-fno-sanitize-recover=all",
                    "-g"], True))
    return builds


def _run(cmd, timeout=300, env=None):
    return subprocess.run(cmd, capture_output=True, text=True,
                          timeout=timeout, env=env)


def _kernel_text(model_cu):
    """The attn_scores_kernel body (definition through the next kernel)."""
    return model_cu.split("__global__ void attn_scores_kernel", 1)[1].split(
        "__global__ void softmax_forward_kernel", 1)[0]


def _base_model_cu():
    out = subprocess.check_output(
        ["git", "-C", str(REPO), "show", BASE_HEAD + ":src/model.cu"],
        text=True)
    return out


def _incumbent_future_mass(window):
    """Lead-control mirror: exact incumbent mask, q=k=1, v[t]=t, T=4, len=4,
    query row 0. Returns the attention mass on future positions t2>0."""
    T, length, query = 4, 4, 0
    scores = []
    for key in range(T):
        masked = (query >= length or key >= length or
                  (window >= 0 and abs(query - key) > window))
        scores.append(-math.inf if masked else 1.0)
    maximum = max(scores)
    weights = [math.exp(s - maximum) for s in scores]
    total = sum(weights)
    probs = [w / total for w in weights]
    return sum(probs[1:])


_HELPER_SRC = r"""
#include "src/causal_mask.h"
#include <cmath>
#include <cstdio>
// Lead-control case through the SHARED mask in LM mode (causal=1):
// T=4, len=4, q=k=1 (visible score 1.0), query row 0, full and sliding128.
// Exit 0 iff the future mass (t2>0) is exactly 0 for both windows.
int main() {
    const int windows[2] = {-1, 128};
    for (int wi = 0; wi < 2; wi++) {
        const int w = windows[wi];
        float sc[4], p[4];
        for (int t2 = 0; t2 < 4; t2++) {
            sc[t2] = m5_causal::attn_pair_visible(0, t2, 4, w, 1)
                         ? 1.0f : -INFINITY;
        }
        float maxv = -INFINITY;
        for (int t2 = 0; t2 < 4; t2++) maxv = fmaxf(maxv, sc[t2]);
        float sum = 0.0f;
        for (int t2 = 0; t2 < 4; t2++) {
            p[t2] = expf(sc[t2] - maxv);
            sum += p[t2];
        }
        float fm = 0.0f;
        for (int t2 = 1; t2 < 4; t2++) fm += p[t2] / sum;
        std::printf("window=%d future_mass=%.6f\n", w, (double)fm);
        if (fm != 0.0f) return 1;
    }
    return 0;
}
"""


def _control_verdict(model_cu_text, tmp):
    """Run the future-leak control against one source tree state.

    Returns "LEAK" (control fails: future mass > 0 in LM mode) or "PASS".
    Raises AssertionError on an unrecognized mask (fail closed).
    """
    kernel = _kernel_text(model_cu_text)
    if "attn_pair_visible" in kernel:
        # Fixed-style tree: the kernel delegates to the shared mask header.
        # Evaluate the shared mask in LM mode (causal=1) via a compiled helper.
        helper = Path(tmp) / "control_helper.cpp"
        helper.write_text(_HELPER_SRC)
        exe = Path(tmp) / "control_helper"
        cxx = os.environ.get("CXX", "g++")
        built = _run([cxx, "-std=c++17", "-O1", "-I", str(REPO),
                      str(helper), "-o", str(exe)])
        assert built.returncode == 0, built.stderr
        run = _run([str(exe)])
        print("[control fixed-tree] " + run.stdout.strip().replace("\n", "; "))
        return "PASS" if run.returncode == 0 else "LEAK"
    # Base-style tree: the kernel carries the incumbent inline condition.
    assert INCUMBENT_CONDITION in kernel, (
        "unrecognized attention mask in attn_scores_kernel (fail closed)")
    assert "t2 <= t1" not in kernel and "t2 > t1" not in kernel, (
        "base-style kernel unexpectedly contains a causal term")
    masses = {w: _incumbent_future_mass(w) for w in (-1, 128)}
    print("[control base-tree] incumbent future masses: " +
          "; ".join(f"window={w} future_mass={m:.6f}"
                    for w, m in masses.items()))
    leaked = any(m > 0.0 for m in masses.values())
    return "LEAK" if leaked else "PASS"


class TestCausalMask(unittest.TestCase):
    def test_cpu_proof_suite_builds_and_runs(self):
        for tag, prefix, sanitized in _builds():
            with self.subTest(build=tag), tempfile.TemporaryDirectory(
                    prefix="causal-mask-test-") as tmp:
                exe = Path(tmp) / "causal_mask_cpu_test"
                cmd = prefix + ["-std=c++17", "-O1", "-Wall", "-Wextra",
                                "-Werror", "-I", str(REPO), str(CPU_TEST),
                                "-o", str(exe)]
                built = _run(cmd)
                self.assertEqual(built.returncode, 0,
                                 tag + ": " + built.stdout + built.stderr)
                env = dict(os.environ)
                if sanitized:
                    env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
                    env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
                run = _run([str(exe)], env=env)
                print(f"[{tag}] {run.stdout.strip().splitlines()[-1]}",
                      flush=True)
                self.assertEqual(run.returncode, 0,
                                 tag + ": " + run.stdout + run.stderr)
                self.assertIn("CAUSAL_MASK_CPU_TEST_OK", run.stdout)

    def test_probe_host_sim_builds_and_runs(self):
        for tag, prefix, sanitized in _builds():
            with self.subTest(build=tag), tempfile.TemporaryDirectory(
                    prefix="causal-probe-hostsim-") as tmp:
                exe = Path(tmp) / "causal_probe_hostsim"
                cmd = prefix + ["-x", "c++", "-std=c++17", "-O1", "-Wall",
                                "-Wextra", "-Werror", "-DCAUSAL_PROBE_HOST_SIM",
                                "-I", str(REPO), str(PROBE), "-o", str(exe)]
                built = _run(cmd)
                self.assertEqual(built.returncode, 0,
                                 tag + ": " + built.stdout + built.stderr)
                env = dict(os.environ)
                if sanitized:
                    env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
                    env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
                run = _run([str(exe)], env=env)
                print(f"[{tag}] {run.stdout.strip().splitlines()[-1]}",
                      flush=True)
                self.assertEqual(run.returncode, 0,
                                 tag + ": " + run.stdout + run.stderr)
                self.assertIn("CAUSAL_ATTN_PROBE_HOST_SIM_OK", run.stdout)
                self.assertIn("HOST-SIM mode (not device execution)",
                              run.stdout)

    def test_model_cu_wiring(self):
        fixed = (REPO / "src" / "model.cu").read_text()
        base = _base_model_cu()
        fkernel = _kernel_text(fixed)
        bkernel = _kernel_text(base)

        # The shared mask header is included and used at the single mask point.
        self.assertIn('#include "causal_mask.h"', fixed)
        self.assertIn("int window, int causal)", fkernel)
        self.assertIn(
            "m5_causal::attn_pair_visible(t1, t2, len, window, causal)",
            fkernel)
        # The incumbent inline mask term is gone from the kernel.
        self.assertNotIn("abs(t1 - t2)", fkernel)
        self.assertNotIn(INCUMBENT_CONDITION, fkernel)

        # Exactly two launch sites (forward + backward recompute), both
        # passing the LM-path-derived causal argument.
        self.assertEqual(fixed.count("attn_scores_kernel<<<"), 2)
        for i, chunk in enumerate(fixed.split("attn_scores_kernel<<<")[1:]):
            self.assertIn("lm_path ? 1 : 0", chunk[:600],
                          f"launch site {i} missing the lm_path causal arg")

        # forward/backward carry lm_path; LM entries pass lm_path=true.
        self.assertGreaterEqual(fixed.count("bool lm_path = false"), 2)
        self.assertGreaterEqual(fixed.count("/*lm_path=*/true"), 2)
        self.assertIn("decision_entry_allowed", fixed)

        # Visible-pair arithmetic is byte-identical to the base HEAD (the
        # only change inside the kernel is the mask predicate).
        for expr in ("sum += q_s[r * stride + i] * k_s[c * stride + i];",
                     "float scale = 1.0f / sqrtf((float)dh);",
                     "s[t1 * T + t2] = sum * scale;"):
            self.assertIn(expr, bkernel)
            self.assertIn(expr, fkernel)

    def test_ship_lists(self):
        import importlib.util

        def load(name, path):
            spec = importlib.util.spec_from_file_location(name, str(path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        modal = load("modal_run_under_test", REPO / "modal_run.py")
        colab = load("colab_run_under_test", REPO / "colab_run.py")
        for mod, attr in ((modal, "SEND_FILES"), (colab, "FILE_PATHS")):
            files = getattr(mod, attr)
            self.assertIn("src/causal_mask.h", files,
                          f"{attr} missing src/causal_mask.h")
            self.assertIn("tools/causal_attn_device_probe.cu", files,
                          f"{attr} missing tools/causal_attn_device_probe.cu")
        cmake = (REPO / "CMakeLists.txt").read_text()
        self.assertIn("causal_attn_device_probe", cmake)
        self.assertIn("tools/causal_attn_device_probe.cu", cmake)

    def test_control_fails_on_base_and_passes_on_fix(self):
        """The SAME future-leak control must FAIL on the current (base HEAD)
        code and PASS on the fixed working tree."""
        with tempfile.TemporaryDirectory(prefix="causal-control-") as tmp:
            base_verdict = _control_verdict(_base_model_cu(), tmp)
            fixed_verdict = _control_verdict(
                (REPO / "src" / "model.cu").read_text(), tmp)
        print(f"[control] base HEAD {BASE_HEAD[:12]} verdict={base_verdict}; "
              f"fixed working tree verdict={fixed_verdict}", flush=True)
        self.assertEqual(base_verdict, "LEAK",
                         "current code must FAIL the control (leak proven)")
        self.assertEqual(fixed_verdict, "PASS",
                         "fixed code must PASS the control")

    def test_nvcc_sm75_sm89_compile_checks(self):
        nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
        if not nvcc:
            self.skipTest("nvcc not available (set NVCC to run the "
                          "sm75/sm89 compile checks)")
        ccbin = os.environ.get("NVCC_CCBIN")
        with tempfile.TemporaryDirectory(prefix="causal-nvcc-") as tmp:
            for arch in ("sm_75", "sm_89"):
                with self.subTest(arch=arch):
                    common = [nvcc, "-std=c++17", "-O3", "--use_fast_math",
                              f"-arch={arch}"]
                    if ccbin:
                        common += ["-ccbin", ccbin]
                    # model.cu compile check.
                    model_o = str(Path(tmp) / f"model_{arch}.o")
                    built = _run(common + ["-I", str(REPO), "-c",
                                           str(REPO / "src" / "model.cu"),
                                           "-o", model_o])
                    self.assertEqual(built.returncode, 0,
                                     arch + " model.cu: " + built.stderr)
                    # Probe device-mode compile + device-link against
                    # model.cu (validates the extern kernel signatures).
                    model_dc = str(Path(tmp) / f"model_dc_{arch}.o")
                    probe_dc = str(Path(tmp) / f"probe_dc_{arch}.o")
                    dlink = str(Path(tmp) / f"dlink_{arch}.o")
                    built = _run(common + ["-dc", "-I", str(REPO), "-c",
                                           str(REPO / "src" / "model.cu"),
                                           "-o", model_dc])
                    self.assertEqual(built.returncode, 0,
                                     arch + " model -dc: " + built.stderr)
                    built = _run(common + ["-dc", "-I", str(REPO), "-c",
                                           str(PROBE), "-o", probe_dc])
                    self.assertEqual(built.returncode, 0,
                                     arch + " probe -dc: " + built.stderr)
                    built = _run([nvcc, "-dlink", f"-arch={arch}"]
                                 + (["-ccbin", ccbin] if ccbin else [])
                                 + [model_dc, probe_dc, "-o", dlink])
                    self.assertEqual(built.returncode, 0,
                                     arch + " device-link: " + built.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
