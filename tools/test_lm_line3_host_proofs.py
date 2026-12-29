#!/usr/bin/env python3
"""test_lm_line3_host_proofs.py — automated host-proof driver for the
pod-eval-line3 Line-3 V16645 eval-runner port (lead brief EVAL-RUNNER-BRIEF.md
sha ed3710e1…). CPU-only: plain g++ + python3, no CUDA/GPU/provider/submit.

Proves, in one reproducible command:
  1. The 4 preserved host suites build with plain g++ (-Wall -Wextra) against
     the ported src/ and PASS: lm_emit_cpu_test (128 checks), lm_gold_eval_
     cpu_test (33), lm_layout_cpu_test (21.6M), lm_bridge_cpu_test (36).
  2. The NEW Line-3 probe (tools/lm_line3_v16645_cpu_test.cpp) builds with
     -Werror against the ported src/ (with -DLINE3_PROBE_WITH_R6) and PASSes
     50 checks incl. the lead LAYOUT-PROOF pins (decision=23,018,496;
     LM=31,540,736; off_lm_head=23,018,496; head_floats=8,522,240) and the
     production checkpoint encode/decode round-trip for BOTH contexts with
     fail-closed negatives.
  3. DEFAULT-OFF BYTE IDENTITY vs the clean e014d34 training HEAD: the same
     probe built against a git-archive of e014d34's src/ (WITHOUT the R6
     macro) prints DIGEST lines (layout/init/checkpoint/identity SHA-256)
     byte-identical to the ported build's — the port changed no incumbent
     layout/init/checkpoint byte at the actual V16645 architecture.
  4. Cross-language emission pin: the probe's --emit-sample M5LPEMIT1 file
     parses in Python value-for-value (writer/reader agreement).
  5. The preserved colab render suite (45 tests) PASSes against the merged
     colab_run.py with e014d34 as the byte-identity base.
  6. Input pins verified: LAYOUT-PROOF.txt (cf99b43b…), brief (ed3710e1…),
     score.py (478d14ae…) rehashed before and after.

Run: python3 tools/test_lm_line3_host_proofs.py -v
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C

LAYOUT_PROOF = Path(
    "/home/carlid/dev/m5-rig/private/lead-parallel-prep-20261229/LAYOUT-PROOF.txt")
LAYOUT_PROOF_SHA256 = "cf99b43bcbfb7839b79dced58313d357afb1b38d332394ee89c6b0ccb12ee587"
BRIEF = Path(
    "/home/carlid/dev/m5-rig/private/lead-parallel-prep-20261229/EVAL-RUNNER-BRIEF.md")
BRIEF_SHA256 = "ed3710e11c60ec11c229f30b71698bffb1b102f9f7f5eb6a675881f678c7d9e7"
E014 = "e014d34718342ab80d9ba71e82a93713464ffb7c"

PRESERVED_SUITES = {
    "lm_emit_cpu_test": "LM_EMIT_CPU_TEST_OK checks=128",
    "lm_gold_eval_cpu_test": "LM_GOLD_EVAL_CPU_TEST_OK checks=33",
    "lm_layout_cpu_test": "LM_LAYOUT_CPU_TEST_OK",
    "lm_bridge_cpu_test": "LM_BRIDGE_CPU_TEST_OK checks=36",
}


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def gpp_build(src: Path, out: Path, include: Path, macro: bool = False) -> None:
    cmd = ["g++", "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
           f"-I{include}"]
    if macro:
        cmd.append("-DLINE3_PROBE_WITH_R6")
    cmd += [str(src), "-o", str(out)]
    r = run(cmd)
    if r.returncode != 0:
        raise AssertionError(f"g++ build failed for {src.name}:\n{r.stderr[:2000]}")


class HostProofTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="l3hostproof-"))
        # input pins
        C.require_sha(LAYOUT_PROOF, LAYOUT_PROOF_SHA256, "LAYOUT-PROOF.txt")
        C.require_sha(BRIEF, BRIEF_SHA256, "EVAL-RUNNER-BRIEF.md")
        C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py (pre)")

    @classmethod
    def tearDownClass(cls):
        C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py (post)")
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_01_preserved_host_suites_pass(self):
        for name, marker in PRESERVED_SUITES.items():
            with self.subTest(suite=name):
                out = self.tmp / name
                gpp_build(TOOLS_DIR / f"{name}.cpp", out, WORKTREE)
                r = run([str(out)])
                self.assertEqual(r.returncode, 0, r.stderr[-500:] + r.stdout[-500:])
                self.assertIn(marker, r.stdout)

    def test_02_line3_probe_pins_and_roundtrip(self):
        out = self.tmp / "lm_line3_probe"
        gpp_build(TOOLS_DIR / "lm_line3_v16645_cpu_test.cpp", out, WORKTREE,
                  macro=True)
        r = run([str(out)])
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertRegex(r.stdout, r"LM_LINE3_V16645_CPU_TEST_OK checks=\d+")
        digests = dict(re.findall(r"DIGEST (\w+)=([0-9a-f]{64})", r.stdout))
        self.assertEqual(len(digests), 7)
        # LAYOUT-PROOF pins are asserted inside the probe (checks); also
        # record the digests for the evidence file
        self.__class__.ported_digests = digests

    def test_03_default_off_byte_identity_vs_clean_e014d34(self):
        # git-archive the CLEAN e014d34 src/ and build the same probe there
        # (without the R6 macro; clean e014d34 has no lm_emit.h / R6 field)
        archive = self.tmp / "e014src"
        archive.mkdir()
        tar_path = self.tmp / "e014src.tar"
        r = subprocess.run(["git", "-C", str(WORKTREE), "archive",
                            "--format=tar", "-o", str(tar_path), E014, "src/"],
                           capture_output=True)
        self.assertEqual(r.returncode, 0, r.stderr.decode()[:500])
        tar = subprocess.run(["tar", "-x", "-C", str(archive), "-f", str(tar_path)],
                             capture_output=True)
        self.assertEqual(tar.returncode, 0, tar.stderr.decode()[:500])
        probe_src = archive / "lm_line3_v16645_cpu_test.cpp"
        shutil.copy(TOOLS_DIR / "lm_line3_v16645_cpu_test.cpp", probe_src)
        out = self.tmp / "lm_line3_probe_e014"
        gpp_build(probe_src, out, archive, macro=False)
        r_e014 = run([str(out)])
        self.assertEqual(r_e014.returncode, 0, r_e014.stderr[-500:])
        digests_e014 = dict(re.findall(r"DIGEST (\w+)=([0-9a-f]{64})",
                                       r_e014.stdout))
        self.assertEqual(len(digests_e014), 7)
        # ported build digests
        out2 = self.tmp / "lm_line3_probe_ported"
        gpp_build(TOOLS_DIR / "lm_line3_v16645_cpu_test.cpp", out2, WORKTREE,
                  macro=True)
        r_ported = run([str(out2)])
        digests_ported = dict(re.findall(r"DIGEST (\w+)=([0-9a-f]{64})",
                                         r_ported.stdout))
        self.assertEqual(digests_e014, digests_ported,
                         "default-off byte identity vs clean e014d34 VIOLATED")
        self.__class__.identity_digests = digests_ported

    def test_04_emission_cross_language_pin(self):
        out = self.tmp / "lm_line3_probe_emit"
        gpp_build(TOOLS_DIR / "lm_line3_v16645_cpu_test.cpp", out, WORKTREE,
                  macro=True)
        sample = self.tmp / "emit_sample.bin"
        r = run([str(out), "--emit-sample", str(sample)])
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertIn("EMIT_SAMPLE_OK positions=11 bytes=149", r.stdout)
        data = sample.read_bytes()
        # Python-side parse: M5LPEMIT1 + u64 LE count + 12-byte LE records
        self.assertEqual(data[:9], b"M5LPEMIT1")
        (count,) = struct.unpack_from("<Q", data, 9)
        self.assertEqual(count, 11)
        self.assertEqual(len(data), 17 + 12 * count)
        records = []
        for i in range(count):
            row, t = struct.unpack_from("<ii", data, 17 + i * 12)
            (lp,) = struct.unpack_from("<f", data, 17 + i * 12 + 8)
            records.append((row, t, lp))
        # expected deterministic values (B=2, T=8, lens {5,8}; ce=0.25*((t+2b)%4+1))
        expected = []
        for b, ln in ((0, 5), (1, 8)):
            for t in range(ln - 1):
                ce = 0.25 * ((t + 2 * b) % 4 + 1)
                expected.append((b, t, struct.unpack("<f", struct.pack("<f", -ce))[0]))
        self.assertEqual([(r, t) for r, t, _ in records],
                         [(r, t) for r, t, _ in expected])
        for (_, _, lp), (_, _, want) in zip(records, expected):
            self.assertEqual(lp, want)  # fp32-exact writer/reader agreement
        # strictly ascending
        self.assertEqual([(r, t) for r, t, _ in records],
                         sorted((r, t) for r, t, _ in records))

    def test_05_colab_render_suite_passes(self):
        r = run([sys.executable, str(TOOLS_DIR / "test_lm_gold_eval_colab.py")],
                cwd=str(WORKTREE), timeout=180)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        self.assertIn("Ran 45 tests", r.stderr)
        self.assertIn("OK", r.stderr)

    def test_06_merged_colab_default_render_byte_identity(self):
        # Direct check: default-mode rendered runner script from the merged
        # colab_run.py must byte-match e014d34's colab_run.py render.
        import importlib.util

        def load(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m

        base_path = self.tmp / "colab_base_e014.py"
        r = run(["git", "-C", str(WORKTREE), "show", f"{E014}:colab_run.py"])
        base_path.write_text(r.stdout)
        base = load("cr_base_e014", base_path)
        new = load("cr_new_merged", WORKTREE / "colab_run.py")
        # default train argv (no --lm-gold-eval): parse + build command must match
        argv = ["--gpu", "T4", "--time-budget", "600",
                "--batch-size", "16", "--seq-len", "1024", "--d-model", "512",
                "--n-heads", "16", "--n-layers", "4", "--d-ff", "2048",
                "--lr", "0.0003", "--seed", "42", "--max-steps", "10"]
        a_base = base.build_parser().parse_args(argv)
        a_new = new.build_parser().parse_args(argv)
        cmd_base = base.build_run_command(a_base)
        cmd_new = new.build_run_command(a_new)
        self.assertEqual(cmd_base, cmd_new,
                         "default train run command differs from e014d34")
        # RUNNER_TEMPLATE must be byte-identical (default render unchanged)
        self.assertEqual(base.RUNNER_TEMPLATE, new.RUNNER_TEMPLATE,
                         "RUNNER_TEMPLATE differs from e014d34 (default render)")


if __name__ == "__main__":
    unittest.main()
