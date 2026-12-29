#!/usr/bin/env python3
"""test_line3_f2_fixture.py — tests for tools/line3_f2_fixture.py (F2 fixture
materialization + replay + GO packet proposal). Hermetic tempdirs; the F2
pipeline test is fully synthetic (no real OD, no real checkpoint)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C
import line3_f2_fixture as F


class PatternTest(unittest.TestCase):
    def test_patterns_deterministic_f32(self):
        # hand-computed float32 expectations (same op order as implementation)
        f32 = np.float32
        self.assertEqual(F.pat_emb_f32(0, 0), f32(f32(-11) * f32(0.05)))
        self.assertEqual(F.pat_emb_f32(1, 0), f32(f32((31) % 23 - 11) * f32(0.05)))
        self.assertEqual(F.pat_emb_f32(0, 1), f32(f32((17) % 23 - 11) * f32(0.05)))
        self.assertEqual(F.pat_ln_final_f32(0), f32(0.5))
        self.assertEqual(F.pat_ln_final_f32(10),
                         f32(f32(0.5) + f32(0.01) * f32(10)))
        self.assertEqual(F.pat_head_f32(0, 0), f32(f32(-9) * f32(0.02)))
        self.assertEqual(F.pat_head_f32(1, 1),
                         f32(f32((13 + 7) % 19 - 9) * f32(0.02)))
        # determinism
        self.assertEqual(F.pat_emb_f32(5, 3), F.pat_emb_f32(5, 3))


class ReplayMathTest(unittest.TestCase):
    def test_lse64_hand(self):
        self.assertAlmostEqual(F.lse64(np.zeros(3)), math.log(3.0), places=12)
        lg = np.array([1.0, 2.0, 3.0])
        want = 3.0 + math.log(math.exp(-2) + math.exp(-1) + 1.0)
        self.assertAlmostEqual(F.lse64(lg), want, places=12)

    def test_logits64_hand(self):
        h = np.array([1.0, 2.0])
        W = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]])  # [d=2, V=3]
        lg = F.logits64(h, W)
        np.testing.assert_allclose(lg, [1.0, 2.0, 4.0], rtol=0, atol=1e-15)

    def test_host_H_row_hand(self):
        x = np.array([3.0, 4.0])
        w = np.array([2.0, 0.5])
        H = F.host_H_row(x, w, 2)
        rstd = 1.0 / math.sqrt(25.0 / 2 + 1e-6)
        np.testing.assert_allclose(H, x * rstd * w, rtol=1e-12, atol=1e-15)
        # zero row -> zero H (PAD semantics)
        np.testing.assert_allclose(F.host_H_row(np.zeros(2), w, 2),
                                   np.zeros(2), rtol=0, atol=0)

    def test_fd_check_position_hand(self):
        rng = np.random.default_rng(7)
        d, V = 4, 6
        h = rng.normal(size=d)
        W = rng.normal(size=(d, V)) * 0.3
        label = 2
        a, c = F.fd_check_position(h, W, label, delta=1e-4)
        self.assertLess(a, 1e-6)
        self.assertLess(c, 1e-6)

    def test_tolerance_proposal_floor(self):
        replay = {"max_abs_diff_lp_float_vs_float64": 0.0,
                  "max_rel_diff_lp_float_vs_float64": 0.0}
        tol = F.propose_tolerance(replay)
        self.assertEqual(tol["proposal"]["rtol"], 1e-5)
        self.assertEqual(tol["proposal"]["atol"], 1e-6)
        replay2 = {"max_abs_diff_lp_float_vs_float64": 1e-4,
                   "max_rel_diff_lp_float_vs_float64": 1e-3}
        tol2 = F.propose_tolerance(replay2)
        self.assertAlmostEqual(tol2["proposal"]["rtol"], 20 * 1e-3)
        self.assertAlmostEqual(tol2["proposal"]["atol"], 20 * 1e-4)


class OrchestratorTest(unittest.TestCase):
    def test_main_oexcl_out_dir(self):
        with tempfile.TemporaryDirectory() as td:
            existing = Path(td) / "exists"
            existing.mkdir()
            with self.assertRaises(C.Line3EvalError):
                F.main(["--out-dir", str(existing)])

    def test_f2_pipeline_hermetic(self):
        """Full F2 pipeline on a tiny synthetic config (no real OD/ckpt)."""
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "f2out"
            args = types.SimpleNamespace(
                rows=3, seed=12345, pack_t=256,
                d_model=8, n_heads=2, n_layers=3, d_ff=16)
            f2 = F.build_f2(out, args)
            rep = f2["helper_report"]
            self.assertEqual(rep["config"]["d_model"], 8)
            self.assertEqual(rep["config"]["n_layers"], 3)
            self.assertEqual(rep["config"]["batch_size"], 3)
            self.assertGreater(rep["expected_emission"]["positions"], 0)
            self.assertEqual(rep["expected_emission"]["bytes"],
                             17 + 12 * rep["expected_emission"]["positions"])
            # checkpoint header binding
            raw = Path(f2["ckpt_out"]).read_bytes()
            self.assertEqual(raw[:8], b"M5CKPT1\x00")
            self.assertEqual(len(raw), 92 + 4 * rep["checkpoint"]["num_params"])
            self.assertEqual(rep["checkpoint"]["identity"],
                             rep["checkpoint"]["identity"])
            # expected emission image format
            img = Path(f2["expected_out"]).read_bytes()
            self.assertEqual(img[:9], b"M5LPEMIT1")
            (count,) = struct_unpack_u64(img, 9)
            self.assertEqual(count, rep["expected_emission"]["positions"])
            self.assertEqual(len(img), 17 + 12 * count)
            # replay + tolerance
            replay = F.replay_f2(f2, out)
            self.assertTrue(replay["payload_pattern_verified"])
            self.assertTrue(replay["zeroed_trunk_verified"])
            self.assertLess(replay["max_rel_diff_lp_float_vs_float64"], 1e-5)
            self.assertLess(replay["finite_diff"]["max_abs_diff_dCE_dlogit"], 1e-5)
            self.assertLess(replay["finite_diff"]["max_abs_diff_dCE_dh"], 1e-5)
            self.assertAlmostEqual(replay["loss_float64"],
                                   rep["expected_emission"]["loss"], places=5)
            tol = F.propose_tolerance(replay)
            self.assertGreaterEqual(tol["proposal"]["rtol"], 1e-5)
            self.assertGreaterEqual(tol["proposal"]["atol"], 1e-6)
            self.assertTrue((out / "f2_replay_report.json").exists())


def struct_unpack_u64(b: bytes, off: int) -> tuple[int]:
    import struct
    return struct.unpack_from("<Q", b, off)


if __name__ == "__main__":
    unittest.main()
