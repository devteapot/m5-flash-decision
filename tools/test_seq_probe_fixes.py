#!/usr/bin/env python3
"""test_seq_probe_fixes.py - pod-perf seq-probe fixes (rig/pod-perf-seq @30fdb76 base).

Stdlib unittest; temp dirs only; no GPU, no live pool, no network.
Covers: prepare.py M5_MAX_SEQ_LEN override (default 256 preserved),
infer.cpp peak_vram_mb print, non-strict clamp loud-warnings (infer+train),
30fdb76 --strict-seq-len presence, pool parse_metrics peak_vram_mb regex.
"""
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _src(rel):
    with open(os.path.join(WT, rel), errors="replace") as f:
        return f.read()


class SeqProbeFixesTest(unittest.TestCase):
    def test_prepare_env_override_static(self):
        self.assertIn('os.environ.get("M5_MAX_SEQ_LEN", "256")', _src("prepare.py"))

    def test_prepare_env_override_functional(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not available on host")
        code = "import prepare; print(prepare.MAX_SEQ_LEN)"
        env = dict(os.environ)
        env.pop("M5_MAX_SEQ_LEN", None)
        out = subprocess.run([sys.executable, "-c", code], cwd=WT, env=env,
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "256")
        env["M5_MAX_SEQ_LEN"] = "512"
        out = subprocess.run([sys.executable, "-c", code], cwd=WT, env=env,
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "512")

    def test_infer_peak_vram_print(self):
        src = _src("src/infer.cpp")
        self.assertIn('peak_vram_point_in_time_mb: %.1f', src)
        self.assertIn("model->peak_memory_mb()", src)

    def test_clamp_loud_warning_nonstrict(self):
        for rel in ("src/infer.cpp", "src/train.cpp"):
            src = _src(rel)
            self.assertIn("!args.strict_seq_len && args.seq_len > meta.max_seq_len", src, rel)
            self.assertIn("T clamped to %d", src, rel)

    def test_strict_seq_flag_from_base(self):
        for rel in ("src/infer.cpp", "src/train.cpp"):
            self.assertIn('"--strict-seq-len"', _src(rel), rel)

    def test_pool_parses_peak_vram(self):
        spec = importlib.util.spec_from_file_location(
            "pool_under_test", os.path.join(WT, "pool", "pool.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "x.log")
            with open(log, "w") as f:
                f.write("infer_nll:       1.220002\npeak_vram_mb:     743.4\nREMOTE_EXIT_CODE=0\n")
            m = mod.parse_metrics(log)
        self.assertEqual(m.get("peak_vram_mb"), 743.4)
        self.assertEqual(m.get("exit_code"), 0)


if __name__ == "__main__":
    unittest.main()
