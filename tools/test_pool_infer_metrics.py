#!/usr/bin/env python3
"""test_pool_infer_metrics.py - D1: pool parse_metrics captures infer + sampled-VRAM
metrics under distinct, unambiguous keys (sampled peak != point-in-time peak)."""
import importlib.util
import os
import tempfile
import unittest

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_pool():
    spec = importlib.util.spec_from_file_location(
        "pool_under_test", os.path.join(WT, "pool", "pool.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class PoolInferMetricsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool = load_pool()

    def _parse(self, log):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "j.log")
            with open(p, "w") as f:
                f.write(log)
            return self.pool.parse_metrics(p)

    def test_infer_and_sampled_metrics_captured(self):
        m = self._parse(
            "infer_nll:       0.537432\n"
            "infer_acc:       0.802000\n"
            "peak_vram_point_in_time_mb: 1234.5\n"
            "nvidia_smi_peak_mb: 1430.0 (samples=17 errors=0)\n"
            "=== REMOTE EXIT: 0 ===\n")
        self.assertEqual(m.get("infer_nll"), 0.537432)
        self.assertEqual(m.get("infer_acc"), 0.802)
        self.assertEqual(m.get("peak_vram_point_in_time_mb"), 1234.5)
        self.assertEqual(m.get("nvidia_smi_peak_mb"), 1430.0)
        self.assertEqual(m.get("nvidia_smi_samples"), 17)
        self.assertEqual(m.get("nvidia_smi_errors"), 0)
        self.assertEqual(m.get("exit_code"), 0)
        # sampled peak and point-in-time peak are distinct keys, never confusable
        self.assertNotEqual(m.get("nvidia_smi_peak_mb"),
                            m.get("peak_vram_point_in_time_mb"))
        self.assertIsNone(m.get("peak_vram_mb"))  # no train-style line present

    def test_sampled_peak_not_mistaken_for_point_in_time(self):
        m = self._parse("nvidia_smi_peak_mb: 999.0 (samples=3 errors=1)\n"
                        "=== REMOTE EXIT: 3 ===\n")
        self.assertEqual(m.get("nvidia_smi_peak_mb"), 999.0)
        self.assertEqual(m.get("nvidia_smi_samples"), 3)
        self.assertEqual(m.get("nvidia_smi_errors"), 1)
        self.assertIsNone(m.get("peak_vram_mb"))
        self.assertIsNone(m.get("peak_vram_point_in_time_mb"))
        self.assertEqual(m.get("exit_code"), 3)


if __name__ == "__main__":
    unittest.main()
