#!/usr/bin/env python3
"""Behavioral regression: production V2 saves must use V2 periodic readback."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "tools") not in sys.path:
    sys.path.insert(0, str(REPO / "tools"))
import test_periodic_checkpoint as periodic  # noqa: E402

LEGACY_CONTEXT = "checkpoint_context_from_config(config, num_params)"
V2_CONTEXT = ("param_init::checkpoint_context_from_layout("
              "config, param_init::compute_layout(config))")


def v2_host_driver():
    # Before the fix, normalize only the fake model to production V2 I/O so the
    # real train call site is exercised. After the fix, HOST_DRIVER is already V2.
    source = periodic.HOST_DRIVER.replace(LEGACY_CONTEXT, V2_CONTEXT)
    if "checkpoint_context_from_layout" not in source:
        raise RuntimeError("V2 host driver normalization failed")
    return source


@unittest.skipUnless(shutil.which("g++"), "g++ not available")
class PeriodicV2ContextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="periodic-v2-context-")
        cls.root = Path(cls._tmp.name)
        cls.old_umask = os.umask(0o077)
        cls.data = cls.root / "data"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        fixture = subprocess.run(
            [sys.executable, str(REPO / "evals/od-adapter/synthetic_realnl_train_fixture.py"),
             "--out", str(cls.data)], cwd=REPO, env=env,
            capture_output=True, text=True, timeout=120)
        if fixture.returncode:
            raise RuntimeError(fixture.stdout + fixture.stderr)
        source = cls.root / "host.cpp"
        cls.driver = cls.root / "host"
        driver_source = v2_host_driver()
        load_call = ("        (void)option_roles_detail::decode_checkpoint(\n"
                     "            bytes, " + V2_CONTEXT + ");")
        restored_call = ("        const auto payload = option_roles_detail::decode_checkpoint(\n"
                         "            bytes, " + V2_CONTEXT + ");\n"
                         "        float restored = 0.0f;\n"
                         "        std::memcpy(&restored, payload.data, sizeof(restored));\n"
                         "        train_digest = static_cast<uint64_t>(restored);")
        if load_call not in driver_source:
            raise RuntimeError("failed to instrument V2 fake best-restore digest")
        source.write_text(driver_source.replace(load_call, restored_call))
        compiled = subprocess.run(
            ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-I", str(REPO), str(source), "-o", str(cls.driver)],
            capture_output=True, text=True, timeout=180)
        if compiled.returncode:
            raise RuntimeError(compiled.stdout + compiled.stderr)

    @classmethod
    def tearDownClass(cls):
        os.umask(cls.old_umask)
        cls._tmp.cleanup()

    def test_v2_periodic_readback_and_early_stop(self):
        case = self.root / "case"
        case.mkdir()
        result = subprocess.run(
            [str(self.driver), "--data", str(self.data),
             "--time-budget", "60", "--max-steps", "4", "--batch-size", "1",
             "--seq-len", "1024", "--eval-every", "1", "--eval-batches", "1",
             "--val-every", "1", "--val-batches", "1",
             "--best-output", "best.bin", "--output", "final.bin",
             "--save-at", "2,4", "--save-dir", "periodic",
             "--early-stop-patience", "2", "--early-stop-min-step", "2"],
            cwd=case, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("checkpoint_identity_version: 2", result.stdout)
        self.assertIn("periodic_checkpoint step=2 path=periodic/step2.bin", result.stdout)
        self.assertIn("early_stop: reason=patience step=2", result.stdout)
        self.assertNotIn("checkpoint identity version mismatch", result.stderr)
        periodic = case / "periodic/step2.bin"
        self.assertTrue(periodic.is_file())
        self.assertFalse((case / "periodic/step4.bin").exists())
        self.assertEqual(periodic.read_bytes()[:8], b"M5CKPT2\x00")
        self.assertEqual((case / "best.bin").read_bytes()[:8], b"M5CKPT2\x00")
        self.assertEqual((case / "best.bin").read_bytes(), (case / "final.bin").read_bytes())
        print("PERIODIC_V2_READBACK_OK early_stop=patience step=2 magic=M5CKPT2", flush=True)


if __name__ == "__main__":
    unittest.main()
