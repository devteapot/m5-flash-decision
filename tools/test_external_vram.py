#!/usr/bin/env python3
"""Host tests for the production full-corpus external VRAM runner."""

import ast
import contextlib
import io
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
import time
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import external_vram  # noqa: E402
import colab_run  # noqa: E402
import nl1_fullcorpus_stage_run as stage  # noqa: E402


FAKE_SMI = r'''#!/usr/bin/env python3
import os
import sys
mode = os.environ["FAKE_SMI_MODE"]
count_path = os.environ.get("FAKE_SMI_COUNT")
count = 0
if count_path:
    try:
        with open(count_path) as f:
            count = int(f.read())
    except FileNotFoundError:
        pass
    count += 1
    with open(count_path, "w") as f:
        f.write(str(count))
if mode == "fail" or (mode == "fail_after_first" and count > 1):
    sys.exit(1)
if mode == "reserve":
    print("GPU-TEST, 14000, 15360")
else:
    print("GPU-TEST, 6000, 15360")
'''


class ExternalVramTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        smi = self.bin / "nvidia-smi"
        smi.write_text(FAKE_SMI)
        smi.chmod(0o755)

    def tearDown(self):
        self.tmp.cleanup()

    def run_with_fake_smi(self, mode, command):
        env = {
            "PATH": str(self.bin) + os.pathsep + os.environ.get("PATH", ""),
            "FAKE_SMI_MODE": mode,
            "FAKE_SMI_COUNT": str(self.root / "count"),
        }
        output = io.StringIO()
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(output):
            rc = external_vram.run_command(command)
        return rc, output.getvalue()

    def python_command(self, source):
        return f"{shlex.quote(sys.executable)} -c {shlex.quote(source)}"

    def test_success_has_identity_and_during_command_samples(self):
        rc, out = self.run_with_fake_smi(
            "ok", self.python_command(
                "import time; print('COMMAND_RAN', flush=True); time.sleep(2.2)"
            ),
        )
        self.assertEqual(rc, 0, out)
        self.assertIn("COMMAND_RAN", out)
        self.assertIn("interval_sec=1.000 reserve_mib=2048.000", out)
        lines = out.splitlines()
        samples = [line for line in lines if line.startswith("EXTERNAL_VRAM ")]
        self.assertGreaterEqual(len(samples), 3, out)
        seqs = [int(re.search(r" seq=(\d+) ", line).group(1)) for line in samples]
        self.assertEqual(seqs, list(range(1, len(samples) + 1)))
        for line in samples:
            self.assertIn("used_mib=6000.000 total_mib=15360.000 gpu_uuid=GPU-TEST", line)
        end = [line for line in lines if line.startswith("EXTERNAL_VRAM_END ")]
        self.assertEqual(len(end), 1, out)
        self.assertGreaterEqual(int(re.search(r" during=(\d+) ", end[0]).group(1)), 1)
        self.assertIn("max_used_mib=6000.000", end[0])
        self.assertIn("failed=0", end[0])
        self.assertNotIn("EXTERNAL_VRAM_ERROR", out)

    def test_initial_query_failure_prevents_command(self):
        marker = self.root / "should-not-exist"
        rc, out = self.run_with_fake_smi("fail", f"touch {shlex.quote(str(marker))}")
        self.assertEqual(rc, 1, out)
        self.assertFalse(marker.exists())
        self.assertIn("EXTERNAL_VRAM_ERROR", out)
        self.assertIn("error=query_failed", out)
        self.assertIn("failed=1", out)

    def test_initial_reserve_excess_prevents_command(self):
        marker = self.root / "should-not-exist"
        rc, out = self.run_with_fake_smi("reserve", f"touch {shlex.quote(str(marker))}")
        self.assertEqual(rc, 1, out)
        self.assertFalse(marker.exists())
        self.assertIn("error=reserve_exceeded", out)

    def test_during_query_failure_kills_command(self):
        start = time.monotonic()
        rc, out = self.run_with_fake_smi(
            "fail_after_first", self.python_command(
                "import time; print('COMMAND_RAN', flush=True); time.sleep(30)"
            ),
        )
        elapsed = time.monotonic() - start
        self.assertNotEqual(rc, 0, out)
        self.assertLess(elapsed, 10, out)
        self.assertIn("COMMAND_RAN", out)
        self.assertIn("error=query_failed", out)
        self.assertIn("failed=1", out)

    def test_success_without_during_sample_fails_closed(self):
        rc, out = self.run_with_fake_smi("ok", "true")
        self.assertEqual(rc, 1, out)
        self.assertIn("error=no_during_run_sample", out)
        self.assertIn("during=0", out)
        self.assertIn("failed=1", out)

    def test_fullcorpus_runner_ships_and_calls_production_module(self):
        self.assertIn("tools/external_vram.py", colab_run.FILE_PATHS)
        src = stage.VM_RUNNER_TEMPLATE.format(
            workdir="/content/m5-flash-decision",
            repo_tarball="/content/m5-flash-decision.tar.gz",
            stage_dir="/content/m5-fullcorpus-stage",
            manifest_rel=stage.MANIFEST_ARCNAME,
            stage_src="/content/m5-flash-decision/.stage_src",
            data_dir="/content/m5-flash-decision/data",
            run_cmd="cmake -B build -S . && ./build/train --data data",
            want_checkpoint=True,
        )
        ast.parse(src)
        self.assertIn("import external_vram", src)
        self.assertIn(
            "rc = external_vram.run_command(RUN_CMD, interval_sec=1.0, reserve_mib=2048.0)",
            src,
        )


if __name__ == "__main__":
    unittest.main()
