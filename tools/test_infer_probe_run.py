#!/usr/bin/env python3
"""test_infer_probe_run.py - stdlib tests for tools/infer_probe_run.py (no GPU/network)."""
import importlib.util, io, os, subprocess, sys, tarfile, tempfile, unittest
from unittest import mock

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_runner():
    spec = importlib.util.spec_from_file_location("infer_probe_run", os.path.join(WT, "tools", "infer_probe_run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

class InferProbeRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_runner()

    def test_build_infer_cmd_inference_only(self):
        cmd = self.mod.build_infer_cmd(512, "val", 16)
        self.assertIn("./build/infer", cmd)
        self.assertNotIn("./build/train", cmd)
        for frag in ("--checkpoint checkpoint.bin", "--strict-seq-len", "--seq-len 512",
                     "--split val", "--num-examples 16", "cmake --build"):
            self.assertIn(frag, cmd)

    def test_split_charset_fail_closed(self):
        for good in ("odreal", "val", "t512-data"):
            self.assertTrue(self.mod.SPLIT_RE.fullmatch(good), good)
        for bad in ("val; rm -rf /", "a b", "", "x$(id)", "a'b", "a/b"):
            self.assertIsNone(self.mod.SPLIT_RE.fullmatch(bad), bad)

    def test_parse_smi_csv(self):
        m = self.mod.parse_smi_csv
        self.assertEqual(m("743\n"), [743.0])
        self.assertEqual(m("743.4\n812\n"), [743.4, 812.0])
        self.assertEqual(m("memory.used [MiB]\n743\n"), [743.0])
        self.assertEqual(m(""), [])
        self.assertEqual(m("garbage\n\n"), [])

    def _mk(self, d):
        data = os.path.join(d, "data"); os.makedirs(data)
        with open(os.path.join(data, "meta.json"), "w") as f: f.write("{}")
        with open(os.path.join(data, "val_tokens.bin"), "wb") as f: f.write(b"\x00" * 8)
        ckpt = os.path.join(d, "ckpt.bin")
        with open(ckpt, "wb") as f: f.write(b"\x01" * 16)
        return data, ckpt

    def test_pack_tarball_contents(self):
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            dest = os.path.join(d, "out.tar.gz")
            n = self.mod.pack_tarball(dest, data, ckpt)
            self.assertGreaterEqual(n, 3)
            with tarfile.open(dest) as t:
                names = t.getnames()
            for want in ("checkpoint.bin", "data/meta.json", "data/val_tokens.bin",
                         "src/infer.cpp", "CMakeLists.txt", "prepare.py"):
                self.assertIn(want, names)
            self.assertFalse(any(n.startswith("/") or ".." in n.split("/") for n in names))

    def test_pack_tarball_missing_checkpoint_fails_fast(self):
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "data"); os.makedirs(data)
            with self.assertRaises(FileNotFoundError):
                self.mod.pack_tarball(os.path.join(d, "o.tar.gz"), data, os.path.join(d, "nope.bin"))

    def test_runner_template_samples_smi(self):
        tpl = self.mod.RUNNER_TEMPLATE
        for frag in ("nvidia_smi_peak_mb", "--query-gpu=memory.used", "threading.Thread",
                     "stop.wait", "=== REMOTE EXIT"):
            self.assertIn(frag, tpl)

    def test_dry_run_no_session(self):
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            argv = ["infer_probe_run.py", "--data-dir", data, "--checkpoint", ckpt,
                    "--split", "val", "--seq-len", "512", "--session", "probe-dry", "--dry-run"]
            with mock.patch.object(sys, "argv", argv), \
                 mock.patch.object(self.mod.colab_run, "ensure_session") as es, \
                 mock.patch.object(self.mod.colab_run, "run_colab") as rc, \
                 mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                code = self.mod.main()
                self.assertEqual(code, 0)
                es.assert_not_called(); rc.assert_not_called()
                text = out.getvalue()
                self.assertIn("DRY-RUN", text)
                self.assertIn("./build/infer", text)
                self.assertIn("checkpoint.bin", text)

    def test_main_rejects_bad_args(self):
        with tempfile.TemporaryDirectory() as d:
            data, ckpt = self._mk(d)
            base = [sys.executable, os.path.join(WT, "tools", "infer_probe_run.py"),
                    "--data-dir", data, "--checkpoint", ckpt, "--session", "s", "--dry-run",
                    "--split", "val", "--seq-len", "512"]
            for extra in (["--split", "a;bad"], ["--seq-len", "0"]):
                r = subprocess.run(base + extra, capture_output=True, text=True, timeout=60)
                self.assertNotEqual(r.returncode, 0, extra)

if __name__ == "__main__":
    unittest.main()
