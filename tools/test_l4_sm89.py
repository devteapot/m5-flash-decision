#!/usr/bin/env python3
"""Hermetic CPU tests for the L4 sm_89 T2304 probe preparation."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parent.parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


synthetic = load_module("l4_synthetic_under_test", REPO / "tools" / "l4_sm89_make_synthetic.py")
runner = load_module("l4_runner_under_test", REPO / "tools" / "l4_sm89_infer_run.py")
gen = load_module("l4_phase1_gen_under_test", REPO / "tasks" / "phase1" / "gen.py")


def layout_params(vocab_size: int, k_max: int) -> int:
    d, ff, layers, r = 128, 512, 4, 32
    total = vocab_size * d + d + d * k_max + 2 * d + 4 * d * r
    for layer in range(layers):
        total += d
        if layer % 3 == 2:
            total += 3 * d * d
        total += d * d + d + 3 * d * ff
        if layer % 3 != 2:
            total += 2 * d
    return total


def write_executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


class CpuToolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which(os.environ.get("CXX", "g++")):
            raise unittest.SkipTest("host C++ compiler not available")
        cls.temp = tempfile.TemporaryDirectory(prefix="l4-sm89-test-", dir=REPO / "data")
        cls.root = Path(cls.temp.name)
        tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]",
                  "option", ":", "-", ".", "1", "2", "foo"]
        cls.vocab = {token: index for index, token in enumerate(tokens)}
        cls.vocab_bytes = json.dumps(cls.vocab, ensure_ascii=False).encode("utf-8")
        cls.roles = gen.build_option_roles(cls.vocab, 2)
        cls.vocab_sha = synthetic.sha256_bytes(cls.vocab_bytes)
        cls.role_sha = cls.roles["role_image_sha256"]
        cls.spec = synthetic.ProbeSpec(
            t=8, vocab_size=len(cls.vocab), k_max=2,
            vocab_sha256=cls.vocab_sha, role_image_sha256=cls.role_sha)
        cls.reference = cls.root / "reference"
        cls.reference.mkdir()
        (cls.reference / "vocab.json").write_bytes(cls.vocab_bytes)
        meta = {
            "vocab_size": len(cls.vocab), "max_seq_len": 8, "k_max": 2,
            "pad_id": 0, "unk_id": 1, "cls_id": 2, "sep_id": 3, "decide_id": 4,
            "option_roles": cls.roles, "vocab_sha256": cls.vocab_sha,
            "role_image_sha256": cls.role_sha,
            "checkpoint_identity_sha256": cls.spec.checkpoint_identity_sha256,
        }
        (cls.reference / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        cls.pack = cls.root / "pack"
        cls.manifest = synthetic.build_pack(cls.reference, cls.pack, rows=4,
                                            seed=42, spec=cls.spec)
        cls.tool = cls.root / "l4_sm89_cpu_tool"
        cls.params = layout_params(len(cls.vocab), 2)
        identity = cls.spec.checkpoint_identity_sha256
        cxx = os.environ.get("CXX", "g++")
        compile_result = subprocess.run([
            cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            "-I", str(REPO),
            "-DL4_SM89_EXPECT_T=8",
            f"-DL4_SM89_EXPECT_V={len(cls.vocab)}",
            "-DL4_SM89_EXPECT_K=2",
            f"-DL4_SM89_EXPECT_PARAMS={cls.params}",
            f'-DL4_SM89_EXPECT_VOCAB_SHA="{cls.vocab_sha}"',
            f'-DL4_SM89_EXPECT_ROLE_SHA="{cls.role_sha}"',
            f'-DL4_SM89_EXPECT_IDENTITY="{identity}"',
            str(REPO / "tools" / "l4_sm89_cpu_tool.cpp"), "-o", str(cls.tool),
        ], capture_output=True, text=True, timeout=180)
        if compile_result.returncode != 0:
            raise RuntimeError(compile_result.stderr)
        cls.carrier = cls.root / "carrier.bin"
        made = subprocess.run([str(cls.tool), "make-carrier", str(cls.pack),
                               str(cls.carrier), "42"],
                              capture_output=True, text=True, timeout=60)
        if made.returncode != 0:
            raise RuntimeError(made.stdout + made.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_tool(self, *args):
        return subprocess.run([str(self.tool), *map(str, args)],
                              capture_output=True, text=True, timeout=60)

    def test_carrier_and_exact_preflight(self):
        result = self.run_tool("preflight", self.pack, self.carrier, "val", "1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("L4_SM89_PREFLIGHT_OK", result.stdout)
        self.assertIn(f"T=8 V={len(self.vocab)} K=2 params={self.params}", result.stdout)
        self.assertIn("token_shape=4 x 8", result.stdout)
        self.assertIn("len_min=8 len_max=8", result.stdout)
        self.assertIn("over_T=0 missing_decides=0", result.stdout)

    def test_preflight_rejects_missing_final_decide(self):
        bad = self.root / "bad-decide"
        shutil.copytree(self.pack, bad)
        path = bad / "val_tokens.bin"
        values = list(struct.unpack("<32H", path.read_bytes()))
        values[7] = 0
        path.write_bytes(struct.pack("<32H", *values))
        result = self.run_tool("preflight", bad, self.carrier, "val", "1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("DECIDE", result.stderr)

    def test_carrier_refuses_overwrite(self):
        result = self.run_tool("make-carrier", self.pack, self.carrier, "42")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing to overwrite", result.stderr)

    def test_synthetic_pack_is_aggregate_and_reproducible(self):
        self.assertTrue(self.manifest["synthetic"])
        self.assertFalse(self.manifest["quality_evidence"])
        self.assertEqual(self.manifest["token_shape"], [4, 8])
        self.assertFalse((self.pack / "val_target.bin").exists())
        self.assertFalse((self.pack / "val_outcome.bin").exists())
        meta = json.loads((self.pack / "meta.json").read_text())
        self.assertTrue(meta["probe_local_synthetic"])
        self.assertNotIn("train_items_sha256", meta)
        self.assertEqual((self.pack / "val_tokens.bin").stat().st_size, 4 * 8 * 2)
        repeat = self.root / "repeat"
        synthetic.build_pack(self.reference, repeat, rows=4, seed=42, spec=self.spec)
        for name in ("meta.json", "vocab.json", "val_tokens.bin", "val_len.bin", "val_k.bin"):
            self.assertEqual((self.pack / name).read_bytes(), (repeat / name).read_bytes(), name)

    def test_data_policy_accepts_hash_verified_synthetic_pack(self):
        policy = runner.validate_data_policy(self.pack, "val", True, False)
        self.assertEqual(policy, "synthetic-allocation-stress")

    def test_data_policy_rejects_unmarked_data(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            (data / "meta.json").write_text("{}")
            with self.assertRaises(ValueError):
                runner.validate_data_policy(data, "val", True, False)

    def test_data_policy_rejects_manifest_tampering(self):
        bad = self.root / "bad-manifest"
        shutil.copytree(self.pack, bad)
        (bad / "meta.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            runner.validate_data_policy(bad, "val", True, False)


class RunnerTest(unittest.TestCase):
    def test_build_commands_pin_shape_and_infer_only(self):
        build, infer = runner.build_commands("val", 16, 42, True, True)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89", build)
        self.assertIn("--target infer", build)
        self.assertNotIn("--target train", build)
        self.assertIn("stdbuf -oL -eL ./build/infer", infer)
        self.assertNotIn("./build/train", infer)
        for fragment in ("--seq-len 2304", "--strict-seq-len", "--eval-only",
                         "--a1-pool", "--d-model 128", "--n-layers 4"):
            self.assertIn(fragment, infer)

    def test_template_compiles_and_has_guards(self):
        source = runner.RUNNER_TEMPLATE.format(
            workdir="/tmp/w", tarball="/tmp/t", build_cmd="true", infer_cmd="true",
            smi_interval=0.25, remote_timeout=30)
        compile(source, "<l4-runner>", "exec")
        for fragment in ("compute_cap", "8.9", "infer_wall_seconds",
                         "nvidia_smi_peak_mb", "thread.join()", "infer-full-private.log",
                         "SAFE_PREFIXES", "allocation_hold: post_model_init_sigstop",
                         "infer_timed_seconds_excluding_hold", "SIGSTOP", "SIGCONT",
                         "shlex.split(INFER_CMD)", "MAX_BASELINE_MIB",
                         "stop_process_tree", "resume_process_tree",
                         "remote_identity_markers", "--target infer"):
            if fragment == "--target infer":
                continue
            self.assertIn(fragment, source)
        self.assertLess(source.index("build_rc = build.wait()"), source.index("thread.start()"))

    def make_remote_fixture(self, root: Path, remote_timeout: int = 30):
        bindir = root / "bin"
        bindir.mkdir()
        for tool in ("cmake", "g++", "make", "nvcc"):
            write_executable(bindir / tool, "#!/bin/sh\nexit 0\n")
        write_executable(bindir / "nvidia-smi", r'''#!/bin/sh
if [ -z "$L4_FAKE_FINGERPRINT" ]; then
  L4_FAKE_FINGERPRINT='NVIDIA L4, 8.9, 23034 MiB'
fi
case "$*" in
  *name,compute_cap,memory.total*)
    printf '%s\n' "$L4_FAKE_FINGERPRINT"
    ;;
  *memory.used*)
    if [ "$L4_FAKE_SMI_FAIL" = "1" ]; then
      exit 1
    fi
    if [ ! -f "$L4_FAKE_STATE" ]; then
      : > "$L4_FAKE_STATE"
      if [ "$L4_FAKE_HIGH_BASELINE" = "1" ]; then echo 10000; else echo 4; fi
    elif [ "$M5_SM89_SAMPLE_KIND" = "hold" ]; then
      pid=$(cat "$L4_FAKE_INFER_PID" 2>/dev/null || echo 0)
      state=$(sed 's/^.*) //' "/proc/$pid/stat" 2>/dev/null | cut -d' ' -f1)
      ppid=$(sed 's/^.*) //' "/proc/$pid/stat" 2>/dev/null | cut -d' ' -f2)
      root_state=$(sed 's/^.*) //' "/proc/$ppid/stat" 2>/dev/null | cut -d' ' -f1)
      echo "$state $root_state" >> "$L4_FAKE_HOLD_STATES"
      if [ "$state" != "T" ] && [ "$state" != "t" ]; then
        echo 1500
      elif [ "$L4_FAKE_LOW_VRAM" = "1" ]; then
        echo 1500
      else
        echo 16000
      fi
    elif [ "$L4_FAKE_LOW_VRAM" = "1" ]; then
      echo 1500
    else
      echo 16000
    fi
    ;;
esac
''')
        write_executable(bindir / "fake-infer", r'''#!/bin/sh
echo $$ > "$L4_FAKE_INFER_PID"
echo 'meta: vocab_size=16374 max_seq_len=2304 k_max=8 pad=0 decide=4'
echo 'role_image_sha256: 515b681a487fef0fa1f47c606f528b117a8ae39fe5d804593f9d9bb2b1a36216'
if [ "$L4_FAKE_BAD_IDENTITY" = "1" ]; then
  echo 'vocab_sha256: bad'
else
  echo 'vocab_sha256: 655e7d9c533da5c62dd4f8ecb80b103c750fbfc36322d76786463fbf92ae0d45'
fi
if [ "$L4_FAKE_SKIP_MODEL" != "1" ]; then
  echo 'model: d_model=128 n_heads=4 n_layers=4 d_ff=512 k_max=8 params=3016576 device=cuda:0 a1_pool=1'
  sleep 0.2
fi
echo 'example 0: K=2 len=2304 pred=1 probs=0:0.5 1:0.5 RAW-PREDICTION'
echo 'data error: example 773 token 999 RAW-ERROR'
echo 'infer_examples: 2'
echo 'device: NVIDIA L4'
sleep "${L4_FAKE_FINAL_SLEEP:-0.2}"
''')
        payload = root / "payload.txt"
        payload.write_text("x")
        tarball = root / "repo.tar.gz"
        with tarfile.open(tarball, "w:gz") as archive:
            archive.add(payload, arcname="payload.txt", recursive=False)
        workdir = root / "work"
        script = root / "runner.py"
        script.write_text(runner.RUNNER_TEMPLATE.format(
            workdir=str(workdir), tarball=str(tarball), build_cmd="true",
            infer_cmd="stdbuf -oL -eL fake-infer", smi_interval=0.05,
            remote_timeout=remote_timeout))
        env = dict(os.environ)
        env["PATH"] = str(bindir) + ":/usr/bin:/bin"
        env["L4_FAKE_STATE"] = str(root / "smi-state")
        env["L4_FAKE_INFER_PID"] = str(root / "infer.pid")
        env["L4_FAKE_HOLD_STATES"] = str(root / "hold-states")
        return script, workdir, env

    def run_remote(self, root: Path, extra_env=None, remote_timeout: int = 30):
        script, workdir, env = self.make_remote_fixture(root, remote_timeout)
        if extra_env:
            env.update(extra_env)
        result = subprocess.run([sys.executable, str(script)], cwd=root, env=env,
                                capture_output=True, text=True, timeout=60)
        return result, workdir

    def test_remote_times_infer_samples_vram_and_filters_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            result, workdir = self.run_remote(Path(temp))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("infer_wall_seconds:", result.stdout)
            self.assertIn("timing_scope: end_to_end_infer_process", result.stdout)
            self.assertIn("infer_e2e_ms_per_example:", result.stdout)
            self.assertIn("infer_timed_seconds_excluding_hold:", result.stdout)
            self.assertIn("remote_identity_markers: bits=15 errors=0", result.stdout)
            self.assertIn("allocation_hold: post_model_init_sigstop attempted=True "
                          "samples=3 errors=0", result.stdout)
            self.assertIn("delta_mb=15996.0", result.stdout)
            self.assertEqual(result.stdout.count("nvidia_smi_hold_mb: 16000.0"), 3)
            states = [line.split() for line in
                      (Path(temp) / "hold-states").read_text().splitlines()]
            self.assertEqual(len(states), 3)
            for infer_state, timeout_state in states:
                self.assertIn(infer_state, ("T", "t"))
                self.assertNotIn(timeout_state, ("T", "t"),
                                 "external timeout backstop was stopped")
            self.assertIn("allocation_floor_mb: 10368.0", result.stdout)
            self.assertIn("nvidia_smi_baseline_mb: 4.0", result.stdout)
            self.assertIn("nvidia_smi_peak_mb: 16000.0", result.stdout)
            self.assertIn("nvidia_smi_delta_mb: 15996.0", result.stdout)
            self.assertNotIn("RAW-PREDICTION", result.stdout)
            self.assertNotIn("RAW-ERROR", result.stdout)
            private = (workdir / "infer-full-private.log").read_text()
            self.assertIn("RAW-PREDICTION", private)
            self.assertIn("RAW-ERROR", private)

    def test_remote_fails_closed_without_post_init_hold_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            result, _ = self.run_remote(Path(temp), {"L4_FAKE_SKIP_MODEL": "1"})
            self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
            self.assertIn("remote shape/identity markers missing or mismatched",
                          result.stderr)

    def test_remote_rejects_held_vram_below_source_allocation_floor(self):
        with tempfile.TemporaryDirectory() as temp:
            result, _ = self.run_remote(Path(temp), {"L4_FAKE_LOW_VRAM": "1"})
            self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
            self.assertIn("samples=3 errors=0 peak_mb=1500.0", result.stdout)
            self.assertIn("allocation_floor_mb: 10368.0", result.stdout)
            self.assertIn("below the source allocation floor", result.stderr)

    def test_remote_rejects_high_baseline_before_infer(self):
        with tempfile.TemporaryDirectory() as temp:
            result, _ = self.run_remote(Path(temp), {"L4_FAKE_HIGH_BASELINE": "1"})
            self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
            self.assertIn("exceeds dedicated-probe limit", result.stderr)
            self.assertNotIn("running infer:", result.stdout)

    def test_remote_rejects_mismatched_identity_markers(self):
        with tempfile.TemporaryDirectory() as temp:
            result, _ = self.run_remote(Path(temp), {"L4_FAKE_BAD_IDENTITY": "1"})
            self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
            self.assertIn("remote shape/identity markers missing or mismatched",
                          result.stderr)

    def test_external_timeout_kills_infer_tree(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result, _ = self.run_remote(
                root, {"L4_FAKE_FINAL_SLEEP": "5"}, remote_timeout=1)
            self.assertEqual(result.returncode, 124, result.stdout + result.stderr)
            pid = int((root / "infer.pid").read_text())
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_external_timeout_kills_stopped_infer_after_runner_death(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            script, _, env = self.make_remote_fixture(root, remote_timeout=2)
            text = script.read_text()
            upgraded = text.replace('["timeout", "-k", "30", str(REMOTE_TIMEOUT)',
                                    '["timeout", "-k", "1", str(REMOTE_TIMEOUT)')
            self.assertNotEqual(upgraded, text)
            script.write_text(upgraded)
            proc = subprocess.Popen([sys.executable, str(script)], cwd=root, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True)
            infer_pid = None
            timeout_pid = None
            try:
                lines = []
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        break
                    lines.append(line)
                    if "nvidia_smi_hold_mb:" in line:
                        break
                self.assertTrue(any("nvidia_smi_hold_mb:" in line for line in lines),
                                "".join(lines))
                infer_pid = int((root / "infer.pid").read_text())
                raw = Path(f"/proc/{infer_pid}/stat").read_text()
                fields = raw[raw.rfind(")") + 2:].split()
                self.assertIn(fields[0], ("T", "t"))
                timeout_pid = int(fields[1])
                os.kill(proc.pid, 9)
                proc.wait(timeout=5)
                deadline = time.monotonic() + 6
                gone = False
                while time.monotonic() < deadline:
                    try:
                        raw = Path(f"/proc/{infer_pid}/stat").read_text()
                        fields = raw[raw.rfind(")") + 2:].split()
                        if fields[0] == "Z":
                            gone = True
                            break
                    except FileNotFoundError:
                        gone = True
                        break
                    time.sleep(0.05)
                self.assertTrue(gone, "stopped infer survived runner death and timeout")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
                if proc.stdout is not None:
                    proc.stdout.close()
                for pid in (infer_pid, timeout_pid):
                    if pid is not None:
                        try:
                            os.kill(pid, 9)
                        except OSError:
                            pass

    def test_remote_rejects_wrong_gpu_before_infer(self):
        with tempfile.TemporaryDirectory() as temp:
            result, _ = self.run_remote(Path(temp), {
                "L4_FAKE_FINGERPRINT": "NVIDIA T4, 7.5, 16384 MiB"})
            self.assertEqual(result.returncode, 4, result.stdout + result.stderr)
            self.assertNotIn("running infer:", result.stdout)

    def test_remote_fails_closed_without_vram_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            result, _ = self.run_remote(Path(temp), {"L4_FAKE_SMI_FAIL": "1"})
            self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
            self.assertNotIn("running infer:", result.stdout)

    def test_dry_run_never_creates_session(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            (data / "meta.json").write_text("{}")
            (data / "vocab.json").write_text("{}")
            checkpoint = root / "checkpoint.bin"
            checkpoint.write_bytes(b"checkpoint")
            argv = ["l4_sm89_infer_run.py", "--data-dir", str(data),
                    "--checkpoint", str(checkpoint), "--eval-only",
                    "--remote-timeout", "30", "--exec-timeout", "120"]
            with mock.patch.object(runner, "git_fingerprint", return_value=("abc123", False)), \
                 mock.patch.object(runner, "validate_data_policy",
                                   return_value="synthetic-allocation-stress"), \
                 mock.patch.object(runner, "run_cpu_preflight"), \
                 mock.patch.object(runner.colab_run, "ensure_session") as ensure, \
                 mock.patch.object(runner.colab_run, "run_colab") as call:
                code = runner.main(argv[1:])
            self.assertEqual(code, 0)
            ensure.assert_not_called()
            call.assert_not_called()

    def test_execute_requires_a1_pool_before_git_or_session(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            checkpoint = root / "checkpoint.bin"
            checkpoint.write_bytes(b"checkpoint")
            argv = ["l4_sm89_infer_run.py", "--data-dir", str(data),
                    "--checkpoint", str(checkpoint), "--execute"]
            with mock.patch.object(runner, "git_fingerprint") as fingerprint:
                with self.assertRaises(SystemExit):
                    runner.main(argv[1:])
            fingerprint.assert_not_called()

    def test_execute_refuses_dirty_tree(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            (data / "meta.json").write_text("{}")
            checkpoint = root / "checkpoint.bin"
            checkpoint.write_bytes(b"checkpoint")
            argv = ["l4_sm89_infer_run.py", "--data-dir", str(data),
                    "--checkpoint", str(checkpoint), "--execute", "--a1-pool",
                    "--remote-timeout", "30", "--exec-timeout", "120"]
            with mock.patch.object(runner, "git_fingerprint", return_value=("abc123", True)):
                with self.assertRaises(SystemExit):
                    runner.main(argv[1:])

    def test_pack_rejects_nested_data_directories(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            (data / "nested").mkdir(parents=True)
            checkpoint = root / "checkpoint.bin"
            checkpoint.write_bytes(b"x")
            with self.assertRaises(ValueError):
                runner.pack_tarball(root / "out.tar.gz", data, checkpoint)


if __name__ == "__main__":
    unittest.main()
