#!/usr/bin/env python3
"""
test_colab_run.py — tests for colab_run.py's additive --infer mode.

Covers: train command regression lock (byte-exact), infer command shape,
build-only, validate_args gates (budget / CPU GPU / num-examples), and
make_tarball checkpoint shipping (arcname checkpoint.bin, data/ inclusion,
missing-checkpoint failure). Hermetic: REPO_ROOT is monkeypatched to a temp
dir; no Colab session is ever created.

Run: python3 -m unittest test_colab_run -v   (from the repo root)
"""

from __future__ import annotations

import argparse
import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_run  # noqa: E402


def make_args(**overrides):
    defaults = dict(
        gpu="T4", build_only=False, infer=False, checkpoint="checkpoint.bin",
        split="val", num_examples=16, time_budget=7200.0, batch_size=16,
        seq_len=256, d_model=128, n_heads=4, n_layers=4, d_ff=512,
        lr=3e-4, seed=42, max_steps=38400, train_args="",
        session="m5-train", keep_session=False, auth="adc",
        exec_timeout=3600.0,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestBuildRunCommand(unittest.TestCase):
    def test_train_command_regression_lock(self):
        """The pre-infer train command must remain byte-identical."""
        args = make_args()
        expected = (
            "cmake -B build -S . -DCMAKE_BUILD_TYPE=Release && "
            "cmake --build build -j$(nproc) && "
            "./build/train --data data --time-budget 7200.0 "
            "--batch-size 16 --seq-len 256 "
            "--d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 "
            "--lr 0.0003 --seed 42 --max-steps 38400  --output checkpoint.bin"
        )
        self.assertEqual(colab_run.build_run_command(args), expected)

    def test_train_command_without_max_steps(self):
        args = make_args(max_steps=0)
        cmd = colab_run.build_run_command(args)
        self.assertIn("./build/train --data data", cmd)
        self.assertNotIn("--max-steps", cmd)
        self.assertTrue(cmd.endswith("--output checkpoint.bin"))

    def test_build_only(self):
        args = make_args(build_only=True)
        self.assertEqual(
            colab_run.build_run_command(args),
            "cmake -B build -S . -DCMAKE_BUILD_TYPE=Release && "
            "cmake --build build -j$(nproc)",
        )

    def test_infer_command(self):
        args = make_args(infer=True, split="odreal", num_examples=0,
                         time_budget=None)
        cmd = colab_run.build_run_command(args)
        self.assertTrue(cmd.startswith("cmake -B build -S ."))
        self.assertIn(
            "./build/infer --data data --checkpoint checkpoint.bin "
            "--split odreal --num-examples 0 --seq-len 256 "
            "--d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 --seed 42",
            cmd,
        )
        self.assertNotIn("./build/train", cmd)

    def test_infer_command_defaults(self):
        args = make_args(infer=True, time_budget=None)
        cmd = colab_run.build_run_command(args)
        self.assertIn("--split val --num-examples 16", cmd)


class TestValidateArgs(unittest.TestCase):
    def setUp(self):
        self.parser = colab_run.build_parser()

    def test_train_requires_budget(self):
        with self.assertRaises(SystemExit):
            colab_run.validate_args(self.parser, make_args(time_budget=None))

    def test_infer_needs_no_budget(self):
        colab_run.validate_args(
            self.parser, make_args(infer=True, time_budget=None))  # no raise

    def test_build_only_needs_no_budget(self):
        colab_run.validate_args(
            self.parser, make_args(build_only=True, time_budget=None))

    def test_cpu_gpu_rejected(self):
        with self.assertRaises(SystemExit):
            colab_run.validate_args(self.parser, make_args(gpu="cpu"))

    def test_nonpositive_budget_rejected(self):
        with self.assertRaises(SystemExit):
            colab_run.validate_args(self.parser, make_args(time_budget=0))

    def test_negative_num_examples_rejected(self):
        with self.assertRaises(SystemExit):
            colab_run.validate_args(
                self.parser, make_args(infer=True, num_examples=-1,
                                       time_budget=None))

    def test_build_only_and_infer_mutually_exclusive(self):
        with self.assertRaises(SystemExit):
            colab_run.validate_args(
                self.parser, make_args(build_only=True, infer=True,
                                       time_budget=None))

    def test_split_shell_metacharacters_rejected(self):
        for bad in ("odreal; rm -rf /", "val && evil", "a$(id)", "x|y",
                    "split name", "", "odreal\nid"):
            with self.subTest(split=bad):
                with self.assertRaises(SystemExit):
                    colab_run.validate_args(
                        self.parser, make_args(infer=True, split=bad,
                                               time_budget=None))

    def test_split_safe_names_accepted(self):
        for good in ("odreal", "val", "train", "my-split_2", "v1.2"):
            with self.subTest(split=good):
                colab_run.validate_args(
                    self.parser, make_args(infer=True, split=good,
                                           time_budget=None))  # no raise


class TestMakeTarball(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="colab-run-test-")
        self.root = Path(self._tmp.name)
        self._old_root = colab_run.REPO_ROOT
        colab_run.REPO_ROOT = str(self.root)
        # minimal fake repo
        for rel in colab_run.FILE_PATHS:
            full = self.root / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(f"# fake {rel}\n")
        (self.root / "data").mkdir()
        (self.root / "data" / "val_tokens.bin").write_bytes(b"\x00" * 8)
        self.ckpt = self.root / "my_ckpt.bin"
        self.ckpt.write_bytes(b"\x01" * 16)

    def tearDown(self):
        colab_run.REPO_ROOT = self._old_root
        self._tmp.cleanup()

    def _names(self, dest):
        with tarfile.open(dest) as tar:
            return tar.getnames()

    def test_train_tarball_has_no_checkpoint(self):
        dest = self.root / "out.tar.gz"
        colab_run.make_tarball(str(dest))
        names = self._names(str(dest))
        self.assertIn("CMakeLists.txt", names)
        self.assertIn("data/val_tokens.bin", names)
        self.assertNotIn("checkpoint.bin", names)

    def test_infer_tarball_ships_checkpoint_at_fixed_name(self):
        dest = self.root / "out.tar.gz"
        colab_run.make_tarball(str(dest), checkpoint=str(self.ckpt))
        names = self._names(str(dest))
        self.assertIn("checkpoint.bin", names)
        self.assertNotIn("my_ckpt.bin", names)
        with tarfile.open(dest) as tar:
            self.assertEqual(tar.extractfile("checkpoint.bin").read(),
                             b"\x01" * 16)

    def test_missing_checkpoint_raises(self):
        dest = self.root / "out.tar.gz"
        with self.assertRaises(FileNotFoundError):
            colab_run.make_tarball(str(dest),
                                   checkpoint=str(self.root / "nope.bin"))


class TestParserFlags(unittest.TestCase):
    def test_infer_flags_parse(self):
        parser = colab_run.build_parser()
        args = parser.parse_args(
            ["--infer", "--checkpoint", "ck.bin", "--split", "odreal",
             "--num-examples", "0", "--seq-len", "256"])
        self.assertTrue(args.infer)
        self.assertEqual(args.checkpoint, "ck.bin")
        self.assertEqual(args.split, "odreal")
        self.assertEqual(args.num_examples, 0)
        self.assertIsNone(args.time_budget)

    def test_defaults_unchanged(self):
        parser = colab_run.build_parser()
        args = parser.parse_args([])
        self.assertFalse(args.infer)
        self.assertEqual(args.checkpoint, "checkpoint.bin")
        self.assertEqual(args.split, "val")
        self.assertEqual(args.num_examples, 16)


if __name__ == "__main__":
    unittest.main()
