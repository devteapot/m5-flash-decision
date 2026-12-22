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
import json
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


class TestH1LocalFailClosed(unittest.TestCase):
    """reviewer-2 H1: invalid inputs must fail LOCALLY before any session is
    created (no billable doomed runs). Hermetic: REPO_ROOT monkeypatched."""

    def setUp(self):
        self.parser = colab_run.build_parser()

    # --- validate_args architecture/sequence gates (mirror remote checks) ---

    def test_negative_seq_len_rejected(self):
        with self.assertRaises(SystemExit):
            colab_run.validate_args(
                self.parser, make_args(infer=True, seq_len=-1, time_budget=None))

    def test_zero_seq_len_allowed(self):
        # 0 = use meta.max_seq_len; the remote accepts it (infer.cpp usage).
        colab_run.validate_args(
            self.parser, make_args(infer=True, seq_len=0, time_budget=None))

    def test_zero_arch_dims_rejected(self):
        for override in (dict(d_model=0), dict(n_heads=0), dict(n_layers=0),
                         dict(d_ff=0), dict(batch_size=0)):
            with self.subTest(override=override):
                with self.assertRaises(SystemExit):
                    colab_run.validate_args(
                        self.parser, make_args(infer=True, time_budget=None,
                                               **override))

    def test_negative_max_steps_rejected(self):
        with self.assertRaises(SystemExit):
            colab_run.validate_args(self.parser, make_args(max_steps=-5))

    def test_indivisible_heads_rejected(self):
        with self.assertRaises(SystemExit):
            colab_run.validate_args(
                self.parser, make_args(infer=True, d_model=100, n_heads=3,
                                       time_budget=None))

    def test_odd_head_dim_rejected(self):
        # 90 / 2 = 45 (odd) -> RoPE check fails remotely; now fails locally.
        with self.assertRaises(SystemExit):
            colab_run.validate_args(
                self.parser, make_args(infer=True, d_model=90, n_heads=2,
                                       time_budget=None))

    def test_d_model_over_4096_rejected(self):
        with self.assertRaises(SystemExit):
            colab_run.validate_args(
                self.parser, make_args(infer=True, d_model=8192, n_heads=4,
                                       time_budget=None))

    def test_head_dim_over_380_rejected(self):
        # 512 / 1 = 512 > 380 attn tile limit.
        with self.assertRaises(SystemExit):
            colab_run.validate_args(
                self.parser, make_args(infer=True, d_model=512, n_heads=1,
                                       time_budget=None))

    # --- require_local_data preflight ---

    def _fake_repo(self, root, splits=(), meta=True, vocab=True):
        (root / "data").mkdir(parents=True, exist_ok=True)
        if meta:
            (root / "data" / "meta.json").write_text("{}")
        if vocab:
            (root / "data" / "vocab.json").write_text("{}")
        for s in splits:
            for suf in colab_run.SPLIT_FILE_SUFFIXES:
                (root / "data" / f"{s}_{suf}.bin").write_bytes(b"\x00" * 8)

    def _with_root(self, root):
        old = colab_run.REPO_ROOT
        colab_run.REPO_ROOT = str(root)
        self.addCleanup(setattr, colab_run, "REPO_ROOT", old)

    def test_missing_split_files_rejected_locally(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._with_root(root)
            self._fake_repo(root, splits=())  # meta+vocab only
            with self.assertRaises(SystemExit):
                colab_run.require_local_data(
                    make_args(infer=True, split="odreal", time_budget=None))

    def test_missing_meta_rejected_locally(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._with_root(root)
            self._fake_repo(root, splits=("odreal",), meta=False)
            with self.assertRaises(SystemExit):
                colab_run.require_local_data(
                    make_args(infer=True, split="odreal", time_budget=None))

    def test_complete_infer_data_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._with_root(root)
            self._fake_repo(root, splits=("odreal",))
            colab_run.require_local_data(
                make_args(infer=True, split="odreal", time_budget=None))

    def test_train_requires_train_and_val_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._with_root(root)
            self._fake_repo(root, splits=("train",))  # val missing
            with self.assertRaises(SystemExit):
                colab_run.require_local_data(make_args())  # train mode

    def test_build_only_skips_data_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._with_root(root)  # no data/ at all
            colab_run.require_local_data(
                make_args(build_only=True, time_budget=None))  # no raise

    # --- validate_local_checkpoint header gates ---

    def _write_ckpt(self, path, fingerprint="a" * 64, num_params=4,
                    payload=None, magic=colab_run.CHECKPOINT_MAGIC):
        payload = num_params * 4 if payload is None else payload
        header = (magic + (64).to_bytes(4, "little") + fingerprint.encode()
                  + num_params.to_bytes(8, "little")
                  + payload.to_bytes(8, "little"))
        path.write_bytes(header + b"\x00" * payload)

    def test_missing_checkpoint_exits(self):
        with self.assertRaises(SystemExit):
            colab_run.validate_local_checkpoint("/nonexistent/ck.bin")

    def test_valid_checkpoint_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._with_root(root)  # no data/meta.json -> cross-check skipped
            ckpt = root / "ck.bin"
            self._write_ckpt(ckpt)
            colab_run.validate_local_checkpoint(str(ckpt))  # no raise

    def test_bad_magic_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ck.bin"
            self._write_ckpt(ckpt, magic=b"XXXXXXXX")
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(ckpt))

    def test_bad_fingerprint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ck.bin"
            self._write_ckpt(ckpt, fingerprint="Z" * 64)  # not lowercase hex
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(ckpt))

    def test_payload_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ck.bin"
            self._write_ckpt(ckpt, num_params=4, payload=999)
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(ckpt))

    def test_truncated_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ck.bin"
            self._write_ckpt(ckpt, num_params=4)
            ckpt.write_bytes(ckpt.read_bytes()[:-4])
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(ckpt))

    def test_fingerprint_mismatch_with_meta_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._with_root(root)
            (root / "data").mkdir()
            (root / "data" / "meta.json").write_text(
                json.dumps({"option_roles": {"role_image_sha256": "b" * 64}}))
            ckpt = root / "ck.bin"
            self._write_ckpt(ckpt, fingerprint="a" * 64)
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(ckpt))

    def test_fingerprint_match_with_meta_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._with_root(root)
            (root / "data").mkdir()
            (root / "data" / "meta.json").write_text(
                json.dumps({"option_roles": {"role_image_sha256": "a" * 64}}))
            ckpt = root / "ck.bin"
            self._write_ckpt(ckpt, fingerprint="a" * 64)
            colab_run.validate_local_checkpoint(str(ckpt))  # no raise


if __name__ == "__main__":
    unittest.main()
