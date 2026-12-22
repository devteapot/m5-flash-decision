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
import hashlib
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

    # --- gridDim.z parity (reviewer-od 6cf780a review corner C) ---

    def test_grid_dim_init_check_applies_to_both_modes(self):
        # Remote init (src/model.cu): max_B_=32, fail if 32*H > 65535; the
        # init path is shared by train and infer. Fail-open repro: train
        # batch 16 x heads 2048 passed the old local check (16*2048=32768)
        # but remote init fails (32*2048=65536) — a billable doomed run.
        # Valid time_budget for train so only the gridDim check can fire.
        for mode in (dict(infer=False, time_budget=3600.0),
                     dict(infer=True, time_budget=None)):
            with self.subTest(mode=mode):
                with self.assertRaises(SystemExit):
                    colab_run.validate_args(
                        self.parser, make_args(d_model=4096, n_heads=2048,
                                               **mode))

    def test_grid_dim_init_boundary_accepted(self):
        # 32*2047 = 65504 <= 65535: init OK; train batch 16 grows to
        # max(32,16)=32 -> 32*2047 = 65504 OK. d_model 4094 = 2*2047
        # (head_dim 2, even, <= 380; d_model <= 4096).
        colab_run.validate_args(
            self.parser, make_args(d_model=4094, n_heads=2047,
                                   time_budget=3600.0))  # no raise

    def test_grid_dim_train_grow_check(self):
        # ensure_capacity grows max_B_ to max(32, batch_size); train
        # batch 64 x heads 1024 -> 64*1024 = 65536 > 65535 remote exit(1).
        # Init alone (32*1024) would pass, isolating the grow check.
        with self.assertRaises(SystemExit):
            colab_run.validate_args(
                self.parser, make_args(d_model=2048, n_heads=1024,
                                       batch_size=64, time_budget=3600.0))
        # Boundary positive: batch 32 x heads 2047 -> max(32,32)*2047 OK.
        colab_run.validate_args(
            self.parser, make_args(d_model=4094, n_heads=2047, batch_size=32,
                                   time_budget=3600.0))  # no raise

    def test_grid_dim_infer_ignores_batch_size(self):
        # infer.cpp is batch-1 and never parses --batch-size; the old local
        # check falsely rejected infer --batch-size 4096 --n-heads 32
        # (4096*32=131072) although remote infer only checks 32*32=1024.
        colab_run.validate_args(
            self.parser, make_args(infer=True, batch_size=4096, n_heads=32,
                                   d_model=128, time_budget=None))  # no raise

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

    # --- checkpoint validation (reviewer-2 findings 1, 3, 4) ---
    # Small arch for hermetic tests: d=8, L=1, ff=16 -> per_layer = 656.
    # expected params: V180/k8 -> 180*8 + 656 + 8*11 = 2184 (payload 8736)
    #                  V162/k8 -> 162*8 + 656 + 8*11 = 2040 (payload 8160)
    SMALL_ARCH = dict(d_model=8, n_heads=2, n_layers=1, d_ff=16)

    def _args(self, **over):
        over.setdefault("infer", True)
        over.setdefault("time_budget", None)
        over.update(self.SMALL_ARCH)
        return make_args(**over)

    def _build_vocab(self, vocab_size, k_max):
        """Realistic vocab containing every token derive_roles requires:
        [PAD]/[UNK]/[CLS]/[SEP]/[DECIDE], 'option', ':', '1'..str(k_max) and
        numeric spellings ('-', '.', '0'-'9'); IDs contiguous from 0."""
        tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]", "option", ":"]
        tokens += [str(k) for k in range(1, k_max + 1)]
        tokens += ["-", ".", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
        seen, uniq = set(), []
        for t in tokens:
            if t not in seen:
                seen.add(t)
                uniq.append(t)
        i = 0
        while len(uniq) < vocab_size:
            t = f"tok{i}"
            if t not in seen:
                seen.add(t)
                uniq.append(t)
            i += 1
        if len(uniq) > vocab_size:
            raise ValueError("vocab_size too small for required tokens")
        return {t: idx for idx, t in enumerate(uniq)}

    def _meta_info(self, root, vocab_size=180, k_max=8, role_image=None,
                   max_seq_len=256):
        """Write a fully contract-valid meta.json+vocab.json (option_roles =
        vocab-derived via colab_run.derive_roles, optionally with overridden
        role_image for mismatch tests) and return load_and_validate_meta's
        result."""
        data = root / "data"
        data.mkdir(parents=True, exist_ok=True)
        vocab = self._build_vocab(vocab_size, k_max)
        (data / "vocab.json").write_text(json.dumps(vocab))
        roles = colab_run.derive_roles(vocab, k_max)
        if role_image is not None:
            roles["role_image_sha256"] = role_image
        meta = {"vocab_size": vocab_size, "max_seq_len": max_seq_len,
                "k_max": k_max, "pad_id": 0,
                "sep_id": roles["sep_id"], "decide_id": roles["decide_id"],
                "option_roles": roles}
        (data / "meta.json").write_text(json.dumps(meta))
        return colab_run.load_and_validate_meta(str(data))

    def _legacy_meta_info(self, root, k_max=8):
        """Roles-absent pinned-V162 meta with a realistic vocab; patches BOTH
        legacy constants to this fake vocab's sha/derived image so the pinned
        legacy path is exercised hermetically."""
        data = root / "data"
        data.mkdir(parents=True, exist_ok=True)
        vocab = self._build_vocab(162, k_max)
        vocab_bytes = json.dumps(vocab).encode()
        (data / "vocab.json").write_bytes(vocab_bytes)
        vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
        derived = colab_run.derive_roles(vocab, k_max)
        old_v = colab_run.LEGACY_V162_VOCAB_SHA256
        old_r = colab_run.LEGACY_V162_ROLE_IMAGE_SHA256
        colab_run.LEGACY_V162_VOCAB_SHA256 = vocab_sha
        colab_run.LEGACY_V162_ROLE_IMAGE_SHA256 = derived["role_image_sha256"]
        self.addCleanup(setattr, colab_run, "LEGACY_V162_VOCAB_SHA256", old_v)
        self.addCleanup(setattr, colab_run, "LEGACY_V162_ROLE_IMAGE_SHA256", old_r)
        meta = {"vocab_size": 162, "max_seq_len": 256, "k_max": k_max,
                "pad_id": 0, "sep_id": derived["sep_id"],
                "decide_id": derived["decide_id"]}  # no option_roles
        (data / "meta.json").write_text(json.dumps(meta))
        return colab_run.load_and_validate_meta(str(data))

    def _write_meta_raw(self, root, meta_text, vocab_obj=None, vocab_size=180):
        data = root / "data"
        data.mkdir(parents=True, exist_ok=True)
        (data / "meta.json").write_text(meta_text)
        vocab = vocab_obj if vocab_obj is not None else {f"t{i}": i for i in range(vocab_size)}
        (data / "vocab.json").write_text(json.dumps(vocab))
        return str(data)

    def _write_ckpt(self, path, fingerprint="a" * 64, num_params=2184,
                    payload=None, magic=colab_run.CHECKPOINT_MAGIC):
        payload = num_params * 4 if payload is None else payload
        header = (magic + (64).to_bytes(4, "little") + fingerprint.encode()
                  + num_params.to_bytes(8, "little")
                  + payload.to_bytes(8, "little"))
        path.write_bytes(header + b"\x00" * payload)

    def test_missing_checkpoint_exits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._meta_info(root)
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(
                    str(root / "nope.bin"), mi, self._args())

    def test_valid_checkpoint_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._meta_info(root)  # V180/k8, vocab-derived role image
            ckpt = root / "ck.bin"
            self._write_ckpt(ckpt, fingerprint=mi["expected_fingerprint"],
                             num_params=2184)
            colab_run.validate_local_checkpoint(str(ckpt), mi, self._args())

    def test_bad_magic_rejected(self):
        # No M5CKPT1 magic -> raw path; size != expected payload -> rejected.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._meta_info(root)
            ckpt = root / "ck.bin"
            self._write_ckpt(ckpt, magic=b"XXXXXXXX", num_params=2184)
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(ckpt), mi, self._args())

    def test_bad_fingerprint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._meta_info(root)
            ckpt = root / "ck.bin"
            self._write_ckpt(ckpt, fingerprint="Z" * 64, num_params=2184)
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(ckpt), mi, self._args())

    def test_payload_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._meta_info(root)
            ckpt = root / "ck.bin"
            self._write_ckpt(ckpt, num_params=4, payload=999)
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(ckpt), mi, self._args())

    def test_truncated_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._meta_info(root)
            ckpt = root / "ck.bin"
            self._write_ckpt(ckpt, num_params=2184)
            ckpt.write_bytes(ckpt.read_bytes()[:-4])
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(ckpt), mi, self._args())

    def test_fingerprint_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._meta_info(root)  # derived role image D
            ckpt = root / "ck.bin"
            self._write_ckpt(ckpt, fingerprint="b" * 64, num_params=2184)
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(ckpt), mi, self._args())

    # Finding 3: num_params must match the architecture-derived count.

    def test_num_params_arch_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._meta_info(root)  # expects 2184 for small arch
            ckpt = root / "ck.bin"
            self._write_ckpt(ckpt, fingerprint=mi["expected_fingerprint"],
                             num_params=4, payload=16)
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(ckpt), mi, self._args())

    # Finding 1: raw pinned-V162 path mirrors the remote decoder exactly.

    def test_raw_legacy_v162_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._legacy_meta_info(root)  # V162, roles-absent, pinned vocab
            self.assertTrue(mi["legacy_pinned"])
            raw = root / "raw.bin"
            raw.write_bytes(b"\x00" * 8160)  # 2040 params * 4
            colab_run.validate_local_checkpoint(str(raw), mi, self._args())

    def test_raw_wrong_size_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._legacy_meta_info(root)
            raw = root / "raw.bin"
            raw.write_bytes(b"\x00" * 8164)
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(raw), mi, self._args())

    def test_raw_nonlegacy_rejected(self):
        # Correct size for the V180 arch but not the pinned legacy contract.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._meta_info(root)  # V180, roles present
            raw = root / "raw.bin"
            raw.write_bytes(b"\x00" * 8736)  # 2184 * 4
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(raw), mi, self._args())

    def test_raw_roles_absent_nonlegacy_vocab_rejected(self):
        # V162 meta without option_roles whose vocab is valid in shape but is
        # NOT the pinned legacy image (constants unpatched in this test).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            vocab = self._build_vocab(162, 8)
            (data / "vocab.json").write_text(json.dumps(vocab))
            derived = colab_run.derive_roles(vocab, 8)
            meta = {"vocab_size": 162, "max_seq_len": 256, "k_max": 8,
                    "pad_id": 0, "sep_id": derived["sep_id"],
                    "decide_id": derived["decide_id"]}  # no option_roles
            (data / "meta.json").write_text(json.dumps(meta))
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(data))

    # Finding 4: derived legacy fingerprint validated when option_roles absent.

    def test_legacy_fingerprint_wrong_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._legacy_meta_info(root)
            ckpt = root / "ck.bin"
            self._write_ckpt(ckpt, fingerprint="b" * 64, num_params=2040)
            with self.assertRaises(SystemExit):
                colab_run.validate_local_checkpoint(str(ckpt), mi, self._args())

    def test_legacy_fingerprint_correct_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._legacy_meta_info(root)
            ckpt = root / "ck.bin"
            self._write_ckpt(ckpt,
                             fingerprint=colab_run.LEGACY_V162_ROLE_IMAGE_SHA256,
                             num_params=2040)
            colab_run.validate_local_checkpoint(str(ckpt), mi, self._args())

    # Finding 2: meta/vocab parse + schema/type/range validation, clean exits.

    def test_malformed_meta_json_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._write_meta_raw(Path(tmp), "not json{")
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(data)

    def test_meta_root_list_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._write_meta_raw(Path(tmp), "[1, 2]")
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(data)

    def test_option_roles_non_object_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = {"vocab_size": 180, "max_seq_len": 256, "k_max": 8,
                    "pad_id": 0, "sep_id": 3, "decide_id": 4,
                    "option_roles": ["x"]}
            data = self._write_meta_raw(Path(tmp), json.dumps(meta))
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(data)

    def test_role_image_non_string_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vocab = self._build_vocab(180, 8)
            roles = colab_run.derive_roles(vocab, 8)
            roles["role_image_sha256"] = 123  # wrong type, all else valid
            data = root / "data"
            data.mkdir()
            (data / "vocab.json").write_text(json.dumps(vocab))
            (data / "meta.json").write_text(json.dumps({
                "vocab_size": 180, "max_seq_len": 256, "k_max": 8, "pad_id": 0,
                "sep_id": roles["sep_id"], "decide_id": roles["decide_id"],
                "option_roles": roles}))
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(data))

    def test_role_image_missing_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vocab = self._build_vocab(180, 8)
            roles = colab_run.derive_roles(vocab, 8)
            del roles["role_image_sha256"]  # missing, all else valid
            data = root / "data"
            data.mkdir()
            (data / "vocab.json").write_text(json.dumps(vocab))
            (data / "meta.json").write_text(json.dumps({
                "vocab_size": 180, "max_seq_len": 256, "k_max": 8, "pad_id": 0,
                "sep_id": roles["sep_id"], "decide_id": roles["decide_id"],
                "option_roles": roles}))
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(data))

    def test_max_seq_len_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._meta_info(root, max_seq_len=65535)  # boundary passes
            self.assertEqual(mi["max_seq_len"], 65535)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(SystemExit):
                self._meta_info(root, max_seq_len=65536)  # model-init limit

    def test_k_max_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._meta_info(root, k_max=16)  # boundary passes
            self.assertEqual(mi["k_max"], 16)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(SystemExit):
                self._meta_info(root, k_max=17)  # model-init cap is 16

    def test_vocab_size_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            (data / "vocab.json").write_text(
                json.dumps({f"t{i}": i for i in range(179)}))  # 179 entries
            (data / "meta.json").write_text(json.dumps(
                {"vocab_size": 180, "max_seq_len": 256, "k_max": 8,
                 "pad_id": 0, "sep_id": 3, "decide_id": 4,
                 "option_roles": {"role_image_sha256": "a" * 64}}))
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(data))

    def test_vocab_root_list_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._write_meta_raw(
                Path(tmp),
                json.dumps({"vocab_size": 2, "max_seq_len": 256, "k_max": 8,
                            "pad_id": 0, "sep_id": 1, "decide_id": 1,
                            "option_roles": {"role_image_sha256": "a" * 64}}),
                vocab_obj=["a", "b"])
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(data)

    def test_vocab_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._write_meta_raw(
                Path(tmp),
                json.dumps({"vocab_size": 2, "max_seq_len": 256, "k_max": 8,
                            "pad_id": 0, "sep_id": 1, "decide_id": 1,
                            "option_roles": {"role_image_sha256": "a" * 64}}),
                vocab_obj={"a": 0, "b": 0})
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(data)

    def test_vocab_noncontiguous_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._write_meta_raw(
                Path(tmp),
                json.dumps({"vocab_size": 2, "max_seq_len": 256, "k_max": 8,
                            "pad_id": 0, "sep_id": 1, "decide_id": 1,
                            "option_roles": {"role_image_sha256": "a" * 64}}),
                vocab_obj={"a": 0, "b": 2})
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(data)

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._write_meta_raw(
                Path(tmp),
                '{"vocab_size": 180, "vocab_size": 181, "max_seq_len": 256,'
                ' "k_max": 8, "pad_id": 0, "sep_id": 3, "decide_id": 4,'
                ' "option_roles": {"role_image_sha256": "' + "a" * 64 + '"}}')
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(data)

    # --- vocab-derived role parity (lead 14:17:24Z residual + r2 finding 4) ---

    def test_derive_roles_roundtrip(self):
        vocab = self._build_vocab(64, 4)
        roles = colab_run.derive_roles(vocab, 4)
        colab_run.validate_roles(roles, 64, 4, roles["sep_id"], roles["decide_id"])
        self.assertEqual(roles["version"], 1)
        self.assertEqual(roles["vocab_size"], 64)
        self.assertEqual(len(roles["option_keyword_ids"]), 1)
        self.assertEqual(len(roles["colon_ids"]), 1)
        self.assertEqual(len(roles["option_number_ids"]), 4)
        self.assertTrue(roles["numeric_value_ids"])
        self.assertEqual(
            roles["role_image_sha256"],
            hashlib.sha256(colab_run.canonical_role_json(roles).encode("utf-8")).hexdigest())

    def test_derive_roles_missing_required_token_rejected(self):
        with self.assertRaises(SystemExit):
            colab_run.derive_roles({"a": 0, "b": 1}, 2)  # no [SEP] etc.

    def test_parse_roles_unknown_field_rejected(self):
        vocab = self._build_vocab(64, 4)
        roles = colab_run.derive_roles(vocab, 4)
        roles["unknown_field"] = 1  # lead repro: unknown_field accepted before
        with self.assertRaises(SystemExit):
            colab_run.parse_roles(roles)

    def test_parse_roles_missing_field_rejected(self):
        vocab = self._build_vocab(64, 4)
        roles = colab_run.derive_roles(vocab, 4)
        del roles["version"]
        with self.assertRaises(SystemExit):
            colab_run.parse_roles(roles)

    def test_parse_roles_option_number_ids_wrong_type_rejected(self):
        vocab = self._build_vocab(64, 4)
        roles = colab_run.derive_roles(vocab, 4)
        roles["option_number_ids"] = ["1"]  # lead repro: wrong type
        with self.assertRaises(SystemExit):
            colab_run.parse_roles(roles)

    def test_validate_roles_numeric_value_ids_empty_rejected(self):
        vocab = self._build_vocab(64, 4)
        roles = colab_run.derive_roles(vocab, 4)
        roles["numeric_value_ids"] = []  # lead repro: empty accepted before
        with self.assertRaises(SystemExit):
            colab_run.validate_roles(roles, 64, 4, roles["sep_id"], roles["decide_id"])

    def test_validate_roles_self_hash_mismatch_rejected(self):
        vocab = self._build_vocab(64, 4)
        roles = colab_run.derive_roles(vocab, 4)
        roles["role_image_sha256"] = "0" * 64  # tampered
        with self.assertRaises(SystemExit):
            colab_run.validate_roles(roles, 64, 4, roles["sep_id"], roles["decide_id"])

    def test_validate_roles_unsorted_numeric_ids_rejected(self):
        vocab = self._build_vocab(64, 4)
        roles = colab_run.derive_roles(vocab, 4)
        roles["numeric_value_ids"] = list(reversed(roles["numeric_value_ids"]))
        with self.assertRaises(SystemExit):
            colab_run.validate_roles(roles, 64, 4, roles["sep_id"], roles["decide_id"])

    def test_expect_same_mismatch_rejected(self):
        # Self-consistent roles (hash recomputed) that diverge from the
        # vocab-derived contract must fail the expect_same comparison.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            vocab = self._build_vocab(64, 4)
            (data / "vocab.json").write_text(json.dumps(vocab))
            roles = colab_run.derive_roles(vocab, 4)
            roles["option_keyword_ids"] = [vocab["[PAD]"]]  # diverge from derived
            roles["role_image_sha256"] = hashlib.sha256(
                colab_run.canonical_role_json(roles).encode("utf-8")).hexdigest()
            meta = {"vocab_size": 64, "max_seq_len": 256, "k_max": 4,
                    "pad_id": 0, "sep_id": roles["sep_id"],
                    "decide_id": roles["decide_id"], "option_roles": roles}
            (data / "meta.json").write_text(json.dumps(meta))
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(data))

    # --- numeric parser parity (lead 14:17:44Z repros) ---

    def test_int32_range_enforced(self):
        # Lead repro: num_train=2**40 was ACCEPTED locally while the remote
        # trainer's int32 parse rejects it. Range is now enforced on both sides.
        with self.assertRaises(SystemExit):
            colab_run._strict_int(2 ** 40, "num_train")
        with self.assertRaises(SystemExit):
            colab_run._strict_int(-(2 ** 31) - 1, "num_train")
        # Positive boundaries: int32 min/max accepted (remote parity).
        self.assertEqual(colab_run._strict_int(2 ** 31 - 1, "num_train"), 2 ** 31 - 1)
        self.assertEqual(colab_run._strict_int(-(2 ** 31), "num_train"), -(2 ** 31))
        # bool is not an int for the remote parse.
        with self.assertRaises(SystemExit):
            colab_run._strict_int(True, "num_train")

    def test_integral_float_accepted_nonintegral_rejected(self):
        # Lead repro: vocab_size=180.0 / num_val=5000.0 were REJECTED locally
        # while the remote strict_int accepts integral NUM. Now accepted as ints.
        self.assertEqual(colab_run._strict_int(180.0, "vocab_size"), 180)
        self.assertEqual(colab_run._strict_int(5000.0, "num_val"), 5000)
        self.assertIsInstance(colab_run._strict_int(180.0, "vocab_size"), int)
        with self.assertRaises(SystemExit):
            colab_run._strict_int(180.5, "vocab_size")

    def test_nan_infinity_rejected_by_parse_constant(self):
        # Lead repro: unknown-field NaN was ACCEPTED locally while remote JSON
        # rejects it. parse_constant now fails closed on both json.loads calls.
        for bad in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(constant=bad):
                with self.assertRaises(SystemExit):
                    json.loads('{"num_val": %s}' % bad,
                               parse_constant=colab_run._reject_json_constant)

    def test_integral_float_meta_fields_end_to_end(self):
        # Full loader path: integral-float meta fields accepted end-to-end
        # (remote parity) and normalized to ints for downstream validation.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            vocab = self._build_vocab(180, 8)
            (data / "vocab.json").write_text(json.dumps(vocab))
            roles = colab_run.derive_roles(vocab, 8)
            meta = {"vocab_size": 180.0, "max_seq_len": 256.0, "k_max": 8.0,
                    "pad_id": 0.0, "sep_id": float(roles["sep_id"]),
                    "decide_id": float(roles["decide_id"]), "num_val": 5000.0,
                    "option_roles": roles}
            (data / "meta.json").write_text(json.dumps(meta))
            mi = colab_run.load_and_validate_meta(str(data))  # must not raise
            self.assertEqual(mi["vocab_size"], 180)
            self.assertIsInstance(mi["vocab_size"], int)
            self.assertEqual(mi["k_max"], 8)

    def test_nan_meta_field_end_to_end_rejected(self):
        # NaN anywhere in meta.json fails closed during parse, before any
        # field validation (remote JSON parity).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            vocab = self._build_vocab(180, 8)
            (data / "vocab.json").write_text(json.dumps(vocab))
            roles = colab_run.derive_roles(vocab, 8)
            meta_text = ('{"vocab_size": 180, "max_seq_len": 256, "k_max": NaN, '
                         '"pad_id": 0, "sep_id": %d, "decide_id": %d, '
                         '"option_roles": %s}'
                         % (roles["sep_id"], roles["decide_id"], json.dumps(roles)))
            (data / "meta.json").write_text(meta_text)
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(data))


    # --- option_roles null vs absent (reviewer-od 525db48 review corner D) ---

    def test_explicit_null_option_roles_rejected_not_legacy(self):
        # Remote member() (option_roles.h:188-196) returns the null-valued key,
        # so a present null routes to parse_roles, which fails non-objects
        # (:534). Old local code used meta.get("option_roles") and conflated
        # explicit null with absence: pinned-V162 meta with "option_roles":
        # null was ACCEPTED as legacy_pinned (fail-open, demonstrated by
        # reviewer-od with the compiled C++ harness: remote rc=1, local accept).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._legacy_meta_info(root)  # pinned vocab + roles-absent meta OK
            data = root / "data"
            meta = json.loads((data / "meta.json").read_text())
            meta["option_roles"] = None  # explicit JSON null
            (data / "meta.json").write_text(json.dumps(meta))
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(data))

    def test_absent_option_roles_legacy_path_preserved(self):
        # Regression: true key absence still takes the pinned legacy path.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mi = self._legacy_meta_info(root)  # validates; no raise
            self.assertTrue(mi["legacy_pinned"])

    def test_non_object_option_roles_rejected_cleanly(self):
        # Present-but-non-object values route to parse_roles' object check:
        # clean SystemExit (no traceback), mirroring remote option_roles.h:534.
        for bad in (None, [], "x", 7):
            with self.subTest(bad=bad):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    data = root / "data"
                    data.mkdir()
                    vocab = self._build_vocab(180, 8)
                    (data / "vocab.json").write_text(json.dumps(vocab))
                    roles = colab_run.derive_roles(vocab, 8)
                    meta = {"vocab_size": 180, "max_seq_len": 256, "k_max": 8,
                            "pad_id": 0, "sep_id": roles["sep_id"],
                            "decide_id": roles["decide_id"],
                            "option_roles": bad}
                    (data / "meta.json").write_text(json.dumps(meta))
                    with self.assertRaises(SystemExit):
                        colab_run.load_and_validate_meta(str(data))


    # --- case-insensitive root key aliases (reviewer-od 525db48 review corner E) ---

    _GET_INT_FIELDS = {"vocab_size", "max_seq_len", "k_max", "num_train",
                       "num_val", "cls_id", "sep_id", "decide_id", "pad_id",
                       "unk_id", "cls_token", "sep_token", "decide_token",
                       "pad_token", "unk_token", "cls", "sep", "decide",
                       "pad", "unk"}

    def _roles_present_meta(self, root, transform=None, extra=None,
                            vocab_size=180, k_max=8):
        """Valid roles-present meta; transform renames keys (applied only to
        get_int-read fields unless the caller says otherwise); extra adds or
        overrides entries."""
        data = root / "data"
        data.mkdir(parents=True, exist_ok=True)
        vocab = self._build_vocab(vocab_size, k_max)
        (data / "vocab.json").write_text(json.dumps(vocab))
        roles = colab_run.derive_roles(vocab, k_max)
        meta = {"vocab_size": vocab_size, "max_seq_len": 256, "k_max": k_max,
                "pad_id": 0, "sep_id": roles["sep_id"],
                "decide_id": roles["decide_id"], "option_roles": roles}
        if extra:
            meta.update(extra)
        if transform:
            meta = {transform(k) if k in self._GET_INT_FIELDS else k: v
                    for k, v in meta.items()}
        (data / "meta.json").write_text(json.dumps(meta))
        return meta

    def test_uppercase_get_int_keys_accepted(self):
        # Remote get_int lowercases root keys (common.h:336-366): "VOCAB_SIZE"
        # satisfies vocab_size. Old local exact-case _get_int falsely rejected
        # (safe direction; reviewer-od demonstrated rc=0 on compiled C++).
        # option_roles stays exact-case remotely (member :188-196), so only
        # the get_int fields are uppercased here.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._roles_present_meta(root, transform=str.upper)
            mi = colab_run.load_and_validate_meta(str(root / "data"))  # no raise
            self.assertEqual(mi["vocab_size"], 180)
            self.assertEqual(mi["sep_id"], 3)

    def test_mixed_case_alias_accepted(self):
        # "Sep_Token" lowercases to the sep_token alias of the sep_id field.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._roles_present_meta(
                root, transform=lambda k: "Sep_Token" if k == "sep_id" else k)
            mi = colab_run.load_and_validate_meta(str(root / "data"))  # no raise
            self.assertEqual(mi["sep_id"], 3)

    def test_case_variant_duplicate_key_rejected(self):
        # Remote get_int throws on a second key lowercasing to a matched alias
        # (pointer-based: even a null first value counts). Old local took the
        # exact-case key silently and ignored the variant (fail-open pin).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._roles_present_meta(root, extra={"VOCAB_SIZE": 180})
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(root / "data"))

    def test_alias_duplicate_key_rejected(self):
        # "sep_token" + "sep_id" are two aliases of the same field: remote
        # throws duplicate 'sep_token'; old local returned the first alias.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._roles_present_meta(root, extra={"sep_token": 3})
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(root / "data"))

    def test_reviewer_od_case_variant_dup_repros(self):
        # reviewer-od 14:35:48Z battery, exact repros (upgrades minor E to a
        # fail-open facet): remote get_int throws "duplicate key 'sep_token'"
        # / "'num_train'" on case-variant alias collisions; 525db48 local
        # silently ignored the variant key (ACCEPT). Closed by the ci
        # _get_int mirror (common.h:336-366).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._roles_present_meta(
                root, transform=lambda k: "sep_token" if k == "sep_id" else k,
                extra={"SEP_TOKEN": 4})
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(root / "data"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._roles_present_meta(
                root, extra={"num_train": 5000, "NUM_TRAIN": 6000})
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(root / "data"))

    def test_uppercase_optional_field_bad_value_rejected(self):
        # "NUM_VAL": "abc" ci-matches num_val remotely and fails strict_int;
        # old local never matched the uppercase key and silently defaulted
        # (fail-open on malformed optional fields).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._roles_present_meta(root, extra={"NUM_VAL": "abc"})
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(root / "data"))

    def test_uppercase_option_roles_still_exact_case(self):
        # Remote member() is exact-case: "OPTION_ROLES" does NOT satisfy
        # option_roles, so the meta takes the roles-absent legacy path and
        # fails on a non-pinned vocab. Guards against over-mirroring the
        # case-insensitive lookup onto option_roles.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir(parents=True, exist_ok=True)
            vocab = self._build_vocab(180, 8)
            (data / "vocab.json").write_text(json.dumps(vocab))
            roles = colab_run.derive_roles(vocab, 8)
            meta = {"vocab_size": 180, "max_seq_len": 256, "k_max": 8,
                    "pad_id": 0, "sep_id": roles["sep_id"],
                    "decide_id": roles["decide_id"],
                    "OPTION_ROLES": roles}  # uppercased: exact-case miss
            (data / "meta.json").write_text(json.dumps(meta))
            with self.assertRaises(SystemExit):
                colab_run.load_and_validate_meta(str(data))


if __name__ == "__main__":
    unittest.main()
