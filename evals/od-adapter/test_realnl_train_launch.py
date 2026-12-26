#!/usr/bin/env python3
"""
evals/od-adapter/test_realnl_train_launch.py — synthetic-only launch-path tests
for the real-NL training seat (Gem4, external-vocab V=16,384, T=1024, K<=8,
batch 1, seed 42, no P1 truncation).

Proves, with no GPU, no nvcc, no real OD/external data, and no pool state
outside temp copies:

  1. Fixture shape (synthetic_realnl_train_fixture.py output):
     T=1024 with zero truncation, [DECIDE] at len-1, PAD-right, K in [1,8],
     exact byte-level targets (sum 1 over first K, zero beyond), outcomes in
     [0,K), a train-only expanded vocab at exactly V=16,384 (zero [UNK] in
     train valid regions, val-only tokens -> [UNK]), role/vocab metadata that
     passes format.validate_metadata, and aggregate-only format reports.
  2. The REAL src/train.cpp driver main on host (realnl_train_host_driver.cpp,
     FakeModel + host param_init::compute_layout): the strict smoke argv passes
     end-to-end, --batch-size 1 / --seq-len 1024 / --seed 42 reach the model
     interface unchanged, num_params == 920704 + 128*V = 3,017,856 at V=16384,
     and every strict fail-closed path (T above meta, overlong rows at smaller
     T, missing [DECIDE], dataset/meta width mismatch, len above width) rejects
     BEFORE model init.
  3. colab_run.py / modal_run.py forward --batch-size 1 --seq-len 1024
     --strict-seq-len to ./build/train unchanged (flag absent by default), the
     colab tarball carries every required top-level data file, a fully mocked
     colab main() emits a runner whose RUN_CMD is the exact smoke invocation,
     and --checkpoint-out downloads the remote checkpoint with size+sha256
     verification BEFORE the session stop (order, mismatch, missing-marker,
     download-failure, and failed-run paths all mocked).
  4. pool.py submit -> run_job forwards the same --extra args (including
     --checkpoint-out for the pilot) into the colab_run.py command line
     (mocked subprocess; hermetic pool copy).

Run from the repo root:
    python3 -m unittest evals.od-adapter.test_realnl_train_launch -v
    # or: python3 evals/od-adapter/test_realnl_train_launch.py
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import format as fmt  # noqa: E402
import synthetic_realnl_train_fixture as fixture_mod  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DRIVER_CPP = Path(__file__).with_name("realnl_train_host_driver.cpp")

PAD_ID, UNK_ID, CLS_ID, SEP_ID, DECIDE_ID = 0, 1, 2, 3, 4
VOCAB_TARGET = 16384
MAX_SEQ_LEN = 1024
K_MAX = 8
EXPECTED_PARAMS = 920704 + 128 * VOCAB_TARGET   # lead formula: 3,017,856

REQUIRED_DATA_FILES = {"meta.json", "vocab.json"} | {
    f"{split}_{field}.bin"
    for split in ("train", "val")
    for field in ("tokens", "len", "k", "target", "outcome")
}

SMOKE_EXTRA = ("--batch-size 1 --seq-len 1024 --strict-seq-len "
               "--max-steps 64 --seed 42")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_uint16s(path: Path) -> list[int]:
    raw = path.read_bytes()
    return list(struct.unpack(f"<{len(raw) // 2}H", raw))


def read_int32s(path: Path) -> list[int]:
    raw = path.read_bytes()
    return list(struct.unpack(f"<{len(raw) // 4}i", raw))


def read_float32s(path: Path) -> list[float]:
    raw = path.read_bytes()
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def parse_train_flags(train_argv: list[str]) -> dict:
    """Parse ./build/train argv into {flag: value-or-True} (value-less flags
    like --strict-seq-len map to True)."""
    flags = {}
    i = 1  # skip the ./build/train binary token
    while i < len(train_argv):
        tok = train_argv[i]
        if tok.startswith("--"):
            if i + 1 < len(train_argv) and not train_argv[i + 1].startswith("--"):
                flags[tok] = train_argv[i + 1]
                i += 2
            else:
                flags[tok] = True
                i += 1
        else:
            i += 1
    return flags


class FixtureMixin:
    """Builds the synthetic V=16384/T=1024 fixture once per test class."""

    @classmethod
    def build_fixture(cls, root: Path) -> dict:
        data = root / "data"
        summary = fixture_mod.build_fixture(data)
        cls.data = data
        cls.summary = summary
        return summary


class TestFixtureShape(FixtureMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="realnl-fixture-")
        cls.root = Path(cls._tmp.name)
        cls.build_fixture(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_meta_contract(self):
        meta = json.loads((self.data / "meta.json").read_text())
        self.assertEqual(meta["vocab_size"], VOCAB_TARGET)
        self.assertEqual(meta["max_seq_len"], MAX_SEQ_LEN)
        self.assertEqual(meta["k_max"], K_MAX)
        self.assertEqual(meta["pad_id"], PAD_ID)
        self.assertEqual(meta["unk_id"], UNK_ID)
        self.assertEqual(meta["cls_id"], CLS_ID)
        self.assertEqual(meta["sep_id"], SEP_ID)
        self.assertEqual(meta["decide_id"], DECIDE_ID)
        self.assertEqual(meta["num_train"], 20)
        self.assertEqual(meta["num_val"], 8)
        self.assertIn("option_roles", meta)
        vocab = fmt.load_vocab_json(self.data / "vocab.json")
        self.assertTrue(fmt.validate_metadata(meta, vocab))

    def test_vocab_exact_and_train_only(self):
        vocab = fmt.load_vocab_json(self.data / "vocab.json")
        self.assertEqual(len(vocab), VOCAB_TARGET)
        # Rebuild the expected vocab from TRAIN counts only via the same
        # preserve-append contract; it must match the fixture byte-for-byte
        # in mapping (proves train-only, deterministic expansion).
        train_counts = fixture_mod._counts(self.summary["train_items"])
        base = {t: i for i, t in enumerate(fmt.SPECIAL_TOKENS)}
        expected = fmt.expand_vocab(base, dict(train_counts), VOCAB_TARGET)
        expected = fmt.complete_option_roles_vocab(expected)
        self.assertEqual(expected, vocab)
        # Val-only synthetic tokens are absent from the vocab...
        val_counts = fixture_mod._counts(self.summary["val_items"])
        val_only = {t for t in val_counts if t not in vocab}
        self.assertGreater(len(val_only), 0)
        self.assertEqual(len(val_only), self.summary["val_only_unique_tokens"])
        # ...and map to [UNK]=1 in val valid regions, while train valid
        # regions contain zero [UNK] (full train coverage).
        for split, expect_unk in (("train", 0), ("val", None)):
            tokens = read_uint16s(self.data / f"{split}_tokens.bin")
            lens = read_int32s(self.data / f"{split}_len.bin")
            unk = sum(1 for i, ln in enumerate(lens)
                      for t in tokens[i * MAX_SEQ_LEN: i * MAX_SEQ_LEN + ln]
                      if t == UNK_ID)
            if expect_unk is not None:
                self.assertEqual(unk, expect_unk, f"{split} [UNK] count")
            else:
                self.assertGreater(unk, 0, "val must exercise [UNK] OOV mapping")

    def test_binary_shapes_and_strict_no_truncation(self):
        for split, n in (("train", 20), ("val", 8)):
            tokens = read_uint16s(self.data / f"{split}_tokens.bin")
            lens = read_int32s(self.data / f"{split}_len.bin")
            ks = read_int32s(self.data / f"{split}_k.bin")
            targets = read_float32s(self.data / f"{split}_target.bin")
            outcomes = read_int32s(self.data / f"{split}_outcome.bin")
            self.assertEqual(len(tokens), n * MAX_SEQ_LEN)
            self.assertEqual(len(lens), n)
            self.assertEqual(len(ks), n)
            self.assertEqual(len(targets), n * K_MAX)
            self.assertEqual(len(outcomes), n)
            for i in range(n):
                ln, k = lens[i], ks[i]
                self.assertGreaterEqual(ln, 1)
                self.assertLessEqual(ln, MAX_SEQ_LEN)      # no truncation
                self.assertGreaterEqual(k, 1)
                self.assertLessEqual(k, K_MAX)             # K <= 8
                row = tokens[i * MAX_SEQ_LEN:(i + 1) * MAX_SEQ_LEN]
                self.assertEqual(row[ln - 1], DECIDE_ID)   # [DECIDE] at len-1
                self.assertTrue(all(t == PAD_ID for t in row[ln:]))  # PAD-right
                trow = targets[i * K_MAX:(i + 1) * K_MAX]
                self.assertAlmostEqual(sum(trow[:k]), 1.0, places=6)
                self.assertTrue(all(v == 0.0 for v in trow[k:]))
                self.assertGreaterEqual(outcomes[i], 0)
                self.assertLess(outcomes[i], k)
        # Some rows exceed 512 so the strict overlong pre-flight is
        # exercisable at smaller T; none exceed 1024.
        all_lens = (read_int32s(self.data / "train_len.bin")
                    + read_int32s(self.data / "val_len.bin"))
        self.assertGreater(max(all_lens), 512)
        self.assertLessEqual(max(all_lens), MAX_SEQ_LEN)
        self.assertIn(8, set(read_int32s(self.data / "train_k.bin")))

    def test_exact_targets_byte_exact(self):
        for split in ("train", "val"):
            raw = (self.data / f"{split}_target.bin").read_bytes()
            ks = read_int32s(self.data / f"{split}_k.bin")
            intended = self.summary["intended_targets"][split]
            self.assertEqual(len(raw), len(intended) * K_MAX * 4)
            for i, row in enumerate(intended):
                k = ks[i]
                self.assertEqual(len(row), k)
                expected = struct.pack(f"<{k}f", *row) + b"\x00" * (4 * (K_MAX - k))
                self.assertEqual(raw[i * K_MAX * 4:(i + 1) * K_MAX * 4], expected,
                                 f"{split} row {i} target bytes differ")

    def test_format_report_aggregate_only(self):
        report = json.loads((self.data / "format_report.json").read_text())
        self.assertTrue(report["aggregate_only"])
        self.assertFalse(report["raw_text_or_ids_emitted"])
        self.assertEqual(report["output_vocab_size"], VOCAB_TARGET)
        for split in ("train", "val"):
            rep = report["splits"][split]
            self.assertEqual(rep["rows_truncated"], 0)        # no P1 used
            self.assertEqual(rep["state_tokens_dropped"], 0)
            self.assertIsNone(rep["truncation_policy"])
            self.assertEqual(rep["infeasible_rows"], 0)
            self.assertGreater(rep["verbatim_rows_validated"], 0)

    def test_overlong_item_fails_before_output(self):
        vocab = self.summary["vocab"]
        huge_state = " ".join(f"zx{i}" for i in range(3000))
        item = fixture_mod._choice_item("syn-overlong", huge_state, 4, 0)
        with self.assertRaises(ValueError):
            fmt.format_a1_tokens(item, vocab, MAX_SEQ_LEN)  # no P1: hard error
        out = self.root / "overlong-out"
        with self.assertRaises(ValueError):
            fmt.build_split([item], vocab, MAX_SEQ_LEN, "train", out,
                            validate_k_bounds=True, validate_verbatim=True)
        self.assertEqual(list(out.iterdir()), [])  # fail-closed: nothing written


@unittest.skipUnless(shutil.which("g++"), "g++ not available")
class TestHostTrainDriver(FixtureMixin, unittest.TestCase):
    """Runs the real src/train.cpp main on host against the fixture."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="realnl-driver-")
        cls.root = Path(cls._tmp.name)
        cls.build_fixture(cls.root)
        cls.build = cls.root / "build"
        cls.build.mkdir()
        cls.driver = cls.build / "realnl_train_host_driver"
        comp = subprocess.run(
            [shutil.which("g++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-I", str(REPO), str(DRIVER_CPP), "-o", str(cls.driver)],
            capture_output=True, text=True, timeout=300)
        if comp.returncode != 0:
            raise RuntimeError(comp.stdout + comp.stderr)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def run_driver(self, *args, data=None):
        return subprocess.run(
            [str(self.driver), "--data", str(data or self.data), *map(str, args)],
            capture_output=True, text=True, timeout=120)

    def copy_fixture(self, name):
        target = self.root / name
        shutil.copytree(self.data, target)
        return target

    def test_smoke_shape_passes_host_driver(self):
        ckpt = self.root / "checkpoint.bin"
        r = self.run_driver("--time-budget", 60, "--max-steps", 4,
                            "--batch-size", 1, "--seq-len", MAX_SEQ_LEN,
                            "--strict-seq-len", "--seed", 42,
                            "--output", ckpt)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout
        self.assertIn("meta: vocab_size=16384 max_seq_len=1024 k_max=8 pad=0 "
                      "decide=4 cls=2 sep=3 unk=1 num_train=20 num_val=8", out)
        self.assertIn("loaded: 20 train examples, 8 val examples, "
                      "max_seq_len=1024 k_max=8", out)
        self.assertIn(f"FAKE_MODEL_INIT vocab=16384 max_seq_len=1024 k_max=8 "
                      f"params={EXPECTED_PARAMS} seed=42", out)
        self.assertEqual(EXPECTED_PARAMS, 3017856)  # 920704 + 128*16384
        self.assertIn(f"params={EXPECTED_PARAMS}", out)
        # batch-1 / T-1024 forwarding into the model interface, 4 steps
        self.assertEqual(out.count("FAKE_TRAIN_BATCH batch=1 seq_len=1024"), 4)
        self.assertRegex(out, r"num_steps:\s+4\b")
        self.assertRegex(out, r"seed:\s+42\b")
        self.assertRegex(out, r"role_image_sha256: [0-9a-f]{64}")
        self.assertRegex(out, r"vocab_sha256: [0-9a-f]{64}")
        self.assertRegex(out, r"val_nll:\s+[\d.]+")
        self.assertIn("saved checkpoint to", out)
        self.assertTrue(ckpt.exists())
        self.assertNotIn("lr_schedule:", out)
        self.assertNotIn("val_step ", out)
        self.assertNotIn("loaded_best_checkpoint", out)

    def test_schedule_and_best_checkpoint_restore(self):
        best = self.root / "best.bin"
        final = self.root / "final.bin"
        r = self.run_driver("--time-budget", 60, "--max-steps", 4,
                            "--batch-size", 1, "--seq-len", MAX_SEQ_LEN,
                            "--strict-seq-len", "--seed", 42,
                            "--eval-every", 2, "--eval-batches", 1,
                            "--val-every", 2, "--val-batches", 1,
                            "--best-output", best, "--output", final,
                            "--lr-final", 0.00003,
                            "--muon-lr-final", 0.000125, "--lr-warmup", 1)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout
        self.assertIn("lr_schedule:", out)
        self.assertEqual(out.count("val_step "), 2)
        self.assertIn("best_checkpoint step=2", out)
        self.assertIn("loaded_best_checkpoint step=2", out)
        self.assertIn("lr_step 4:", out)
        self.assertIn("muon_lr=0.000125", out)
        self.assertRegex(out, r"best_step:\s+2\b")
        best_nll = float(re.search(r"best_val_nll:\s+([\d.]+)", out).group(1))
        final_nll = float(re.search(r"val_nll:\s+([\d.]+)", out).group(1))
        self.assertEqual(final_nll, best_nll)
        self.assertTrue(best.is_file() and best.stat().st_size > 0)
        self.assertTrue(final.is_file() and final.stat().st_size > 0)

    def test_batch_size_forwarding_is_real(self):
        r = self.run_driver("--time-budget", 60, "--max-steps", 2,
                            "--batch-size", 2, "--seq-len", MAX_SEQ_LEN,
                            "--strict-seq-len", "--seed", 42,
                            "--output", self.root / "ckpt-b2.bin")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.count("FAKE_TRAIN_BATCH batch=2 seq_len=1024"), 2)

    def test_vram_sample_steps_flag_reports_max_over_time(self):
        """pod-d448-l4 v2 GO: opt-in per-step VRAM sampling + finiteness gate."""
        r = self.run_driver("--time-budget", 60, "--max-steps", 4,
                            "--batch-size", 1, "--seq-len", MAX_SEQ_LEN,
                            "--strict-seq-len", "--seed", 42,
                            "--vram-sample-steps",
                            "--output", self.root / "ckpt-vram.bin")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout
        # One cudaMemGetInfo sample per optimizer step (FakeModel reports 0.0).
        self.assertRegex(out, r"step_vram_samples:\s+4\b")
        self.assertRegex(out, r"step_sampled_max_vram_mb:\s+0\.0\b")
        self.assertIn("finite_metrics_check: PASS", out)
        # Legacy end-of-run snapshot line is preserved unchanged.
        self.assertRegex(out, r"peak_vram_mb:\s+0\.0\b")
        self.assertRegex(out, r"num_steps:\s+4\b")

    def test_vram_sample_steps_default_off_preserves_output(self):
        """Default-off preservation: no new lines and no behavior change."""
        r = self.run_driver("--time-budget", 60, "--max-steps", 4,
                            "--batch-size", 1, "--seq-len", MAX_SEQ_LEN,
                            "--strict-seq-len", "--seed", 42,
                            "--output", self.root / "ckpt-vram-default.bin")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("step_vram_samples", r.stdout)
        self.assertNotIn("step_sampled_max_vram_mb", r.stdout)
        self.assertNotIn("finite_metrics_check", r.stdout)

    def test_nonstrict_default_path_unchanged(self):
        r = self.run_driver("--time-budget", 60, "--max-steps", 2,
                            "--batch-size", 1, "--seq-len", MAX_SEQ_LEN,
                            "--seed", 42, "--output", self.root / "ckpt-ns.bin")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("FAKE_MODEL_INIT", r.stdout)

    def test_strict_rejects_seq_len_above_meta(self):
        r = self.run_driver("--time-budget", 60, "--max-steps", 2,
                            "--batch-size", 1, "--seq-len", 2048,
                            "--strict-seq-len", "--seed", 42)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("exceeds meta.max_seq_len=1024", r.stderr)
        self.assertNotIn("FAKE_MODEL_INIT", r.stdout)

    def test_strict_overlong_preflight_at_smaller_t(self):
        r = self.run_driver("--time-budget", 60, "--max-steps", 2,
                            "--batch-size", 1, "--seq-len", 512,
                            "--strict-seq-len", "--seed", 42)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("would truncate", r.stderr)
        self.assertNotIn("FAKE_MODEL_INIT", r.stdout)

    def test_strict_missing_decide_rejected(self):
        changed = self.copy_fixture("missing-decide")
        len_path = changed / "val_len.bin"
        valid_len = read_int32s(len_path)[0]
        token_path = changed / "val_tokens.bin"
        tokens = read_uint16s(token_path)
        tokens[valid_len - 1] = PAD_ID
        token_path.write_bytes(struct.pack(f"<{len(tokens)}H", *tokens))
        r = self.run_driver("--time-budget", 60, "--max-steps", 2,
                            "--batch-size", 1, "--seq-len", MAX_SEQ_LEN,
                            "--strict-seq-len", "--seed", 42, data=changed)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("without [DECIDE]", r.stderr)
        self.assertNotIn("FAKE_MODEL_INIT", r.stdout)

    def test_dataset_meta_width_mismatch_rejected(self):
        changed = self.copy_fixture("width-mismatch")
        meta_path = changed / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["max_seq_len"] = 2048
        meta_path.write_text(json.dumps(meta, indent=2))
        r = self.run_driver("--time-budget", 60, "--max-steps", 2,
                            "--batch-size", 1, "--seq-len", MAX_SEQ_LEN,
                            "--strict-seq-len", "--seed", 42, data=changed)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("dataset/meta max_seq_len mismatch", r.stderr)
        self.assertNotIn("FAKE_MODEL_INIT", r.stdout)

    def test_len_above_width_fails_load(self):
        changed = self.copy_fixture("len-overflow")
        len_path = changed / "train_len.bin"
        lens = read_int32s(len_path)
        lens[0] = MAX_SEQ_LEN + 1
        len_path.write_bytes(struct.pack(f"<{len(lens)}i", *lens))
        r = self.run_driver("--time-budget", 60, "--max-steps", 2,
                            "--batch-size", 1, "--seq-len", MAX_SEQ_LEN,
                            "--strict-seq-len", "--seed", 42, data=changed)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("out of range", r.stderr)
        self.assertNotIn("FAKE_MODEL_INIT", r.stdout)


class RunnerCopyMixin:
    """Hermetic temp copy of a runner module (REPO_ROOT points at the copy)."""

    RUNNER = ""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="realnl-runner-")
        self.tmp = Path(self._tmp.name)
        shutil.copy(REPO / self.RUNNER, self.tmp / self.RUNNER)
        self.mod = load_module(self.RUNNER.replace(".", "_") + "_under_test",
                               self.tmp / self.RUNNER)

    def tearDown(self):
        self._tmp.cleanup()


class TestColabLaunchPath(RunnerCopyMixin, unittest.TestCase):
    RUNNER = "colab_run.py"

    def setUp(self):
        super().setUp()
        # Actual-shape data dir inside the hermetic repo root.
        fixture_mod.build_fixture(self.tmp / "data")
        for rel in self.mod.FILE_PATHS:
            src = REPO / rel
            if src.is_file():
                dst = self.tmp / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, dst)

    def parse(self, *argv):
        p = self.mod.build_parser()
        args = p.parse_args(list(argv))
        self.mod.validate_args(p, args)
        return args

    def test_strict_flag_forwarded_to_train_command(self):
        args = self.parse("--gpu", "T4", "--time-budget", "600",
                          "--max-steps", "64", "--batch-size", "1",
                          "--seq-len", "1024", "--strict-seq-len", "--seed", "42")
        cmd = self.mod.build_run_command(args)
        self.assertEqual(cmd.count("--strict-seq-len"), 1)
        self.assertIn("--batch-size 1 --seq-len 1024", cmd)
        self.assertIn("--max-steps 64", cmd)
        self.assertIn("--seed 42", cmd)
        self.assertIn("--time-budget 600.0", cmd)
        # The train invocation itself carries the flags as standalone tokens.
        train_argv = shlex.split(cmd.split("&& ")[-1])
        flags = parse_train_flags(train_argv)
        self.assertIs(flags.get("--strict-seq-len"), True)
        self.assertEqual(flags.get("--batch-size"), "1")
        self.assertEqual(flags.get("--seq-len"), "1024")
        self.assertEqual(flags.get("--max-steps"), "64")
        self.assertEqual(flags.get("--seed"), "42")
        # Default (flag absent) is unchanged.
        args2 = self.parse("--gpu", "T4", "--time-budget", "600",
                           "--max-steps", "64", "--batch-size", "1",
                           "--seq-len", "1024", "--seed", "42")
        self.assertNotIn("--strict-seq-len", self.mod.build_run_command(args2))

    def test_tarball_contains_every_required_data_file(self):
        dest = self.tmp / "repo.tar.gz"
        self.mod.make_tarball(str(dest))
        with tarfile.open(dest) as tar:
            names = set(tar.getnames())
        required = {f"data/{f}" for f in REQUIRED_DATA_FILES}
        missing = required - names
        self.assertEqual(missing, set(), f"tarball missing {missing}")
        self.assertIn("data/format_report.json", names)
        for rel in self.mod.FILE_PATHS:
            self.assertIn(rel, names, f"tarball missing {rel}")
        for name in names:
            self.assertTrue(name in self.mod.FILE_PATHS or name.startswith("data/"),
                            f"unexpected tarball member {name}")

    def test_mocked_main_emits_exact_smoke_runner(self):
        calls = []
        captured = {}

        class _Resp:
            returncode = 0
            stdout = "ok"
            stderr = ""

        def fake_run_colab(auth, args, timeout=120):
            calls.append(list(args))
            if args[0] == "upload":
                with tarfile.open(args[3]) as tar:
                    captured["tar_names"] = set(tar.getnames())
            if args[0] == "exec":
                runner_path = args[args.index("-f") + 1]
                captured["runner"] = Path(runner_path).read_text()
            return _Resp()

        argv = ["colab_run.py", "--gpu", "T4", "--session", "smoke-test",
                "--time-budget", "600", "--max-steps", "64", "--batch-size", "1",
                "--seq-len", "1024", "--strict-seq-len", "--seed", "42"]
        with mock.patch.object(self.mod, "run_colab", fake_run_colab), \
                mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                self.mod.main()
        self.assertEqual(cm.exception.code, 0)

        # Session reuse -> upload -> exec -> stop, in order.
        self.assertEqual(calls[0], ["status", "-s", "smoke-test"])
        self.assertEqual(calls[1][0], "upload")
        self.assertEqual(calls[2][0], "exec")
        self.assertEqual(calls[3], ["stop", "-s", "smoke-test"])
        self.assertEqual(len(calls), 4)  # no download without --checkpoint-out

        # The uploaded tarball carried every required top-level data file.
        required = {f"data/{f}" for f in REQUIRED_DATA_FILES}
        self.assertEqual(required - captured["tar_names"], set())

        # The remote runner's RUN_CMD is the exact actual-shape smoke invocation.
        runner = captured["runner"]
        compile(runner, "colab_runner.py", "exec")  # valid Python
        self.assertIn("./build/train --data data --time-budget 600.0 "
                      "--batch-size 1 --seq-len 1024", runner)
        self.assertEqual(runner.count("--strict-seq-len"), 1)
        self.assertIn("--max-steps 64", runner)
        self.assertIn("--seed 42", runner)
        self.assertIn("--output checkpoint.bin", runner)
        self.assertIn("WANT_CHECKPOINT = False", runner)  # retention off by default

    # --- checkpoint retention (--checkpoint-out) ----------------------------

    def _fake_colab(self, calls, captured, exec_stdout="", exec_rc=0,
                    download_content=None, download_rc=0):
        """Fake run_colab; a successful download writes download_content locally."""
        class _Resp:
            def __init__(self, returncode, stdout="", stderr=""):
                self.returncode = returncode
                self.stdout = stdout
                self.stderr = stderr

        def fake(auth, args, timeout=120):
            calls.append(list(args))
            if args[0] == "upload":
                with tarfile.open(args[3]) as tar:
                    captured["tar_names"] = set(tar.getnames())
            elif args[0] == "exec":
                runner_path = args[args.index("-f") + 1]
                captured["runner"] = Path(runner_path).read_text()
                return _Resp(exec_rc, exec_stdout)
            elif args[0] == "download":
                if download_rc == 0 and download_content is not None:
                    Path(args[4]).write_bytes(download_content)
                return _Resp(download_rc, "downloaded", "dl failed")
            return _Resp(0, "ok")
        return fake

    def _run_main(self, argv, fake):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(self.mod, "run_colab", fake), \
                mock.patch.object(sys, "argv", ["colab_run.py"] + argv), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as cm:
                self.mod.main()
        return cm.exception.code, out.getvalue(), err.getvalue()

    def test_checkpoint_out_flag_and_validation(self):
        p = self.mod.build_parser()
        args = p.parse_args(["--gpu", "T4", "--time-budget", "600",
                             "--checkpoint-out", "ck.bin"])
        self.mod.validate_args(p, args)
        self.assertEqual(args.checkpoint_out, "ck.bin")
        # Local-side flag: never forwarded into the remote train command.
        self.assertNotIn("--checkpoint-out", self.mod.build_run_command(args))
        args2 = p.parse_args(["--gpu", "T4", "--time-budget", "600"])
        self.mod.validate_args(p, args2)
        self.assertIsNone(args2.checkpoint_out)
        # --build-only produces no checkpoint: fail fast.
        args3 = p.parse_args(["--build-only", "--checkpoint-out", "ck.bin"])
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.mod.validate_args(p, args3)

    def test_runner_template_checkpoint_markers(self):
        base = self.mod.RUNNER_TEMPLATE.format(
            workdir="/content/x", tarball="/content/x.tar.gz", run_cmd="true")
        # format() alone still compiles (the placeholder is a plain name) —
        # the pre-existing template contract used by tools/test_active_path.py.
        compile(base, "runner_base.py", "exec")
        on = base.replace("__WANT_CHECKPOINT__", "True")
        compile(on, "runner_on.py", "exec")
        self.assertIn("WANT_CHECKPOINT = True", on)
        self.assertIn("if WANT_CHECKPOINT and rc == 0:", on)
        self.assertIn("CHECKPOINT_REMOTE_SIZE=", on)
        self.assertIn("CHECKPOINT_REMOTE_SHA256=", on)
        off = base.replace("__WANT_CHECKPOINT__", "False")
        compile(off, "runner_off.py", "exec")
        self.assertIn("WANT_CHECKPOINT = False", off)
        self.assertNotIn("__WANT_CHECKPOINT__", off)

    def test_checkpoint_helper_units(self):
        text = ("noise\nCHECKPOINT_REMOTE_SIZE=123\n"
                "CHECKPOINT_REMOTE_SHA256=abc123\n")
        self.assertEqual(self.mod.parse_remote_checkpoint(text), (123, "abc123"))
        self.assertEqual(self.mod.parse_remote_checkpoint("no markers"),
                         (None, None))
        self.assertEqual(self.mod.parse_remote_checkpoint(
            "CHECKPOINT_REMOTE_SIZE=notanint\nCHECKPOINT_REMOTE_SHA256=abc\n"),
            (None, "abc"))
        good = self.tmp / "good.bin"
        good.write_bytes(b"abc")
        sha = hashlib.sha256(b"abc").hexdigest()
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertTrue(self.mod.verify_checkpoint(str(good), 3, sha))
            self.assertFalse(self.mod.verify_checkpoint(str(good), 3, "0" * 64))
            self.assertFalse(self.mod.verify_checkpoint(str(good), 4, sha))
            self.assertFalse(self.mod.verify_checkpoint(
                str(self.tmp / "missing.bin"), 3, sha))

    def test_mocked_main_downloads_and_verifies_before_stop(self):
        content = b"fake-checkpoint-bytes"
        sha = hashlib.sha256(content).hexdigest()
        exec_stdout = ("=== REMOTE EXIT: 0 ===\n"
                       f"CHECKPOINT_REMOTE_SIZE={len(content)}\n"
                       f"CHECKPOINT_REMOTE_SHA256={sha}\n")
        calls, captured = [], {}
        fake = self._fake_colab(calls, captured, exec_stdout=exec_stdout,
                                download_content=content)
        ckpt = self.tmp / "retained" / "pilot-ckpt.bin"  # nested: tests makedirs
        code, out, err = self._run_main(
            ["--gpu", "T4", "--session", "pilot-test", "--time-budget", "1800",
             "--max-steps", "200", "--batch-size", "1", "--seq-len", "1024",
             "--strict-seq-len", "--seed", "42", "--checkpoint-out", str(ckpt)],
            fake)
        self.assertEqual(code, 0, out + err)
        # status -> upload -> exec -> download -> stop: download BEFORE stop.
        self.assertEqual([c[0] for c in calls],
                         ["status", "upload", "exec", "download", "stop"])
        self.assertEqual(calls[3][3], self.mod.REMOTE_CHECKPOINT)
        self.assertEqual(calls[3][4], str(ckpt))
        self.assertEqual(ckpt.read_bytes(), content)
        self.assertIn("WANT_CHECKPOINT = True", captured["runner"])
        self.assertIn("VERIFY OK", out)
        self.assertIn("checkpoint retained at", out)
        self.assertIn(f"sha256={sha}", out)

    def test_mocked_main_verify_mismatch_fails(self):
        content = b"fake-checkpoint-bytes"
        wrong_sha = hashlib.sha256(b"different-bytes").hexdigest()
        exec_stdout = (f"=== REMOTE EXIT: 0 ===\n"
                       f"CHECKPOINT_REMOTE_SIZE={len(content)}\n"
                       f"CHECKPOINT_REMOTE_SHA256={wrong_sha}\n")
        calls, captured = [], {}
        fake = self._fake_colab(calls, captured, exec_stdout=exec_stdout,
                                download_content=content)
        ckpt = self.tmp / "mismatch.bin"
        code, out, err = self._run_main(
            ["--gpu", "T4", "--session", "pilot-test", "--time-budget", "1800",
             "--checkpoint-out", str(ckpt)], fake)
        self.assertEqual(code, 1, out + err)
        self.assertIn("CHECKPOINT VERIFY FAILED", err)
        self.assertEqual(calls[-1][0], "stop")  # session still stopped cleanly

    def test_mocked_main_missing_markers_fails(self):
        calls, captured = [], {}
        fake = self._fake_colab(calls, captured,
                                exec_stdout="=== REMOTE EXIT: 0 ===\nno markers\n")
        code, out, err = self._run_main(
            ["--gpu", "T4", "--session", "pilot-test", "--time-budget", "1800",
             "--checkpoint-out", str(self.tmp / "ck.bin")], fake)
        self.assertEqual(code, 1, out + err)
        self.assertIn("no checkpoint markers", err)
        # No download attempted; session still stopped.
        self.assertEqual([c[0] for c in calls],
                         ["status", "upload", "exec", "stop"])

    def test_mocked_main_download_failure_exits(self):
        content = b"fake-checkpoint-bytes"
        sha = hashlib.sha256(content).hexdigest()
        exec_stdout = (f"=== REMOTE EXIT: 0 ===\n"
                       f"CHECKPOINT_REMOTE_SIZE={len(content)}\n"
                       f"CHECKPOINT_REMOTE_SHA256={sha}\n")
        calls, captured = [], {}
        fake = self._fake_colab(calls, captured, exec_stdout=exec_stdout,
                                download_rc=1)
        code, out, err = self._run_main(
            ["--gpu", "T4", "--session", "pilot-test", "--time-budget", "1800",
             "--checkpoint-out", str(self.tmp / "ck.bin")], fake)
        self.assertIn("failed to download checkpoint", str(code))
        # Retried once (two attempts), then the finally block still stops.
        self.assertEqual([c[0] for c in calls].count("download"), 2)
        self.assertEqual(calls[-1][0], "stop")

    def test_mocked_main_failed_run_skips_download(self):
        calls, captured = [], {}
        fake = self._fake_colab(calls, captured, exec_rc=1,
                                exec_stdout="=== REMOTE EXIT: 1 ===\n")
        code, out, err = self._run_main(
            ["--gpu", "T4", "--session", "pilot-test", "--time-budget", "1800",
             "--checkpoint-out", str(self.tmp / "ck.bin")], fake)
        self.assertEqual(code, 1, out + err)
        self.assertEqual([c[0] for c in calls],
                         ["status", "upload", "exec", "stop"])


class TestModalLaunchPath(RunnerCopyMixin, unittest.TestCase):
    RUNNER = "modal_run.py"

    def test_strict_flag_forwarded_to_train_command(self):
        p = self.mod.build_parser()
        args = p.parse_args(["--time-budget", "600", "--max-steps", "64",
                             "--batch-size", "1", "--seq-len", "1024",
                             "--strict-seq-len", "--seed", "42"])
        self.mod.validate_args(p, args)
        cmd = self.mod.build_command(args)
        self.assertEqual(cmd.count("--strict-seq-len"), 1)
        self.assertIn("--batch-size 1 --seq-len 1024", cmd)
        self.assertIn("--max-steps 64", cmd)
        self.assertIn("--seed 42", cmd)
        train_argv = shlex.split(cmd.split("&& ")[-1])
        flags = parse_train_flags(train_argv)
        self.assertIs(flags.get("--strict-seq-len"), True)
        # Rendered app still compiles with the flag present.
        src = self.mod.render_app_source(args, cmd, "testtag", False)
        compile(src, "generated_modal_app.py", "exec")
        # Default (flag absent) is unchanged.
        args2 = p.parse_args(["--time-budget", "600", "--max-steps", "64",
                              "--batch-size", "1", "--seq-len", "1024",
                              "--seed", "42"])
        self.mod.validate_args(p, args2)
        self.assertNotIn("--strict-seq-len", self.mod.build_command(args2))

    def test_vram_sampler_flag_renders_and_defaults_off(self):
        """pod-d448-l4 v2 GO: external nvidia-smi sampler opt-in plumbing."""
        p = self.mod.build_parser()
        args = p.parse_args(["--time-budget", "240", "--max-steps", "128",
                             "--batch-size", "1", "--seq-len", "1024",
                             "--strict-seq-len", "--seed", "42",
                             "--vram-sampler",
                             "--train-args", "--vram-sample-steps"])
        self.mod.validate_args(p, args)
        self.assertTrue(args.vram_sampler)
        cmd = self.mod.build_command(args)
        # train-args passthrough reaches the train binary verbatim.
        self.assertIn("--vram-sample-steps", cmd)
        src = self.mod.render_app_source(args, cmd, "testtag", False)
        self.assertIn("VRAM_SAMPLER = True", src)
        compile(src, "generated_modal_app.py", "exec")
        # Default off: sampler disabled in the rendered app, command unchanged.
        args2 = p.parse_args(["--time-budget", "240", "--max-steps", "128",
                              "--batch-size", "1", "--seq-len", "1024",
                              "--strict-seq-len", "--seed", "42"])
        self.mod.validate_args(p, args2)
        self.assertFalse(args2.vram_sampler)
        cmd2 = self.mod.build_command(args2)
        self.assertNotIn("--vram-sample-steps", cmd2)
        src2 = self.mod.render_app_source(args2, cmd2, "testtag", False)
        self.assertIn("VRAM_SAMPLER = False", src2)
        compile(src2, "generated_modal_app.py", "exec")


class TestPoolForwarding(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="realnl-pool-")
        self.tmp = Path(self._tmp.name)
        (self.tmp / "pool").mkdir()
        shutil.copy(REPO / "pool" / "pool.py", self.tmp / "pool" / "pool.py")
        self.pool = load_module("pool_under_test", self.tmp / "pool" / "pool.py")
        (self.tmp / "wt").mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def _submit_and_run(self, extra):
        """Submit a colab job with --extra and run it with mocked subprocess.

        Returns (bash_command, result, job).
        """
        p = self.pool.build_parser()
        args = p.parse_args([
            "submit", "--worktree", str(self.tmp / "wt"),
            "--desc", "realnl-train: t1024-v16384 launch",
            "--provider", "colab", "--gpu", "T4", "--time-budget", "600",
            "--extra", extra])
        with contextlib.redirect_stdout(io.StringIO()):
            args.fn(args)
        queue = self.tmp / "pool" / "queue"
        jobs = list(queue.glob("*.json"))
        self.assertEqual(len(jobs), 1)
        job = json.loads(jobs[0].read_text())

        cmds = []

        def fake_run(cmd, **kwargs):
            cmds.append(cmd)
            if isinstance(cmd, list) and cmd and cmd[0] == "git":
                return SimpleNamespace(returncode=0, stdout="abc1234\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with mock.patch.object(self.pool.subprocess, "run", fake_run):
            result = self.pool.run_job(job, "test-worker")

        bash_cmds = [c for c in cmds if isinstance(c, list) and c[:2] == ["bash", "-c"]]
        self.assertEqual(len(bash_cmds), 1)
        return bash_cmds[0][2], result, job

    def test_submit_then_run_job_forwards_smoke_args(self):
        cmd, result, job = self._submit_and_run(SMOKE_EXTRA)
        self.assertIn("colab_run.py", cmd)
        self.assertIn("--time-budget 600.0", cmd)
        self.assertIn(SMOKE_EXTRA, cmd)   # extra args forwarded verbatim
        self.assertEqual(result["local_exit"], 0)
        self.assertEqual(result["commit"], "abc1234")
        done = self.tmp / "pool" / "done" / f"{job['id']}.json"
        self.assertTrue(done.exists())
        self.assertTrue(str(done).startswith(str(self.tmp)))  # hermetic only

    def test_submit_then_run_job_forwards_pilot_checkpoint_args(self):
        pilot_extra = ("--batch-size 1 --seq-len 1024 --strict-seq-len "
                       "--max-steps 200 --seed 42 --checkpoint-out checkpoint.bin")
        cmd, result, job = self._submit_and_run(pilot_extra)
        self.assertIn("colab_run.py", cmd)
        self.assertIn(pilot_extra, cmd)   # incl. --checkpoint-out, verbatim
        self.assertEqual(result["local_exit"], 0)


if __name__ == "__main__":
    unittest.main()
