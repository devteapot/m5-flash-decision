#!/usr/bin/env python3
"""Driver tests for evals/od-repr/arm1_initfrom_cpu_test.cpp: the train.cpp
--init-from warm-start wiring on a synthetic arm-1 fixture (host-only, no
CUDA). Builds the fixture data dir (vocab.json + meta.json + train/val
binaries) through the arm1_build helpers and the real format.py metadata
contract, then runs the real train.cpp main (FakeModel backend) through six
scenarios:

  1. default (no --init-from)          -> exit 0, no load (unchanged path)
  2. --init-from <matching V2 identity> -> exit 0, production decode runs
  3. --init-from <wrong role>          -> exit 1 (fail closed)
  4. --init-from <wrong layout>        -> exit 1 (fail closed)
  5. --init-from <legacy V1>           -> exit 1 (fail closed)
  6. --init-from <missing file>        -> exit 1 (fail closed)
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import armcommon as ac  # noqa: E402
import arm1_build as ab  # noqa: E402
import arm1_numeric_spans as a1  # noqa: E402
import test_arm1_warmstart as tw  # noqa: E402  (Python format/layout replicas)

fmt = ac.load_format()
gen = ac.load_gen()

CPP = HERE / "arm1_initfrom_cpu_test.cpp"

# Synthetic fixture shape (small; exercised through the real host code path).
D_MODEL, N_HEADS, N_LAYERS, D_FF, K_MAX, MAX_SEQ_LEN = 8, 2, 2, 16, 2, 64


def build_fixture(root: Path):
    """Create the synthetic arm-1 data dir + matching/wrong checkpoints."""
    base_vocab = {tok: i for i, tok in enumerate(fmt.SPECIAL_TOKENS)}
    for tok in (["option", ":", "1", "2", "0", "3", "-", "."]
                + list("456789")
                + ["hello", "world", "rate", "them", "not", "good", "ok"]):
        if tok not in base_vocab:
            base_vocab[tok] = len(base_vocab)
    arm_vocab, arm_roles, appended = a1.build_arm1_vocab(
        base_vocab, fmt, gen, k_max=K_MAX)
    data = root / "data"
    data.mkdir()
    vocab_bytes = json.dumps(arm_vocab, ensure_ascii=False).encode("utf-8")
    (data / "vocab.json").write_bytes(vocab_bytes)
    vocab_sha = tw.hashlib.sha256(vocab_bytes).hexdigest()

    items = [
        {"state": "hello world",
         "question": {"type": "score", "instructions": "rate them",
                      "criteria": ["not good", "ok 3"]}},
        {"state": "hello",
         "question": {"type": "score", "instructions": "rate them",
                      "criteria": ["good 10", "ok 3"]}},
    ]
    targets = [[0.7, 0.3], [0.4, 0.6]]
    outcomes = [0, 1]
    for split in ("train", "val"):
        ids_list, lens, ks = [], [], []
        for item in items:
            tokens = ab.arm1_item_tokens(fmt, item)
            ids = [arm_vocab.get(t, fmt.UNK_ID) for t in tokens]
            ids_list.append(ids)
            lens.append(len(ids))
            ks.append(len(fmt.options(item["question"])))
        ab.write_split_binaries(data, split, ids_list, lens, ks,
                                targets, outcomes, MAX_SEQ_LEN, K_MAX, fmt)
    agg_meta = {
        "split": "all", "num_examples": len(items),
        "max_seq_len": MAX_SEQ_LEN,
        "max_observed_len": max(len(ab.arm1_item_tokens(fmt, it)) for it in items),
        "min_observed_len": min(len(ab.arm1_item_tokens(fmt, it)) for it in items),
        "k_values": [2],
    }
    meta = fmt.build_metadata(agg_meta, arm_vocab, k_max=K_MAX, roles=arm_roles)
    (data / "meta.json").write_bytes(
        json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")

    layout = tw.compute_layout(len(arm_vocab), D_MODEL, N_LAYERS, D_FF, K_MAX)
    num_params = layout["num_params"]
    layout_sha = tw.layout_sha256(layout)
    payload = [((i * 5) % 11) - 5 + 0.5 for i in range(num_params)]
    good = tw.encode_checkpoint_py(arm_roles["role_image_sha256"], vocab_sha,
                                   num_params, payload, layout_sha=layout_sha)
    good_path = root / "init_good.bin"
    good_path.write_bytes(good)
    wrong = tw.encode_checkpoint_py("ab" * 32, vocab_sha, num_params, payload,
                                    layout_sha=layout_sha)
    wrong_path = root / "init_wrong.bin"
    wrong_path.write_bytes(wrong)
    legacy = tw.encode_checkpoint_py_v1(
        arm_roles["role_image_sha256"], vocab_sha, num_params, payload)
    (root / "init_legacy_v1.bin").write_bytes(legacy)
    wrong_layout = tw.encode_checkpoint_py(
        arm_roles["role_image_sha256"], vocab_sha, num_params, payload,
        layout_sha="cd" * 32)
    (root / "init_wrong_layout.bin").write_bytes(wrong_layout)
    return data, good_path, wrong_path, num_params


class TestInitFromWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cxx = tw.ti.find_sanitizer_compiler()
        if cxx is None:
            raise unittest.SkipTest(
                "no compiler with working ASan/UBSan runtimes available")
        cls._tmp = tempfile.TemporaryDirectory(prefix="arm1-initfrom-build-")
        cls.binary = Path(cls._tmp.name) / "arm1_initfrom_cpu_test"
        cmd = [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
               "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
               "-I", str(ac.REPO), str(CPP), "-o", str(cls.binary)]
        build = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if build.returncode != 0:
            cls._tmp.cleanup()
            raise RuntimeError("initfrom driver build failed:\n"
                               + build.stdout + build.stderr)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _run_train(self, data: Path, *extra):
        out = data.parent / "checkpoint.bin"
        cmd = [str(self.binary), "--data", str(data),
               "--time-budget", "60", "--max-steps", "2",
               "--batch-size", "1", "--seq-len", str(MAX_SEQ_LEN),
               "--d-model", str(D_MODEL), "--n-heads", str(N_HEADS),
               "--n-layers", str(N_LAYERS), "--d-ff", str(D_FF),
               "--seed", "42", "--eval-every", "1",
               "--output", str(out), *extra]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    def test_default_path_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, _good, _wrong, _np = build_fixture(Path(tmp))
            run = self._run_train(data)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertNotIn("init_from:", run.stdout)
            self.assertIn("FAKE_MODEL_INIT", run.stdout)
            self.assertIn("FAKE_TRAIN_BATCH", run.stdout)

    def test_init_from_matching_identity_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, good, _wrong, num_params = build_fixture(Path(tmp))
            run = self._run_train(data, "--init-from", str(good))
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn(f"init_from: {good}", run.stdout)
            self.assertIn("init_from_identity:", run.stdout)
            self.assertIn("checkpoint_identity_version: 2", run.stdout)
            self.assertIn("checkpoint_layout_payload_version: "
                          "m5-host-parameter-layout-v1", run.stdout)
            self.assertIn("checkpoint_layout_sha256:", run.stdout)
            self.assertEqual(good.read_bytes()[:8], tw.MAGIC_V2)
            self.assertIn("FAKE_MODEL_LOAD identity_checked "
                          f"bytes={num_params * 4}", run.stdout)
            # load happens before any training step
            self.assertLess(run.stdout.index("FAKE_MODEL_LOAD"),
                            run.stdout.index("FAKE_TRAIN_BATCH"))

    def test_init_from_wrong_identity_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, _good, wrong, _np = build_fixture(Path(tmp))
            run = self._run_train(data, "--init-from", str(wrong))
            self.assertEqual(run.returncode, 1)
            self.assertIn("init-from load error", run.stderr)
            self.assertNotIn("FAKE_TRAIN_BATCH", run.stdout)

    def test_init_from_wrong_layout_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _good, _wrong, _np = build_fixture(root)
            run = self._run_train(data, "--init-from",
                                  str(root / "init_wrong_layout.bin"))
            self.assertEqual(run.returncode, 1)
            self.assertIn("init-from load error", run.stderr)
            self.assertNotIn("FAKE_TRAIN_BATCH", run.stdout)

    def test_init_from_legacy_v1_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, _good, _wrong, _np = build_fixture(root)
            run = self._run_train(data, "--init-from",
                                  str(root / "init_legacy_v1.bin"))
            self.assertEqual(run.returncode, 1)
            self.assertIn("init-from load error", run.stderr)
            self.assertNotIn("FAKE_TRAIN_BATCH", run.stdout)

    def test_init_from_missing_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, _good, _wrong, _np = build_fixture(Path(tmp))
            run = self._run_train(data, "--init-from",
                                  str(data.parent / "does_not_exist.bin"))
            self.assertEqual(run.returncode, 1)
            self.assertNotIn("FAKE_TRAIN_BATCH", run.stdout)


if __name__ == "__main__":
    unittest.main()
