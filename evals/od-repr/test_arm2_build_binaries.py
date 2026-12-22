#!/usr/bin/env python3
"""Tests for evals/od-repr/arm2_build_binaries.py and arm2_od_eval_layout.py.

Synthetic fixtures only; no OD or external raw data. Covers the brief's
Arm 2 build requirements:
  - deterministic subword A1 formatting (layout, strict-T, no truncation,
    verbatim re-encode, UNK-per-base-token, force-atomic role spellings)
  - byte-compatibility of the binary writer with format.build_split and with
    the production C++ Dataset::load / load_meta path (host-compiled)
  - targets/outcomes unchanged (round-trip byte checks)
  - vocab SHA + role image bound into metadata/checkpoint identity;
    old-vocab fail-closed (Python gate + real-identity ASan/UBSan C++ harness)
  - strict full coverage (over-T / K / role-guard / bad target / bad outcome
    all raise before any file is written; documented role-guard bypass)
  - aggregate-only OD eval layout: covers every over-T row, preserves source
    row order (order-chain hash) and metric compatibility (targets/outcomes),
    role-guard rows isolated, cross-checks fail closed
  - hash manifest presence + tamper detection
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[1]

import armcommon as ac  # noqa: E402
import arm2_subword as a2  # noqa: E402
import arm2_build_binaries as abb  # noqa: E402
import arm2_od_eval_layout as lay  # noqa: E402
import test_arm_identity as ti  # noqa: E402

fmt = ac.load_format()
gen = ac.load_gen()
probe_mod = ac.load_probe()
diag = ac.load_module("od_repr_odperf_diagnose",
                      REPO / "evals" / "od-perf" / "odperf_diagnose.py")

SENT = a2.SENTINEL


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------
def make_item(qtype="choice", state=None, instructions="pick one",
              criteria=None):
    if state is None:
        state = "alpha beta"
    if criteria is None:
        criteria = {"a": "alpha 1", "b": "beta 2"}
    return {"state": state,
            "question": {"type": qtype, "instructions": instructions,
                         "criteria": criteria}}


def make_od_row(row_id, qtype="choice", state="alpha beta",
                instructions="pick one", criteria=None, labels=None,
                expected=None, target_probs=None):
    if criteria is None:
        criteria = {"a": "alpha 1", "b": "beta 2"}
    if labels is None:
        labels = ["a", "b"]
    if expected is None:
        expected = "a"
    row = {"id": row_id,
           "state": state,
           "question": {"type": qtype, "instructions": instructions,
                        "criteria": criteria},
           "labels": labels,
           "expected": expected}
    if target_probs is not None:
        row["target_probs"] = target_probs
    return row


def identity_vocab(items):
    """Word-level vocab over exactly these items' tokens (identity tokenizer)."""
    return fmt.build_vocab(items, include_option_roles=True)


def subword_vocab(counts, target=256):
    """Deterministic arm-2 subword vocab from synthetic counts."""
    symbols, _merges = a2.train_bpe(counts, target - len(fmt.SPECIAL_TOKENS)
                                    - len(a2.ROLE_REQUIRED))
    vocab, roles, _appended = a2.assemble_vocab(symbols, fmt, gen, target)
    return vocab, roles


def write_data_dir(dir_path, vocab, roles, split_metas, t, merge_sha=""):
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / "vocab.json").write_bytes(ac.canonical_vocab_bytes(vocab))
    meta = abb.build_arm2_metadata(fmt, gen, vocab, roles, split_metas, t,
                                   merge_sha=merge_sha, items_sha={})
    (dir_path / "meta.json").write_bytes(
        json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")
    abb._write_manifest(dir_path, {"max_seq_len": t},
                        vocab_sha256=ac.vocab_sha256_of(vocab),
                        role_image_sha256=roles["role_image_sha256"])
    return meta


# ---------------------------------------------------------------------------
# Checkpoint identity mirror
# ---------------------------------------------------------------------------
class TestCheckpointIdentity(unittest.TestCase):
    def test_known_answer(self):
        role = "ab" * 32
        vocab = "cd" * 32
        expected = hashlib.sha256(
            ("m5-checkpoint-identity-v1\n" + role + "\n" + vocab
             ).encode("utf-8")).hexdigest()
        self.assertEqual(abb.checkpoint_identity_sha256(role, vocab), expected)

    def test_malformed_inputs_fail_closed(self):
        for bad in ("", "xyz", "AB" * 32, "ab" * 31):
            with self.assertRaises(ValueError):
                abb.checkpoint_identity_sha256(bad, "cd" * 32)
            with self.assertRaises(ValueError):
                abb.checkpoint_identity_sha256("ab" * 32, bad)

    def test_arm2_identity_differs_from_baseline(self):
        self.assertNotEqual(abb.arm2_checkpoint_identity(),
                            abb.baseline_checkpoint_identity())
        # pinned constants are well-formed 64-hex
        self.assertEqual(len(abb.ARM2_VOCAB_SHA256), 64)
        self.assertEqual(len(abb.ARM2_ROLE_IMAGE_SHA256), 64)

    def test_python_mirror_matches_cpp(self):
        """The Python identity mirror must equal the production C++ formula."""
        cpp = HERE / "arm2_dataset_cpu_test.cpp"
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            self.skipTest("no host C++ compiler available")
        with tempfile.TemporaryDirectory(prefix="arm2-id-mirror-") as tmp:
            binary = Path(tmp) / "id_mirror"
            src = Path(tmp) / "id_mirror.cpp"
            src.write_text(
                '#include "src/common.h"\n#include <iostream>\n'
                'int main(int argc, char** argv) {\n'
                '  std::cout << option_roles_detail::checkpoint_identity_sha256('
                'argv[1], argv[2]) << "\\n";\n  return 0;\n}\n')
            build = subprocess.run(
                [cxx, "-std=c++17", "-I", str(REPO), str(src), "-o", str(binary)],
                capture_output=True, text=True, timeout=300)
            if build.returncode != 0:
                self.skipTest("identity mirror build failed: " + build.stderr)
            role = "11" * 32
            vocab = "22" * 32
            run = subprocess.run([str(binary), role, vocab],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(run.stdout.strip(),
                             abb.checkpoint_identity_sha256(role, vocab))


# ---------------------------------------------------------------------------
# Strict arm-2 A1 formatting
# ---------------------------------------------------------------------------
class TestFormatA1Arm2(unittest.TestCase):
    def setUp(self):
        self.vocab, self.roles = subword_vocab(
            {"alpha": 5, "beta": 4, "pick": 3, "one": 2, "gamma": 2})
        self.tok = a2.SubwordTokenizer(self.vocab)

    def test_layout_and_padding(self):
        item = make_item()
        T = 64
        ids, valid_len, stats = abb.format_a1_tokens_arm2(item, self.tok, fmt, T)
        self.assertEqual(len(ids), T)
        self.assertEqual(ids[0], fmt.CLS_ID)
        self.assertEqual(ids[valid_len - 1], fmt.DECIDE_ID)
        self.assertTrue(all(t == fmt.PAD_ID for t in ids[valid_len:]))
        self.assertFalse(stats["truncated"])
        self.assertIsNone(stats["truncation_policy"])
        # independent re-assembly matches
        expect = [fmt.CLS_ID]
        expect += self.tok.encode_text(fmt.state_text(item["state"]), fmt)
        expect.append(fmt.SEP_ID)
        expect += self.tok.encode_text("pick one", fmt)
        expect.append(fmt.SEP_ID)
        for o in fmt.options(item["question"]):
            expect += self.tok.encode_text(o["description"], fmt)
            expect.append(fmt.SEP_ID)
        expect.append(fmt.DECIDE_ID)
        self.assertEqual(ids[:valid_len], expect)
        self.assertEqual(valid_len, len(expect))

    def test_strict_t_over_length_raises(self):
        item = make_item(state="alpha beta gamma " * 40)
        with self.assertRaises(ValueError):
            abb.format_a1_tokens_arm2(item, self.tok, fmt, 16)

    def test_no_truncation_state_fully_present(self):
        item = make_item(state="alpha beta gamma")
        T = 128
        ids, valid_len, _ = abb.format_a1_tokens_arm2(item, self.tok, fmt, T)
        self.assertTrue(abb.verify_a1_verbatim_arm2(item, self.tok, fmt, ids,
                                                    valid_len, T))

    def test_verbatim_detects_tampering(self):
        item = make_item()
        T = 64
        ids, valid_len, _ = abb.format_a1_tokens_arm2(item, self.tok, fmt, T)
        tampered = list(ids)
        tampered[1] = fmt.PAD_ID  # corrupt a state token
        with self.assertRaises(ValueError):
            abb.verify_a1_verbatim_arm2(item, self.tok, fmt, tampered,
                                        valid_len, T)
        # missing DECIDE
        tampered2 = list(ids)
        tampered2[valid_len - 1] = fmt.PAD_ID
        with self.assertRaises(ValueError):
            abb.verify_a1_verbatim_arm2(item, self.tok, fmt, tampered2,
                                        valid_len, T)

    def test_unk_per_base_token(self):
        # a base token with a char that has no vocab candidate -> one UNK
        vocab, _roles = subword_vocab({"alpha": 5, "beta": 4})
        tok = a2.SubwordTokenizer(vocab)
        ids = abb.encode_base_tokens(tok, ["alpha", "zzzzz", "beta"])
        self.assertEqual(ids.count(tok.unk_id), 1)
        self.assertEqual(len(ids),
                         len(tok.encode_token("alpha"))
                         + 1 + len(tok.encode_token("beta")))

    def test_force_atomic_role_spellings(self):
        for tok_str in ("option", ":", "1", "8"):
            self.assertIn(tok_str, self.vocab)
            self.assertEqual(self.tok.encode_token(tok_str),
                             [self.vocab[tok_str]])


# ---------------------------------------------------------------------------
# Byte-compatibility with format.build_split (identity tokenizer)
# ---------------------------------------------------------------------------
class TestBuildSplitByteCompat(unittest.TestCase):
    def test_identity_tokenizer_matches_format_build_split_bytes(self):
        items = [make_item(state="alpha beta", instructions="pick one",
                           criteria={"a": "alpha 1", "b": "beta 2"}),
                 make_item(state="gamma", instructions="pick one",
                           criteria={"a": "alpha 1", "b": "beta 2",
                                     "c": "gamma 3"})]
        vocab = identity_vocab(items)
        tok = a2.SubwordTokenizer(vocab)
        # sanity: identity tokenizer maps each base token to exactly its own id
        for item in items:
            for text in (fmt.state_text(item["state"]),
                         str(item["question"]["instructions"])):
                for base in fmt.tokenize(text):
                    self.assertEqual(tok.encode_token(base), [vocab[base]])
        targets = [[0.7, 0.3], [0.2, 0.5, 0.3]]
        outcomes = [0, 2]
        T = 48
        with tempfile.TemporaryDirectory(prefix="arm2-bytecompat-") as tmp:
            dir_a = Path(tmp) / "a"
            dir_b = Path(tmp) / "b"
            dir_a.mkdir()
            dir_b.mkdir()
            # reference: existing producer (word-level)
            fmt.build_split(items, vocab, T, "train", dir_a,
                            targets=targets, outcomes=outcomes,
                            validate_k_bounds=False, p1_truncation=False,
                            validate_verbatim=False)
            # arm-2 builder under the identity tokenizer
            abb.build_split_arm2(items, targets, outcomes, tok, fmt, T,
                                 "train", dir_b)
            for name in ("train_tokens.bin", "train_len.bin", "train_k.bin",
                         "train_target.bin", "train_outcome.bin"):
                self.assertEqual((dir_a / name).read_bytes(),
                                 (dir_b / name).read_bytes(),
                                 f"byte mismatch in {name}")

    def test_targets_outcomes_unchanged_roundtrip(self):
        items = [make_item(criteria={"a": "alpha 1", "b": "beta 2"}),
                 make_item(criteria={"a": "alpha 1", "b": "beta 2",
                                     "c": "gamma 3"})]
        vocab = identity_vocab(items)
        tok = a2.SubwordTokenizer(vocab)
        targets = [[0.7, 0.3], [0.2, 0.5, 0.3]]
        outcomes = [1, 2]
        T = 48
        with tempfile.TemporaryDirectory(prefix="arm2-targets-") as tmp:
            abb.build_split_arm2(items, targets, outcomes, tok, fmt, T,
                                 "val", tmp)
            got_t = np.fromfile(str(Path(tmp) / "val_target.bin"), dtype="<f4")
            got_o = np.fromfile(str(Path(tmp) / "val_outcome.bin"), dtype="<i4")
            got_k = np.fromfile(str(Path(tmp) / "val_k.bin"), dtype="<i4")
            self.assertEqual(got_t.size, 2 * ac.K_MAX)
            # row 0: [0.7,0.3,0,...]; row 1: [0.2,0.5,0.3,0,...]
            np.testing.assert_allclose(got_t[:2], [0.7, 0.3], rtol=1e-6)
            np.testing.assert_allclose(got_t[ac.K_MAX:ac.K_MAX + 3],
                                       [0.2, 0.5, 0.3], rtol=1e-6)
            self.assertTrue((got_t[2:ac.K_MAX] == 0.0).all())
            self.assertEqual(list(got_o), outcomes)
            self.assertEqual(list(got_k), [2, 3])


# ---------------------------------------------------------------------------
# Strict full coverage / fail-closed build
# ---------------------------------------------------------------------------
class TestBuildSplitStrict(unittest.TestCase):
    def setUp(self):
        self.items = [make_item()]
        self.vocab = identity_vocab(self.items)
        self.tok = a2.SubwordTokenizer(self.vocab)
        self.targets = [[0.5, 0.5]]
        self.outcomes = [0]

    def test_over_t_raises_and_writes_nothing(self):
        with tempfile.TemporaryDirectory(prefix="arm2-strict-") as tmp:
            with self.assertRaises(ValueError):
                abb.build_split_arm2(self.items, self.targets, self.outcomes,
                                     self.tok, fmt, 4, "train", tmp)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_k_out_of_bounds_raises(self):
        items = [make_item(criteria={str(i): f"opt {i}" for i in range(9)})]
        vocab = identity_vocab(items)
        tok = a2.SubwordTokenizer(vocab)
        with tempfile.TemporaryDirectory(prefix="arm2-k-") as tmp:
            with self.assertRaises(ValueError):
                abb.build_split_arm2(items, [[1/9]*9], [0], tok, fmt, 128,
                                     "train", tmp)

    def test_role_guard_raises_unless_documented_bypass(self):
        items = [make_item(state="option 1 : is mentioned in prose")]
        vocab = identity_vocab(items)
        tok = a2.SubwordTokenizer(vocab)
        with tempfile.TemporaryDirectory(prefix="arm2-rg-") as tmp:
            with self.assertRaises(ValueError):
                abb.build_split_arm2(items, [[0.5, 0.5]], [0], tok, fmt, 128,
                                     "train", tmp)
            # documented bypass allows exactly this row and counts it
            meta, report = abb.build_split_arm2(
                items, [[0.5, 0.5]], [0], tok, fmt, 128, "odarm2_rg_a", tmp,
                role_guard_bypass=True)
            self.assertEqual(report["role_guard_bypassed_rows"], 1)
            self.assertEqual(meta["num_examples"], 1)

    def test_bad_target_sum_raises(self):
        with tempfile.TemporaryDirectory(prefix="arm2-badt-") as tmp:
            with self.assertRaises(ValueError):
                abb.build_split_arm2(self.items, [[0.9, 0.9]], self.outcomes,
                                     self.tok, fmt, 128, "train", tmp)

    def test_bad_outcome_raises(self):
        with tempfile.TemporaryDirectory(prefix="arm2-bado-") as tmp:
            with self.assertRaises(ValueError):
                abb.build_split_arm2(self.items, self.targets, [5],
                                     self.tok, fmt, 128, "train", tmp)

    def test_target_length_mismatch_raises(self):
        with tempfile.TemporaryDirectory(prefix="arm2-badl-") as tmp:
            with self.assertRaises(ValueError):
                abb.build_split_arm2(self.items, [[0.5, 0.5, 0.0]],
                                     self.outcomes, self.tok, fmt, 128,
                                     "train", tmp)


# ---------------------------------------------------------------------------
# Metadata identity binding
# ---------------------------------------------------------------------------
class TestMetadataIdentity(unittest.TestCase):
    def test_metadata_binds_computed_identity(self):
        items = [make_item()]
        vocab = identity_vocab(items)
        roles = gen.build_option_roles(vocab, ac.K_MAX)
        tok = a2.SubwordTokenizer(vocab)
        with tempfile.TemporaryDirectory(prefix="arm2-meta-") as tmp:
            meta_split, _rep = abb.build_split_arm2(
                items, [[0.5, 0.5]], [0], tok, fmt, 64, "train", tmp)
            meta = abb.build_arm2_metadata(
                fmt, gen, vocab, roles, {"train": meta_split}, 64,
                merge_sha="ab" * 32, items_sha={"train": "cd" * 32})
            vocab_sha = ac.vocab_sha256_of(vocab)
            self.assertEqual(meta["vocab_sha256"], vocab_sha)
            self.assertEqual(meta["role_image_sha256"],
                             roles["role_image_sha256"])
            self.assertEqual(meta["checkpoint_identity_sha256"],
                             abb.checkpoint_identity_sha256(
                                 roles["role_image_sha256"], vocab_sha))
            self.assertEqual(meta["tokenizer"]["vocab_sha256"], vocab_sha)
            self.assertEqual(meta["tokenizer"]["rule"], "greedy_longest_match")
            self.assertFalse(meta["p1_truncation"])
            self.assertTrue(meta["strict_full_coverage"])
            self.assertEqual(meta["max_seq_len"], 64)
            # generator contract still validates
            fmt.validate_metadata(meta, vocab, ac.K_MAX)


# ---------------------------------------------------------------------------
# Fail-closed data-dir verification (Python gate)
# ---------------------------------------------------------------------------
class TestLoadAndVerifyDataDir(unittest.TestCase):
    def _build_dir(self, tmp):
        items = [make_item(), make_item(state="gamma delta")]
        vocab = identity_vocab(items)
        roles = gen.build_option_roles(vocab, ac.K_MAX)
        tok = a2.SubwordTokenizer(vocab)
        targets = [[0.5, 0.5], [0.4, 0.6]]
        outcomes = [0, 1]
        split_metas = {}
        for split in ("train", "val", "test"):
            meta, _rep = abb.build_split_arm2(items, targets, outcomes, tok,
                                              fmt, 64, split, tmp)
            split_metas[split] = meta
        meta = write_data_dir(tmp, vocab, roles, split_metas, 64)
        return vocab, roles, meta

    def _pins(self, vocab, roles):
        return dict(expect_vocab_sha256=ac.vocab_sha256_of(vocab),
                    expect_role_image_sha256=roles["role_image_sha256"],
                    expect_vocab_size=len(vocab))

    def test_valid_dir_passes(self):
        with tempfile.TemporaryDirectory(prefix="arm2-verify-") as tmp:
            vocab, roles, _meta = self._build_dir(tmp)
            report = abb.load_and_verify_data_dir(tmp, fmt, gen, expect_t=64,
                                                  **self._pins(vocab, roles))
            self.assertTrue(report["all_checks_pass"])
            self.assertEqual(report["splits"]["train"]["num_examples"], 2)

    def test_old_vocab_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="arm2-oldv-") as tmp:
            vocab, roles, _meta = self._build_dir(tmp)
            # swap in a different (old) vocab -> sha mismatch must fail closed
            other_items = [make_item(state="completely different words")]
            old_vocab = identity_vocab(other_items)
            (Path(tmp) / "vocab.json").write_bytes(
                ac.canonical_vocab_bytes(old_vocab))
            with self.assertRaises(ValueError):
                abb.load_and_verify_data_dir(tmp, fmt, gen, expect_t=64,
                                             **self._pins(vocab, roles))

    def test_tampered_binary_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="arm2-tamp-") as tmp:
            vocab, roles, _meta = self._build_dir(tmp)
            target = Path(tmp) / "train_tokens.bin"
            data = bytearray(target.read_bytes())
            data[0] ^= 0xFF
            target.write_bytes(bytes(data))
            with self.assertRaises(ValueError):
                abb.load_and_verify_data_dir(tmp, fmt, gen, expect_t=64,
                                             **self._pins(vocab, roles))

    def test_tampered_meta_identity_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="arm2-tamperm-") as tmp:
            vocab, roles, _meta = self._build_dir(tmp)
            meta_path = Path(tmp) / "meta.json"
            meta = json.loads(meta_path.read_text())
            meta["role_image_sha256"] = "00" * 32
            meta_path.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                abb.load_and_verify_data_dir(tmp, fmt, gen, expect_t=64,
                                             **self._pins(vocab, roles))

    def test_missing_decide_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="arm2-nodecide-") as tmp:
            vocab, roles, _meta = self._build_dir(tmp)
            # corrupt the manifest so the sha check passes but row check fails:
            # rewrite tokens with DECIDE removed, then refresh manifest entry
            tok_path = Path(tmp) / "train_tokens.bin"
            arr = np.fromfile(str(tok_path), dtype="<u2")
            lens = np.fromfile(str(Path(tmp) / "train_len.bin"), dtype="<i4")
            arr2 = arr.reshape(len(lens), 64).copy()
            arr2[0, lens[0] - 1] = 0  # remove DECIDE -> PAD
            arr2.tofile(str(tok_path))
            # refresh manifest so only the row-level check can catch it
            abb._write_manifest(tmp, {"max_seq_len": 64})
            with self.assertRaises(ValueError):
                abb.load_and_verify_data_dir(tmp, fmt, gen, expect_t=64,
                                             **self._pins(vocab, roles))


# ---------------------------------------------------------------------------
# C++ production loader compat (host-compiled)
# ---------------------------------------------------------------------------
class TestCppDatasetLoaderCompat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cxx = shutil.which("g++") or shutil.which("clang++")
        if cls.cxx is None:
            raise unittest.SkipTest("no host C++ compiler available")
        cls._tmp = tempfile.TemporaryDirectory(prefix="arm2-cpp-build-")
        cls.binary = Path(cls._tmp.name) / "arm2_dataset_cpu_test"
        build = subprocess.run(
            [cls.cxx, "-std=c++17", "-O1", "-I", str(REPO),
             str(HERE / "arm2_dataset_cpu_test.cpp"), "-o", str(cls.binary)],
            capture_output=True, text=True, timeout=300)
        if build.returncode != 0:
            cls._tmp.cleanup()
            raise unittest.SkipTest("dataset loader build failed: "
                                    + build.stderr)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _build_dir(self, tmp):
        items = [make_item(), make_item(state="gamma delta"),
                 make_item(criteria={"a": "alpha 1", "b": "beta 2",
                                     "c": "gamma 3"})]
        vocab = identity_vocab(items)
        roles = gen.build_option_roles(vocab, ac.K_MAX)
        tok = a2.SubwordTokenizer(vocab)
        targets = [[0.5, 0.5], [0.4, 0.6], [0.2, 0.3, 0.5]]
        outcomes = [0, 1, 2]
        split_metas = {}
        for split in ("train", "val", "test"):
            meta, _rep = abb.build_split_arm2(items, targets, outcomes, tok,
                                              fmt, 64, split, tmp)
            split_metas[split] = meta
        write_data_dir(tmp, vocab, roles, split_metas, 64)
        return vocab, roles

    def test_cpp_loads_arm2_binaries_and_identity_matches(self):
        with tempfile.TemporaryDirectory(prefix="arm2-cpp-") as tmp:
            vocab, roles = self._build_dir(tmp)
            vocab_sha = ac.vocab_sha256_of(vocab)
            role_sha = roles["role_image_sha256"]
            run = subprocess.run(
                [str(self.binary), tmp, "train", "64", vocab_sha, role_sha],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("arm2 dataset OK", run.stdout)
            # C++-computed identity must equal the Python mirror
            for line in run.stdout.splitlines():
                if line.startswith("checkpoint_identity_full="):
                    self.assertEqual(line.split("=", 1)[1],
                                     abb.checkpoint_identity_sha256(role_sha,
                                                                    vocab_sha))
                if line.startswith("vocab_sha256_full="):
                    self.assertEqual(line.split("=", 1)[1], vocab_sha)

    def test_cpp_old_vocab_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="arm2-cpp-old-") as tmp:
            vocab, roles = self._build_dir(tmp)
            # pass the WRONG expected vocab sha (simulating an old-vocab dir)
            run = subprocess.run(
                [str(self.binary), tmp, "train", "64", "00" * 32,
                 roles["role_image_sha256"]],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 1)
            self.assertIn("FAIL vocab_sha256 mismatch", run.stderr)


# ---------------------------------------------------------------------------
# Real-identity fail-closed via the shared ASan/UBSan C++ harness
# ---------------------------------------------------------------------------
class TestRealIdentityFailClosed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.harness = ti.IdentityHarness()

    @classmethod
    def tearDownClass(cls):
        cls.harness.cleanup()

    def test_arm2_vs_baseline_real_identities_fail_closed(self):
        old_triple = (ac.TRAIN_VOCAB_SIZE, ac.TRAIN_ROLE_IMAGE_SHA256,
                      ac.TRAIN_VOCAB_SHA256)
        new_triple = (abb.ARM2_VOCAB_SIZE, abb.ARM2_ROLE_IMAGE_SHA256,
                      abb.ARM2_VOCAB_SHA256)
        rc, out, err = self.harness.run_identity_check(old_triple, new_triple)
        self.assertEqual(rc, 0, out + err)
        self.assertIn("identity fail-closed OK", out)


# ---------------------------------------------------------------------------
# Aggregate-only OD eval layout
# ---------------------------------------------------------------------------
class TestOdEvalLayout(unittest.TestCase):
    def _fis(self):
        # small subword vocab over the synthetic OD text
        counts = {"alpha": 5, "beta": 4, "pick": 3, "one": 2, "gamma": 2,
                  "delta": 2, "option": 3, "is": 2, "mentioned": 1,
                  "prose": 1, "long": 2}
        return subword_vocab(counts, target=256)

    def _rows(self):
        # 4 rows: 3 clean choice rows + 1 role-guard row.
        return [
            make_od_row("r0", state="alpha beta", target_probs={"a": 0.7, "b": 0.3}),
            make_od_row("r1", state="gamma delta", expected="b",
                        target_probs={"a": 0.2, "b": 0.8}),
            make_od_row("r2", state="alpha gamma", target_probs={"a": 0.6, "b": 0.4}),
            make_od_row("r3", state="option 1 : is mentioned in prose",
                        target_probs={"a": 0.5, "b": 0.5}),
        ]

    def test_layout_covers_all_rows_and_preserves_order(self):
        vocab, roles = self._fis()
        tok = a2.SubwordTokenizer(vocab)
        rows = self._rows()
        # classify expectations from the actual synthetic rows
        infos = lay.analyze_od_rows_arm2(fmt, probe_mod, diag, tok, rows, 128)
        n_rg = sum(1 for i in infos if not i["role_guard_ok"])
        self.assertEqual(n_rg, 1)  # only r3
        expect = {
            "rows_total": len(rows),
            "baseline_feasible": sum(1 for i in infos if i["base_feasible"]),
            "baseline_over_t1024": sum(1 for i in infos
                                       if i["base_reason"] == "over_t1024"),
            "baseline_role_guard": sum(1 for i in infos
                                       if i["base_reason"] == "role_guard"),
            "arm2_over_t1024_full": sum(1 for i in infos
                                        if i["arm_len"] > lay.T_BASELINE),
            "arm2_over_t1024_feasible": sum(
                1 for i in infos
                if i["base_feasible"] and i["arm_len"] > lay.T_BASELINE),
            "arm2_max_len": max(i["arm_len"] for i in infos),
            "arm2_native_feasible_t1024": sum(
                1 for i in infos
                if i["arm_len"] <= lay.T_BASELINE and i["k_ok"]
                and i["role_guard_ok"]),
        }
        with tempfile.TemporaryDirectory(prefix="arm2-layout-") as tmp:
            result, plan, _metas, split_names = lay.build_od_eval_layout(
                fmt, gen, probe_mod, diag, tok, vocab, roles, rows, tmp, t=128,
                expect=expect,
                expect_vocab_sha256=ac.vocab_sha256_of(vocab),
                expect_role_image_sha256=roles["role_image_sha256"])
            self.assertTrue(result["all_checks_pass"])
            # full coverage: main + RG splits account for every row
            total = sum(b["rows"] for b in result["splits"])
            self.assertEqual(total, len(rows))
            # main split preserves source order of the clean rows (r0,r1,r2)
            main = next(b for b in result["splits"] if b["split"] == "odarm2")
            self.assertEqual(main["rows"], 3)
            self.assertEqual(main["order_chain_sha256"],
                             lay.order_chain_sha256([0, 1, 2]))
            # RG row isolated into its own one-row split with documented bypass
            rg = next(b for b in result["splits"] if b["split"] == "odarm2_rg_a")
            self.assertEqual(rg["rows"], 1)
            self.assertEqual(rg["role_guard_bypassed_rows"], 1)
            self.assertEqual(rg["pool_ok_zero_rows"], 1)
            self.assertEqual(rg["order_chain_sha256"],
                             lay.order_chain_sha256([3]))
            # no truncation anywhere
            for b in result["splits"]:
                self.assertEqual(b["rows_truncated"], 0)
                self.assertEqual(b["verbatim_rows_validated"], b["rows"])

    def test_layout_metric_compatibility_targets_outcomes(self):
        vocab, roles = self._fis()
        tok = a2.SubwordTokenizer(vocab)
        rows = self._rows()[:3]  # clean rows only
        infos = lay.analyze_od_rows_arm2(fmt, probe_mod, diag, tok, rows, 128)
        expect = {
            "rows_total": 3,
            "baseline_feasible": sum(1 for i in infos if i["base_feasible"]),
            "baseline_over_t1024": 0,
            "baseline_role_guard": 0,
            "arm2_over_t1024_full": 0,
            "arm2_over_t1024_feasible": 0,
            "arm2_max_len": max(i["arm_len"] for i in infos),
            "arm2_native_feasible_t1024": sum(
                1 for i in infos
                if i["arm_len"] <= lay.T_BASELINE and i["k_ok"]
                and i["role_guard_ok"]),
        }
        with tempfile.TemporaryDirectory(prefix="arm2-layoutm-") as tmp:
            result, _plan, _m, _n = lay.build_od_eval_layout(
                fmt, gen, probe_mod, diag, tok, vocab, roles, rows, tmp, t=128,
                expect=expect,
                expect_vocab_sha256=ac.vocab_sha256_of(vocab),
                expect_role_image_sha256=roles["role_image_sha256"])
            # targets/outcomes in the binaries match diag.target_and_outcome
            got_t = np.fromfile(str(Path(tmp) / "odarm2_target.bin"),
                                dtype="<f4").reshape(3, ac.K_MAX)
            got_o = np.fromfile(str(Path(tmp) / "odarm2_outcome.bin"),
                                dtype="<i4")
            for idx, item in enumerate(rows):
                t, o = diag.target_and_outcome(item)
                np.testing.assert_allclose(got_t[idx, :len(t)], t, rtol=1e-6)
                self.assertEqual(int(got_o[idx]), o)

    def test_layout_cross_check_mismatch_fails_closed(self):
        vocab, roles = self._fis()
        tok = a2.SubwordTokenizer(vocab)
        rows = self._rows()[:3]
        bad_expect = dict(lay.DEFAULT_EXPECT)  # real pins; won't match synthetic
        with tempfile.TemporaryDirectory(prefix="arm2-layoutx-") as tmp:
            with self.assertRaises(ValueError):
                lay.build_od_eval_layout(
                    fmt, gen, probe_mod, diag, tok, vocab, roles, rows, tmp,
                    t=128, expect=bad_expect,
                    expect_vocab_sha256=ac.vocab_sha256_of(vocab),
                    expect_role_image_sha256=roles["role_image_sha256"])

    def test_layout_over_t_row_fails_closed(self):
        vocab, roles = self._fis()
        tok = a2.SubwordTokenizer(vocab)
        rows = [make_od_row("big", state="alpha beta gamma delta " * 30)]
        with tempfile.TemporaryDirectory(prefix="arm2-layouto-") as tmp:
            with self.assertRaises(ValueError):
                lay.analyze_od_rows_arm2(fmt, probe_mod, diag, tok, rows, 32)

    def test_order_chain_distinguishes_order(self):
        self.assertNotEqual(lay.order_chain_sha256([0, 1, 2]),
                            lay.order_chain_sha256([2, 1, 0]))
        self.assertEqual(lay.order_chain_sha256([0, 1, 2]),
                         lay.order_chain_sha256([0, 1, 2]))


if __name__ == "__main__":
    unittest.main()
