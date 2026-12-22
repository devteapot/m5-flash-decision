#!/usr/bin/env python3
"""
evals/od-adapter/test_format.py — oracle tests for prompt formatting + tokenization.

Uses SYNTHETIC items only and releases no OD data. Fixed role-token append is
tested as eval metadata only. Tests verify:
  - A1 layout: [CLS] state [SEP] instr [SEP] (option [SEP])*K [DECIDE]
  - Tokenizer: verbatim prepare.py regex
  - Special IDs: PAD=0 UNK=1 CLS=2 SEP=3 DECIDE=4
  - OOV → UNK mapping
  - Binary format: uint16 LE tokens, int32 LE len/k
  - Sequence length computation (K+4 non-PAD specials)
  - options() verbatim from predict_letters.py
  - state_text canonical JSON for dicts

Run: python3 -m unittest discover -s evals/od-adapter -p 'test_*.py' -v
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from format import (  # noqa: E402
    CLS_ID, DECIDE_ID, K_MAX, OPTION_ROLE_TOKENS, PAD_ID, _phase1_gen,
    SEP_ID, UNK_ID, build_metadata, build_option_roles, build_split, build_vocab,
    format_a1_tokens, load_vocab_json, options, state_text, tokenize,
    validate_metadata, validate_option_roles,
)

REPO = Path(__file__).resolve().parents[2]
PHASE1_GEN = _phase1_gen()
FORMAT_PY = Path(__file__).with_name("format.py")
CPP_HARNESS = Path(__file__).with_name("option_roles_cpu_test.cpp")
V180_ROLE_SHA = "c37cc58c197fb514d0b9d0527e0c4a6afc3d0435327a984a56b36399ebadf03b"
LEGACY_FORMAT_COMMIT = "b572021defa58d58b16ea952cdaf3f3173eb6b9f"
LEGACY_TRAIN_VOCAB_SHA = "76d9307e882c6187f699e97dd1fa36806161a7ced7e5f288fedb3a4a6a308fb8"
LEGACY_TRAIN_META_SHA = "aebbf5afd136ebf9d19ef40d8aa50ef28077a0d51a133b02044aa65a128abace"


def make_synthetic_item(qtype: str, item_id: str = "syn-1") -> dict:
    """Construct a synthetic OD-schema item (NOT real OD data).

    Content varies deterministically with item_id so different IDs produce
    different token sequences (needed for mock-model diversity tests).
    Uses sum of char codes (not hash()) for cross-run determinism.
    """
    variant = sum(ord(c) for c in item_id) % 5
    if qtype == "noul":
        states = [
            {"policy": "on-premise only", "request": "analyze this data"},
            {"policy": "cloud ok", "request": "summarize the report"},
            {"policy": "restricted", "request": "process payment info"},
            {"policy": "open", "request": "translate this text"},
            {"policy": "hybrid", "request": "review the contract"},
        ]
        return {
            "id": item_id,
            "state": states[variant],
            "question": {
                "type": "noul",
                "instructions": "Does the policy require on-premise processing?",
                "criteria": {
                    "true": "The request contains sensitive data.",
                    "false": "No sensitive data present.",
                },
            },
            "labels": ["no", "yes"],
            "expected": "yes" if variant % 2 == 0 else "no",
            "tier": "standard",
        }
    elif qtype == "choice":
        states = [
            "User asks: write a poem about cats.",
            "User asks: calculate the quarterly revenue.",
            "User asks: what is the weather today?",
            "User asks: debug this python script.",
            "User asks: summarize the meeting notes.",
        ]
        return {
            "id": item_id,
            "state": states[variant],
            "question": {
                "type": "choice",
                "instructions": "Classify the task type.",
                "criteria": {
                    "creative": "Compose original text.",
                    "analysis": "Compute statistics.",
                    "chat": "Casual conversation.",
                },
            },
            "labels": ["creative", "analysis", "chat"],
            "expected": ["creative", "analysis", "chat"][variant % 3],
            "tier": "easy",
        }
    else:  # score
        states = [
            "Fix the bug in line 42.",
            "Add a new feature to the dashboard.",
            "Refactor the entire authentication module.",
            "Write a sorting algorithm from scratch.",
            "Design a distributed caching system.",
        ]
        return {
            "id": item_id,
            "state": states[variant],
            "question": {
                "type": "score",
                "instructions": "Rate the task difficulty.",
                "criteria": [
                    "trivial: a greeting or formatting change",
                    "routine: standard code fix",
                    "involved: multi-part investigation",
                    "hard: novel research problem",
                ],
            },
            "labels": ["0", "1", "2", "3"],
            "expected": str(variant % 4),
            "tier": "judge",
        }


def write_items(path: Path, items: list[dict]) -> None:
    path.write_text("".join(json.dumps(item) + "\n" for item in items))


def refresh_role_fingerprint(roles: dict) -> None:
    """Recompute a tampered image's hash to test semantic, not just stale-hash, rejection."""
    roles.pop("role_image_sha256", None)
    canonical = json.dumps(roles, sort_keys=True, separators=(",", ":"))
    roles["role_image_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_opt_in_format_cli(items_path: Path, out_dir: Path, *,
                          vocab_path: Path | None = None,
                          max_seq_len: int = 256) -> subprocess.CompletedProcess:
    command = [sys.executable, str(FORMAT_PY), "--items", str(items_path),
               "--out", str(out_dir), "--max-seq-len", str(max_seq_len),
               "--split", "val", "--emit-option-roles"]
    if vocab_path is not None:
        command.extend(["--vocab", str(vocab_path)])
    return subprocess.run(command, capture_output=True, text=True, timeout=60)


def run_legacy_format_cli(script_path: Path, items_path: Path, out_dir: Path, *,
                          vocab_path: Path | None = None,
                          max_seq_len: int = 256) -> subprocess.CompletedProcess:
    """Run without --emit-option-roles, including for the current formatter."""
    command = [sys.executable, "-S", str(script_path), "--items", str(items_path),
               "--out", str(out_dir), "--max-seq-len", str(max_seq_len),
               "--split", "val"]
    if vocab_path is not None:
        command.extend(["--vocab", str(vocab_path)])
    return subprocess.run(command, cwd=REPO, capture_output=True, text=True, timeout=60)


class TestTokenizer(unittest.TestCase):
    def test_lowercase(self):
        self.assertEqual(tokenize("Hello World"), ["hello", "world"])

    def test_punctuation_split(self):
        self.assertEqual(tokenize("foo,bar!"), ["foo", ",", "bar", "!"])

    def test_numbers(self):
        self.assertEqual(tokenize("abc123 def"), ["abc123", "def"])

    def test_mixed(self):
        result = tokenize("The quick-brown fox jumps over 13 lazy dogs.")
        self.assertIn("quick", result)
        self.assertIn("-", result)
        self.assertIn("13", result)
        self.assertIn(".", result)


class TestStateText(unittest.TestCase):
    def test_string_passthrough(self):
        self.assertEqual(state_text("hello world"), "hello world")

    def test_dict_canonical_json(self):
        result = state_text({"b": 2, "a": 1})
        self.assertEqual(result, '{"a":1,"b":2}')  # sort_keys, compact

    def test_dict_nested(self):
        result = state_text({"x": {"y": [1, 2]}})
        self.assertEqual(result, '{"x":{"y":[1,2]}}')


class TestOptions(unittest.TestCase):
    def test_noul_options(self):
        item = make_synthetic_item("noul")
        opts = options(item["question"])
        self.assertEqual(len(opts), 2)
        self.assertEqual(opts[0]["id"], "true")
        self.assertEqual(opts[1]["id"], "false")
        self.assertTrue(opts[0]["description"].startswith("true: "))
        self.assertTrue(opts[1]["description"].startswith("false: "))

    def test_choice_dict_options(self):
        item = make_synthetic_item("choice")
        opts = options(item["question"])
        self.assertEqual(len(opts), 3)
        self.assertEqual([o["id"] for o in opts], ["creative", "analysis", "chat"])

    def test_score_options(self):
        item = make_synthetic_item("score")
        opts = options(item["question"])
        self.assertEqual(len(opts), 4)
        self.assertEqual([o["id"] for o in opts], ["0", "1", "2", "3"])


class TestA1Layout(unittest.TestCase):
    def setUp(self):
        # Build a small vocab from synthetic items
        self.items = [make_synthetic_item(t) for t in ("noul", "choice", "score")]
        self.vocab = build_vocab(self.items)

    def test_special_ids(self):
        self.assertEqual(PAD_ID, 0)
        self.assertEqual(UNK_ID, 1)
        self.assertEqual(CLS_ID, 2)
        self.assertEqual(SEP_ID, 3)
        self.assertEqual(DECIDE_ID, 4)

    def test_cls_first(self):
        item = make_synthetic_item("choice")
        ids, _ = format_a1_tokens(item, self.vocab, 1024)
        self.assertEqual(ids[0], CLS_ID)

    def test_decide_last_valid(self):
        item = make_synthetic_item("choice")
        ids, valid_len = format_a1_tokens(item, self.vocab, 1024)
        self.assertEqual(ids[valid_len - 1], DECIDE_ID)

    def test_pad_right(self):
        item = make_synthetic_item("choice")
        ids, valid_len = format_a1_tokens(item, self.vocab, 1024)
        for i in range(valid_len, 1024):
            self.assertEqual(ids[i], PAD_ID)

    def test_sep_count(self):
        """K+4 non-PAD specials: CLS + SEP + SEP + K*(SEP) + DECIDE = K+4."""
        item = make_synthetic_item("choice")  # K=3
        ids, valid_len = format_a1_tokens(item, self.vocab, 1024)
        valid_ids = ids[:valid_len]
        n_cls = sum(1 for x in valid_ids if x == CLS_ID)
        n_sep = sum(1 for x in valid_ids if x == SEP_ID)
        n_decide = sum(1 for x in valid_ids if x == DECIDE_ID)
        # CLS=1, DECIDE=1, SEP = 2 + K (one after instr, one after each option)
        self.assertEqual(n_cls, 1)
        self.assertEqual(n_decide, 1)
        self.assertEqual(n_sep, 2 + 3)  # K=3

    def test_seq_len_exceeds_max_raises(self):
        item = make_synthetic_item("choice")
        with self.assertRaises(ValueError):
            format_a1_tokens(item, self.vocab, 10)  # way too small

    def test_oov_maps_to_unk(self):
        item = make_synthetic_item("choice")
        empty_vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"])}
        ids, _ = format_a1_tokens(item, empty_vocab, 1024)
        # All non-special tokens should be UNK
        non_special = [x for x in ids if x not in (PAD_ID, CLS_ID, SEP_ID, DECIDE_ID)]
        self.assertTrue(all(x == UNK_ID for x in non_special))


class TestBinaryFormat(unittest.TestCase):
    def setUp(self):
        self.items = [make_synthetic_item(t, f"syn-{i}")
                      for i, t in enumerate(("noul", "choice", "score"))]
        self.vocab = build_vocab(self.items)

    def test_build_split_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = build_split(self.items, self.vocab, 256, "val", tmp)
            self.assertEqual(meta["num_examples"], 3)
            self.assertTrue((Path(tmp) / "val_tokens.bin").exists())
            self.assertTrue((Path(tmp) / "val_len.bin").exists())
            self.assertTrue((Path(tmp) / "val_k.bin").exists())

    def test_tokens_binary_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_split(self.items, self.vocab, 256, "val", tmp)
            with open(Path(tmp) / "val_tokens.bin", "rb") as f:
                data = f.read()
            # uint16 LE: 3 items * 256 max_seq_len * 2 bytes
            self.assertEqual(len(data), 3 * 256 * 2)
            # First token should be CLS_ID=2
            first = struct.unpack("<H", data[:2])[0]
            self.assertEqual(first, CLS_ID)

    def test_len_binary_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_split(self.items, self.vocab, 256, "val", tmp)
            with open(Path(tmp) / "val_len.bin", "rb") as f:
                data = f.read()
            # int32 LE: 3 items * 4 bytes
            self.assertEqual(len(data), 3 * 4)
            lens = struct.unpack("<3i", data)
            for length in lens:
                self.assertGreater(length, 0)
                self.assertLessEqual(length, 256)

    def test_k_binary_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_split(self.items, self.vocab, 256, "val", tmp)
            with open(Path(tmp) / "val_k.bin", "rb") as f:
                data = f.read()
            ks = struct.unpack("<3i", data)
            # noul K=2, choice K=3, score K=4
            self.assertEqual(list(ks), [2, 3, 4])

    def test_decide_at_len_minus_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_split(self.items, self.vocab, 256, "val", tmp)
            with open(Path(tmp) / "val_tokens.bin", "rb") as f:
                tokens = struct.unpack(f"<{3*256}H", f.read())
            with open(Path(tmp) / "val_len.bin", "rb") as f:
                lens = struct.unpack("<3i", f.read())
            for i, length in enumerate(lens):
                offset = i * 256
                self.assertEqual(tokens[offset + length - 1], DECIDE_ID)


class TestBuildVocab(unittest.TestCase):
    def test_special_tokens_first(self):
        items = [make_synthetic_item("choice")]
        vocab = build_vocab(items)
        self.assertEqual(vocab["[PAD]"], 0)
        self.assertEqual(vocab["[UNK]"], 1)
        self.assertEqual(vocab["[CLS]"], 2)
        self.assertEqual(vocab["[SEP]"], 3)
        self.assertEqual(vocab["[DECIDE]"], 4)

    def test_content_tokens_after_specials(self):
        items = [make_synthetic_item("choice")]
        vocab = build_vocab(items)
        # All content tokens should have IDs >= 5
        for tok, idx in vocab.items():
            if tok not in ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"):
                self.assertGreaterEqual(idx, 5)

    def test_deterministic(self):
        items = [make_synthetic_item(t) for t in ("noul", "choice", "score")]
        v1 = build_vocab(items)
        v2 = build_vocab(items)
        self.assertEqual(v1, v2)


class TestLegacyCliBytePreservation(unittest.TestCase):
    """Byte-compare default mode with the pre-opt-in formatter from b572021."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="od-legacy-format-")
        cls.legacy_py = Path(cls._tmp.name) / "legacy_format.py"
        result = subprocess.run(
            ["git", "-C", str(REPO), "show",
             f"{LEGACY_FORMAT_COMMIT}:evals/od-adapter/format.py"],
            capture_output=True, timeout=60,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
        cls.legacy_py.write_bytes(result.stdout)
        spec = importlib.util.spec_from_file_location("od_legacy_format", cls.legacy_py)
        cls.legacy_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.legacy_module)
        cls.train = {
            "id": "train", "state": "alpha",
            "question": {"type": "choice", "instructions": "beta",
                         "criteria": {"x": "gamma"}},
            "labels": ["x"], "expected": "x", "tier": "standard",
        }
        cls.val = {
            "id": "val", "state": "option 7",
            "question": {"type": "choice", "instructions": "choose",
                         "criteria": {"x": "gamma"}},
            "labels": ["x"], "expected": "x", "tier": "standard",
        }

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def run_pair(self, root: Path, items: list[dict], *, vocab_path: Path | None = None,
                 precreate_out: bool = False):
        items_path = root / "items.jsonl"
        write_items(items_path, items)
        runs = []
        for name, script in (("legacy", self.legacy_py), ("current", FORMAT_PY)):
            out = root / name
            if precreate_out:
                out.mkdir()
            result = run_legacy_format_cli(
                script, items_path, out, vocab_path=vocab_path, max_seq_len=256)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            runs.append((result, out))
        (legacy_result, legacy_out), (current_result, current_out) = runs
        self.assertEqual(current_result.stdout, legacy_result.stdout)
        self.assertEqual(current_result.stderr, legacy_result.stderr)
        legacy_files = sorted(path.name for path in legacy_out.iterdir())
        current_files = sorted(path.name for path in current_out.iterdir())
        self.assertEqual(current_files, legacy_files)
        for name in legacy_files:
            with self.subTest(file=name):
                self.assertEqual((current_out / name).read_bytes(),
                                 (legacy_out / name).read_bytes())
        return legacy_out, current_out

    def test_built_vocab_default_preserves_exact_pod_data_train_val_case(self):
        with tempfile.TemporaryDirectory(prefix="od-legacy-built-") as tmp:
            legacy_out, current_out = self.run_pair(
                Path(tmp), [self.train], precreate_out=True)
            self.assertEqual(
                hashlib.sha256((current_out / "vocab.json").read_bytes()).hexdigest(),
                LEGACY_TRAIN_VOCAB_SHA,
            )
            self.assertEqual(
                hashlib.sha256((current_out / "meta.json").read_bytes()).hexdigest(),
                LEGACY_TRAIN_META_SHA,
            )
            meta = json.loads((current_out / "meta.json").read_text())
            self.assertEqual(set(meta), {
                "split", "num_examples", "max_seq_len", "max_observed_len",
                "min_observed_len", "k_values", "vocab_size", "k_max",
                "pad_id", "decide_id",
            })

        legacy_vocab = self.legacy_module.build_vocab([self.train])
        current_vocab = build_vocab([self.train])
        self.assertEqual(len(legacy_vocab), 10)
        self.assertEqual(current_vocab, legacy_vocab)
        legacy_tokens = self.legacy_module.format_a1_tokens(self.val, legacy_vocab, 256)
        current_tokens = format_a1_tokens(self.val, current_vocab, 256)
        self.assertEqual(current_tokens, legacy_tokens)
        self.assertEqual(current_tokens[0][:current_tokens[1]],
                         [2, 1, 1, 3, 1, 3, 7, 8, 9, 3, 4])

        role_vocab = build_vocab([self.train], include_option_roles=True)
        role_tokens = format_a1_tokens(self.val, role_vocab, 256)
        self.assertEqual(len(role_vocab), 21)
        self.assertEqual(role_tokens[0][:role_tokens[1]],
                         [2, 10, 19, 3, 1, 3, 7, 8, 9, 3, 4])
        self.assertNotEqual(role_tokens, legacy_tokens)

    def test_supplied_vocab_default_preserves_bytes_and_omits_vocab_json(self):
        with tempfile.TemporaryDirectory(prefix="od-legacy-supplied-") as tmp:
            root = Path(tmp)
            supplied = self.legacy_module.build_vocab([self.train])
            vocab_path = root / "supplied.json"
            vocab_path.write_text(json.dumps(supplied))
            before = vocab_path.read_bytes()
            legacy_out, current_out = self.run_pair(
                root, [self.val], vocab_path=vocab_path, precreate_out=False)
            self.assertEqual(vocab_path.read_bytes(), before)
            self.assertFalse((legacy_out / "vocab.json").exists())
            self.assertFalse((current_out / "vocab.json").exists())
            meta = json.loads((current_out / "meta.json").read_text())
            self.assertEqual(set(meta), {
                "split", "num_examples", "max_seq_len", "max_observed_len",
                "min_observed_len", "k_values", "vocab_size", "k_max",
                "pad_id", "decide_id",
            })
            valid_len = struct.unpack("<i", (current_out / "val_len.bin").read_bytes())[0]
            tokens = struct.unpack("<256H", (current_out / "val_tokens.bin").read_bytes())
            self.assertEqual(list(tokens[:valid_len]),
                             [2, 1, 1, 3, 1, 3, 7, 8, 9, 3, 4])


class TestOptionRoleVocab(unittest.TestCase):
    def setUp(self):
        self.items = [make_synthetic_item(t) for t in ("noul", "choice", "score")]
        self.legacy = build_vocab(self.items, include_option_roles=False)
        self.vocab = build_vocab(self.items, include_option_roles=True)

    def test_role_tokens_append_without_remapping_or_a1_changes(self):
        missing = [tok for tok in OPTION_ROLE_TOKENS if tok not in self.legacy]
        self.assertTrue(missing, "fixture must exercise role-token append")
        appended = [tok for tok in self.vocab if tok not in self.legacy]
        self.assertEqual(appended, missing)
        self.assertEqual(len(self.vocab), len(self.legacy) + len(missing))
        for tok, token_id in self.legacy.items():
            self.assertEqual(self.vocab[tok], token_id)
        for offset, tok in enumerate(missing):
            self.assertEqual(self.vocab[tok], len(self.legacy) + offset)
        for item in self.items:
            with self.subTest(item=item["id"]):
                self.assertEqual(
                    format_a1_tokens(item, self.legacy, 512),
                    format_a1_tokens(item, self.vocab, 512),
                )
        self.assertTrue(validate_option_roles(build_option_roles(self.vocab), self.vocab))

    def test_extra_specials_precede_appended_role_tokens(self):
        legacy = build_vocab(self.items, ["[EXTRA]"], include_option_roles=False)
        vocab = build_vocab(self.items, ["[EXTRA]"], include_option_roles=True)
        self.assertEqual(vocab["[EXTRA]"], len(legacy) - 1)
        for tok, token_id in legacy.items():
            self.assertEqual(vocab[tok], token_id)
        missing = [tok for tok in OPTION_ROLE_TOKENS if tok not in legacy]
        self.assertEqual([tok for tok in vocab if tok not in legacy], missing)
        for offset, tok in enumerate(missing):
            self.assertEqual(vocab[tok], len(legacy) + offset)

    def test_exact_v180_generator_contract_and_fingerprint(self):
        vocab = PHASE1_GEN.build_vocab()
        self.assertEqual(len(vocab), 180)
        roles = build_option_roles(vocab)
        self.assertEqual(roles, PHASE1_GEN.build_option_roles(vocab))
        self.assertEqual(roles["role_image_sha256"], V180_ROLE_SHA)
        self.assertEqual(roles["numeric_value_ids"], list(range(7, 119)))
        self.assertEqual((vocab["+"], vocab[","]), (5, 6))
        self.assertNotIn(5, roles["numeric_value_ids"])
        self.assertNotIn(6, roles["numeric_value_ids"])
        self.assertEqual(
            [roles["option_number_ids"][str(k)] for k in range(1, 9)],
            [20, 31, 42, 53, 64, 75, 86, 97],
        )
        overlap = set(roles["numeric_value_ids"]) & set(roles["option_number_ids"].values())
        self.assertEqual(len(overlap), 8)  # legitimate span-scoped overlap
        self.assertTrue(validate_option_roles(copy.deepcopy(roles), vocab))
        reversed_vocab = dict(reversed(list(vocab.items())))
        self.assertEqual(build_option_roles(reversed_vocab), roles)
        self.assertTrue(validate_option_roles(roles, reversed_vocab))

    def test_duplicate_vocab_json_keys_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vocab.json"
            path.write_text('{"[PAD]":0,"[PAD]":0}')
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                load_vocab_json(path)


class TestOptionRoleMetadata(unittest.TestCase):
    def setUp(self):
        self.items = [make_synthetic_item(t) for t in ("noul", "choice", "score")]
        self.vocab = build_vocab(self.items, include_option_roles=True)
        self.roles = build_option_roles(self.vocab)
        self.split_meta = {
            "split": "val",
            "num_examples": 3,
            "max_seq_len": 256,
            "max_observed_len": 200,
            "min_observed_len": 100,
            "k_values": [2, 3, 4],
        }
        self.meta = build_metadata(self.split_meta, self.vocab)

    def test_root_and_role_metadata_are_complete(self):
        expected = {
            "vocab_size": len(self.vocab),
            "k_max": K_MAX,
            "pad_id": PAD_ID,
            "unk_id": UNK_ID,
            "cls_id": CLS_ID,
            "sep_id": SEP_ID,
            "decide_id": DECIDE_ID,
            "max_seq_len": 256,
        }
        for field, value in expected.items():
            self.assertEqual(self.meta[field], value)
        self.assertEqual(self.meta["option_roles"], self.roles)
        self.assertTrue(validate_metadata(self.meta, self.vocab))
        roundtrip = json.loads(json.dumps(self.meta, indent=2))
        self.assertTrue(validate_metadata(roundtrip, self.vocab))
        self.assertEqual(roundtrip["option_roles"]["role_image_sha256"],
                         self.roles["role_image_sha256"])

    def test_max_seq_len_bounds(self):
        for value in (1, 65535):
            with self.subTest(valid=value):
                meta = build_metadata({"max_seq_len": value}, self.vocab)
                self.assertTrue(validate_metadata(meta, self.vocab))
        for value in (-1, 0, 65536, True, 1.5):
            with self.subTest(invalid=value):
                with self.assertRaises(ValueError):
                    build_metadata({"max_seq_len": value}, self.vocab)

    def test_fail_closed_role_and_root_mutations(self):
        mutations = []

        def add(name, mutate, *, refresh=False):
            meta = copy.deepcopy(self.meta)
            mutate(meta)
            if refresh:
                refresh_role_fingerprint(meta["option_roles"])
            mutations.append((name, meta))

        add("missing_roles", lambda m: m.pop("option_roles"))
        add("missing_inverse", lambda m: m["option_roles"]["option_number_values"].pop(
            str(m["option_roles"]["option_number_ids"]["1"])), refresh=True)

        def wrong_keyword(m):
            m["option_roles"]["option_keyword_ids"] = [self.vocab["the"]]
        add("wrong_in_range_keyword", wrong_keyword, refresh=True)

        def wrong_colon(m):
            m["option_roles"]["colon_ids"] = [self.vocab["policy"]]
        add("wrong_in_range_colon", wrong_colon, refresh=True)

        def permute_numerics(m):
            ids = m["option_roles"]["numeric_value_ids"]
            ids[0], ids[1] = ids[1], ids[0]
        add("permuted_numerics", permute_numerics, refresh=True)

        def permute_option_numbers(m):
            roles = m["option_roles"]
            ids = roles["option_number_ids"]
            ids["1"], ids["2"] = ids["2"], ids["1"]
            roles["option_number_values"] = {
                str(token_id): int(number) for number, token_id in ids.items()
            }
        add("permuted_option_numbers", permute_option_numbers, refresh=True)
        add("stale_fingerprint", permute_numerics)

        def recomputed_tamper(m):
            m["option_roles"]["numeric_value_ids"].pop()
        add("recomputed_tampered_fingerprint", recomputed_tamper, refresh=True)
        add("unknown_field", lambda m: m["option_roles"].__setitem__("unexpected", 1),
            refresh=True)
        add("wrong_type", lambda m: m["option_roles"].__setitem__(
            "numeric_value_ids", "7..118"))
        add("duplicate_numeric", lambda m: m["option_roles"]["numeric_value_ids"].insert(
            1, m["option_roles"]["numeric_value_ids"][0]), refresh=True)
        add("out_of_range", lambda m: m["option_roles"].__setitem__(
            "option_keyword_ids", [len(self.vocab)]), refresh=True)
        add("root_sep_mismatch", lambda m: m.__setitem__("sep_id", DECIDE_ID))
        add("root_vocab_size_mismatch", lambda m: m.__setitem__(
            "vocab_size", len(self.vocab) + 1))
        add("root_k_max_mismatch", lambda m: m.__setitem__("k_max", K_MAX - 1))
        add("missing_root_pad", lambda m: m.pop("pad_id"))

        for name, meta in mutations:
            with self.subTest(mutation=name):
                with self.assertRaises(ValueError):
                    validate_metadata(meta, self.vocab)

        tampered_roles = copy.deepcopy(self.roles)
        tampered_roles["colon_ids"] = [self.vocab["policy"]]
        refresh_role_fingerprint(tampered_roles)
        with self.assertRaises(ValueError):
            build_metadata(self.split_meta, self.vocab, roles=tampered_roles)


class TestOptionRoleCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="od-option-roles-cli-")
        self.root = Path(self._tmp.name)
        self.items = [make_synthetic_item(t) for t in ("noul", "choice", "score")]
        self.items_path = self.root / "items.jsonl"
        write_items(self.items_path, self.items)

    def tearDown(self):
        self._tmp.cleanup()

    def assert_cli_ok(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def assert_no_output(self, out: Path):
        self.assertFalse((out / "meta.json").exists())
        self.assertFalse((out / "vocab.json").exists())
        self.assertEqual(list(out.glob("*.bin")) if out.exists() else [], [])

    def test_built_vocab_emission_is_complete_and_deterministic(self):
        out1, out2 = self.root / "out1", self.root / "out2"
        self.assert_cli_ok(run_opt_in_format_cli(self.items_path, out1))
        self.assert_cli_ok(run_opt_in_format_cli(self.items_path, out2))
        filenames = ("vocab.json", "meta.json", "val_tokens.bin", "val_len.bin",
                     "val_k.bin", "val_target.bin", "val_outcome.bin")
        for name in filenames:
            with self.subTest(file=name):
                self.assertEqual((out1 / name).read_bytes(), (out2 / name).read_bytes())
        vocab = load_vocab_json(out1 / "vocab.json")
        meta = json.loads((out1 / "meta.json").read_text())
        self.assertEqual(vocab, build_vocab(self.items, include_option_roles=True))
        self.assertTrue(validate_metadata(meta, vocab))
        self.assertEqual(meta["num_examples"], 3)
        self.assertEqual(meta["k_values"], [2, 3, 4])
        self.assertEqual(meta["option_roles"], build_option_roles(vocab))

    def test_supplied_vocab_appends_missing_roles_without_modifying_input(self):
        supplied = build_vocab(self.items, ["[EXTRA]"], include_option_roles=False)
        expected = build_vocab(self.items, ["[EXTRA]"], include_option_roles=True)
        self.assertLess(len(supplied), len(expected))
        vocab_path = self.root / "supplied.json"
        vocab_path.write_text(json.dumps(supplied, indent=3))
        before = hashlib.sha256(vocab_path.read_bytes()).hexdigest()
        out = self.root / "out"
        self.assert_cli_ok(run_opt_in_format_cli(self.items_path, out, vocab_path=vocab_path))
        self.assertTrue((out / "vocab.json").exists())
        emitted = load_vocab_json(out / "vocab.json")
        self.assertEqual(emitted, expected)
        for token, token_id in supplied.items():
            self.assertEqual(emitted[token], token_id)
        self.assertEqual(hashlib.sha256(vocab_path.read_bytes()).hexdigest(), before)
        meta = json.loads((out / "meta.json").read_text())
        self.assertTrue(validate_metadata(meta, emitted))

    def test_invalid_supplied_vocab_fails_before_output(self):
        base = build_vocab(self.items, include_option_roles=True)
        cases = []

        wrong_special = copy.deepcopy(base)
        wrong_special["[SEP]"] = DECIDE_ID
        cases.append(("wrong_special", json.dumps(wrong_special), "OD vocab requires"))

        missing_role = copy.deepcopy(base)
        missing_role.pop(":")
        cases.append(("missing_role", json.dumps(missing_role), "contiguous from zero"))

        duplicate = json.dumps(base).replace(
            '"[SEP]": 3', '"[SEP]": 3, "[SEP]": 3', 1)
        self.assertNotEqual(duplicate, json.dumps(base))
        cases.append(("duplicate_key", duplicate, "duplicate JSON key"))

        for name, text, error in cases:
            with self.subTest(case=name):
                vocab_path = self.root / f"{name}.json"
                vocab_path.write_text(text)
                out = self.root / f"out-{name}"
                result = run_opt_in_format_cli(self.items_path, out, vocab_path=vocab_path)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assert_no_output(out)

    def test_invalid_k_and_max_seq_len_fail_before_binary_output(self):
        for k in (0, K_MAX + 1):
            with self.subTest(K=k):
                item = make_synthetic_item("choice", f"bad-k-{k}")
                item["question"]["criteria"] = {
                    str(i): "synthetic description" for i in range(k)
                }
                items_path = self.root / f"bad-k-{k}.jsonl"
                write_items(items_path, [item])
                out = self.root / f"out-k-{k}"
                result = run_opt_in_format_cli(items_path, out)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"K={k} outside [1, {K_MAX}]", result.stderr)
                self.assert_no_output(out)

        for value in (-1, 0, 65536):
            with self.subTest(max_seq_len=value):
                out = self.root / f"out-len-{value}"
                result = run_opt_in_format_cli(self.items_path, out, max_seq_len=value)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("invalid --max-seq-len", result.stderr)
                self.assert_no_output(out)


@unittest.skipUnless(shutil.which("g++"), "g++ not available")
class TestOptionRoleCppConsumer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._build_tmp = tempfile.TemporaryDirectory(prefix="od-option-roles-build-")
        cls.binary = Path(cls._build_tmp.name) / "option_roles_cpu_test"
        cls.compile_command = [
            shutil.which("g++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
            "-I", str(REPO), str(CPP_HARNESS), "-o", str(cls.binary),
        ]
        result = subprocess.run(cls.compile_command, capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            cls._build_tmp.cleanup()
            raise RuntimeError("OD CPU harness build failed:\n" + result.stdout + result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls._build_tmp.cleanup()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="od-option-roles-cpp-")
        self.root = Path(self._tmp.name)
        self.items = [make_synthetic_item(t) for t in ("noul", "choice", "score")]

    def tearDown(self):
        self._tmp.cleanup()

    def run_harness(self, *args):
        command = [str(self.binary), *(str(arg) for arg in args)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def make_fixture(self, name, *, items=None, vocab=None):
        items = self.items if items is None else items
        items_path = self.root / f"{name}.jsonl"
        write_items(items_path, items)
        vocab_path = None
        if vocab is not None:
            vocab_path = self.root / f"{name}-supplied-vocab.json"
            vocab_path.write_text(json.dumps(vocab, indent=2))
        out = self.root / name
        result = run_opt_in_format_cli(items_path, out, vocab_path=vocab_path)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return out

    def make_direct_role_fixture(self, name, item, vocab, *, validate_k_bounds=True):
        """Build a direct role fixture; False intentionally bypasses the adapter guard."""
        out = self.root / name
        split_meta = build_split([item], vocab, 256, "val", out,
                                 validate_k_bounds=validate_k_bounds)
        meta = build_metadata(split_meta, vocab)
        with open(out / "vocab.json", "w", encoding="utf-8") as f:
            json.dump(vocab, f, ensure_ascii=False)
        with open(out / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        return out

    def test_load_meta_accepts_cli_output_and_rejects_tampering(self):
        self.items[0]["state"] = "option is best"  # ordinary prose, not a header candidate
        good = self.make_fixture("good")
        vocab = load_vocab_json(good / "vocab.json")
        meta = json.loads((good / "meta.json").read_text())
        loaded = self.run_harness("load", good)
        self.assertIn(f"vocab={len(vocab)}", loaded.stdout)
        self.assertIn(meta["option_roles"]["role_image_sha256"], loaded.stdout)
        # No row has a pre-SEP canonical header. With n=0 and K>0, model.cu
        # sets pool_ok=0 and retains the [DECIDE] fallback.
        fallback = self.run_harness("expect-spans-accept", good, "val")
        self.assertIn("rejected=0", fallback.stdout)
        self.assertIn("headers=0", fallback.stdout)
        self.assertIn("zero_header_rows=3", fallback.stdout)

        roles = meta["option_roles"]
        used = set(range(5)) | set(roles["numeric_value_ids"]) | {
            roles["sep_id"], roles["decide_id"], *roles["option_keyword_ids"],
            *roles["colon_ids"], *roles["option_number_ids"].values(),
        }
        nonrole_ids = sorted(token_id for token_id in vocab.values() if token_id not in used)
        self.assertGreaterEqual(len(nonrole_ids), 2)

        def missing_inverse(m):
            r = m["option_roles"]
            r["option_number_values"].pop(str(r["option_number_ids"]["1"]))

        def wrong_keyword(m):
            m["option_roles"]["option_keyword_ids"] = [nonrole_ids[0]]

        def wrong_colon(m):
            m["option_roles"]["colon_ids"] = [nonrole_ids[1]]

        def permute_numerics(m):
            ids = m["option_roles"]["numeric_value_ids"]
            ids[0], ids[1] = ids[1], ids[0]

        def remove_numeric(m):
            m["option_roles"]["numeric_value_ids"].pop()

        mutations = (
            ("missing_roles", lambda m: m.pop("option_roles"), False),
            ("missing_inverse", missing_inverse, True),
            ("wrong_in_range_keyword", wrong_keyword, True),
            ("wrong_in_range_colon", wrong_colon, True),
            ("permuted_numerics", permute_numerics, True),
            ("stale_fingerprint", remove_numeric, False),
            ("recomputed_tampered_fingerprint", remove_numeric, True),
            ("unknown_field", lambda m: m["option_roles"].__setitem__("unexpected", 1), True),
            ("root_sep_mismatch", lambda m: m.__setitem__("sep_id", DECIDE_ID), False),
        )
        for name, mutate, refresh in mutations:
            with self.subTest(mutation=name):
                bad = self.root / "bad" / name
                shutil.copytree(good, bad)
                mutated = copy.deepcopy(meta)
                mutate(mutated)
                if refresh:
                    refresh_role_fingerprint(mutated["option_roles"])
                (bad / "meta.json").write_text(json.dumps(mutated, indent=2))
                with self.assertRaises(ValueError):
                    validate_metadata(mutated, vocab)
                rejected = self.run_harness("expect-reject", bad)
                self.assertIn("rejected=", rejected.stdout)

        with self.subTest(mutation="duplicate_json_key"):
            bad = self.root / "bad" / "duplicate_json_key"
            shutil.copytree(good, bad)
            path = bad / "meta.json"
            text = path.read_text()
            needle = f'"vocab_size": {len(vocab)},'
            self.assertIn(needle, text)
            path.write_text(text.replace(
                needle, needle + f'\n  "vocab_size": {len(vocab)},', 1))
            rejected = self.run_harness("expect-reject", bad)
            self.assertIn("rejected=", rejected.stdout)

    def test_supplied_v180_output_loads_with_exact_fingerprint(self):
        vocab = PHASE1_GEN.build_vocab()
        out = self.make_fixture("v180", vocab=vocab)
        emitted_vocab = load_vocab_json(out / "vocab.json")
        meta = json.loads((out / "meta.json").read_text())
        self.assertEqual(emitted_vocab, vocab)
        self.assertTrue(validate_metadata(meta, emitted_vocab))
        self.assertEqual(meta["option_roles"]["role_image_sha256"], V180_ROLE_SHA)
        loaded = self.run_harness("load", out)
        self.assertIn("vocab=180", loaded.stdout)
        self.assertIn(V180_ROLE_SHA, loaded.stdout)

    def test_synthetic_v180_generator_output_is_role_complete_compatible(self):
        """synthetic_v180.py items must pass the role-complete contract.

        Regression: the generator's pre-SEP state prose used 'option N has ...'
        phrasing, which format.py --emit-option-roles and the C++ span validator
        (validate_sequence_spans) both reject fail-closed as option-header
        candidates — making the approved synthetic V180 real-model benchmark
        unrunnable on current main (legacy output also fails C++ load_meta).
        State prose now uses 'choice N has ...', so no header candidate exists
        and every row keeps the ordinary A1 [DECIDE] fallback readout.
        """
        import synthetic_v180
        items = synthetic_v180.generate_items(num_per_type=2)
        self.assertEqual(len(items), 6)
        stats = synthetic_v180.verify_v180_compatible(items)
        self.assertGreaterEqual(stats["coverage"], 0.97)
        self.assertEqual(stats["oov_tokens"], ["false", "true"])
        out = self.make_fixture("v180-gen", items=items,
                                vocab=PHASE1_GEN.build_vocab())
        loaded = self.run_harness("load", out)
        self.assertIn("vocab=180", loaded.stdout)
        self.assertIn(V180_ROLE_SHA, loaded.stdout)
        spans = self.run_harness("expect-spans-accept", out, "val")
        self.assertIn("rejected=0", spans.stdout)
        self.assertIn("headers=0", spans.stdout)
        self.assertIn(f"zero_header_rows={len(items)}", spans.stdout)

    def test_unicode_digit_is_nonnumeric_in_python_and_cpp(self):
        item = make_synthetic_item("choice", "unicode-digit")
        item["state"] = "unicode ١"
        out = self.make_fixture("unicode-digit", items=[item])
        vocab = load_vocab_json(out / "vocab.json")
        meta = json.loads((out / "meta.json").read_text())
        unicode_id = vocab["١"]
        self.assertIsNotNone(re.fullmatch(r"\d+", "١"))
        self.assertIsNone(re.fullmatch(r"[0-9]+", "١"))
        self.assertNotIn(unicode_id, meta["option_roles"]["numeric_value_ids"])
        self.assertIn("١".encode("utf-8"), (out / "vocab.json").read_bytes())
        self.assertNotIn(b"\\u0661", (out / "vocab.json").read_bytes())
        loaded = self.run_harness("load", out)
        self.assertIn(meta["option_roles"]["role_image_sha256"], loaded.stdout)

        bad = self.root / "unicode-digit-tampered"
        shutil.copytree(out, bad)
        tampered = copy.deepcopy(meta)
        numeric = tampered["option_roles"]["numeric_value_ids"]
        numeric.append(unicode_id)
        numeric.sort()
        refresh_role_fingerprint(tampered["option_roles"])
        (bad / "meta.json").write_text(json.dumps(tampered, indent=2))
        with self.assertRaises(ValueError):
            validate_metadata(tampered, vocab)
        self.run_harness("expect-reject", bad)

    def test_a1_tokens_are_preserved_but_natural_language_option_prose_is_not_a_header(self):
        base_item = {
            "id": "synthetic-a1-prose",
            "state": "option 1 has quality 0.8 .",
            "question": {
                "type": "choice",
                "instructions": "which option is best",
                "criteria": {"1": "quality 0.8"},
            },
            "labels": ["1"],
            "expected": "1",
            "tier": "standard",
        }
        vocab = PHASE1_GEN.build_vocab()
        vocab_path = self.root / "a1-supplied-vocab.json"
        vocab_path.write_text(json.dumps(vocab))

        # K=1 makes the canonical prose case a pooling hazard, not just a
        # malformed-span case. Opt-in mode rejects both before writing output.
        for name, state in (("malformed", "option 1 has quality 0.8 ."),
                            ("canonical", "option 1 : 0.8")):
            with self.subTest(opt_in_prose=name):
                item = copy.deepcopy(base_item)
                item["id"] = f"synthetic-a1-{name}"
                item["state"] = state
                items_path = self.root / f"a1-{name}.jsonl"
                write_items(items_path, [item])
                out = self.root / f"a1-{name}-opt-in"
                result = run_opt_in_format_cli(items_path, out, vocab_path=vocab_path)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("rejects option-like pre-SEP state prose", result.stderr)
                self.assertFalse((out / "meta.json").exists())
                self.assertFalse((out / "vocab.json").exists())
                self.assertEqual(list(out.glob("*.bin")) if out.exists() else [], [])

        # Default mode remains byte-compatible and unguarded. This is not a
        # claim of universal legacy-A1 safety.
        canonical = copy.deepcopy(base_item)
        canonical["state"] = "option 1 : 0.8"
        canonical_items = self.root / "a1-canonical.jsonl"
        write_items(canonical_items, [canonical])
        legacy_out = self.root / "a1-canonical-legacy"
        legacy_result = run_legacy_format_cli(
            FORMAT_PY, canonical_items, legacy_out, vocab_path=vocab_path)
        self.assertEqual(legacy_result.returncode, 0,
                         legacy_result.stdout + legacy_result.stderr)
        self.assertFalse((legacy_out / "vocab.json").exists())
        self.assertNotIn("option_roles", json.loads((legacy_out / "meta.json").read_text()))

        # Role-complete direct producers are guarded before any binary write.
        item = copy.deepcopy(base_item)
        for name, candidate in (("malformed", item), ("canonical", canonical)):
            with self.subTest(direct_role_prose=name):
                guarded_out = self.root / f"a1-{name}-direct-guarded"
                with self.assertRaisesRegex(ValueError, "rejects option-like pre-SEP state prose"):
                    build_split([candidate], vocab, 256, "val", guarded_out,
                                validate_k_bounds=True)
                self.assertEqual(list(guarded_out.glob("*.bin")), [])
                self.assertFalse((guarded_out / "meta.json").exists())
                self.assertFalse((guarded_out / "vocab.json").exists())

        # Raw C++ controls intentionally bypass the adapter guard with hand-built
        # role-complete metadata. Malformed input fails closed; canonical prose
        # records the remaining raw-consumer pooling hazard.
        out = self.make_direct_role_fixture("a1-prose-direct", item, vocab,
                                            validate_k_bounds=False)
        self.run_harness("load", out)
        rejected = self.run_harness("expect-spans-reject", out, "val")
        self.assertIn("rejected=1", rejected.stdout)
        self.assertIn("error=", rejected.stdout)

        canonical_out = self.make_direct_role_fixture("a1-canonical-direct", canonical, vocab,
                                                      validate_k_bounds=False)
        canonical_span = self.run_harness("expect-spans-accept", canonical_out, "val")
        self.assertIn("headers=1", canonical_span.stdout)

        expected, valid_len = format_a1_tokens(item, vocab, 256)
        tokens = struct.unpack("<256H", (out / "val_tokens.bin").read_bytes())
        lens = struct.unpack("<i", (out / "val_len.bin").read_bytes())
        self.assertEqual(list(tokens), expected)
        self.assertEqual(lens[0], valid_len)
        valid = expected[:valid_len]
        self.assertEqual(tokenize(state_text(item["state"]))[:3], ["option", "1", "has"])
        self.assertEqual(valid[1:4], [vocab["option"], vocab["1"], vocab["has"]])
        self.assertNotEqual(vocab["has"], vocab[":"])
        first_sep = valid.index(SEP_ID)
        colon_positions = [i for i, token_id in enumerate(valid) if token_id == vocab[":"]]
        self.assertTrue(colon_positions)
        self.assertGreater(min(colon_positions), first_sep)

        # Appending metadata roles does not migrate A1 to Gem4 header layout.
        legacy = build_vocab([item], include_option_roles=False)
        complete = build_vocab([item], include_option_roles=True)
        self.assertEqual(format_a1_tokens(item, legacy, 256),
                         format_a1_tokens(item, complete, 256))


if __name__ == "__main__":
    unittest.main()
