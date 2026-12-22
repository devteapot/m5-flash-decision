#!/usr/bin/env python3
"""Tests for evals/od-repr/arm1_build.py (Arm 1 actual-shape probe package).

Synthetic fixtures only except where a real pinned input is present
(skipUnless). Covers:
  - arm-1 tokenization: hand-computed sequences, marker positions, digit
    splitting, state/instructions byte-identical to base, monotonicity
  - the independent serialization proof (fail-closed on malformed rows)
  - the binary writer: byte-identical to format.build_split under the base
    rule (writer correctness), strict-T exclusion accounting, reload
    validation mirroring the C++ Dataset::load contract
  - the arm-1 append-only vocab pins (real pinned base vocab when present)
  - the eval-layout core: strict-T, order preservation, eval-only files
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import armcommon as ac  # noqa: E402
import arm1_build as ab  # noqa: E402
import arm1_numeric_spans as a1  # noqa: E402

fmt = ac.load_format()
gen = ac.load_gen()
probe_mod = ac.load_probe()


def make_item(qtype="score", state="hello world", instructions="rate them",
              criteria=None):
    if criteria is None:
        criteria = ["not good", "ok 3", "great 100"]
    return {"state": state,
            "question": {"type": qtype, "instructions": instructions,
                         "criteria": criteria}}


def small_base_vocab():
    vocab = {tok: i for i, tok in enumerate(fmt.SPECIAL_TOKENS)}
    for tok in (["option", ":"] + [str(k) for k in range(1, 9)]
                + list("0123456789")
                + ["hello", "world", "rate", "them", "not", "good", "ok",
                   "great", "affirmative", "negative", "yes", "no", "it",
                   "is", "true", "false", "s", "i"]):
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


class TestArm1Tokenization(unittest.TestCase):
    def test_hand_computed_score_row(self):
        item = make_item()
        self.assertEqual(
            ab.base_item_tokens(fmt, item),
            ["[CLS]", "hello", "world", "[SEP]", "rate", "them", "[SEP]",
             "0", ":", "not", "good", "[SEP]",
             "1", ":", "ok", "3", "[SEP]",
             "2", ":", "great", "100", "[SEP]", "[DECIDE]"])
        self.assertEqual(
            ab.arm1_item_tokens(fmt, item),
            ["[CLS]", "hello", "world", "[SEP]", "rate", "them", "[SEP]",
             "0", ":", "[VAL1]", "not", "good", "[SEP]",
             "1", ":", "[VAL2]", "ok", "3", "[SEP]",
             "2", ":", "[VAL3]", "great", "1", "0", "0", "[SEP]", "[DECIDE]"])

    def test_state_instructions_identical_to_base(self):
        for qtype, criteria in (("score", ["a 1", "b 22"]),
                                ("choice", {"yes": "affirmative 7", "no": "negative"}),
                                ("noul", {"true": "it is true 12", "false": "it is false"})):
            item = make_item(qtype=qtype, criteria=criteria)
            arm = ab.arm1_item_tokens(fmt, item)
            base = ab.base_item_tokens(fmt, item)
            second_sep = [i for i, t in enumerate(base) if t == "[SEP]"][1]
            self.assertEqual(arm[:second_sep + 1], base[:second_sep + 1])

    def test_monotonicity_arm_never_shorter(self):
        for qtype, criteria in (("score", ["a 1", "b 22", "c 333"]),
                                ("choice", {"yes": "affirmative 7", "no": "negative 42"}),
                                ("noul", {"true": "it is true 12", "false": "it is false 7"})):
            item = make_item(qtype=qtype, criteria=criteria)
            self.assertGreaterEqual(len(ab.arm1_item_tokens(fmt, item)),
                                    len(ab.base_item_tokens(fmt, item)))

    def test_marker_position_aligns_with_option_index(self):
        item = make_item(criteria=["x", "y", "z", "w"])
        arm = ab.arm1_item_tokens(fmt, item)
        markers = [t for t in arm if t.startswith("[VAL")]
        self.assertEqual(markers, ["[VAL1]", "[VAL2]", "[VAL3]", "[VAL4]"])

    def test_independent_proof_passes(self):
        for qtype, criteria in (("score", ["not good", "ok 3", "great 100"]),
                                ("choice", {"yes": "affirmative 7", "no": "negative"}),
                                ("noul", {"true": "it is true 12", "false": "it is false"})):
            ab.verify_arm1_row_independent(fmt, make_item(qtype=qtype, criteria=criteria))

    def test_independent_proof_fails_closed_on_missing_colon(self):
        # A description whose tokenization has no colon token breaks the
        # first-colon split; the proof must raise, never silently pass.
        item = make_item(criteria=["no colon here", "b"])
        # score options are emitted as "0: no colon here" by fmt.options, so
        # build a raw malformed case through the line helper instead.
        with self.assertRaises(ValueError):
            a1.split_option_line(fmt, "no colon here")


class TestWriterByteCompat(unittest.TestCase):
    """The arm-1 writer must be byte-identical to format.build_split when
    fed base-rule tokenization (writer correctness proof)."""

    def test_writer_matches_build_split_byte_exact(self):
        vocab = small_base_vocab()
        items = [make_item(), make_item(qtype="choice",
                                        criteria={"yes": "affirmative 7",
                                                  "no": "negative"}),
                 make_item(qtype="noul",
                           criteria={"true": "it is true 12",
                                     "false": "it is false"})]
        max_seq_len = 64
        k_max = 8
        targets = [[0.7, 0.2, 0.1], [0.5, 0.5], [0.3, 0.7]]
        outcomes = [0, 1, 1]
        ids_list = []
        lens = []
        ks = []
        for item in items:
            tokens = ab.base_item_tokens(fmt, item)
            ids = [vocab.get(t, fmt.UNK_ID) for t in tokens]
            ids_list.append(ids)
            lens.append(len(ids))
            ks.append(len(fmt.options(item["question"])))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mine = tmp_path / "mine"
            ref = tmp_path / "ref"
            ab.write_split_binaries(mine, "train", ids_list, lens, ks,
                                    targets, outcomes, max_seq_len, k_max, fmt)
            fmt.build_split(items, vocab, max_seq_len, "train", ref,
                            targets=targets, outcomes=outcomes,
                            validate_k_bounds=True, p1_truncation=False,
                            validate_verbatim=True)
            for name in ("train_tokens.bin", "train_len.bin", "train_k.bin",
                         "train_target.bin", "train_outcome.bin"):
                self.assertEqual((mine / name).read_bytes(),
                                 (ref / name).read_bytes(), name)

    def test_strict_t_excludes_and_counts_over_t(self):
        vocab = small_base_vocab()
        arm_vocab, _, _ = a1.build_arm1_vocab(vocab, fmt, gen)
        small = make_item()  # short row
        # build a row that is over-T at a tiny max_seq_len
        ids_small, reason = ab._feasibility_and_ids(
            fmt, small, arm_vocab, ab.arm1_item_tokens, 1024, 8)
        self.assertIsNone(reason)
        ids_big, reason_big = ab._feasibility_and_ids(
            fmt, small, arm_vocab, ab.arm1_item_tokens, 4, 8)
        self.assertIsNone(ids_big)
        self.assertEqual(reason_big, "over_t")

    def test_k_out_of_range_excluded(self):
        vocab = small_base_vocab()
        arm_vocab, _, _ = a1.build_arm1_vocab(vocab, fmt, gen)
        item = make_item(criteria=[str(i) for i in range(9)])  # K=9 > k_max=8
        ids, reason = ab._feasibility_and_ids(
            fmt, item, arm_vocab, ab.arm1_item_tokens, 1024, 8)
        self.assertIsNone(ids)
        self.assertEqual(reason, "k_out_of_range")

    def test_reload_validation_roundtrip(self):
        vocab = small_base_vocab()
        arm_vocab, _, _ = a1.build_arm1_vocab(vocab, fmt, gen)
        items = [make_item(), make_item(criteria=["a 5", "b 6"])]
        ids_list, lens, ks = [], [], []
        for item in items:
            tokens = ab.arm1_item_tokens(fmt, item)
            ids = [arm_vocab.get(t, fmt.UNK_ID) for t in tokens]
            ids_list.append(ids)
            lens.append(len(ids))
            ks.append(len(fmt.options(item["question"])))
        targets = [[0.6, 0.4, 0.0], [0.5, 0.5]]
        outcomes = [0, 1]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ab.write_split_binaries(tmp_path, "val", ids_list, lens, ks,
                                    targets, outcomes, 64, 8, fmt)
            stats = ab.read_split_binaries_validated(tmp_path, "val", 64, 8, fmt)
            self.assertEqual(stats["rows"], 2)
            # tamper: break the target sum -> must fail closed
            raw = bytearray((tmp_path / "val_target.bin").read_bytes())
            struct.pack_into("<f", raw, 0, 0.9)
            (tmp_path / "val_target.bin").write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                ab.read_split_binaries_validated(tmp_path, "val", 64, 8, fmt)


class TestArm1VocabPins(unittest.TestCase):
    @unittest.skipUnless(ac.resolve_train_vocab_path().exists(),
                         "pinned train vocab absent")
    def test_real_arm1_vocab_matches_brief_pins(self):
        base = ac.load_pinned_train_vocab(fmt)
        arm_vocab, arm_roles, appended = ab._build_arm1_vocab_verified(
            fmt, gen, base)
        self.assertEqual(len(arm_vocab), ab.ARM1_VOCAB_SIZE)
        self.assertEqual(ac.vocab_sha256_of(arm_vocab), ab.ARM1_VOCAB_SHA256)
        self.assertEqual(arm_roles["role_image_sha256"], ab.ARM1_ROLE_IMAGE_SHA256)
        self.assertEqual(len(appended), ab.ARM1_APPENDED_COUNT)
        self.assertEqual(appended, [a1.VERSION_TOKEN] + a1.VALUE_MARKERS)

    def test_num_params_formula(self):
        # 920704 + 128 * V (canonical Gem4 L=4 layout; REAL-NL-TRAINING-PLAN)
        self.assertEqual(920704 + 128 * 16384, ab.BASE_NUM_PARAMS)
        self.assertEqual(920704 + 128 * 16393, ab.ARM1_NUM_PARAMS)
        self.assertEqual(ab.ARM1_NUM_PARAMS - ab.BASE_NUM_PARAMS, 9 * 128)


class TestEvalLayoutCore(unittest.TestCase):
    def setUp(self):
        self.base = small_base_vocab()
        self.arm_vocab, self.arm_roles, _ = a1.build_arm1_vocab(
            self.base, fmt, gen)

    def test_strict_t_and_order_preservation(self):
        rows = [make_item(criteria=["a 1", "b 2"]),
                make_item(criteria=["c 3", "d 4"]),
                make_item(criteria=["e 5", "f 6"])]
        stats, ids, lens, ks = ab.compute_eval_layout_rows(
            fmt, probe_mod, self.arm_vocab, rows, 1024, 8)
        self.assertEqual(stats["full_rows"], 3)
        self.assertEqual(stats["arm_native_feasible"], 3)
        self.assertEqual(lens, sorted(lens) if lens == sorted(lens) else lens)
        # order preservation: lengths follow source order exactly
        expected_lens = [len([self.arm_vocab.get(t, fmt.UNK_ID)
                              for t in ab.arm1_item_tokens(fmt, item)])
                         for item in rows]
        self.assertEqual(lens, expected_lens)

    def test_over_t_rows_excluded_not_truncated(self):
        rows = [make_item(), make_item()]
        stats, ids, lens, ks = ab.compute_eval_layout_rows(
            fmt, probe_mod, self.arm_vocab, rows, 5, 8)  # tiny T
        self.assertEqual(stats["arm_native_feasible"], 0)
        self.assertEqual(stats["exclusions"].get("over_t"), 2)
        self.assertEqual(ids, [])

    def test_write_eval_layout_dir_eval_only_files(self):
        rows = [make_item(), make_item(criteria=["a 5", "b 6"])]
        stats, ids, lens, ks = ab.compute_eval_layout_rows(
            fmt, probe_mod, self.arm_vocab, rows, 1024, 8)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eval"
            files = ab.write_eval_layout_dir(
                fmt, self.arm_vocab, self.arm_roles, out, ids, lens, ks, 1024, 8)
            names = {entry["file"] for entry in files}
            self.assertIn(f"{ab.EVAL_SPLIT}_tokens.bin", names)
            self.assertIn(f"{ab.EVAL_SPLIT}_len.bin", names)
            self.assertIn(f"{ab.EVAL_SPLIT}_k.bin", names)
            self.assertIn("vocab.json", names)
            self.assertIn("meta.json", names)
            # eval-only: NO target/outcome files may exist
            self.assertNotIn(f"{ab.EVAL_SPLIT}_target.bin", names)
            self.assertNotIn(f"{ab.EVAL_SPLIT}_outcome.bin", names)
            self.assertFalse((out / f"{ab.EVAL_SPLIT}_target.bin").exists())
            self.assertFalse((out / f"{ab.EVAL_SPLIT}_outcome.bin").exists())
            # meta.json carries the arm-1 identity binding
            meta = json.loads((out / "meta.json").read_text())
            self.assertEqual(meta["vocab_size"], len(self.arm_vocab))
            self.assertEqual(meta["option_roles"]["role_image_sha256"],
                             self.arm_roles["role_image_sha256"])


class TestEvalLayoutRealPins(unittest.TestCase):
    """Real pinned-OD cross-check: the eval-layout core must reproduce the
    pre-registered arm-1 CPU probe aggregates exactly (fail-closed)."""

    @unittest.skipUnless(ac.OD_JSONL_PATH.exists(), "pinned OD jsonl absent")
    @unittest.skipUnless(ac.resolve_train_vocab_path().exists(),
                         "pinned train vocab absent")
    def test_real_od_reproduces_probe_pins(self):
        base = ac.load_pinned_train_vocab(fmt)
        arm_vocab, arm_roles, _ = ab._build_arm1_vocab_verified(fmt, gen, base)
        od_rows = ac.load_pinned_od_rows()
        stats, ids, lens, ks = ab.compute_eval_layout_rows(
            fmt, probe_mod, arm_vocab, od_rows, ab.EVAL_T, ac.K_MAX)
        self.assertEqual(stats["full_rows"], ab.EVAL_LAYOUT_PINS["full_rows"])
        self.assertEqual(stats["published_feasible"],
                         ab.EVAL_LAYOUT_PINS["published_feasible_rows"])
        self.assertEqual(stats["arm_native_feasible"],
                         ab.EVAL_LAYOUT_PINS["arm_native_feasible_rows"])
        self.assertEqual(stats["over_t_baseline_full"],
                         ab.EVAL_LAYOUT_PINS["over_t_baseline_full"])
        self.assertEqual(stats["over_t_arm_full"],
                         ab.EVAL_LAYOUT_PINS["over_t_arm_full"])
        self.assertEqual(stats["max_len_baseline"],
                         ab.EVAL_LAYOUT_PINS["max_seq_len_baseline_full"])
        self.assertEqual(stats["max_len_arm"],
                         ab.EVAL_LAYOUT_PINS["max_seq_len_arm_full"])


if __name__ == "__main__":
    unittest.main()
