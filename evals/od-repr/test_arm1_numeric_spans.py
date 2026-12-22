#!/usr/bin/env python3
"""Unit tests for evals/od-repr/arm1_numeric_spans.py (Arm 1: numeric-value/
digit-aware option-span tokens). Synthetic fixtures only; the real-identity
test uses the pinned V=16384 train vocab when present (skipUnless).

Covers the mission-required test classes for this arm:
  - numbers unit tests (digit splitting, markers, option-line splitting)
  - OOV/numeric aggregate deltas (analyze_row, hand-computed expectations)
  - serialization 6/6 under arm-1 tokenization (producer channel analogs)
  - identity: append-only prefix preservation, special IDs fixed, role image
    recomputed, numeric_value_ids unchanged, old-V fail-closed via the shared
    ASan/UBSan C++ harness (synthetic + real pinned-vocab identities)
  - sequence-length accounting on synthetic rows
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import armcommon as ac  # noqa: E402
import arm1_numeric_spans as a1  # noqa: E402
import test_arm_identity as ti  # noqa: E402

fmt = ac.load_format()
gen = ac.load_gen()
probe_mod = ac.load_probe()
measure = ac.load_module("od_repr_measure", ac.REPO / "evals" / "od-measure" / "measure.py")
db = ac.load_module("od_repr_db", ac.REPO / "evals" / "od-measure" / "decisionbank_pipeline.py")


def make_item(qtype="score", state="hello", instructions="rate",
              criteria=None):
    if criteria is None:
        criteria = ["not good", "ok 3", "great 100"]
    return {"state": state,
            "question": {"type": qtype, "instructions": instructions,
                         "criteria": criteria}}


def small_base_vocab():
    """Synthetic word vocab: specials + role spellings + digits + some words."""
    vocab = {tok: i for i, tok in enumerate(fmt.SPECIAL_TOKENS)}
    for tok in ["option", ":"] + [str(k) for k in range(1, 9)]:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    for tok in list("0123456789") + ["hello", "rate", "not", "good", "ok"]:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


class TestNumbers(unittest.TestCase):
    def test_digit_split(self):
        cases = {
            "0": ["0"], "7": ["7"], "10": ["1", "0"], "100": ["1", "0", "0"],
            "007": ["0", "0", "7"], "123456": ["1", "2", "3", "4", "5", "6"],
            "abc": ["abc"], "a1": ["a1"], "3.5": ["3.5"], "-5": ["-5"],
            "5-": ["5-"], "": [""], "1,000": ["1,000"],
        }
        for tok, expected in cases.items():
            self.assertEqual(a1.digit_split(tok), expected, tok)

    def test_marker_spelling(self):
        self.assertEqual(a1.marker_spelling(1), "[VAL1]")
        self.assertEqual(a1.marker_spelling(8), "[VAL8]")
        for bad in (0, 9, -1, True, "1", 1.5, None):
            with self.assertRaises(ValueError):
                a1.marker_spelling(bad)

    def test_split_option_line(self):
        id_part, span = a1.split_option_line(fmt, "0: not good")
        self.assertEqual(id_part, ["0"])
        self.assertEqual(span, ["not", "good"])
        # first-colon split mirrors the published pool probe
        id_part, span = a1.split_option_line(fmt, "a: b: c")
        self.assertEqual(id_part, ["a"])
        self.assertEqual(span, ["b", ":", "c"])
        with self.assertRaises(ValueError):
            a1.split_option_line(fmt, "no colon here")

    def test_arm1_span_tokens(self):
        self.assertEqual(a1.arm1_span_tokens(fmt, ["not", "good"], 1),
                         ["[VAL1]", "not", "good"])
        self.assertEqual(a1.arm1_span_tokens(fmt, ["100", "x"], 2),
                         ["[VAL2]", "1", "0", "0", "x"])
        self.assertEqual(a1.arm1_span_tokens(fmt, [], 3), ["[VAL3]"])


class TestBuildArm1Vocab(unittest.TestCase):
    def test_append_only_prefix_identity(self):
        base = small_base_vocab()
        vocab, roles, appended = a1.build_arm1_vocab(base, fmt, gen)
        for tok, vid in base.items():
            self.assertEqual(vocab[tok], vid, tok)
        for i, tok in enumerate(fmt.SPECIAL_TOKENS):
            self.assertEqual(vocab[tok], i)
        self.assertEqual(sorted(vocab.values()), list(range(len(vocab))))
        self.assertEqual(appended, [a1.VERSION_TOKEN] + a1.VALUE_MARKERS)
        self.assertEqual(len(vocab), len(base) + 9)

    def test_role_image_recomputed_numeric_ids_unchanged(self):
        base = small_base_vocab()
        base_roles = gen.build_option_roles(base)
        vocab, roles, _ = a1.build_arm1_vocab(base, fmt, gen)
        self.assertNotEqual(roles["role_image_sha256"],
                            base_roles["role_image_sha256"])
        self.assertNotEqual(ac.vocab_sha256_of(vocab), ac.vocab_sha256_of(base))
        # markers are not numeric-spelling -> numeric value table unchanged
        self.assertEqual(roles["numeric_value_ids"],
                         base_roles["numeric_value_ids"])
        self.assertEqual(roles["vocab_size"], len(vocab))
        self.assertEqual(roles["sep_id"], vocab["[SEP]"])
        self.assertEqual(roles["decide_id"], vocab["[DECIDE]"])

    def test_existing_markers_not_duplicated(self):
        base = small_base_vocab()
        vocab1, _, appended1 = a1.build_arm1_vocab(base, fmt, gen)
        vocab2, _, appended2 = a1.build_arm1_vocab(vocab1, fmt, gen)
        self.assertEqual(appended2, [])
        self.assertEqual(vocab2, vocab1)


class TestAnalyzeRowAggregates(unittest.TestCase):
    """Hand-computed numeric/OOV aggregate deltas on a synthetic score row."""

    def setUp(self):
        self.base = small_base_vocab()
        self.arm, self.arm_roles, self.appended = a1.build_arm1_vocab(
            self.base, fmt, gen)

    def test_hand_computed_score_row(self):
        item = make_item()  # state "hello", instr "rate",
                            # criteria ["not good", "ok 3", "great 100"]
        analysis = a1.analyze_row(fmt, probe_mod, item, self.base, self.arm)
        self.assertEqual(analysis["qtype"], "score")
        self.assertTrue(analysis["feasible"])
        self.assertEqual(analysis["k"], 3)
        lines = analysis["lines"]
        self.assertEqual(len(lines), 3)

        # line 1 "0: not good": span ["not","good"] — zero numeric baseline
        l1 = lines[0]
        self.assertEqual(l1["span"], ["not", "good"])
        self.assertFalse(l1["baseline_has_numeric"])
        self.assertEqual(l1["arm_span"], ["[VAL1]", "not", "good"])
        self.assertFalse(l1["arm_has_numeric_legacy"])  # marker not numeric-spelling
        self.assertTrue(l1["arm_has_value_signal"])
        self.assertEqual(l1["baseline_numeric_oov"], 0)
        self.assertEqual(l1["baseline_line_unk"], 0)
        self.assertEqual(l1["arm_line_unk"], 0)

        # line 2 "1: ok 3": span ["ok","3"] — numeric via "3"
        l2 = lines[1]
        self.assertTrue(l2["baseline_has_numeric"])
        self.assertEqual(l2["arm_span"], ["[VAL2]", "ok", "3"])
        self.assertEqual(l2["baseline_line_unk"], 0)

        # line 3 "2: great 100": "great" OOV, "100" numeric-spelling but OOV
        l3 = lines[2]
        self.assertTrue(l3["baseline_has_numeric"])  # spelling-based, like the probe
        self.assertEqual(l3["baseline_numeric_oov"], 1)   # "100" not in vocab
        self.assertEqual(l3["recovered_numeric_oov"], 1)  # multi-digit -> digits
        self.assertEqual(l3["residual_numeric_oov"], 0)
        self.assertEqual(l3["arm_span"], ["[VAL3]", "great", "1", "0", "0"])
        self.assertEqual(l3["baseline_line_unk"], 2)      # "great" + "100"
        self.assertEqual(l3["arm_line_unk"], 1)           # only "great" remains

        # row-level zero-numeric logic (mirrors the published pool probe)
        self.assertFalse(analysis["baseline_row_all_zero"])   # lines 2,3 numeric
        self.assertFalse(analysis["arm_row_all_zero_legacy"])

        # lengths, hand-computed
        self.assertEqual(analysis["base_len"], 21)
        self.assertEqual(analysis["base_len"], probe_mod.a1_original_len(item))
        self.assertEqual(analysis["arm_len"], 26)
        self.assertTrue(analysis["arm_native_feasible"])

    def test_all_zero_numeric_row(self):
        item = make_item(criteria=["not good", "very bad"])
        analysis = a1.analyze_row(fmt, probe_mod, item, self.base, self.arm)
        self.assertTrue(analysis["baseline_row_all_zero"])
        # arm-1 legacy metric unchanged (markers are not numeric-spelling)...
        self.assertTrue(analysis["arm_row_all_zero_legacy"])
        # ...but every span carries explicit value signal via the marker
        for line in analysis["lines"]:
            self.assertTrue(line["arm_has_value_signal"])

    def test_marker_position_beyond_kmax_fails_closed(self):
        item = make_item(criteria=[str(i) for i in range(9)])  # K=9 > k_max
        with self.assertRaises(ValueError):
            a1.analyze_row(fmt, probe_mod, item, self.base, self.arm)


class TestSerialization6of6UnderArm1(unittest.TestCase):
    def _converted(self, item):
        opts = fmt.options(item["question"])
        return {
            "state_text": fmt.state_text(item["state"]),
            "instructions": str(item["question"]["instructions"]),
            "option_lines": [o["description"] for o in opts],
            "option_ids": [o["id"] for o in opts],
        }

    def test_channels_1_to_5_text_level(self):
        for qtype, criteria in (("score", ["a", "b 2", "c 100"]),
                                ("choice", {"yes": "affirmative 7",
                                            "no": "negative"}),
                                ("noul", {"true": "it is true",
                                          "false": "it is false"})):
            item = make_item(qtype=qtype, criteria=criteria)
            converted = self._converted(item)
            fmt_opts = fmt.options(item["question"])
            self.assertEqual([o["id"] for o in fmt_opts], converted["option_ids"])
            self.assertEqual([o["description"] for o in fmt_opts],
                             converted["option_lines"])
            meas_opts = measure.options(item["question"])
            self.assertEqual([o["description"] for o in meas_opts],
                             converted["option_lines"])
            self.assertEqual(fmt.state_text(item["state"]), converted["state_text"])
            self.assertEqual(measure.state_text(item["state"]),
                             converted["state_text"])

    def test_channel_6_baseline_control(self):
        item = make_item()
        converted = self._converted(item)
        self.assertEqual(db.sequence_length(converted),
                         probe_mod.a1_original_len(item))

    def test_channel_6_under_arm1_tokenization(self):
        base = small_base_vocab()
        arm, _roles, _appended = a1.build_arm1_vocab(base, fmt, gen)
        for qtype, criteria in (("score", ["not good", "ok 3", "great 100"]),
                                ("choice", {"yes": "hello 5", "no": "not good"})):
            item = make_item(qtype=qtype, criteria=criteria)
            analysis = a1.analyze_row(fmt, probe_mod, item, base, arm)
            # independent token-string assembly under the arm-1 rule
            parts = ["[CLS]"]
            parts += fmt.tokenize(fmt.state_text(item["state"]))
            parts.append("[SEP]")
            parts += fmt.tokenize(str(item["question"]["instructions"]))
            parts.append("[SEP]")
            for position, opt in enumerate(fmt.options(item["question"]), start=1):
                id_part, span = a1.split_option_line(fmt, opt["description"])
                parts += id_part + [":"] + a1.arm1_span_tokens(fmt, span, position)
                parts.append("[SEP]")
            parts.append("[DECIDE]")
            self.assertEqual(analysis["arm_len"], len(parts))


class TestArm1Identity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.harness = ti.IdentityHarness()

    @classmethod
    def tearDownClass(cls):
        cls.harness.cleanup()

    def test_synthetic_identity_fail_closed(self):
        base = small_base_vocab()
        arm, roles, _ = a1.build_arm1_vocab(base, fmt, gen)
        old_triple = (len(base), gen.build_option_roles(base)["role_image_sha256"],
                      ac.vocab_sha256_of(base))
        new_triple = (len(arm), roles["role_image_sha256"], ac.vocab_sha256_of(arm))
        rc, out, err = self.harness.run_identity_check(old_triple, new_triple)
        self.assertEqual(rc, 0, out + err)
        self.assertIn("identity fail-closed OK", out)

    @unittest.skipUnless(ac.resolve_train_vocab_path().exists(),
                         "pinned train vocab absent")
    def test_real_pinned_vocab_identity_fail_closed(self):
        base = ac.load_pinned_train_vocab(fmt)
        ac.check_pinned_vocab_canonical_form(fmt, base)
        arm, roles, appended = a1.build_arm1_vocab(base, fmt, gen)
        self.assertEqual(len(appended), 9)
        self.assertEqual(len(arm), ac.TRAIN_VOCAB_SIZE + 9)
        old_triple = (len(base), ac.TRAIN_ROLE_IMAGE_SHA256, ac.TRAIN_VOCAB_SHA256)
        new_triple = (len(arm), roles["role_image_sha256"], ac.vocab_sha256_of(arm))
        self.assertNotEqual(old_triple, new_triple)
        rc, out, err = self.harness.run_identity_check(old_triple, new_triple)
        self.assertEqual(rc, 0, out + err)
        self.assertIn("identity fail-closed OK", out)
        # prefix identity on the real pinned vocab
        for tok, vid in base.items():
            self.assertEqual(arm[tok], vid, tok)


if __name__ == "__main__":
    unittest.main()
