#!/usr/bin/env python3
"""Unit tests for evals/od-repr/arm2_subword.py (Arm 2: external-train-only
subword tokenization). Synthetic fixtures only; no OD or external raw data.

Covers the mission-required test classes for this arm:
  - numbers/segmentation unit tests (BPE determinism, tie-breaks, apply rules)
  - OOV aggregate deltas (analyze_row on synthetic items, hand-computed)
  - serialization 6/6 under arm-2 tokenization (producer channel analogs)
  - identity: special IDs fixed, role spellings guaranteed, role image
    recomputed, old-V fail-closed via the shared ASan/UBSan C++ harness
  - sequence-length accounting on synthetic rows
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import armcommon as ac  # noqa: E402
import arm2_subword as a2  # noqa: E402
import test_arm_identity as ti  # noqa: E402

fmt = ac.load_format()
gen = ac.load_gen()
probe_mod = ac.load_probe()
measure = ac.load_module("od_repr_measure", ac.REPO / "evals" / "od-measure" / "measure.py")
db = ac.load_module("od_repr_db", ac.REPO / "evals" / "od-measure" / "decisionbank_pipeline.py")

SENT = a2.SENTINEL


def make_item(qtype="score", state=None, instructions="Rate from 1 to 5",
              criteria=None):
    if state is None:
        state = {"price": 100, "city": "paris"}
    if criteria is None:
        criteria = ["not good", "ok 3", "great 100"]
    return {"state": state,
            "question": {"type": qtype, "instructions": instructions,
                         "criteria": criteria}}


def hand_vocab(spellings):
    """Specials 0..4 + role-required spellings + extra spellings in order.

    Duplicate or already-present spellings are skipped; IDs are assigned
    sequentially so the result is always contiguous.
    """
    vocab = {tok: i for i, tok in enumerate(fmt.SPECIAL_TOKENS)}
    for tok in a2.ROLE_REQUIRED:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    for tok in spellings:
        if tok in vocab:
            continue
        vocab[tok] = len(vocab)
    return vocab


class TestTrainBpe(unittest.TestCase):
    def test_tiny_corpus_exact_merge_sequence(self):
        symbols, merges = a2.train_bpe({"ab": 2}, symbol_budget=10)
        self.assertEqual(merges, [("a", "b", "ab"), ("ab", SENT, "ab" + SENT)])
        self.assertEqual(symbols[:3], sorted(["a", "b", SENT]))
        self.assertEqual(symbols[3:], ["ab", "ab" + SENT])

    def test_tie_break_is_total_order_by_pair_spelling(self):
        # All pairs count 5; heap keys (-5, pair) pick the lexicographically
        # smallest pair first: ("a","b") < ("a","c") < ("b",SENT) < ("c",SENT).
        symbols, merges = a2.train_bpe({"ab": 5, "ac": 5}, symbol_budget=10)
        self.assertEqual(merges[0], ("a", "b", "ab"))
        self.assertEqual(merges[1], ("a", "c", "ac"))

    def test_deterministic_across_runs(self):
        counts = {"hello": 7, "world": 5, "help": 4, "held": 3, "old": 6,
                  "word": 2, "lord": 1, "hello\u00e9": 2}
        s1, m1 = a2.train_bpe(counts, symbol_budget=40)
        s2, m2 = a2.train_bpe(counts, symbol_budget=40)
        self.assertEqual(s1, s2)
        self.assertEqual(m1, m2)
        # and independent of insertion order
        s3, m3 = a2.train_bpe(dict(reversed(list(counts.items()))), symbol_budget=40)
        self.assertEqual(s1, s3)
        self.assertEqual(m1, m3)

    def test_sentinel_collision_fails_closed(self):
        with self.assertRaises(ValueError):
            a2.train_bpe({"a" + SENT + "b": 1}, symbol_budget=10)

    def test_budget_respected(self):
        counts = {"abcdef": 10, "abc": 5, "def": 5, "ab": 3}
        symbols, merges = a2.train_bpe(counts, symbol_budget=8)
        self.assertLessEqual(len(symbols), 8)
        self.assertEqual(len(symbols) - len(merges),
                         len({c for t in counts for c in t} | {SENT}))

    def test_invalid_inputs_fail_closed(self):
        with self.assertRaises(ValueError):
            a2.train_bpe({"": 1}, symbol_budget=10)
        with self.assertRaises(ValueError):
            a2.train_bpe({"ab": 1}, symbol_budget=0)


class TestAssembleVocab(unittest.TestCase):
    def test_special_ids_fixed_and_contiguous(self):
        symbols = ["a", "b", "ab", "ab" + SENT]
        vocab, roles, appended = a2.assemble_vocab(symbols, fmt, gen, 100)
        for i, tok in enumerate(fmt.SPECIAL_TOKENS):
            self.assertEqual(vocab[tok], i)
        self.assertEqual(sorted(vocab.values()), list(range(len(vocab))))
        self.assertLessEqual(len(vocab), 100)
        # role-required spellings guaranteed present
        for tok in a2.ROLE_REQUIRED:
            self.assertIn(tok, vocab)
        # role image derives cleanly on the arm vocab
        self.assertEqual(roles["vocab_size"], len(vocab))
        self.assertEqual(len(roles["role_image_sha256"]), 64)

    def test_bare_sentinel_excluded(self):
        symbols = [SENT, "a", "a" + SENT]
        vocab, _roles, _appended = a2.assemble_vocab(symbols, fmt, gen, 100)
        self.assertNotIn(SENT, vocab)

    def test_missing_role_spellings_appended_in_fixed_order(self):
        # symbols lack "option" entirely -> appended after symbols
        symbols = ["a", ":", "1", "2", "3", "4", "5", "6", "7", "8"]
        vocab, _roles, appended = a2.assemble_vocab(symbols, fmt, gen, 100)
        self.assertEqual(appended, ["option"])
        self.assertEqual(vocab["option"], len(vocab) - 1)

    def test_role_image_differs_from_baseline_style_vocab(self):
        symbols = ["a", "b", "ab"]
        vocab, roles, _ = a2.assemble_vocab(symbols, fmt, gen, 100)
        base = fmt.build_vocab([], include_option_roles=True)
        base_roles = gen.build_option_roles(base)
        self.assertNotEqual(roles["role_image_sha256"],
                            base_roles["role_image_sha256"])
        self.assertNotEqual(ac.vocab_sha256_of(vocab),
                            ac.vocab_sha256_of(base))


class TestSubwordTokenizerApply(unittest.TestCase):
    def setUp(self):
        self.vocab = hand_vocab(
            ["h", "e", "l", "o", "he", "hel", "hell", "hello",
             "hello" + SENT, "o" + SENT, "w", "wo", "wor", "world",
             "world" + SENT, "d" + SENT, "option" + SENT, "z" + SENT,
             "7" + SENT])
        self.tok = a2.SubwordTokenizer(self.vocab)

    def test_force_atomic_role_spellings(self):
        # "option" must map to its own ID even though "option<SENT>" exists
        # and is longer.
        self.assertEqual(self.tok.encode_token("option"), [self.vocab["option"]])
        self.assertEqual(self.tok.encode_token(":"), [self.vocab[":"]])
        self.assertEqual(self.tok.encode_token("3"), [self.vocab["3"]])

    def test_single_char_prefers_own_entry(self):
        self.assertEqual(self.tok.encode_token("7"), [self.vocab["7"]])
        # unknown single char with sentinel variant falls back to the variant
        self.assertEqual(self.tok.encode_token("z"), [self.vocab["z" + SENT]])
        # unknown single char with no variant at all -> UNK (None)
        self.assertIsNone(self.tok.encode_token("q"))

    def test_greedy_longest_match_prefers_sentinel_variant_at_end(self):
        # "hello" + SENT: longest match is "hello<SENT>" consuming to the end
        self.assertEqual(self.tok.encode_token("hello"),
                         [self.vocab["hello" + SENT]])
        # "world" similarly
        self.assertEqual(self.tok.encode_token("world"),
                         [self.vocab["world" + SENT]])

    def test_multi_symbol_segmentation(self):
        # "helloo" + SENT: at 0 the longest match is "hello" ("hello<SENT>"
        # does not match — the extended string continues with 'o'); at 5 the
        # sentinel candidate "o<SENT>" consumes through the token end.
        ids = self.tok.encode_token("helloo")
        self.assertEqual(ids, [self.vocab["hello"], self.vocab["o" + SENT]])

    def test_segmentation_stops_before_trailing_sentinel(self):
        # "hellow" + SENT: "hello" then "w"; the trailing sentinel position
        # needs no consumption (loop stops at n-1) — no UNK.
        ids = self.tok.encode_token("hellow")
        self.assertEqual(ids, [self.vocab["hello"], self.vocab["w"]])

    def test_unmatched_real_char_makes_whole_token_unk(self):
        # "helloq": 'q' has no candidate -> whole token UNK (None)
        self.assertIsNone(self.tok.encode_token("helloq"))

    def test_trailing_sentinel_needs_no_consumption(self):
        # "he" + SENT: at 0 "he" matches (non-sentinel); i=2 == n-1 -> loop
        # ends without consuming SENT -> no UNK.
        self.assertEqual(self.tok.encode_token("he"), [self.vocab["he"]])

    def test_encode_text_maps_unk_per_base_token(self):
        ids = self.tok.encode_text("hello q world", fmt)
        self.assertEqual(ids, [self.vocab["hello" + SENT], self.tok.unk_id,
                               self.vocab["world" + SENT]])

    def test_cache_consistent(self):
        first = self.tok.encode_token("hello")
        second = self.tok.encode_token("hello")
        self.assertEqual(first, second)
        self.assertIs(first, second)


class TestAnalyzeRowAggregates(unittest.TestCase):
    """OOV aggregate deltas on synthetic items with hand-computed expectations."""

    def setUp(self):
        self.vocab = hand_vocab(
            ["h", "e", "l", "o", "he", "hello", "hello" + SENT,
             "o" + SENT, "w", "world", "world" + SENT, "d" + SENT,
             "r", "r" + SENT, "a", "t", "e" + SENT, "0",
             "good", "good" + SENT, "n", "no", "not", "not" + SENT])
        self.tok = a2.SubwordTokenizer(self.vocab)
        # baseline word vocab: specials + role spellings + a few whole words
        self.baseline = dict(self.vocab)
        for tok in ["hello", "world", "not", "good"]:
            if tok not in self.baseline:
                self.baseline[tok] = len(self.baseline)

    def test_score_row_hand_computed(self):
        item = make_item(criteria=["not good", "ok 3", "great 100"])
        analysis = a2.analyze_row(fmt, probe_mod, self.tok, self.baseline, item)
        self.assertEqual(analysis["qtype"], "score")
        self.assertTrue(analysis["feasible"])
        flat = analysis["flat"]
        # hand-computed UNK set under the arm-2 tokenizer:
        # state tokens: {"price":100,"city":"paris"} canonical JSON tokens
        #   -> {',', '"', ...} many punctuation tokens are NOT in vocab -> UNK
        # option lines: "0: not good" -> ["0",":","not","good"]
        #   "0" in vocab (single char own entry), ":" force-atomic,
        #   "not" -> "not<SENT>"? extended "not<SENT>": at 0 candidates
        #   starting 'n': "not<SENT>" matches to end -> covered.
        #   "good" -> "good<SENT>" covered.
        #   "1: ok 3" -> "ok" not in vocab -> UNK; "3" single char in vocab.
        #   "2: great 100" -> "great" UNK; "100" -> '1' own entry, then "00":
        #       '0' own entry... extended "100<SENT>": at 0 '1': candidates
        #       "1" (own entry, non-sentinel) vs "1<SENT>"? not in vocab ->
        #       "1" matches; at 1 '0': "0" matches; at 2 '0': "0" matches;
        #       i=3 == n-1 stop -> covered as three single-digit ids.
        unk = analysis["arm_unk_tokens"]
        self.assertIn("ok", unk)
        self.assertIn("great", unk)
        self.assertNotIn("not", unk)
        self.assertNotIn("good", unk)
        self.assertNotIn("100", unk)
        self.assertNotIn("0", unk)
        # baseline word vocab: "ok"/"great"/punctuation OOV, whole words covered
        base_oov = {t for t in flat if t not in self.baseline}
        self.assertIn("ok", base_oov)
        self.assertIn("great", base_oov)
        self.assertNotIn("hello", base_oov)
        # arm-2 UNK set is a subset relationship check: digits recovered
        self.assertNotIn("100", unk)  # digit-split recovered under arm 2
        self.assertIn("100", base_oov)  # ...while the word vocab OOVs it

    def test_seq_len_accounting_exact(self):
        item = make_item(state="hello world", instructions="rate",
                         criteria=["not good"])
        analysis = a2.analyze_row(fmt, probe_mod, self.tok, self.baseline, item)
        # hand-computed baseline A1 length: [CLS] + 2 state tokens + [SEP]
        # + 1 instruction token + [SEP] + (4 line tokens + [SEP]) + [DECIDE]
        self.assertEqual(analysis["base_len"], 12)
        self.assertEqual(analysis["base_len"], probe_mod.a1_original_len(item))
        # arm-2 length via independent full-ID assembly
        ids = [fmt.CLS_ID]
        ids += self.tok.encode_text(fmt.state_text(item["state"]), fmt)
        ids.append(fmt.SEP_ID)
        ids += self.tok.encode_text("rate", fmt)
        ids.append(fmt.SEP_ID)
        for o in fmt.options(item["question"]):
            ids += self.tok.encode_text(o["description"], fmt)
            ids.append(fmt.SEP_ID)
        ids.append(fmt.DECIDE_ID)
        self.assertEqual(analysis["arm_len"], len(ids))
        # "rate" is OOV under arm 2 here ('r','a','t','e' exist but "rate"
        # segments: r,a,t then 'e<SENT>' -> covered actually) — just assert
        # internal consistency, growth ratio is measured on real data.
        self.assertGreaterEqual(analysis["arm_len"], 6)

    def test_arm_native_feasible_flag(self):
        item = make_item()
        analysis = a2.analyze_row(fmt, probe_mod, self.tok, self.baseline, item)
        self.assertTrue(analysis["arm_native_feasible"])
        self.assertEqual(analysis["k"], 3)


class TestSerialization6of6UnderArm2(unittest.TestCase):
    """The six producer serialization-proof channels under arm-2 tokenization.

    Channels 1-5 are text-level (tokenizer-independent) and must still hold;
    channel 6 (A1 length equality between two independent stacks) is re-proven
    with the arm-2 tokenizer on both sides, plus the baseline control.
    """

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
            # 1. format.options id order == converted option_ids
            self.assertEqual([o["id"] for o in fmt_opts], converted["option_ids"])
            # 2. format.options descriptions == converted option_lines
            self.assertEqual([o["description"] for o in fmt_opts],
                             converted["option_lines"])
            # 3. measure.options descriptions == converted option_lines
            meas_opts = measure.options(item["question"])
            self.assertEqual([o["description"] for o in meas_opts],
                             converted["option_lines"])
            # 4. format.state_text == converted state_text
            self.assertEqual(fmt.state_text(item["state"]), converted["state_text"])
            # 5. measure.state_text == converted state_text
            self.assertEqual(measure.state_text(item["state"]),
                             converted["state_text"])

    def test_channel_6_baseline_control(self):
        item = make_item()
        converted = self._converted(item)
        # decisionbank stack length vs format-stack recomputation (baseline
        # tokenizer on both sides) — the producer's channel 6.
        db_len = db.sequence_length(converted)
        fmt_len = probe_mod.a1_original_len(item)
        self.assertEqual(db_len, fmt_len)

    def test_channel_6_under_arm2_tokenizer(self):
        vocab = hand_vocab(
            ["h", "e", "l", "o", "he", "hello", "hello" + SENT,
             "o" + SENT, "w", "world", "world" + SENT, "d" + SENT,
             "r", "a", "t", "e", "e" + SENT, "0",
             "good", "good" + SENT, "n", "no", "not", "not" + SENT,
             "g", "gr", "gre", "grea", "great", "great" + SENT])
        tok = a2.SubwordTokenizer(vocab)
        for qtype, criteria in (("score", ["not good", "ok 3", "great 100"]),
                                ("choice", {"yes": "hello world",
                                            "no": "not good"})):
            item = make_item(qtype=qtype, criteria=criteria)
            analysis = a2.analyze_row(fmt, probe_mod, tok, vocab, item)
            # independent full-ID assembly under the same arm-2 tokenizer
            ids = [fmt.CLS_ID]
            ids += tok.encode_text(fmt.state_text(item["state"]), fmt)
            ids.append(fmt.SEP_ID)
            ids += tok.encode_text(str(item["question"]["instructions"]), fmt)
            ids.append(fmt.SEP_ID)
            for o in fmt.options(item["question"]):
                ids += tok.encode_text(o["description"], fmt)
                ids.append(fmt.SEP_ID)
            ids.append(fmt.DECIDE_ID)
            self.assertEqual(analysis["arm_len"], len(ids))


class TestArm2Identity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.harness = ti.IdentityHarness()

    @classmethod
    def tearDownClass(cls):
        cls.harness.cleanup()

    def test_synthetic_arm2_vocab_identity_fail_closed(self):
        symbols, _merges = a2.train_bpe({"hello": 5, "world": 3}, symbol_budget=30)
        vocab, roles, _appended = a2.assemble_vocab(symbols, fmt, gen, 64)
        new_triple = (len(vocab), roles["role_image_sha256"],
                      ac.vocab_sha256_of(vocab))
        old_triple = (ac.TRAIN_VOCAB_SIZE, ac.TRAIN_ROLE_IMAGE_SHA256,
                      ac.TRAIN_VOCAB_SHA256)
        rc, out, err = self.harness.run_identity_check(old_triple, new_triple)
        self.assertEqual(rc, 0, out + err)
        self.assertIn("identity fail-closed OK", out)

    def test_special_ids_and_prefix_rules(self):
        symbols, _merges = a2.train_bpe({"hello": 5}, symbol_budget=30)
        vocab, roles, _ = a2.assemble_vocab(symbols, fmt, gen, 64)
        for i, tok in enumerate(fmt.SPECIAL_TOKENS):
            self.assertEqual(vocab[tok], i)
        self.assertEqual(roles["sep_id"], vocab["[SEP]"])
        self.assertEqual(roles["decide_id"], vocab["[DECIDE]"])
        # numeric value ids non-empty and sorted (digit chars are symbols)
        self.assertTrue(roles["numeric_value_ids"])
        self.assertEqual(roles["numeric_value_ids"],
                         sorted(roles["numeric_value_ids"]))


if __name__ == "__main__":
    unittest.main()
