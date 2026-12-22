#!/usr/bin/env python3
"""Tests for evals/od-repr/kmax16_role_pins.py (k_max=16 vocab role pins).

Synthetic fixtures plus the SHA-verified pinned production vocab when available
(candidate paths below; skipUnless). Covers: pin derivation determinism,
append-only prefix identity, role-image/identity divergence from k_max=8,
num_params replica pins, C++ ASan/UBSan identity drive with real triples,
fail-closed behavior on missing role tokens / wrong vocab SHA / cap violations,
and the aggregate-only record validator.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import kmax16_role_pins as kp  # noqa: E402
import test_arm_identity as ti  # noqa: E402

fmt = kp.load_format()
gen = kp.load_gen()

VOCAB_CANDIDATES = [
    os.environ.get("KMAX16_VOCAB", ""),
    "/home/carlid/dev/m5-rig/wt/od-data-3-d2/data/vocab.json",
    "/home/carlid/dev/m5-rig/wt/od-perf/data/vocab.json",
]


def find_pinned_vocab():
    for cand in VOCAB_CANDIDATES:
        if cand and Path(cand).exists():
            if kp.sha256_file(Path(cand)) == kp.TRAIN_VOCAB_SHA256:
                return Path(cand)
    return None


PINNED_VOCAB = find_pinned_vocab()


def small_vocab(extra=()):
    vocab = {tok: i for i, tok in enumerate(fmt.SPECIAL_TOKENS)}
    for tok in ["option", ":", "-", "."] + [str(k) for k in range(1, 9)]:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    for tok in extra:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


class TestDerivePins(unittest.TestCase):
    @unittest.skipUnless(PINNED_VOCAB, "pinned vocab not available")
    def test_derive_matches_pinned_constants(self):
        vocab = fmt.load_vocab_json(PINNED_VOCAB)
        derived = kp.derive_pins(vocab, fmt, gen)
        comparison = kp.compare_pins(derived)
        self.assertTrue(comparison["pins_match_all"],
                        json.dumps(comparison["mismatches"]))
        self.assertEqual(derived["v_kmax16"], kp.PINNED_V_KMAX16)
        self.assertEqual(derived["vocab_sha256_kmax16"], kp.TRAIN_VOCAB_SHA256)
        self.assertEqual(derived["appended_count_kmax16"], 0)
        self.assertEqual(derived["role_image_sha256_kmax16"],
                         kp.PINNED_ROLE_IMAGE_SHA256_KMAX16)
        self.assertEqual(derived["checkpoint_identity_kmax16"],
                         kp.PINNED_CHECKPOINT_IDENTITY_KMAX16)
        self.assertEqual(derived["num_params_kmax16"], kp.PINNED_NUM_PARAMS_KMAX16)

    @unittest.skipUnless(PINNED_VOCAB, "pinned vocab not available")
    def test_derive_deterministic(self):
        vocab = fmt.load_vocab_json(PINNED_VOCAB)
        self.assertEqual(kp.derive_pins(vocab, fmt, gen),
                         kp.derive_pins(vocab, fmt, gen))

    @unittest.skipUnless(PINNED_VOCAB, "pinned vocab not available")
    def test_append_only_prefix_identity(self):
        vocab = fmt.load_vocab_json(PINNED_VOCAB)
        vocab16 = fmt.complete_option_roles_vocab(vocab, kp.K_MAX16)
        for tok, vid in vocab.items():
            self.assertEqual(vocab16[tok], vid, tok)
        self.assertEqual(len(vocab16), len(vocab))  # all "1".."16" already present

    @unittest.skipUnless(PINNED_VOCAB, "pinned vocab not available")
    def test_role_image_and_identity_differ_from_kmax8(self):
        vocab = fmt.load_vocab_json(PINNED_VOCAB)
        derived = kp.derive_pins(vocab, fmt, gen)
        self.assertTrue(derived["role_image_differs"])
        self.assertTrue(derived["identity_differs"])
        self.assertNotEqual(derived["role_image_sha256_kmax16"],
                            derived["role_image_sha256_kmax8"])
        self.assertNotEqual(derived["checkpoint_identity_kmax16"],
                            derived["checkpoint_identity_kmax8"])

    def test_derive_fails_closed_on_wrong_size(self):
        with self.assertRaises(ValueError):
            kp.derive_pins(small_vocab(), fmt, gen)


class TestNumParamsReplica(unittest.TestCase):
    def test_pinned_baseline(self):
        self.assertEqual(kp.compute_num_params(kp.TRAIN_VOCAB_SIZE, 8),
                         kp.BASELINE_NUM_PARAMS_KMAX8)

    def test_kmax16_delta_is_head_block_only(self):
        n8 = kp.compute_num_params(kp.TRAIN_VOCAB_SIZE, 8)
        n16 = kp.compute_num_params(kp.TRAIN_VOCAB_SIZE, kp.K_MAX16)
        self.assertEqual(n16 - n8, kp.D_MODEL * (kp.K_MAX16 - 8))
        self.assertEqual(n16, kp.PINNED_NUM_PARAMS_KMAX16)

    def test_replica_asserts_baseline(self):
        # The replica must fail closed if the pinned baseline constant drifts
        # from the formula output at the pinned shape.
        original = kp.BASELINE_NUM_PARAMS_KMAX8
        try:
            kp.BASELINE_NUM_PARAMS_KMAX8 = original + 1
            with self.assertRaises(ValueError):
                kp.compute_num_params(kp.TRAIN_VOCAB_SIZE, 8)
        finally:
            kp.BASELINE_NUM_PARAMS_KMAX8 = original


class TestCheckpointIdentityReplica(unittest.TestCase):
    def test_formula(self):
        role = "a" * 64
        vsha = "b" * 64
        expected = kp.hashlib.sha256(
            ("m5-checkpoint-identity-v1\n" + role + "\n" + vsha).encode()).hexdigest()
        self.assertEqual(kp.checkpoint_identity_sha256(role, vsha), expected)

    def test_fail_closed_on_bad_hex(self):
        with self.assertRaises(ValueError):
            kp.checkpoint_identity_sha256("xyz", "b" * 64)

    @unittest.skipUnless(PINNED_VOCAB, "pinned vocab not available")
    def test_cpp_harness_real_triples_fail_closed(self):
        vocab = fmt.load_vocab_json(PINNED_VOCAB)
        derived = kp.derive_pins(vocab, fmt, gen)
        old = (kp.TRAIN_VOCAB_SIZE, derived["role_image_sha256_kmax8"],
               kp.TRAIN_VOCAB_SHA256)
        new = (derived["v_kmax16"], derived["role_image_sha256_kmax16"],
               derived["vocab_sha256_kmax16"])
        harness = ti.IdentityHarness()
        try:
            rc, out, err = harness.run_identity_check(old, new)
            self.assertEqual(rc, 0, out + err)
            self.assertIn("identity fail-closed OK", out)
            # sensitivity: identical triples must NOT pass (fail-open detector)
            rc2, _, err2 = harness.run_identity_check(old, old)
            self.assertEqual(rc2, 1, err2)
        finally:
            harness.cleanup()


class TestFailClosedBehavior(unittest.TestCase):
    def test_missing_role_token_fails_closed_in_gen(self):
        vocab = small_vocab()  # has "1".."8" only
        with self.assertRaises(Exception):
            gen.build_option_roles(vocab, kp.K_MAX16)

    def test_completion_appends_missing_tokens_append_only(self):
        vocab = small_vocab()
        completed = fmt.complete_option_roles_vocab(vocab, kp.K_MAX16)
        for tok, vid in vocab.items():
            self.assertEqual(completed[tok], vid, tok)
        for k in range(9, kp.K_MAX16 + 1):
            self.assertIn(str(k), completed)
        roles = gen.build_option_roles(completed, kp.K_MAX16)
        self.assertEqual(len(roles["option_number_ids"]), kp.K_MAX16)

    def test_compare_pins_detects_mismatch(self):
        derived = {k: v for k, v in kp.PIN_COMPARISONS.items()}
        derived["appended_count_kmax16"] = 1  # simulate a changed world
        derived["role_image_differs"] = True
        derived["identity_differs"] = True
        derived["option_number_tokens_missing_count"] = 0
        comparison = kp.compare_pins(derived)
        self.assertFalse(comparison["pins_match_all"])
        self.assertIn("appended_count_kmax16", comparison["mismatches"])

    def test_format_cap_fail_closed(self):
        for bad in (17, 0, -1, True, "16", 16.5):
            with self.assertRaises(ValueError):
                fmt._checked_k_max(bad)
        self.assertEqual(fmt._checked_k_max(16), 16)
        self.assertEqual(fmt._checked_k_max(8), 8)

    def test_cli_fail_closed_on_wrong_vocab_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "vocab.json"
            bad.write_text(json.dumps(small_vocab()))
            with self.assertRaises(ValueError):
                kp.main(["--vocab", str(bad)])


class TestRecordValidator(unittest.TestCase):
    def test_valid_record_passes(self):
        record = {
            "probe": "pins", "arm": "kmax16", "stage": "pins", "k_max": 16,
            "vocab_file_sha256": kp.TRAIN_VOCAB_SHA256,
            "vocab_sha256_kmax16": kp.TRAIN_VOCAB_SHA256,
            "v_kmax16": 16384, "appended_count_kmax16": 0,
            "appended_tokens_sha256": "c" * 64,
            "option_number_tokens_missing_count": 0,
            "role_image_sha256_kmax8": kp.TRAIN_ROLE_IMAGE_SHA256_KMAX8,
            "role_image_pin_match_kmax8": True,
            "role_image_sha256_kmax16": kp.PINNED_ROLE_IMAGE_SHA256_KMAX16,
            "role_image_differs": True,
            "checkpoint_identity_kmax8": kp.PINNED_CHECKPOINT_IDENTITY_KMAX8,
            "checkpoint_identity_kmax16": kp.PINNED_CHECKPOINT_IDENTITY_KMAX16,
            "identity_differs": True,
            "num_params_kmax8": kp.BASELINE_NUM_PARAMS_KMAX8,
            "num_params_pin_match_kmax8": True,
            "num_params_kmax16": kp.PINNED_NUM_PARAMS_KMAX16,
            "option_number_token_count_kmax16": 16,
            "numeric_value_ids_count": 546,
            "pins_match_all": True, "identity_cpp_check": "PASS",
            "fail_closed": "old_v_rejected",
            "aggregate_only": True, "code_commit": "d" * 40, "code_dirty": False,
            "raw_rows_ids_or_token_strings_in_report": False,
        }
        kp.make_validator()(record)

    def test_token_string_value_rejected(self):
        record = {"probe": "pins", "leaked": "hello"}
        with self.assertRaises(ValueError):
            kp.make_validator()(record)

    def test_non_schema_key_rejected(self):
        with self.assertRaises(ValueError):
            kp.make_validator()({"probe": "pins", "not_a_key": 1})


class TestCliEndToEnd(unittest.TestCase):
    @unittest.skipUnless(PINNED_VOCAB, "pinned vocab not available")
    def test_cli_emits_passing_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "record.json"
            rc = kp.main(["--vocab", str(PINNED_VOCAB), "--out", str(out)])
            self.assertEqual(rc, 0)
            record = json.loads(out.read_text())
            self.assertTrue(record["pins_match_all"])
            self.assertEqual(record["identity_cpp_check"], "PASS")
            self.assertEqual(record["role_image_sha256_kmax16"],
                             kp.PINNED_ROLE_IMAGE_SHA256_KMAX16)
            self.assertEqual(record["checkpoint_identity_kmax16"],
                             kp.PINNED_CHECKPOINT_IDENTITY_KMAX16)
            self.assertIsInstance(record["code_dirty"], bool)
            kp.make_validator()(record)


if __name__ == "__main__":
    unittest.main()
