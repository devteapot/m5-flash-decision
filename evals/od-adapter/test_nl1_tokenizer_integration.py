#!/usr/bin/env python3
"""test_nl1_tokenizer_integration.py — package-D integration proof against
pod-nl-tokenizer's PUBLISHED interface (Stage-0 package C -> D handoff).

Reference (pinned): tools/nl_tokenizer.py @ rig/pod-nl-tokenizer commit
44736ba792d94b34cf018ad559d1a58c5b19442c (supersedes 42b37a7; adds the
build_tokenizer(vocab) swap-in protocol per their spec §9), interface spec
docs/nl1-tokenizer-interface.md, synthetic fixture evidence at
private/pod-nl-tokenizer-v1/fixture-synthetic/ (vocab.json SHA 890c3314...,
role_image fce46c08...). The reference module is loaded through the ACTUAL
swap-in path — format_nl1.load_tokenizer_module (--tokenizer-module) — not a
private adapter. Env overrides: NL1_TOKENIZER_MODULE, NL1_TOKENIZER_WORKTREE,
NL1_TOKENIZER_COMMIT, NL1_TOKENIZER_FIXTURE_DIR. The commit pin is
fail-closed: if their worktree moves past the pinned commit the test fails
loudly so the integration is re-verified before use.

Proves (all CPU-only, synthetic fixtures, no OD):
  1. Fixture rehash: their evidence vocab.json/meta.json SHAs match their
     published spec table; double-build build-a == build-b;
     build_tokenizer(None) reproduces the fixture vocab byte-identically.
  2. Native consumability: production C++ parse_vocab + derive_roles
     (nl1_transfer_cpu_test roles mode) reproduce their published
     vocab_sha256 and role_image_sha256 EXACTLY through the U+0001/2/3
     namespace spellings; Python fmt.build_option_roles agrees field-by-field
     incl. their published meta.json option_roles.
  3. Swap-in protocol: format_nl1.load_tokenizer_module + protocol validation
     pass; base_tokenize == fmt.tokenize (pinned pretokenization equivalence).
  4. FORCE_ATOMIC invariant: role-table IDs appear in apply output ONLY with
     kind='atomic' (whole-base-token positions) via the reference
     encode_token_spans provenance API; no namespaced spelling collides with
     a role spelling (exhaustive vocab scan via their classify_spelling).
  5. Producer span-guard equivalence: format_nl1's base-token guard decisions
     are EXACTLY equal to the incumbent producer guard on an adversarial
     corpus; the native piece-level guard rejects only a subset (no dangerous
     direction); every divergence is base-reject ∧ piece-accept and is
     rejected at format time, so no divergent row is ever emitted (their spec
     §7.1 item mitigated at the producer layer; lead ruling requested for the
     record). Divergence set re-verified identical to the mock's.
  6. OOV + arbitrary Unicode: encode never emits UNK; deterministic; degraded
     vocab (byte entry removed) rejected at construction.
  7. Pathological-input difference (their spec §9, fail-closed direction):
     input text containing U+0001/2/3 raises ValueError at encode time (the
     mock byte-fallbacks these); base_tokenize never raises, so the producer
     guard sees identical base tokens and the row is rejected at encode time.
  8. format_nl1 end-to-end with their tokenizer via --tokenizer-module: K=2..8
     build, strict seq-len failure without truncation, K=9 fail-closed,
     deterministic double-build byte identity, verbatim spans valid.
  9. Native acceptance: production load_meta + Dataset::load +
     span_guard_row_allowed + strict seq-len pre-flight accept rows formatted
     with their tokenizer under BOTH my emitted meta.json and THEIR published
     meta.json (max_seq_len=4096) with binaries formatted at T=4096.
 10. Numeric-table note (their spec §7.2): numeric_value_ids == [7..18]
     exactly; multi-digit base tokens emit namespaced pieces outside the
     numeric table — irrelevant for the NL1 A1 readout (the numeric mask is
     not consulted in A1 pooling, src/model.cu:861-893); flagged for lead if
     canonical-mode numeric tasks are ever planned.
 11. FULL 164-check transfer proof re-run with the reference tokenizer as the
     NL1 arm (loaded via the swap-in path): PASS x {plain, ASan/UBSan}, with
     vocab_sha256/role_image matching their published SHAs.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "od-repr"))

import format as fmt  # noqa: E402
import format_nl1 as f1  # noqa: E402
import nl1_synthetic_items as si  # noqa: E402
import nl1_transfer_proof as proof  # noqa: E402
import test_format_nl1 as tfn  # noqa: E402  (shared adversarial corpus + ports)

K_MAX = 8
MODULE = Path(os.environ.get("NL1_TOKENIZER_MODULE")
              or "/home/carlid/dev/m5-rig/wt/pod-nl-tokenizer/tools/nl_tokenizer.py")
WORKTREE = Path(os.environ.get("NL1_TOKENIZER_WORKTREE")
                or "/home/carlid/dev/m5-rig/wt/pod-nl-tokenizer")
COMMIT_PIN = os.environ.get(
    "NL1_TOKENIZER_COMMIT") or "44736ba792d94b34cf018ad559d1a58c5b19442c"
FIXTURE_DIR = Path(os.environ.get("NL1_TOKENIZER_FIXTURE_DIR")
                   or "/home/carlid/dev/m5-rig/private/pod-nl-tokenizer-v1/fixture-synthetic")
FIXTURE_VOCAB_SHA = os.environ.get(
    "NL1_TOKENIZER_FIXTURE_SHA256") or (
    "890c3314c4f8b11be6daa81436cab5bf44f45f087485a86ab47b751a8c3d056a")
FIXTURE_META_SHA = os.environ.get(
    "NL1_TOKENIZER_META_SHA256") or (
    "0536b37090d6d6e17c2e3a9f352a191a8b9c654c67331352073dc62d6f904938")
FIXTURE_ROLE_IMAGE_SHA = os.environ.get(
    "NL1_TOKENIZER_ROLE_IMAGE_SHA256") or (
    "fce46c083f6ed1158287d4197259bc549ce503743d8ff570d36a708a7435e4dd")

ADVERSARIAL = tfn.TestSpanGuardEquivalence.ADVERSARIAL_STATES


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_module():
    """Import the reference module object itself (for classify_spelling /
    NlTokenizer / build_tokenizer access). Tokenizer instances are obtained
    through the ACTUAL swap-in path: f1.load_tokenizer_module(MODULE[, vocab])."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_nl1_reference_module", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestReferencePin(unittest.TestCase):
    def test_worktree_commit_matches_pin(self):
        p = subprocess.run(["git", "-C", str(WORKTREE), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        head = p.stdout.strip()
        self.assertEqual(head, COMMIT_PIN,
                         f"reference tokenizer moved past pinned commit "
                         f"{COMMIT_PIN} (HEAD={head}); re-verify the "
                         f"integration before use and update the pin")

    def test_fixture_rehash_matches_published_shas(self):
        va = FIXTURE_DIR / "build-a" / "vocab.json"
        vb = FIXTURE_DIR / "build-b" / "vocab.json"
        ma = FIXTURE_DIR / "build-a" / "meta.json"
        self.assertEqual(sha256_file(va), FIXTURE_VOCAB_SHA)
        self.assertEqual(sha256_file(vb), FIXTURE_VOCAB_SHA,
                         "double-build build-b must equal build-a")
        self.assertEqual(sha256_file(ma), FIXTURE_META_SHA)

    def test_build_tokenizer_none_reproduces_fixture_byte_identically(self):
        tok = f1.load_tokenizer_module(MODULE)  # swap-in path, vocab=None
        data = json.dumps(tok.vocab, ensure_ascii=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(data).hexdigest(), FIXTURE_VOCAB_SHA)
        # and equals the published fixture file byte-for-byte
        self.assertEqual(data, (FIXTURE_DIR / "build-a" / "vocab.json").read_bytes())


class TestNativeConsumability(unittest.TestCase):
    """Production C++ must consume their vocab/meta byte-exactly."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="nl1-tok-int-")
        cls.harness = Path(cls._tmp.name) / "nl1_transfer_cpu_test"
        proof.compile_harness(cls.harness, sanitize=False)
        cls.vocab_path = FIXTURE_DIR / "build-a" / "vocab.json"
        cls.vocab = json.loads(cls.vocab_path.read_bytes().decode("utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_cpp_derive_roles_reproduces_published_shas(self):
        rc, out, err = proof.run_harness(
            str(self.harness), ["roles", str(self.vocab_path), str(K_MAX)])
        self.assertEqual(rc, 0, err)
        kv = proof.parse_kv(out)
        self.assertEqual(kv.get("VOCAB_SHA256"), FIXTURE_VOCAB_SHA)
        self.assertEqual(kv.get("ROLE_IMAGE_SHA256"), FIXTURE_ROLE_IMAGE_SHA)
        self.assertEqual(int(kv.get("VOCAB_SIZE", -1)), len(self.vocab))
        self.assertEqual(int(kv.get("SEP_ID", -1)), 3)
        self.assertEqual(int(kv.get("DECIDE_ID", -1)), 4)
        self.assertEqual(int(kv.get("OPTION_KEYWORD_ID", -1)),
                         self.vocab["option"])
        self.assertEqual(int(kv.get("COLON_ID", -1)), self.vocab[":"])
        self.assertEqual(int(kv.get("NUMERIC_VALUE_COUNT", -1)), 12)

    def test_python_role_contract_agrees(self):
        roles = fmt.build_option_roles(self.vocab, K_MAX)
        self.assertEqual(roles["role_image_sha256"], FIXTURE_ROLE_IMAGE_SHA)
        self.assertEqual(roles["numeric_value_ids"], list(range(7, 19)))
        meta = json.loads((FIXTURE_DIR / "build-a" / "meta.json")
                          .read_bytes().decode("utf-8"))
        self.assertEqual(meta["option_roles"], roles)
        self.assertTrue(fmt.validate_metadata(meta, self.vocab, K_MAX))


class TestSwapInProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_module()
        cls.tok = f1.load_tokenizer_module(MODULE)  # swap-in path
        cls.vocab = cls.tok.vocab

    def test_protocol_validation_passes(self):
        f1.validate_tokenizer_protocol(self.tok)

    def test_base_tokenize_equals_incumbent_pretokenization(self):
        corpus = (ADVERSARIAL + si.OOV_WORDS + si.UNICODE_STRS
                  + [json.dumps({"a": 1, "b": "café 🚀"}, ensure_ascii=False)])
        for text in corpus:
            self.assertEqual(self.tok.base_tokenize(text), fmt.tokenize(text),
                             f"pretokenization diverges for {text!r}")

    def test_force_atomic_invariant_via_provenance_api(self):
        """Role-table IDs appear ONLY as kind='atomic' at whole-base-token
        positions (base token exactly equals the role spelling)."""
        roles = fmt.build_option_roles(self.vocab, K_MAX)
        role_ids = set(roles["option_keyword_ids"]) | set(roles["colon_ids"]) \
            | set(roles["option_number_ids"].values()) \
            | set(roles["numeric_value_ids"])
        inv = {v: k for k, v in self.vocab.items()}
        corpus = (ADVERSARIAL + si.OOV_WORDS + si.UNICODE_STRS
                  + ["option5", "5x", "x5", "a5", "option", "5", ":", "-",
                     ".", "10", "123", "optionoption", "üoption", "25"])
        for text in corpus:
            for base in self.tok.base_tokenize(text):
                for pid, kind, _detail in self.tok.encode_token_spans(base):
                    if pid in role_ids:
                        self.assertEqual(kind, "atomic",
                                         f"role ID {pid} emitted as {kind!r} "
                                         f"inside base token {base!r}")
                        self.assertEqual(base, inv[pid],
                                         f"role ID {pid} ({inv[pid]!r}) emitted "
                                         f"at non-exact base token {base!r}")

    def test_no_namespaced_spelling_collides_with_role_spellings(self):
        module = self.module
        role_spellings = ({"option", ":", "-", "."}
                          | {str(k) for k in range(1, K_MAX + 1)}
                          | {str(d) for d in range(10)})
        for spelling in self.vocab:
            cls = module.classify_spelling(spelling)
            if cls in ("single", "mid", "end", "byte"):
                self.assertNotIn(spelling, role_spellings,
                                 f"namespaced spelling collides: {spelling!r}")
            elif cls == "atomic":
                self.assertIn(spelling, role_spellings)
            else:  # special
                self.assertIn(spelling, fmt.SPECIAL_TOKENS)

    def test_oov_unicode_unk_free_and_deterministic(self):
        for text in si.OOV_WORDS + si.UNICODE_STRS + ["".join(si.UNICODE_STRS)]:
            ids1 = self.tok.encode_text(text)
            ids2 = self.tok.encode_text(text)
            self.assertEqual(ids1, ids2)
            self.assertNotIn(fmt.UNK_ID, ids1)
            self.assertTrue(ids1)
            self.assertEqual(len(self.tok.spellings_of(text)), len(ids1))

    def test_degraded_vocab_rejected_at_construction(self):
        byte_spellings = [k for k in self.vocab
                          if self.module.classify_spelling(k) == "byte"]
        self.assertEqual(len(byte_spellings), 256)
        dropped = byte_spellings[0]
        degraded = {k: v for k, v in self.vocab.items() if k != dropped}
        degraded = {k: i for i, k in enumerate(
            sorted(degraded, key=lambda k: self.vocab[k]))}
        with self.assertRaises(ValueError):
            self.module.NlTokenizer(degraded, k_max=K_MAX,
                                    vocab_target=len(degraded))

    def test_pathological_namespace_input_fails_closed(self):
        """Their spec §9: input containing U+0001/2/3 raises at encode time
        (the mock byte-fallbacks these). base_tokenize never raises, so the
        producer guard sees identical base tokens; the row is rejected at
        encode time — fail-closed direction."""
        for ch in ("\x01", "\x02", "\x03"):
            text = f"a{ch}b"
            self.assertEqual(self.tok.base_tokenize(text), fmt.tokenize(text))
            with self.assertRaises(ValueError):
                self.tok.encode_text(text)
            # and the producer rejects the row at format time
            item = {"id": "p", "state": text,
                    "question": {"type": "noul", "instructions": "i",
                                 "criteria": {"true": "t", "false": "f"}},
                    "labels": ["no", "yes"]}
            with self.assertRaises(ValueError):
                f1.format_a1_row(item, self.tok, 512)


class TestProducerGuardEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_module()
        cls.tok = f1.load_tokenizer_module(MODULE)  # swap-in path

    def _base_guard_rejects(self, base_tokens):
        number_tokens = fmt.option_number_tokens(K_MAX)
        for index, token in enumerate(base_tokens):
            if token != "option":
                continue
            nxt = base_tokens[index + 1] if index + 1 < len(base_tokens) else None
            aft = base_tokens[index + 2] if index + 2 < len(base_tokens) else None
            if nxt == ":" or nxt in number_tokens or aft == ":":
                return True
        return False

    def test_producer_guard_exact_equivalence(self):
        for state in ADVERSARIAL:
            item = {"id": "g", "state": state,
                    "question": {"type": "noul", "instructions": "i",
                                 "criteria": {"true": "t", "false": "f"}},
                    "labels": ["no", "yes"]}
            results = []
            for guard in (lambda: fmt.validate_a1_state_for_option_roles(item, k_max=K_MAX),
                          lambda: f1.validate_state_guard(item, self.tok, k_max=K_MAX)):
                try:
                    guard()
                    results.append("accept")
                except ValueError:
                    results.append("reject")
            self.assertEqual(results[0], results[1],
                             f"producer guard divergence for {state!r}")

    def test_piece_guard_subset_and_divergence_characterization(self):
        """No dangerous direction (piece-reject ∧ base-accept); every
        divergence is base-reject ∧ piece-accept and is therefore rejected
        at format time (their spec §7.1 item mitigated at the producer).
        Divergence set re-verified identical to the mock's expected set."""
        divergences = []
        for state in ADVERSARIAL:
            base = fmt.tokenize(state)
            pieces = ["[CLS]"] + self.tok.spellings_of(state) + ["[SEP]"]
            base_reject = self._base_guard_rejects(base)
            piece_reject = tfn.native_span_guard_rejects_spellings(
                pieces, "[SEP]", K_MAX)
            self.assertFalse(piece_reject and not base_reject,
                             f"DANGEROUS divergence for {state!r}")
            if base_reject and not piece_reject:
                divergences.append(state)
                item = {"id": "g", "state": state,
                        "question": {"type": "noul", "instructions": "i",
                                     "criteria": {"true": "t", "false": "f"}},
                        "labels": ["no", "yes"]}
                with self.assertRaises(ValueError):
                    f1.validate_state_guard(item, self.tok, k_max=K_MAX)
        self.assertEqual(divergences, ["option xy : z",
                                       "the option 1 : first option 2 : second"],
                         f"divergence set changed vs mock: {divergences}")
        print(f"\n[integration] piece-level permissive divergences "
              f"(base-reject ∧ piece-accept, all producer-rejected): "
              f"{divergences}")


class TestFormatNl1WithReferenceTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_module()
        cls.tok = f1.load_tokenizer_module(MODULE)  # swap-in path
        cls.items = si.make_items(24, seed=11)
        cls._tmp = tempfile.TemporaryDirectory(prefix="nl1-tok-fmt-")
        cls.harness = Path(cls._tmp.name) / "nl1_transfer_cpu_test"
        proof.compile_harness(cls.harness, sanitize=False)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _fresh_tok(self):
        return f1.load_tokenizer_module(MODULE)  # swap-in path

    def test_k2_through_k8_and_double_build(self):
        with tempfile.TemporaryDirectory() as d1, \
                tempfile.TemporaryDirectory() as d2:
            m1 = f1.build_split(self.items, self.tok, 512, "val", d1, k_max=K_MAX)
            m2 = f1.build_split(self.items, self._fresh_tok(), 512, "val", d2,
                               k_max=K_MAX)
            self.assertEqual(m1["k_values"], sorted({len(it["labels"])
                                                     for it in self.items}))
            self.assertTrue(any(2 <= k <= 8 for k in m1["k_values"]))
            for name in ("val_tokens.bin", "val_len.bin", "val_k.bin",
                         "val_target.bin", "val_outcome.bin"):
                self.assertEqual((Path(d1) / name).read_bytes(),
                                 (Path(d2) / name).read_bytes(), name)
            self.assertEqual(m1, m2)

    def test_strict_seq_len_and_k9_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                f1.build_split(self.items, self.tok, 8, "val", d, k_max=K_MAX)
            self.assertEqual(os.listdir(d), [])
        big = {"id": "k9", "state": "x",
               "question": {"type": "choice", "instructions": "i",
                            "criteria": {str(i): "opt" for i in range(9)}},
               "labels": [str(i) for i in range(9)]}
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                f1.build_split([big], self.tok, 512, "val", d, k_max=K_MAX)

    def test_native_acceptance_with_my_meta(self):
        with tempfile.TemporaryDirectory() as d:
            meta = f1.build_split(self.items, self.tok, 512, "val", d,
                                 k_max=K_MAX)
            f1.write_vocab_json(self.tok, d)
            with open(Path(d) / "meta.json", "w") as f:
                json.dump(meta, f, indent=2)
            rc, out, err = proof.run_harness(
                str(self.harness), ["span-guard", d, "val"])
            self.assertEqual(rc, 0, err + out)
            self.assertIn("SPAN_GUARD_OK", out)
            rc, out, err = proof.run_harness(
                str(self.harness), ["strict-seq", d, "val", "512"])
            self.assertEqual(rc, 0, err + out)
            rc, out, err = proof.run_harness(
                str(self.harness), ["strict-seq", d, "val", "64"])
            self.assertEqual(rc, 1, "strict pre-flight must fail at smaller T")

    def test_native_acceptance_with_their_published_meta(self):
        """Their published meta.json (max_seq_len=4096) + vocab.json must
        load natively with binaries formatted at T=4096."""
        with tempfile.TemporaryDirectory() as d:
            dd = Path(d)
            meta = f1.build_split(self.items, self.tok, 4096, "val", dd,
                                 k_max=K_MAX)
            (dd / "vocab.json").write_bytes(
                (FIXTURE_DIR / "build-a" / "vocab.json").read_bytes())
            (dd / "meta.json").write_bytes(
                (FIXTURE_DIR / "build-a" / "meta.json").read_bytes())
            rc, out, err = proof.run_harness(
                str(self.harness), ["span-guard", d, "val"])
            self.assertEqual(rc, 0, err + out)
            self.assertIn("SPAN_GUARD_OK", out)
            rc, out, err = proof.run_harness(
                str(self.harness), ["strict-seq", d, "val", "4096"])
            self.assertEqual(rc, 0, err + out)
            self.assertEqual(meta["option_roles"],
                             json.loads((FIXTURE_DIR / "build-a" / "meta.json")
                                        .read_bytes().decode("utf-8"))["option_roles"])

    def test_numeric_table_note(self):
        """Their spec §7.2: multi-digit base tokens emit namespaced pieces
        outside numeric_value_ids (an END-namespaced piece like '25\\x01'
        counts as namespaced). Irrelevant for the NL1 A1 readout (mask not
        consulted in A1 pooling, src/model.cu:861-893); flagged for lead only
        if canonical-mode numeric tasks are planned."""
        roles = fmt.build_option_roles(self.tok.vocab, K_MAX)
        self.assertEqual(roles["numeric_value_ids"], list(range(7, 19)))
        inv = {v: k for k, v in self.tok.vocab.items()}
        for text in ("25", "123", "007"):
            ids = self.tok.encode_text(text)
            self.assertTrue(ids)
            self.assertTrue(all(i not in roles["numeric_value_ids"] for i in ids),
                            f"{text!r} emitted a bare numeric ID: {ids}")
            self.assertTrue(all(any(ord(c) < 0x20 for c in inv[i]) for i in ids),
                            f"{text!r} emitted an un-namespaced piece: "
                            f"{[inv[i] for i in ids]}")
        single = self.tok.encode_text("5")
        self.assertEqual(single, [self.tok.vocab["5"]])
        self.assertIn(single[0], roles["numeric_value_ids"])


class TestFullTransferProofWithReferenceTokenizer(unittest.TestCase):
    """The complete 164-check transfer proof with pod-nl-tokenizer's
    PUBLISHED tokenizer as the NL1 arm (loaded via the swap-in path), both
    arms x {plain, ASan/UBSan}, identical Stage-1/Stage-2 vocab within each
    arm, new synthetic checkpoints only."""

    def test_full_proof_with_reference_arm(self):
        tok = f1.load_tokenizer_module(MODULE)  # swap-in path
        arms = proof.build_arm_vocabs()
        arms["nl1-reference"] = {
            "vocab": tok.vocab,
            "tokenizer_kind": (f"pod-nl-tokenizer reference @ {COMMIT_PIN[:7]}"
                               " (published interface, swap-in path)"),
            "make_tokenizer": lambda v: f1.load_tokenizer_module(MODULE, v),
        }
        del arms["nl1-mock"]  # replace the mock arm with the reference arm
        with tempfile.TemporaryDirectory() as d:
            record = proof.run_proof(Path(d) / "work", Path(d) / "record.json",
                                     arms=arms)
            self.assertEqual(record["verdict"], "PASS",
                             "failed: "
                             f"{[k for a in record['arms'].values() for k, v in a['checks'].items() if not v['pass']]}")
            self.assertEqual(record["failed_checks"], 0)
            self.assertIn("nl1-reference", record["arms"])
            arm = record["arms"]["nl1-reference"]
            self.assertEqual(arm["vocab_sha256"], FIXTURE_VOCAB_SHA)
            self.assertEqual(arm["role_image_sha256_python"],
                             FIXTURE_ROLE_IMAGE_SHA)
            self.assertTrue(arm["stage1_stage2_vocab_identical"])
            for tag in ("plain", "asan_ubsan"):
                self.assertTrue(
                    arm["checks"][f"{tag}.P3_double_build_byte_identity"]["pass"])
                self.assertTrue(
                    arm["checks"][f"{tag}.P5_span_guard_accepts_all_rows"]["pass"])
                self.assertTrue(
                    arm["checks"][f"{tag}.N4c_architecture_mismatch_fail_closed"]["pass"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
