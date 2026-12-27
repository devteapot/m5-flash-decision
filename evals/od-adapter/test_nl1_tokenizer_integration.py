#!/usr/bin/env python3
"""test_nl1_tokenizer_integration.py — package-D integration proof against
pod-nl-tokenizer's PUBLISHED interface (Stage-0 package C -> D handoff).

Reference (pinned): tools/nl_tokenizer.py @ rig/pod-nl-tokenizer commit
31b1f46f74ad4e71c0346fc4346eec21e91bb0e1 (supersedes 44736ba7 / 42b37a7; adds
the build_tokenizer(vocab) swap-in protocol per their spec §9 plus Addenda
A-C: reference_row_mask / intersection_row_mask / numeric_mask_complete /
validate_interchange_json_bytes, docs/nl1-tokenizer-addenda.md), interface
spec docs/nl1-tokenizer-interface.md, synthetic fixture evidence at
private/pod-nl-tokenizer-v1/fixture-synthetic/ (vocab.json SHA 890c3314...,
role_image fce46c08...). The reference module is loaded through the ACTUAL
swap-in path — format_nl1.load_tokenizer_module (--tokenizer-module) — not a
private adapter. Env overrides: NL1_TOKENIZER_MODULE, NL1_TOKENIZER_WORKTREE,
NL1_TOKENIZER_COMMIT, NL1_TOKENIZER_FIXTURE_DIR, NL1_TOKENIZER_FIXTURE_SHA256,
NL1_TOKENIZER_META_SHA256, NL1_TOKENIZER_ROLE_IMAGE_SHA256,
NL1_TOKENIZER_TRAIN_REPORT_SHA256, and NL1_TOKENIZER_LOAD_PUBLISHED_VOCAB=1
(explicitly load build-a/vocab.json instead of build_tokenizer(None)'s
synthetic fixture). The commit pin is fail-closed: if their worktree moves
past the pinned commit the test fails loudly so the integration is re-verified
before use.

Proves (all CPU-only, synthetic fixtures or the explicitly selected published
vocab, no OD):
  1. Fixture rehash: their evidence vocab.json/meta.json SHAs match their
     published spec table; double-build build-a == build-b (plus train_report
     when its SHA is supplied); the selected vocab loads byte-identically.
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
     record). Divergence set is pinned separately for synthetic and final
     vocabs; the final vocab's additional piece rejection is fail-closed.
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
    "NL1_TOKENIZER_COMMIT") or "31b1f46f74ad4e71c0346fc4346eec21e91bb0e1"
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
TRAIN_REPORT_SHA = os.environ.get("NL1_TOKENIZER_TRAIN_REPORT_SHA256")
LOAD_PUBLISHED_VOCAB = os.environ.get(
    "NL1_TOKENIZER_LOAD_PUBLISHED_VOCAB") == "1"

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


def _load_tokenizer(vocab=None):
    """Load through the actual swap-in path, explicitly selecting the
    published vocab in final-vocab mode. Default mode retains build_tokenizer
    (None)'s deterministic synthetic-fixture behavior."""
    if vocab is None and LOAD_PUBLISHED_VOCAB:
        vocab = json.loads((FIXTURE_DIR / "build-a" / "vocab.json")
                           .read_bytes().decode("utf-8"))
    return f1.load_tokenizer_module(MODULE, vocab)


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
        mb = FIXTURE_DIR / "build-b" / "meta.json"
        self.assertEqual(sha256_file(va), FIXTURE_VOCAB_SHA)
        self.assertEqual(sha256_file(vb), FIXTURE_VOCAB_SHA,
                         "double-build build-b must equal build-a")
        self.assertEqual(sha256_file(ma), FIXTURE_META_SHA)
        self.assertEqual(sha256_file(mb), FIXTURE_META_SHA,
                         "double-build meta.json must be byte-identical")
        if TRAIN_REPORT_SHA:
            for build in ("build-a", "build-b"):
                self.assertEqual(
                    sha256_file(FIXTURE_DIR / build / "train_report.json"),
                    TRAIN_REPORT_SHA,
                    f"{build}/train_report.json hash mismatch")

    def test_tokenizer_vocab_reproduces_published_byte_identically(self):
        # Default mode exercises build_tokenizer(None); final mode explicitly
        # loads build-a/vocab.json through the same production swap-in path.
        tok = _load_tokenizer()
        data = json.dumps(tok.vocab, ensure_ascii=False).encode("utf-8")
        self.assertEqual(hashlib.sha256(data).hexdigest(), FIXTURE_VOCAB_SHA)
        # and equals the published vocab file byte-for-byte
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
        cls.tok = _load_tokenizer()  # swap-in path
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
        cls.tok = _load_tokenizer()  # swap-in path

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
        Divergence set is pinned per vocab: the final vocab additionally
        rejects 'option xy : z' at the piece layer (fail-closed), while the
        synthetic fixture retains the original two-item characterization."""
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
        expected_divergences = (
            ["the option 1 : first option 2 : second"]
            if LOAD_PUBLISHED_VOCAB else
            ["option xy : z", "the option 1 : first option 2 : second"])
        self.assertEqual(divergences, expected_divergences,
                         f"divergence set changed for this vocab: {divergences}")
        print(f"\n[integration] piece-level permissive divergences "
              f"(base-reject ∧ piece-accept, all producer-rejected): "
              f"{divergences}")


class TestFormatNl1WithReferenceTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_module()
        cls.tok = _load_tokenizer()  # swap-in path
        cls.items = si.make_items(24, seed=11)
        cls._tmp = tempfile.TemporaryDirectory(prefix="nl1-tok-fmt-")
        cls.harness = Path(cls._tmp.name) / "nl1_transfer_cpu_test"
        proof.compile_harness(cls.harness, sanitize=False)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _fresh_tok(self):
        return _load_tokenizer()  # swap-in path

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
            with open(Path(d) / "meta.json", "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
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


class TestNumericSpansReference(unittest.TestCase):
    """Lead ruling 2026-12-27: multi-digit / decimal / negative numeric span
    tests under the REFERENCE tokenizer (mock equivalents in
    test_format_nl1.py::TestNumericSpans)."""

    NUMERIC_CASES = [
        ("multi-digit", "the count is 25 widgets", "rate 25 gadgets"),
        ("multi-digit-3", "total 123", "level 123 description"),
        ("decimal", "pi is 3.14 here", "value 3.14 units"),
        ("decimal-2", "rate 0.72", "score 0.72 given"),
        ("negative", "delta -5 today", "change -5 percent"),
        ("negative-decimal", "delta -0.13", "loss -0.13 dollars"),
    ]

    @classmethod
    def setUpClass(cls):
        cls.module = _load_module()  # module-level access (classify_spelling etc.)
        cls.tok = _load_tokenizer()  # swap-in path
        cls.roles = fmt.build_option_roles(cls.tok.vocab, K_MAX)
        cls.numeric_ids = set(cls.roles["numeric_value_ids"])

    def _item(self, state: str, desc: str) -> dict:
        return {"id": "num", "state": state,
                "question": {"type": "choice", "instructions": "pick",
                             "criteria": {"a": desc, "b": "plain widget"}},
                "labels": ["a", "b"]}

    def test_numeric_rows_accepted_and_spans_valid(self):
        for name, state, desc in self.NUMERIC_CASES:
            with self.subTest(case=name):
                item = self._item(state, desc)
                with tempfile.TemporaryDirectory() as d:
                    meta = f1.build_split([item], self.tok, 512, "val", d,
                                         k_max=K_MAX)
                    self.assertEqual(meta["num_examples"], 1)
                ids, valid_len = f1.format_a1_row(item, self.tok, 512)
                f1.validate_piece_spans(ids, valid_len, self.roles)
                spans = f1.a1_option_spans(item, self.tok, ids, valid_len,
                                           self.roles, k_max=K_MAX)
                self.assertEqual(len(spans), 2)
                desc_ids = self.tok.encode_text(desc)
                span = spans[0]
                self.assertEqual(ids[span["description_span"][0]:
                                    span["description_span"][1]], desc_ids)

    def test_numeric_table_membership_reference(self):
        inv = {v: k for k, v in self.tok.vocab.items()}
        for tok_str in ("5", "-", ".", "0"):
            ids = self.tok.encode_text(tok_str)
            self.assertEqual(len(ids), 1)
            self.assertIn(ids[0], self.numeric_ids)
            self.assertEqual(inv[ids[0]], tok_str)
        for text in ("25", "123", "14"):
            ids = self.tok.encode_text(text)
            self.assertTrue(ids)
            self.assertTrue(all(i not in self.numeric_ids for i in ids),
                            f"{text!r} emitted a numeric-table ID")
            self.assertTrue(all(any(ord(c) < 0x20 for c in inv[i]) for i in ids),
                            f"{text!r} emitted an un-namespaced piece")
        ids = self.tok.encode_text("3.14")
        spellings = [inv[i] for i in ids]
        self.assertIn("3", spellings)
        self.assertIn(".", spellings)
        ids = self.tok.encode_text("-5")
        self.assertEqual([inv[i] for i in ids], ["-", "5"])
        self.assertTrue(all(i in self.numeric_ids for i in ids))
        ids = self.tok.encode_text("-0.13")
        spellings = [inv[i] for i in ids]
        self.assertIn("-", spellings)
        self.assertIn("0", spellings)
        self.assertIn(".", spellings)


class TestIntersectionMaskDifferential(unittest.TestCase):
    """Lead ruling 2026-12-27 + pod-nl-tokenizer Addendum A (@31b1f46):
    format_nl1's reference_row_mask / intersection_row_mask / piece-guard
    port must agree EXACTLY with the reference module's published
    reference_row_mask / intersection_row_mask / py_validate_sequence_spans /
    numeric_mask_complete on the adversarial + numeric + synthetic corpus
    (differential proof, reference-tokenizer arm). Their derive_roles output
    is field-identical to fmt.build_option_roles on the fixture vocab
    (pinned in TestNativeConsumability), so roles are interchangeable."""

    REJECT_STATES = ["option 25 : x", "option 01 : x", "option 3.14 : x",
                     "option 123 : x", "option 1234 : x", "option 5 : x",
                     "option 10 : x", "option 100 : x"]
    ACCEPT_STATES = ["option -5 : x", "option - 5 : x", "option 0.5 : x"]

    @classmethod
    def setUpClass(cls):
        cls.module = _load_module()
        cls.tok = _load_tokenizer()  # swap-in path
        cls.roles = fmt.build_option_roles(cls.tok.vocab, K_MAX)
        cls.roles_theirs = cls.module.derive_roles(cls.tok.vocab, K_MAX)

    def _item(self, state: str) -> dict:
        return {"id": "d", "state": state,
                "question": {"type": "noul", "instructions": "i",
                             "criteria": {"true": "t", "false": "f"}},
                "labels": ["no", "yes"]}

    def _their_args(self, item):
        return (fmt.state_text(item["state"]),
                str(item["question"]["instructions"]),
                [opt["description"]
                 for opt in fmt.options(item["question"])])

    def _corpus(self):
        items = [self._item(s) for s in (
            list(ADVERSARIAL) + list(si.OOV_WORDS) + list(si.UNICODE_STRS)
            + self.REJECT_STATES + self.ACCEPT_STATES
            + ["option xy : z", "the option 1 : first option 2 : second",
               "option 1 : x", "the count is 25", "rate 3.14 now",
               "delta -0.13", "negative -5 widgets", "value 123 total"])]
        items.extend(si.make_items(24, seed=17))
        return items

    @staticmethod
    def _decision(fn):
        """Run fn(); return ('raise',) on ValueError else ('ok', value)."""
        try:
            return ("ok", fn())
        except ValueError:
            return ("raise",)

    def test_reference_row_mask_differential(self):
        checked = 0
        for item in self._corpus():
            args = self._their_args(item)
            mine = self._decision(
                lambda: f1.reference_row_mask(item, self.tok, self.roles,
                                              k_max=K_MAX))
            theirs = self._decision(
                lambda: self.module.reference_row_mask(
                    *args, self.tok, k_max=K_MAX))
            self.assertEqual(mine, theirs,
                             f"reference_row_mask divergence for "
                             f"{item['state']!r}: mine={mine} theirs={theirs}")
            checked += 1
        self.assertGreaterEqual(checked, 40)
        print(f"\n[differential] reference_row_mask: {checked} rows agree "
              f"(incl. raise-for-raise on out-of-domain input)")

    def test_intersection_row_mask_differential(self):
        checked = 0
        for item in self._corpus():
            args = self._their_args(item)
            try:
                ids, valid_len = f1.format_a1_row(item, self.tok, 4096)
            except ValueError as e:
                # unencodable/out-of-domain input: their mask must fail
                # closed too (seq-len is an orthogonal producer layer)
                if "seq len" in str(e):
                    continue
                self.assertEqual(
                    self._decision(lambda: self.module.intersection_row_mask(
                        *args, self.tok, k_max=K_MAX)), ("raise",),
                    f"their intersection_row_mask must raise for "
                    f"{item['state']!r}")
                continue
            mine = self._decision(
                lambda: f1.intersection_row_mask(
                    item, self.tok, ids, valid_len, self.roles, k_max=K_MAX))
            theirs = self._decision(
                lambda: self.module.intersection_row_mask(
                    *args, self.tok, k_max=K_MAX))
            self.assertEqual(mine, theirs,
                             f"intersection_row_mask divergence for "
                             f"{item['state']!r}: mine={mine} theirs={theirs}")
            checked += 1
        self.assertGreaterEqual(checked, 40)
        print(f"\n[differential] intersection_row_mask: {checked} rows agree")

    def test_piece_guard_port_differential(self):
        """My validate_piece_spans port vs their py_validate_sequence_spans,
        cross-checked with BOTH role derivations, on emitted NL1 rows and on
        word-level reference rows."""
        checked = 0
        for item in self._corpus():
            try:
                ids, valid_len = f1.format_a1_row(item, self.tok, 4096)
            except ValueError:
                continue
            rows = [("nl1", ids[:valid_len])]
            try:
                rows.append(("reference",
                             f1._a1_reference_row_ids(item, self.tok.vocab)))
            except ValueError:
                pass
            for tag, row in rows:
                for roles in (self.roles, self.roles_theirs):
                    mine = self._decision(
                        lambda: f1.validate_piece_spans(row, len(row), roles))
                    ok, _err = self.module.py_validate_sequence_spans(
                        roles, row, K_MAX)
                    self.assertEqual(mine == ("ok", None), bool(ok),
                                     f"piece-guard port divergence ({tag}) "
                                     f"for {item['state']!r}: mine={mine} "
                                     f"theirs_ok={ok}")
                    checked += 1
        self.assertGreaterEqual(checked, 80)
        print(f"\n[differential] piece-guard port: {checked} row/roles "
              f"combinations agree")

    def test_numeric_mask_complete_differential(self):
        """Their numeric_mask_complete (Addendum B fail-closed helper) vs an
        independent mirror over fmt.tokenize + encode_token, with pinned
        ground-truth values (verified against their module @31b1f46)."""
        expected = {
            "-5": True, "0.5": True, "5": True, "-": True, ".": True,
            "0": True, "option -5 : x": True, "option 0.5 : x": True,
            "25": False, "3.14": False, "-0.13": False, "123": False,
            "1234": False, "0.72": False, "rate 0.72": False,
            "the count is 25 widgets": False,
        }
        numeric_ids = set(self.roles["numeric_value_ids"])

        def mine(text):
            for t in fmt.tokenize(text):
                if t in ("-", ".") or (t and all("0" <= ch <= "9"
                                                 for ch in t)):
                    for tid in self.tok.encode_token(t):
                        if tid not in numeric_ids:
                            return False
            return True

        for text, want in expected.items():
            with self.subTest(text=text):
                theirs = self.module.numeric_mask_complete(text, self.tok)
                self.assertEqual(theirs, want,
                                 f"ground truth changed for {text!r}")
                self.assertEqual(mine(text), theirs,
                                 f"numeric_mask_complete mirror diverges "
                                 f"for {text!r}")
        # fail-closed on out-of-domain input
        with self.assertRaises(ValueError):
            self.module.numeric_mask_complete("bad \x01", self.tok)

    def test_numeric_header_ground_truth_reference_arm(self):
        """Addendum A/B numeric header vectors under the REFERENCE tokenizer:
        incumbent producer fn (ground truth), my mask, their mask, and
        build_split accept/reject must all agree."""
        for state in self.REJECT_STATES + self.ACCEPT_STATES:
            item = self._item(state)
            expect_accept = state in self.ACCEPT_STATES
            with self.subTest(state=state):
                try:
                    fmt.validate_a1_state_for_option_roles(item, k_max=K_MAX)
                    incumbent_accepts = True
                except ValueError:
                    incumbent_accepts = False
                self.assertEqual(incumbent_accepts, expect_accept)
                args = self._their_args(item)
                self.assertEqual(
                    self.module.reference_row_mask(*args, self.tok,
                                                   k_max=K_MAX),
                    expect_accept, "their reference_row_mask disagrees")
                self.assertEqual(
                    f1.reference_row_mask(item, self.tok, self.roles,
                                          k_max=K_MAX),
                    expect_accept, "my reference_row_mask disagrees")
                with tempfile.TemporaryDirectory() as d:
                    if expect_accept:
                        meta = f1.build_split([item], self.tok, 512, "val",
                                              d, k_max=K_MAX)
                        self.assertEqual(meta["num_examples"], 1)
                    else:
                        with self.assertRaises(ValueError):
                            f1.build_split([item], self.tok, 512, "val", d,
                                           k_max=K_MAX)

    def test_domain_fail_closed_differential(self):
        """Out-of-domain input (namespace chars / lone surrogates): both
        implementations must raise (fail-closed), never silently accept."""
        for bad in ("bad \x01 state", "bad \x02 state", "bad \x03 state",
                    "bad \ud800 state"):
            item = self._item(bad)
            args = self._their_args(item)
            with self.subTest(state=bad):
                self.assertEqual(
                    self._decision(lambda: f1.reference_row_mask(
                        item, self.tok, self.roles, k_max=K_MAX)),
                    ("raise",))
                self.assertEqual(
                    self._decision(lambda: self.module.reference_row_mask(
                        *args, self.tok, k_max=K_MAX)),
                    ("raise",))


class TestFullTransferProofWithReferenceTokenizer(unittest.TestCase):
    """The complete 164-check transfer proof with pod-nl-tokenizer's
    PUBLISHED tokenizer as the NL1 arm (loaded via the swap-in path), both
    arms x {plain, ASan/UBSan}, identical Stage-1/Stage-2 vocab within each
    arm, new synthetic checkpoints only."""

    def test_full_proof_with_reference_arm(self):
        tok = _load_tokenizer()  # swap-in path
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
            record_out = os.environ.get("NL1_TRANSFER_RECORD_OUT")
            if record_out:
                record["input_package"] = {
                    "fixture_dir": str(FIXTURE_DIR),
                    "tokenizer_commit": COMMIT_PIN,
                    "tokenizer_module_sha256": sha256_file(MODULE),
                    "vocab_sha256": FIXTURE_VOCAB_SHA,
                    "meta_sha256": FIXTURE_META_SHA,
                    "role_image_sha256": FIXTURE_ROLE_IMAGE_SHA,
                    "train_report_sha256": TRAIN_REPORT_SHA,
                }
                # Exclusive creation preserves prior evidence; aggregate-only
                # record, raw UTF-8 per Addendum C.
                with Path(record_out).open("x", encoding="utf-8") as f:
                    json.dump(record, f, indent=1, sort_keys=True,
                              ensure_ascii=False)
                    f.write("\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
