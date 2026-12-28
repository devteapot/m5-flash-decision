#!/usr/bin/env python3
"""test_format_nl1.py — required Stage-0 package D tests for the NL1
new-line producer/format variant (seat pod-nl-native, CPU-only, synthetic
fixtures only; no OD rows, no eval).

Covers the mission-required test matrix:
  - role derivation vs vocab/meta (Python contract + meta emission)
  - specials IDs 0-4
  - sentinel/mid-word span-guard equivalence incl. OOV and arbitrary Unicode
  - K=2..8 and padded-K behavior
  - strict sequence-length failure without truncation
  - deterministic double-build (vocab + split binaries + meta)
  - parser/adapter position-index compatibility on synthetic rows
  - incumbent-control equivalence: format_nl1 behind the word-level
    tokenizer reproduces legacy format.py bytes exactly

Native-side acceptance (production load_meta / Dataset::load / span guard /
strict seq-len pre-flight on NL1-formatted rows) is proven in
evals/od-repr/nl1_transfer_proof.py (checks P5/N2b) which drives
evals/od-repr/nl1_transfer_cpu_test.cpp under ASan/UBSan.
"""

from __future__ import annotations

import inspect
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import adapter  # noqa: E402  (evals/od-adapter/adapter.py, unmodified)
import format as fmt  # noqa: E402
import format_nl1 as f1  # noqa: E402
import nl1_mock_tokenizer as mock  # noqa: E402
import nl1_synthetic_items as si  # noqa: E402
import parse_infer  # noqa: E402  (evals/od-adapter/parse_infer.py, unmodified)

K_MAX = fmt.K_MAX


def read_bins(dirpath: Path, split: str) -> dict:
    out = {}
    n = None
    with open(dirpath / f"{split}_len.bin", "rb") as f:
        raw = f.read()
    n = len(raw) // 4
    out["lens"] = list(struct.unpack(f"<{n}i", raw))
    with open(dirpath / f"{split}_k.bin", "rb") as f:
        out["ks"] = list(struct.unpack(f"<{n}i", f.read()))
    with open(dirpath / f"{split}_tokens.bin", "rb") as f:
        raw = f.read()
    out["tokens"] = list(struct.unpack(f"<{len(raw) // 2}H", raw))
    tpath = dirpath / f"{split}_target.bin"
    if tpath.exists():
        with open(tpath, "rb") as f:
            raw = f.read()
        out["targets"] = list(struct.unpack(f"<{len(raw) // 4}f", raw))
    return out


def native_span_guard_rejects_spellings(pieces: list[str], sep_spelling: str,
                                        k_max: int) -> bool:
    """Spelling-level port of src/option_roles.h validate_sequence_spans
    (:658-697) for equivalence characterization. Role tables are
    spelling-equivalent for the keyword/colon/number checks (IDs map 1:1 to
    these spellings); the numeric mask is never consulted pre-SEP.
    Returns True when the native guard would REJECT the row."""
    number_spellings = {str(k) for k in range(1, k_max + 1)}
    try:
        sep = pieces.index(sep_spelling, 1)
    except ValueError:
        return False  # no SEP -> guard passes
    header_count = 0
    for t in range(1, sep):
        if pieces[t] != "option":
            continue
        has_number = t + 1 < sep
        has_colon = t + 2 < sep
        candidate = has_number and (pieces[t + 1] == ":"
                                    or pieces[t + 1] in number_spellings)
        if has_colon and pieces[t + 2] == ":":
            candidate = True
        if not candidate:
            continue
        if not has_colon:
            return True  # truncated option header
        # header grammar: option(t) -> number(t+1) -> colon(t+2)
        if pieces[t + 1] not in number_spellings or pieces[t + 2] != ":":
            return True  # malformed or noncanonical header
        value = int(pieces[t + 1])
        header_count += 1
        if value != header_count:
            return True  # nonsequential header
    return False


class Nl1TestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = mock.load_mock_tokenizer()
        cls.vocab = cls.tok.vocab
        cls.items = si.make_items(24, seed=11)
        # incumbent-control tokenizer over a fresh synthetic word vocab built
        # WITHOUT the OOV word pool (so OOV words are genuinely OOV for it)
        cls.inc_vocab = fmt.build_vocab(
            si.make_items(24, seed=11, include_oov=False),
            include_option_roles=True, k_max=K_MAX)
        cls.wt = f1.WordLevelTokenizer(cls.inc_vocab)


class TestRoleDerivation(Nl1TestBase):
    """Required: role derivation vs vocab/meta."""

    def test_mock_vocab_role_contract_builds(self):
        roles = fmt.build_option_roles(self.vocab, K_MAX)
        self.assertEqual(roles["sep_id"], self.vocab["[SEP]"])
        self.assertEqual(roles["decide_id"], self.vocab["[DECIDE]"])
        self.assertEqual(roles["option_keyword_ids"], [self.vocab["option"]])
        self.assertEqual(roles["colon_ids"], [self.vocab[":"]])
        for k in range(1, K_MAX + 1):
            self.assertEqual(roles["option_number_ids"][str(k)],
                             self.vocab[str(k)])
        self.assertTrue(roles["numeric_value_ids"])
        self.assertTrue(fmt.validate_option_roles(roles, self.vocab, K_MAX))

    def test_numeric_table_exact(self):
        # Mock simplification: digits never merge, so the numeric role table
        # is exactly {"-", ".", "0".."9"} (no sentinel/byte spelling is
        # all-digits, so none can leak into numeric_value_ids).
        roles = fmt.build_option_roles(self.vocab, K_MAX)
        expected = sorted(self.vocab[t] for t in
                          ["-", "."] + [str(d) for d in range(10)])
        self.assertEqual(roles["numeric_value_ids"], expected)

    def test_tampered_roles_fail_closed(self):
        roles = fmt.build_option_roles(self.vocab, K_MAX)
        bad = dict(roles)
        bad["sep_id"] = roles["decide_id"]
        with self.assertRaises(ValueError):
            fmt.validate_option_roles(bad, self.vocab, K_MAX)
        bad2 = dict(roles)
        bad2["role_image_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            fmt.validate_option_roles(bad2, self.vocab, K_MAX)

    def test_meta_emission_validates(self):
        with tempfile.TemporaryDirectory() as d:
            meta = f1.build_split(self.items, self.tok, 512, "val", d,
                                  k_max=K_MAX)
            self.assertTrue(fmt.validate_metadata(meta, self.vocab, K_MAX))
            self.assertEqual(meta["option_roles"]["role_image_sha256"],
                             fmt.build_option_roles(self.vocab, K_MAX)
                             ["role_image_sha256"])
            # root fields present for the native loader (src/common.h load_meta)
            for field in ("vocab_size", "k_max", "max_seq_len", "pad_id",
                          "unk_id", "cls_id", "sep_id", "decide_id",
                          "option_roles"):
                self.assertIn(field, meta)
            # tampered root field fails closed
            bad = dict(meta)
            bad["sep_id"] = meta["decide_id"]
            with self.assertRaises(ValueError):
                fmt.validate_metadata(bad, self.vocab, K_MAX)

    def test_vocab_json_roundtrip_through_loader(self):
        with tempfile.TemporaryDirectory() as d:
            sha = f1.write_vocab_json(self.tok, d)
            loaded = fmt.load_vocab_json(Path(d) / "vocab.json")
            self.assertEqual(loaded, self.vocab)
            import hashlib
            self.assertEqual(sha, hashlib.sha256(
                (Path(d) / "vocab.json").read_bytes()).hexdigest())


class TestSpecials(Nl1TestBase):
    """Required: specials IDs 0-4."""

    def test_mock_vocab_specials_exact(self):
        for i, tok in enumerate(fmt.SPECIAL_TOKENS):
            self.assertEqual(self.vocab[tok], i)
        self.assertEqual(fmt.SPECIAL_TOKENS,
                         ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"])

    def test_tampered_special_rejected(self):
        bad = dict(self.vocab)
        bad["[SEP]"] = 99
        with self.assertRaises(ValueError):
            fmt._validate_od_vocab(bad)

    def test_emitted_rows_special_positions(self):
        with tempfile.TemporaryDirectory() as d:
            f1.build_split(self.items, self.tok, 512, "val", d, k_max=K_MAX)
            bins = read_bins(Path(d), "val")
            T = 512
            for i, (ln, k) in enumerate(zip(bins["lens"], bins["ks"])):
                row = bins["tokens"][i * T:(i + 1) * T]
                self.assertEqual(row[0], fmt.CLS_ID)
                self.assertEqual(row[ln - 1], fmt.DECIDE_ID)
                self.assertTrue(all(t == fmt.PAD_ID for t in row[ln:]))
                # K+4 non-PAD specials per A1 row: CLS + (K+2) SEP + DECIDE
                seps = sum(1 for t in row[:ln] if t == fmt.SEP_ID)
                self.assertEqual(seps, k + 2)


class TestSpanGuardEquivalence(Nl1TestBase):
    """Required: sentinel/mid-word span-guard equivalence incl OOV and
    arbitrary Unicode."""

    ADVERSARIAL_STATES = [
        "the widget hums softly",                       # ordinary prose
        "pick the option 5 widget",                     # option + number
        "the option: chosen",                           # option + colon
        "option xy : z",                                # after_next colon family
        "option5 : x",                                  # role spelling inside word
        "a5 option",                                    # digit inside word
        "the zqxjkv blorptastic widget",                # OOV words
        "café 日本語 🚀 option",                        # arbitrary unicode
        "option",                                       # bare keyword at end
        "options: are fine",                            # plural, not keyword
        "the option 1 : first option 2 : second",       # well-formed headers
        "option 9 : noncanonical",                      # noncanonical number
    ]

    def test_no_role_spelling_collisions(self):
        """No sentinel-namespaced or byte-fallback spelling may collide with
        any role-table spelling; no bare non-role piece may be numeric."""
        roles = fmt.build_option_roles(self.vocab, K_MAX)
        role_spellings = ({"option", ":", "-", "."}
                          | {str(k) for k in range(1, K_MAX + 1)}
                          | {str(d) for d in range(10)})
        for spelling in self.vocab:
            if spelling in fmt.SPECIAL_TOKENS:
                continue
            if spelling.startswith(mock.SENTINEL) or spelling.startswith("<0x"):
                self.assertNotIn(spelling, role_spellings,
                                 f"namespaced/byte spelling collides: {spelling!r}")
            else:
                # bare pieces: only FORCE_ATOMIC spellings may be role spellings
                if spelling in role_spellings:
                    self.assertIn(spelling, mock.FORCE_ATOMIC)
                # bare non-role pieces must not be all-digits (numeric table)
                if spelling not in mock.FORCE_ATOMIC:
                    self.assertFalse(spelling.isdigit(),
                                     f"bare numeric piece leaked: {spelling!r}")
        # role table IDs resolve to exactly the expected spellings
        id_to_spelling = {v: k for k, v in self.vocab.items()}
        for rid in roles["numeric_value_ids"]:
            self.assertIn(id_to_spelling[rid],
                          {"-", "."} | {str(d) for d in range(10)})

    def test_force_atomic_invariant_vs_incumbent(self):
        """Bare role spellings appear in mock output exactly where the
        incumbent word-level tokenizer emits them (exact base-token match)."""
        role_spellings = ({"option", ":", "-", "."}
                          | {str(d) for d in range(10)})
        corpus = (self.ADVERSARIAL_STATES
                  + si.OOV_WORDS + si.UNICODE_STRS
                  + ["option5", "5x", "x5", "a5", "5a", "option", "5", ":",
                     "-", ".", "10", "123", "optionoption", "üoption"])
        for text in corpus:
            base = fmt.tokenize(text)
            inc = [t for t in base if t in role_spellings]
            nl1_pieces = self.tok.spellings_of(text)
            nl1 = [p for p in nl1_pieces if p in role_spellings]
            self.assertEqual(inc, nl1,
                             f"role-spelling emission diverges for {text!r}: "
                             f"incumbent={inc} nl1={nl1} pieces={nl1_pieces}")

    def test_producer_guard_exact_equivalence(self):
        """Producer-level guard decisions are EXACTLY equivalent to the
        incumbent producer (same pinned-pretokenization input, same rule)."""
        for state in self.ADVERSARIAL_STATES:
            item = {"id": "g", "state": state,
                    "question": {"type": "noul", "instructions": "i",
                                 "criteria": {"true": "t", "false": "f"}},
                    "labels": ["no", "yes"]}
            results = []
            for tok, guard in ((self.wt, fmt.validate_a1_state_for_option_roles),
                               (self.tok, f1.validate_state_guard)):
                try:
                    guard(item, k_max=K_MAX) if guard is fmt.validate_a1_state_for_option_roles \
                        else guard(item, tok, k_max=K_MAX)
                    results.append("accept")
                except ValueError:
                    results.append("reject")
            self.assertEqual(results[0], results[1],
                             f"guard divergence for state {state!r}: {results}")

    def test_native_piece_guard_subset_relation(self):
        """Native piece-level guard rejects only a subset of what the
        producer base-level guard rejects (so every emitted row passes the
        native guard; production proof in nl1_transfer_proof.py P5).
        Divergences can only be base-reject ∧ piece-accept (producer is
        stricter at format time; fail-closed direction)."""
        divergences = []
        for state in self.ADVERSARIAL_STATES:
            base = fmt.tokenize(state)
            # Prepend a CLS placeholder: the native guard scans t in [1, sep)
            # (position 0 is [CLS] in a real A1 row); append the state [SEP].
            pieces = ["[CLS]"] + self.tok.spellings_of(state) + ["[SEP]"]
            base_reject = self._base_guard_rejects(base)
            piece_reject = native_span_guard_rejects_spellings(
                pieces, "[SEP]", K_MAX)
            if piece_reject and not base_reject:
                self.fail(f"DANGEROUS divergence (piece rejects, base accepts): {state!r}")
            if base_reject and not piece_reject:
                divergences.append(state)
        # Characterize (do not hide) the fail-closed-direction divergences:
        # (a) multi-piece word between "option" and ":" hides the after_next
        #     colon from the piece-level scan;
        # (b) well-formed sequential pre-SEP headers pass the native grammar
        #     check but are rejected by the producer's any-candidate rule.
        self.assertEqual(divergences, ["option xy : z",
                                       "the option 1 : first option 2 : second"],
                         f"unexpected divergence set: {divergences}")

    def _base_guard_rejects(self, base_tokens: list[str]) -> bool:
        number_tokens = fmt.option_number_tokens(K_MAX)
        for index, token in enumerate(base_tokens):
            if token != "option":
                continue
            nxt = base_tokens[index + 1] if index + 1 < len(base_tokens) else None
            aft = base_tokens[index + 2] if index + 2 < len(base_tokens) else None
            if nxt == ":" or nxt in number_tokens or aft == ":":
                return True
        return False

    def test_oov_incumbent_unk_vs_nl1_byte_fallback(self):
        """OOV: incumbent emits [UNK]; NL1 byte fallback covers the same word
        with no UNK; a degraded vocab fails closed instead of emitting UNK."""
        for word in si.OOV_WORDS:
            self.assertNotIn(word, self.inc_vocab)
            inc_ids = self.wt.encode_text(word)
            self.assertIn(fmt.UNK_ID, inc_ids)
            nl1_ids = self.tok.encode_text(word)
            self.assertNotIn(fmt.UNK_ID, nl1_ids)
            self.assertTrue(nl1_ids)
        # degraded vocab (byte entries removed) -> fail closed, never UNK
        degraded = {k: v for k, v in self.vocab.items()
                    if not k.startswith("<0x")}
        # re-index contiguously so the vocab itself stays valid
        degraded = {k: i for i, k in enumerate(sorted(degraded, key=degraded.get))}
        deg_tok = mock.MockNl1Tokenizer(degraded)
        with self.assertRaises(ValueError):
            deg_tok.encode_text("🚀")
        with self.assertRaises(ValueError):
            deg_tok.encode_text("café")

    def test_arbitrary_unicode_deterministic_and_unk_free(self):
        for text in si.UNICODE_STRS + ["".join(si.UNICODE_STRS),
                                       "İ", "ﬃ", "𝑥𝑦𝑧"]:
            ids1 = self.tok.encode_text(text)
            ids2 = self.tok.encode_text(text)
            self.assertEqual(ids1, ids2, f"non-deterministic encode: {text!r}")
            self.assertNotIn(fmt.UNK_ID, ids1)
            self.assertTrue(ids1)
            # spellings align 1:1 with ids
            self.assertEqual(len(self.tok.spellings_of(text)), len(ids1))

    def test_unicode_items_verbatim_and_spans(self):
        items = [it for it in si.make_items(24, seed=11)
                 if any(u in json.dumps(it, ensure_ascii=False)
                        for u in si.UNICODE_STRS)]
        self.assertTrue(items)
        with tempfile.TemporaryDirectory() as d:
            meta = f1.build_split(items, self.tok, 512, "val", d, k_max=K_MAX)
            self.assertEqual(meta["num_examples"], len(items))
            bins = read_bins(Path(d), "val")
            roles = fmt.build_option_roles(self.vocab, K_MAX)
            T = 512
            for i, item in enumerate(items):
                row = bins["tokens"][i * T:(i + 1) * T]
                ln = bins["lens"][i]
                spans = f1.a1_option_spans(item, self.tok, row, ln, roles,
                                           k_max=K_MAX)
                self.assertEqual(len(spans), bins["ks"][i])
                for j, span in enumerate(spans):
                    self.assertEqual(span["option_index"], j)
                    line = row[span["line_span"][0]:span["line_span"][1]]
                    self.assertEqual(
                        line, self.tok.encode_text(
                            fmt.options(item["question"])[j]["description"]))

    def test_span_structure_equivalence_across_tokenizers(self):
        """A1 position-indexed span STRUCTURE (option count, order, boundary
        semantics) is equivalent across tokenizers; token IDs differ."""
        roles_nl1 = fmt.build_option_roles(self.vocab, K_MAX)
        roles_inc = fmt.build_option_roles(self.inc_vocab, K_MAX)
        for item in self.items[:12]:
            ids_n, ln_n = f1.format_a1_row(item, self.tok, 512)
            ids_i, ln_i = f1.format_a1_row(item, self.wt, 512)
            spans_n = f1.a1_option_spans(item, self.tok, ids_n, ln_n,
                                         roles_nl1, k_max=K_MAX)
            spans_i = f1.a1_option_spans(item, self.wt, ids_i, ln_i,
                                         roles_inc, k_max=K_MAX)
            self.assertEqual(len(spans_n), len(spans_i))
            self.assertEqual([s["option_index"] for s in spans_n],
                             [s["option_index"] for s in spans_i])
            self.assertEqual([s["id_sha256"] for s in spans_n],
                             [s["id_sha256"] for s in spans_i])
            self.assertEqual([s["line_sha256"] for s in spans_n],
                             [s["line_sha256"] for s in spans_i])
            # position-indexed: span j is the j-th post-second-SEP span
            for spans, ids, ln in ((spans_n, ids_n, ln_n), (spans_i, ids_i, ln_i)):
                for j, span in enumerate(spans):
                    self.assertEqual(ids[span["line_span"][1]], fmt.SEP_ID)
                self.assertEqual(ids[ln - 1], fmt.DECIDE_ID)


class TestKBehavior(Nl1TestBase):
    """Required: K=2..8 and padded-K behavior."""

    def _choice_item(self, k: int) -> dict:
        ids = [chr(ord("a") + j) for j in range(k)]
        return {"id": f"k{k}", "state": "the widget hums",
                "question": {"type": "choice", "instructions": "pick one",
                             "criteria": {i: f"gadget number {j}"
                                          for j, i in enumerate(ids)}},
                "labels": ids}

    def test_k2_through_k8_build(self):
        items = [self._choice_item(k) for k in range(2, 9)]
        with tempfile.TemporaryDirectory() as d:
            meta = f1.build_split(items, self.tok, 512, "val", d, k_max=K_MAX)
            self.assertEqual(meta["k_values"], list(range(2, 9)))
            bins = read_bins(Path(d), "val")
            self.assertEqual(bins["ks"], list(range(2, 9)))
            # target rows: first K sum to 1, zero beyond K (padded-K)
            for i, k in enumerate(range(2, 9)):
                row = bins["targets"][i * K_MAX:(i + 1) * K_MAX]
                self.assertAlmostEqual(sum(row[:k]), 1.0, places=5)
                self.assertTrue(all(abs(v) < 1e-6 for v in row[k:]))

    def test_k9_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                f1.build_split([self._choice_item(9)], self.tok, 512, "val",
                               d, k_max=K_MAX)
            self.assertEqual(os.listdir(d), [])  # no partial output

    def test_padded_k_adapter_slices_and_renormalizes(self):
        item = self._choice_item(3)
        # model emits k_max-wide probs; only the first K are valid
        position_probs = [0.5, 0.3, 0.2, 9.9, 9.9, 9.9, 9.9, 9.9]
        probs = adapter.position_probs_to_label_probs(item, position_probs)
        self.assertEqual(set(probs), set(item["labels"]))
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertAlmostEqual(probs["a"], 0.5, places=6)
        self.assertAlmostEqual(probs["c"], 0.2, places=6)

    def test_padded_k_noul_mapping(self):
        item = {"id": "n", "state": "s",
                "question": {"type": "noul", "instructions": "i",
                             "criteria": {"true": "t", "false": "f"}},
                "labels": ["no", "yes"]}
        probs = adapter.position_probs_to_label_probs(item, [0.7, 0.3])
        self.assertEqual(probs, {"no": 0.3, "yes": 0.7})


class TestStrictSeqLen(Nl1TestBase):
    """Required: strict sequence-length failure without truncation."""

    def test_overlong_row_raises_and_writes_nothing(self):
        items = si.make_items(4, seed=3)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                f1.build_split(items, self.tok, 8, "val", d, k_max=K_MAX)
            self.assertEqual(os.listdir(d), [],
                             "strict failure must not write partial output")

    def test_no_truncation_parameter_exists(self):
        sig = inspect.signature(f1.format_a1_row)
        self.assertNotIn("truncate", sig.parameters)
        sig2 = inspect.signature(f1.build_split)
        self.assertNotIn("p1_truncation", sig2.parameters)
        self.assertNotIn("truncate_state", sig2.parameters)

    def test_exact_fit_passes(self):
        item = si.make_items(1, seed=5)[0]
        ids, ln = f1.format_a1_row(item, self.tok, 4096)
        with tempfile.TemporaryDirectory() as d:
            meta = f1.build_split([item], self.tok, ln, "val", d, k_max=K_MAX)
            self.assertEqual(meta["max_observed_len"], ln)
            bins = read_bins(Path(d), "val")
            self.assertEqual(bins["lens"], [ln])

    def test_len_bin_never_exceeds_max_seq_len(self):
        with tempfile.TemporaryDirectory() as d:
            f1.build_split(self.items, self.tok, 512, "val", d, k_max=K_MAX)
            bins = read_bins(Path(d), "val")
            self.assertTrue(all(1 <= ln <= 512 for ln in bins["lens"]))
            T = 512
            for i, ln in enumerate(bins["lens"]):
                row = bins["tokens"][i * T:(i + 1) * T]
                self.assertEqual(row[ln - 1], fmt.DECIDE_ID)


class TestDoubleBuild(Nl1TestBase):
    """Required: deterministic double-build."""

    def test_vocab_double_build_byte_identity(self):
        v1 = mock.build_mock_vocab()
        v2 = mock.build_mock_vocab()
        b1 = json.dumps(v1, ensure_ascii=False).encode("utf-8")
        b2 = json.dumps(v2, ensure_ascii=False).encode("utf-8")
        self.assertEqual(b1, b2)

    def test_split_double_build_byte_identity(self):
        with tempfile.TemporaryDirectory() as d1, \
                tempfile.TemporaryDirectory() as d2:
            tok1 = mock.load_mock_tokenizer()
            tok2 = mock.load_mock_tokenizer()
            m1 = f1.build_split(self.items, tok1, 512, "val", d1, k_max=K_MAX)
            m2 = f1.build_split(self.items, tok2, 512, "val", d2, k_max=K_MAX)
            f1.write_vocab_json(tok1, d1)
            f1.write_vocab_json(tok2, d2)
            for name in ("val_tokens.bin", "val_len.bin", "val_k.bin",
                         "val_target.bin", "val_outcome.bin", "vocab.json"):
                self.assertEqual((Path(d1) / name).read_bytes(),
                                 (Path(d2) / name).read_bytes(), name)
            self.assertEqual(m1, m2)
            # meta contains no timestamps/randomness
            meta_bytes = json.dumps(m1, indent=2, sort_keys=True,
                                     ensure_ascii=False)
            self.assertEqual(meta_bytes, json.dumps(m2, indent=2, sort_keys=True,
                                                    ensure_ascii=False))

    def test_item_fixture_determinism(self):
        self.assertEqual(si.make_items(10, seed=42), si.make_items(10, seed=42))
        self.assertNotEqual(si.make_items(10, seed=42), si.make_items(10, seed=43))


class TestIncumbentEquivalence(Nl1TestBase):
    """Control: format_nl1 behind the incumbent word-level tokenizer
    reproduces legacy format.py build_split bytes exactly."""

    def test_binary_byte_equality_with_legacy(self):
        with tempfile.TemporaryDirectory() as d1, \
                tempfile.TemporaryDirectory() as d2:
            f1.build_split(self.items, self.wt, 512, "val", d1, k_max=K_MAX)
            fmt.build_split(self.items, self.inc_vocab, 512, "val", d2,
                            validate_k_bounds=True, k_max=K_MAX)
            for name in ("val_tokens.bin", "val_len.bin", "val_k.bin",
                         "val_target.bin", "val_outcome.bin"):
                self.assertEqual((Path(d1) / name).read_bytes(),
                                 (Path(d2) / name).read_bytes(), name)

    def test_eval_only_mode(self):
        with tempfile.TemporaryDirectory() as d:
            f1.build_split(self.items, self.tok, 512, "val", d, k_max=K_MAX,
                           eval_only=True)
            names = set(os.listdir(d))
            self.assertNotIn("val_target.bin", names)
            self.assertNotIn("val_outcome.bin", names)
            self.assertIn("val_tokens.bin", names)


class TestParserAdapterCompat(Nl1TestBase):
    """Required: parser/adapter position-index compatibility on synthetic
    rows (parse_infer.py and adapter.py unmodified)."""

    def _synthesize_infer_log(self, bins: dict, items: list[dict], T: int,
                              probs_full: bool) -> str:
        """Emit infer.cpp-identical stdout lines (src/infer.cpp:392-407) from
        formatted binaries with deterministic pseudo-probs."""
        lines = []
        n = len(bins["lens"])
        for i in range(n):
            k = bins["ks"][i]
            ln = bins["lens"][i]
            # deterministic pseudo position probs over the first K positions
            raw = [((i * 7 + p * 13) % 10 + 1) / 10.0 for p in range(k)]
            total = sum(raw)
            probs = [r / total for r in raw]
            pred = max(range(k), key=lambda p: probs[p])
            if probs_full:
                prob_str = " ".join(f"{p}:{probs[p]:.9g}" for p in range(k))
            else:
                # sorted-descending emission with stable order (temperature.h
                # prob_emission_order): ties keep option-index order
                order = sorted(range(k), key=lambda p: (-probs[p], p))
                prob_str = " ".join(f"{order[j]}:{probs[order[j]]:.4f}"
                                    for j in range(k))
            lines.append(f"example {i}: K={k} len={ln} pred={pred} "
                         f"probs= {prob_str}")
        return "\n".join(lines) + "\n"

    def test_parse_and_adapter_roundtrip_both_tokenizers(self):
        for label, tok, vocab in (("nl1", self.tok, self.vocab),
                                  ("incumbent", self.wt, self.inc_vocab)):
            with self.subTest(tokenizer=label), \
                    tempfile.TemporaryDirectory() as d:
                f1.build_split(self.items, tok, 512, "val", d, k_max=K_MAX)
                bins = read_bins(Path(d), "val")
                for probs_full in (False, True):
                    log = self._synthesize_infer_log(bins, self.items, 512,
                                                     probs_full)
                    parsed = parse_infer.parse_infer_output(log)
                    self.assertEqual(len(parsed), len(self.items))
                    # position-indexed reconstruction
                    position_probs = {it["id"]: parsed[i]
                                      for i, it in enumerate(self.items)}
                    predictions = adapter.build_predictions(self.items,
                                                            position_probs)
                    self.assertEqual(len(predictions), len(self.items))
                    for item, pred in zip(self.items, predictions):
                        self.assertEqual(pred["id"], item["id"])
                        k = len(item["labels"])
                        self.assertEqual(len(position_probs[item["id"]]), k)
                        self.assertAlmostEqual(
                            sum(pred["probs"].values()), 1.0, places=4)
                        if item["question"]["type"] == "noul":
                            self.assertEqual(set(pred["probs"]), {"no", "yes"})
                        else:
                            self.assertEqual(set(pred["probs"]),
                                             set(item["labels"]))
                        # position i <-> labels[i] (choice/score)
                        if item["question"]["type"] != "noul":
                            for pos, lab in enumerate(item["labels"]):
                                self.assertIn(lab, pred["probs"])

    def test_parse_sorted_descending_reconstruction(self):
        log = ("example 0: K=3 len=10 pred=2 probs= 2:0.5000 0:0.3000 1:0.2000\n"
               "example 1: K=2 len=8 pred=0 probs= 0:0.6000 1:0.4000\n")
        parsed = parse_infer.parse_infer_output(log)
        self.assertEqual(parsed[0], [0.3, 0.2, 0.5])
        self.assertEqual(parsed[1], [0.6, 0.4])

    def test_adapter_fail_closed(self):
        item = self.items[0]
        with self.assertRaises(ValueError):
            adapter.build_predictions([item], {})  # missing probs
        with self.assertRaises(ValueError):
            adapter.build_predictions([item, item],
                                      {item["id"]: [0.5] * 8})  # duplicate id
        with self.assertRaises(ValueError):
            adapter.position_probs_to_label_probs(item, [0.0] * 8)  # zero sum
        with self.assertRaises(ValueError):
            adapter.position_probs_to_label_probs(item, [0.5])  # too short


class TestGuardIntersection(unittest.TestCase):
    """Lead ruling 2026-12-27: format_nl1 enforces the reference-guard
    INTERSECTION (word-level reference row mask — producer any-candidate rule
    AND production runtime guard over the word-level reference encoding —
    AND the native piece-level guard on the emitted NL1 IDs) for both arms;
    common-item acceptance must not change. Mirrors pod-nl-tokenizer
    Addendum A (reference_row_mask / intersection_row_mask @31b1f46)."""

    @classmethod
    def setUpClass(cls):
        cls.tok = mock.load_mock_tokenizer()
        cls.items = si.make_items(48, seed=17)
        cls.inc_vocab = fmt.build_vocab(
            si.make_items(48, seed=17, include_oov=False),
            include_option_roles=True, k_max=K_MAX)
        cls.wt = f1.WordLevelTokenizer(cls.inc_vocab)

    def _base_guard_accepts(self, item, tok) -> bool:
        try:
            f1.validate_state_guard(item, tok, k_max=K_MAX)
            return True
        except ValueError:
            return False

    def _item(self, state: str) -> dict:
        return {"id": "g", "state": state,
                "question": {"type": "noul", "instructions": "i",
                             "criteria": {"true": "t", "false": "f"}},
                "labels": ["no", "yes"]}

    def test_acceptance_unchanged_common_items_both_arms(self):
        """The added intersection layers must never reject a row the
        incumbent producer guard accepts — full intersection acceptance ==
        base-guard acceptance on the common synthetic set, for BOTH arms
        (mock NL1 + incumbent word-level)."""
        extra_states = (TestSpanGuardEquivalence.ADVERSARIAL_STATES
                        + si.OOV_WORDS + si.UNICODE_STRS
                        + ["the count is 25", "rate 3.14 now", "delta -0.13",
                           "negative -5 widgets", "value 123 total"])
        items = list(self.items)
        for i, state in enumerate(extra_states):
            items.append(self._item(state))
        for arm, tok in (("nl1-mock", self.tok), ("incumbent", self.wt)):
            roles = fmt.build_option_roles(tok.vocab, K_MAX)
            checked = 0
            for item in items:
                if not self._base_guard_accepts(item, tok):
                    continue  # rejected by the reference producer layer already
                # reference row mask (producer rule + runtime guard over the
                # word-level reference encoding) must accept
                self.assertTrue(
                    f1.reference_row_mask(item, tok, roles, k_max=K_MAX),
                    f"{arm}: reference_row_mask rejects a base-accepted row: "
                    f"{item['state']!r}")
                try:
                    ids, valid_len = f1.format_a1_row(item, tok, 4096)
                except ValueError:
                    continue  # seq-len layer, orthogonal to the guards
                # piece layer must not reject what the base layer accepted
                f1.validate_piece_spans(ids, valid_len, roles)
                self.assertTrue(
                    f1.intersection_row_mask(item, tok, ids, valid_len, roles,
                                             k_max=K_MAX))
                checked += 1
            self.assertGreater(checked, 50, f"{arm}: too few rows checked")
            print(f"\n[intersection] {arm}: {checked} base-accepted rows also "
                  f"intersection-accepted (acceptance unchanged)")

    def test_intersection_rejects_divergence_family(self):
        """The characterized divergence family is rejected at format time by
        the intersection (reference producer layer), for both arms."""
        for state in ("option xy : z", "the option 1 : first option 2 : second"):
            item = self._item(state)
            for tok in (self.tok, self.wt):
                roles = fmt.build_option_roles(tok.vocab, K_MAX)
                with self.assertRaises(ValueError):
                    f1.validate_state_guard(item, tok, k_max=K_MAX)
                self.assertFalse(
                    f1.reference_row_mask(item, tok, roles, k_max=K_MAX))
                with tempfile.TemporaryDirectory() as d:
                    with self.assertRaises(ValueError):
                        f1.build_split([item], tok, 512, "val", d,
                                       k_max=K_MAX)

    def test_numeric_header_ground_truth_vectors(self):
        """pod-nl-tokenizer Addendum A/B numeric header ground truth, pinned
        as explicit guard-decision vectors for BOTH arms and cross-checked
        against the REAL incumbent producer function
        (fmt.validate_a1_state_for_option_roles):
          REJECT: option 25/01/3.14/123/1234/5/10/100 : x
          ACCEPT: option -5 : x, option - 5 : x, option 0.5 : x
        ("-5" tokenizes to ["-","5"] and "0.5" to ["0",".","5"] under the
        pinned regex, so no header candidate exists; multi-digit/decimal
        forms leave a colon two positions after "option" or a noncanonical
        number, and fail closed)."""
        reject_states = ["option 25 : x", "option 01 : x", "option 3.14 : x",
                         "option 123 : x", "option 1234 : x", "option 5 : x",
                         "option 10 : x", "option 100 : x"]
        accept_states = ["option -5 : x", "option - 5 : x", "option 0.5 : x"]
        for state in reject_states + accept_states:
            item = self._item(state)
            expect_accept = state in accept_states
            # (i) REAL incumbent producer function is the ground truth
            try:
                fmt.validate_a1_state_for_option_roles(item, k_max=K_MAX)
                incumbent_accepts = True
            except ValueError:
                incumbent_accepts = False
            self.assertEqual(incumbent_accepts, expect_accept,
                             f"incumbent ground truth disagrees for {state!r}")
            # (ii) my reference row mask matches, for both arms
            for arm, tok in (("nl1-mock", self.tok), ("incumbent", self.wt)):
                roles = fmt.build_option_roles(tok.vocab, K_MAX)
                self.assertEqual(
                    f1.reference_row_mask(item, tok, roles, k_max=K_MAX),
                    expect_accept,
                    f"{arm}: reference_row_mask disagrees for {state!r}")
                # (iii) build_split accept/reject agrees
                with tempfile.TemporaryDirectory() as d:
                    if expect_accept:
                        meta = f1.build_split([item], tok, 512, "val", d,
                                              k_max=K_MAX)
                        self.assertEqual(meta["num_examples"], 1)
                    else:
                        with self.assertRaises(ValueError):
                            f1.build_split([item], tok, 512, "val", d,
                                           k_max=K_MAX)

    def test_sequential_header_divergence_direction_pinned(self):
        """'option 1 : x' in state: the runtime guard ALONE accepts it
        (canonical sequential header value 1 == header_count 1), but the
        incumbent producer any-candidate rule rejects it — the intersection
        must reject (fail-closed direction: producer stricter). Pinned so the
        layer semantics cannot silently swap."""
        item = self._item("option 1 : x")
        try:
            fmt.validate_a1_state_for_option_roles(item, k_max=K_MAX)
            incumbent_accepts = True
        except ValueError:
            incumbent_accepts = False
        self.assertFalse(incumbent_accepts,
                         "incumbent producer must reject 'option 1 : x'")
        for arm, tok in (("nl1-mock", self.tok), ("incumbent", self.wt)):
            roles = fmt.build_option_roles(tok.vocab, K_MAX)
            # runtime guard alone over the word-level reference encoding
            row = f1._a1_reference_row_ids(item, tok.vocab)
            f1.validate_piece_spans(row, len(row), roles)  # must NOT raise
            # but the full reference row mask rejects (producer layer)
            self.assertFalse(
                f1.reference_row_mask(item, tok, roles, k_max=K_MAX),
                f"{arm}: intersection must reject 'option 1 : x'")

    def test_domain_check_fail_closed(self):
        """Namespace chars / lone surrogates in any text field fail closed
        (mirror of the reference module's _check_text): reference_row_mask
        raises, build_split raises, reject_yield attributes the layer."""
        for bad in ("bad \x01 state", "bad \x02 state", "bad \x03 state",
                    "bad \ud800 state"):
            item = self._item(bad)
            for tok in (self.tok, self.wt):
                roles = fmt.build_option_roles(tok.vocab, K_MAX)
                with self.assertRaises(ValueError):
                    f1.reference_row_mask(item, tok, roles, k_max=K_MAX)
                with tempfile.TemporaryDirectory() as d:
                    with self.assertRaises(ValueError):
                        f1.build_split([item], tok, 512, "val", d,
                                       k_max=K_MAX)
            report = f1.reject_yield([item], self.tok, 512, k_max=K_MAX)
            self.assertEqual(report["rejected_reference_domain"], 1)
            self.assertEqual(report["accepted"], 0)

    def test_piece_guard_port_matches_spelling_port(self):
        """The ID-based production port in format_nl1 must agree with the
        spelling-level port used for characterization (IDs map 1:1 to
        spellings via the vocab inverse)."""
        roles = fmt.build_option_roles(self.tok.vocab, K_MAX)
        inv = {v: k for k, v in self.tok.vocab.items()}
        for state in TestSpanGuardEquivalence.ADVERSARIAL_STATES:
            ids, valid_len = None, None
            item = self._item(state)
            try:
                ids, valid_len = f1.format_a1_row(item, self.tok, 4096)
            except ValueError:
                continue
            pieces = ["[CLS]"] + [inv[i] for i in ids[:valid_len]] + ["[SEP]"]
            spelling_reject = native_span_guard_rejects_spellings(
                pieces, "[SEP]", K_MAX)
            try:
                f1.validate_piece_spans(ids, valid_len, roles)
                id_reject = False
            except ValueError:
                id_reject = True
            self.assertEqual(spelling_reject, id_reject,
                             f"guard port disagreement for {state!r}")

    def test_meta_declares_a1_pool_required(self):
        with tempfile.TemporaryDirectory() as d:
            meta = f1.build_split(self.items[:4], self.tok, 512, "val", d,
                                 k_max=K_MAX)
            self.assertEqual(meta["a1_pool_required"], 1)
            self.assertEqual(meta["guard_intersection"],
                             "reference_row_mask_and_piece_guard")
            self.assertTrue(fmt.validate_metadata(meta, self.tok.vocab, K_MAX))


class TestNumericSpans(unittest.TestCase):
    """Lead ruling 2026-12-27: multi-digit / decimal / negative numeric span
    tests. Pins span boundaries, verbatim validity, numeric-table membership,
    and unchanged acceptance under the guard intersection, for the mock NL1
    tokenizer (the reference-tokenizer equivalents live in
    test_nl1_tokenizer_integration.py)."""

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
        cls.tok = mock.load_mock_tokenizer()
        cls.roles = fmt.build_option_roles(cls.tok.vocab, K_MAX)
        cls.numeric_ids = set(cls.roles["numeric_value_ids"])

    def _item(self, state: str, desc: str) -> dict:
        return {"id": "num", "state": state,
                "question": {"type": "choice", "instructions": "pick",
                             "criteria": {"a": desc, "b": "plain widget"}},
                "labels": ["a", "b"]}

    def test_numeric_rows_accepted_and_spans_valid(self):
        """Acceptance unchanged: every numeric case formats, passes the guard
        intersection, and yields valid position-indexed spans."""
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
                # description span covers the numeric description exactly
                desc_ids = self.tok.encode_text(desc)
                span = spans[0]
                self.assertEqual(ids[span["description_span"][0]:
                                    span["description_span"][1]], desc_ids)

    def test_numeric_table_membership(self):
        """Single digits, '-' and '.' are bare atomic numeric entries;
        multi-digit and decimal FRACTION pieces are namespaced/byte pieces
        outside numeric_value_ids (mock mechanism; the reference tokenizer
        behaves equivalently via END/MID namespaces — see integration tests).
        The incumbent word-level vocab CAN hold multi-digit entries in the
        table — pinned here as the known arm difference (their spec §7.2)."""
        inv = {v: k for k, v in self.tok.vocab.items()}
        # single digit / sign / dot: bare atomic, IN the numeric table
        for tok_str in ("5", "-", ".", "0"):
            ids = self.tok.encode_text(tok_str)
            self.assertEqual(len(ids), 1)
            self.assertIn(ids[0], self.numeric_ids)
            self.assertEqual(inv[ids[0]], tok_str)
        # multi-digit: NO emitted ID may be in the numeric table
        for text in ("25", "123", "14"):
            ids = self.tok.encode_text(text)
            self.assertTrue(ids)
            self.assertTrue(all(i not in self.numeric_ids for i in ids),
                            f"{text!r} emitted a numeric-table ID")
        # decimal: integer part and dot are atomic numeric; fraction pieces
        # are not
        ids = self.tok.encode_text("3.14")
        spellings = [inv[i] for i in ids]
        self.assertIn("3", spellings)
        self.assertIn(".", spellings)
        frac = [s for s in spellings if s not in ("3", ".")]
        self.assertTrue(frac)
        self.assertTrue(all(i not in self.numeric_ids
                            for i, s in zip(ids, spellings)
                            if s not in ("3", ".")))
        # negative: '-' and digit both atomic numeric
        ids = self.tok.encode_text("-5")
        self.assertEqual([inv[i] for i in ids], ["-", "5"])
        self.assertTrue(all(i in self.numeric_ids for i in ids))

    def test_wordlevel_arm_numeric_difference_pinned(self):
        """The incumbent word-level arm CAN place multi-digit words in the
        numeric table (all-digits spellings) — the known arm difference;
        NL1 cannot by construction. Pinned so the difference is explicit."""
        items = [self._item("the count is 25 widgets", "rate 25 gadgets")]
        wv = fmt.build_vocab(items, include_option_roles=True, k_max=K_MAX)
        self.assertIn("25", wv)
        roles = fmt.build_option_roles(wv, K_MAX)
        self.assertIn(wv["25"], roles["numeric_value_ids"],
                      "word-level multi-digit entry lands in the numeric table")
        # NL1 mock: same text emits no numeric-table ID for "25"
        ids = self.tok.encode_text("25")
        self.assertTrue(all(i not in self.numeric_ids for i in ids))


class TestRejectYield(unittest.TestCase):
    """Lead ruling 2026-12-27: non-OD rejection-yield reporting (aggregate
    counts per guard layer; reported with the final input manifest)."""

    @classmethod
    def setUpClass(cls):
        cls.tok = mock.load_mock_tokenizer()

    def test_wellformed_items_zero_yield(self):
        items = si.make_items(48, seed=23)
        report = f1.reject_yield(items, self.tok, 4096, k_max=K_MAX)
        self.assertEqual(report["rows_total"], 48)
        self.assertEqual(report["accepted"], 48)
        self.assertEqual(report["rejection_yield"], 0.0)
        self.assertTrue(report["aggregate_only"])

    def test_layer_counts(self):
        items = si.make_items(8, seed=23)
        # base-guard rejection: option-like pre-SEP prose
        items.append({"id": "g1", "state": "pick the option 5 widget",
                      "question": {"type": "noul", "instructions": "i",
                                   "criteria": {"true": "t", "false": "f"}},
                      "labels": ["no", "yes"]})
        # seq-len rejection
        items.append({"id": "g2", "state": "word " * 500,
                      "question": {"type": "noul", "instructions": "i",
                                   "criteria": {"true": "t", "false": "f"}},
                      "labels": ["no", "yes"]})
        # k-bounds rejection
        items.append({"id": "g3", "state": "x",
                      "question": {"type": "choice", "instructions": "i",
                                   "criteria": {str(i): "o" for i in range(9)}},
                      "labels": [str(i) for i in range(9)]})
        report = f1.reject_yield(items, self.tok, 512, k_max=K_MAX)
        self.assertEqual(report["rows_total"], 11)
        self.assertEqual(report["rejected_reference_producer"], 1)
        self.assertEqual(report["rejected_seq_len"], 1)
        self.assertEqual(report["rejected_k_bounds"], 1)
        self.assertEqual(report["accepted"], 8)
        self.assertAlmostEqual(report["rejection_yield"], 3 / 11)

    def test_cli_reject_yield_json(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            items_path = Path(d) / "items.jsonl"
            si.write_items_jsonl(si.make_items(6, seed=29), items_path)
            out = Path(d) / "yield.json"
            cmd = [sys.executable, str(HERE := Path(__file__).parent / "format_nl1.py"),
                   "--items", str(items_path),
                   "--tokenizer-module", str(Path(__file__).parent / "nl1_mock_tokenizer.py"),
                   "--max-seq-len", "512",
                   "--reject-yield-json", str(out)]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr)
            report = json.loads(out.read_text())
            self.assertEqual(report["rows_total"], 6)
            self.assertEqual(report["accepted"], 6)
            self.assertIn("items_sha256", report)
            self.assertFalse((Path(d) / "val_tokens.bin").exists(),
                             "scan-only mode must not build binaries")


if __name__ == "__main__":
    unittest.main(verbosity=2)
