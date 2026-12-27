#!/usr/bin/env python3
"""tools/test_nl_tokenizer.py — hermetic CPU tests for the NL1 deterministic
tokenizer (tools/nl_tokenizer.py, Stage-0 package C, pod-nl-tokenizer).

No GPU, no CUDA, no provider, no OD data. Synthetic fixtures only. Run from
the repo root:
    python3 tools/test_nl_tokenizer.py -v

Covers:
  1. Determinism: in-process double-build byte identity, cross-run subprocess
     byte identity under different PYTHONHASHSEED values, corpus line-order
     independence, CLI double-build.
  2. Exhaustive coverage: all 256 byte entries; every regex-reachable
     character (all Unicode code points) encodes without UNK and
     deterministically; UTF-8 byte-value coverage 0x00-0xF4 round-trip.
  3. Role derivation vs meta option_roles: Python derive_roles vs
     tasks/phase1/gen.py build_option_roles (exact dict equality), meta
     validates under evals/od-adapter/format.py validate_metadata, and the
     production C++ derive_roles/load_roles agree (harness derive/span modes).
  4. Sentinel/mid-word role-collision + validate_sequence_spans equivalence
     incl OOV words: role-table IDs appear only at whole-token atomic
     positions; Python mirror of production validate_sequence_spans agrees
     with the reference word-level role encoding on a battery, and with the
     production C++ function on battery + randomized differential cases.
  5. Native apply differential: reference C++ byte-level apply (harness apply
     mode) matches Python encode_token exactly on a token battery.
  6. Contiguous IDs <= 65536 and <= 16384+256+specials budget; guaranteed
     entries never truncated; deterministic BPE truncation.
  7. Malformed input fail-closed (namespace chars, surrogates, non-base-token
     strings, malformed vocabs/metas/manifests, budget overflow STOP).
  8. Non-OD sequence-inflation harness: percentile structure/ordering,
     determinism, empty-document handling, OD-path refusal.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import nl_tokenizer as nt  # noqa: E402

GEN_PATH = REPO / "tasks" / "phase1" / "gen.py"
FORMAT_PATH = REPO / "evals" / "od-adapter" / "format.py"
CPP_SRC = REPO / "tools" / "nl_tokenizer_span_cpu_test.cpp"

MAX_SYMBOLS = 600
K_MAX = 8


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Synthetic fixtures (deterministic; non-OD; generated in-repo)
# ---------------------------------------------------------------------------
def synthetic_corpus_lines() -> list[str]:
    """Deterministic synthetic non-OD corpus (module-pinned generator)."""
    return nt.synthetic_fixture_lines()


SPAN_BATTERY = [
    "option 1 : alpha .",
    "option 1 : alpha option 2 : beta .",
    "option 2 : beta .",                       # nonsequential (first must be 1)
    "option 1 : alpha option 3 : gamma .",     # nonsequential
    "option 01 : alpha .",                     # noncanonical number spelling
    "option 9 : alpha .",                      # out of k_max range
    "option : alpha .",                        # missing number
    "option 1 alpha .",                        # missing colon
    "option 1 : ",                             # header then sep
    "options 1 : alpha .",                     # mid-word collision attempt
    "option1 : alpha .",                       # glued collision attempt
    "myoption 1 : alpha .",                    # prefix collision attempt
    "aoption 1 : alpha .",
    "option1: alpha .",                        # no spaces at all
    "xoption 2 : y .",
    "the option 1 : quoted prose .",           # prose header (valid grammar)
    "option 1 : café 中文 🎉 .",               # OOV unicode inside span
    "zzzqxx qjjv option 1 : wwk .",            # OOV words around a header
    "option 1 : zzzqxx qjjv .",                # OOV words inside span
    "no header here at all .",
    "option 1 : a option 2 : b option 3 : c option 4 : d .",
    "option 1 : a option 2 : b option 2 : b .",  # duplicate number
    "1 : option .",                            # number before keyword
    ": option 1 .",                            # colon before keyword
    "option -1 : alpha .",                     # negative number
    "option 1.5 : alpha .",                    # decimal number
    "",                                        # empty
    "   ",                                     # whitespace only
]

APPLY_BATTERY_EXTRA = [
    "option", ":", "-", ".", "0", "1", "9", "options", "option1", "1option",
    "a1", "x9z", "zzzqxx", "qjjv", "a", "z", "0a", "a0", "abc", "abcdefghij",
    "café", "é", "中", "🎉", "→", "€", "!", "?", "~", "A", "Z",
]


def build_fixture(out_dir: Path, lines: list[str], max_symbols: int = MAX_SYMBOLS):
    """Train a fixture tokenizer from synthetic lines via the module API."""
    from collections import Counter
    counts = Counter()
    multibyte = set()
    for line in lines:
        for tok in nt.tokenize(line):
            counts[tok] += 1
            for ch in tok:
                if ord(ch) >= 0x80:
                    multibyte.add(ch)
    symbols, merges = nt.train_bpe(dict(counts), max_symbols)
    vocab = nt.assemble_vocab(symbols, multibyte)
    roles = nt.derive_roles(vocab, K_MAX)
    meta = nt.build_meta(vocab, K_MAX, 4096, roles)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.json").write_bytes(nt.canonical_vocab_bytes(vocab))
    (out_dir / "meta.json").write_bytes(nt.canonical_meta_bytes(meta))
    return vocab, meta, roles, symbols, merges


def reference_role_encode(text: str, tok: nt.NlTokenizer) -> list[int]:
    """Incumbent word-level role-relevant reference: FORCE_ATOMIC role
    spellings map to their role IDs at whole-base-token positions; every
    other base token maps to UNK (a non-role ID), mirroring the incumbent
    word-level tokenizer's role-table behavior exactly."""
    ids = []
    for t in nt.tokenize(text):
        ids.append(tok.vocab[t] if t in nt.FORCE_ATOMIC else tok.unk_id)
    return ids


def compile_cpp_harness(out: Path):
    """Compile the C++ harness with ASan/UBSan; try clang++ then g++ (this
    host's g++ libasan symlink is broken). Returns None when no toolchain."""
    for cxx in ("clang++", "g++"):
        if shutil.which(cxx) is None:
            continue
        for san in (True, False):
            cmd = [cxx, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror"]
            if san:
                cmd += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
            cmd += ["-I.", str(CPP_SRC), "-o", str(out)]
            r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                               timeout=300)
            if r.returncode == 0:
                return out
    return None


# ---------------------------------------------------------------------------
# Shared fixture (built once per process)
# ---------------------------------------------------------------------------
class FixtureMixin:
    @classmethod
    def setUpClass(cls):
        cls._tmp = Path(tempfile.mkdtemp(prefix="nl_tok_test_"))
        cls.lines = synthetic_corpus_lines()
        cls.vocab, cls.meta, cls.roles, cls.symbols, cls.merges = build_fixture(
            cls._tmp / "fixture", cls.lines)
        cls.tok = nt.NlTokenizer(cls.vocab, K_MAX)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1. Determinism
# ---------------------------------------------------------------------------
class DeterminismTest(FixtureMixin, unittest.TestCase):
    def test_double_build_byte_identity_inprocess(self):
        a = self._tmp / "build_a"
        b = self._tmp / "build_b"
        va, ma, _, _, _ = build_fixture(a, self.lines)
        vb, mb, _, _, _ = build_fixture(b, self.lines)
        self.assertEqual((a / "vocab.json").read_bytes(),
                         (b / "vocab.json").read_bytes())
        self.assertEqual((a / "meta.json").read_bytes(),
                         (b / "meta.json").read_bytes())
        self.assertEqual(va, vb)
        self.assertEqual(ma, mb)

    def test_corpus_line_order_independence(self):
        a = self._tmp / "order_a"
        b = self._tmp / "order_b"
        build_fixture(a, self.lines)
        build_fixture(b, list(reversed(self.lines)))
        self.assertEqual((a / "vocab.json").read_bytes(),
                         (b / "vocab.json").read_bytes())
        self.assertEqual((a / "meta.json").read_bytes(),
                         (b / "meta.json").read_bytes())

    def test_cross_run_pythonhashseed_identity(self):
        corpus = self._tmp / "corpus.txt"
        corpus.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        shas = []
        for seed in ("0", "1", "42", "12345"):
            out = self._tmp / f"seed_{seed}"
            env = dict(os.environ, PYTHONHASHSEED=seed)
            r = subprocess.run(
                [sys.executable, str(REPO / "tools" / "nl_tokenizer.py"), "train",
                 "--corpus", str(corpus), "--out-dir", str(out),
                 "--max-symbols", str(MAX_SYMBOLS), "--k-max", str(K_MAX)],
                cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            shas.append(tuple(
                (out / f).read_bytes() for f in
                ("vocab.json", "meta.json", "train_report.json")))
        for other in shas[1:]:
            self.assertEqual(shas[0], other)

    def test_cli_double_build_and_verify(self):
        corpus = self._tmp / "corpus_cli.txt"
        corpus.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        outs = []
        for tag in ("x", "y"):
            out = self._tmp / f"cli_{tag}"
            r = subprocess.run(
                [sys.executable, str(REPO / "tools" / "nl_tokenizer.py"), "train",
                 "--corpus", str(corpus), "--out-dir", str(out),
                 "--max-symbols", str(MAX_SYMBOLS), "--k-max", str(K_MAX)],
                cwd=REPO, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            outs.append(out)
        for f in ("vocab.json", "meta.json", "train_report.json"):
            self.assertEqual((outs[0] / f).read_bytes(), (outs[1] / f).read_bytes())
        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "nl_tokenizer.py"), "verify",
             "--vocab", str(outs[0] / "vocab.json"),
             "--meta", str(outs[0] / "meta.json"), "--k-max", str(K_MAX)],
            cwd=REPO, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        report = json.loads(r.stdout)
        self.assertEqual(report["load_validation"], "PASS")
        self.assertEqual(report["role_image_sha256"],
                         self.roles["role_image_sha256"])

    def test_train_report_deterministic_fields(self):
        corpus = self._tmp / "corpus_rep.txt"
        corpus.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        out = self._tmp / "cli_rep"
        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "nl_tokenizer.py"), "train",
             "--corpus", str(corpus), "--out-dir", str(out),
             "--max-symbols", str(MAX_SYMBOLS), "--k-max", str(K_MAX)],
            cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        rep = json.loads((out / "train_report.json").read_bytes())
        self.assertTrue(rep["deterministic"])
        self.assertTrue(rep["non_od_input_only"])
        self.assertEqual(rep["vocab_size"], len(self.vocab))
        self.assertEqual(rep["merges_learned"], len(self.merges))
        self.assertEqual(rep["role_image_sha256"], self.roles["role_image_sha256"])


# ---------------------------------------------------------------------------
# 2. Exhaustive coverage
# ---------------------------------------------------------------------------
class CoverageTest(FixtureMixin, unittest.TestCase):
    def test_all_256_byte_entries_present(self):
        for b in range(256):
            spelling = nt.BYTE_NS + format(b, "02x")
            self.assertIn(spelling, self.vocab)
        self.assertEqual(len(self.tok.byte_ids), 256)
        self.assertTrue(all(i is not None for i in self.tok.byte_ids))
        self.assertEqual(len(set(self.tok.byte_ids)), 256)

    def test_utf8_byte_value_coverage_roundtrip(self):
        # Every byte value that can appear in valid UTF-8 encodings of
        # in-domain characters must be emit-able via the byte fallback.
        # Excluded: 0x01-0x03 (forbidden namespace chars, out of domain) and
        # 0xC0/0xC1 (overlong lead bytes, never produced by valid UTF-8).
        seen = set()
        for cp in range(0x110000):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            ch = chr(cp)
            if ch in nt.FORBIDDEN_CHARS:
                continue
            for b in ch.encode("utf-8"):
                seen.add(b)
        self.assertEqual(seen, set(range(0xF5)) - {1, 2, 3, 0xC0, 0xC1})
        # untrained multi-byte chars encode to exactly their byte entries
        # (trained ones are those with a single-code-point end piece c+END)
        trained = {s[:-1] for s in self.vocab
                   if s.endswith(nt.END) and len(s[:-1]) == 1}
        checked = 0
        for cp in range(0x80, 0x110000):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            ch = chr(cp)
            if ch in nt.FORBIDDEN_CHARS or ch in trained:
                continue
            if ch.isspace() or nt.TOKEN_RE.fullmatch(ch) is None:
                continue
            ids = self.tok.encode_token(ch)
            expected = [self.tok.byte_ids[b] for b in ch.encode("utf-8")]
            self.assertEqual(ids, expected, f"U+{cp:04X}")
            self.assertNotIn(self.tok.unk_id, ids)
            checked += 1
            if checked >= 4000:
                break
        self.assertGreater(checked, 1000)

    def test_exhaustive_regex_reachable_character_coverage(self):
        """Every Unicode code point: whitespace is unreachable (empty
        tokenization); forbidden namespace chars and surrogates fail closed;
        everything else tokenizes and encodes without UNK, deterministically."""
        unk = self.tok.unk_id
        n_reachable = 0
        for cp in range(0x110000):
            ch = chr(cp)
            if 0xD800 <= cp <= 0xDFFF:
                with self.assertRaises(ValueError):
                    nt.tokenize(ch)
                continue
            if ch in nt.FORBIDDEN_CHARS:
                with self.assertRaises(ValueError):
                    nt.tokenize(ch)
                with self.assertRaises(ValueError):
                    self.tok.encode_token(ch)
                continue
            tokens = nt.tokenize(ch)
            if not tokens:
                continue  # whitespace: not regex-reachable
            n_reachable += 1
            for t in tokens:
                ids1 = self.tok.encode_token(t)
                ids2 = self.tok.encode_token(t)
                self.assertEqual(ids1, ids2)
                self.assertNotIn(unk, ids1, f"U+{cp:04X} token {t!r}")
                self.assertTrue(ids1)
        self.assertGreater(n_reachable, 100000)

    def test_no_unk_anywhere_on_battery(self):
        texts = SPAN_BATTERY + self.lines[:200] + [
            "".join(chr(cp) for cp in range(0x20, 0x7F)),
            "中文日本語한국어🎉🚀àéîõü",
        ]
        for text in texts:
            ids = self.tok.encode_text(text)
            self.assertNotIn(self.tok.unk_id, ids, text[:40])


# ---------------------------------------------------------------------------
# 3. Role derivation vs meta option_roles
# ---------------------------------------------------------------------------
class RoleDerivationTest(FixtureMixin, unittest.TestCase):
    def test_derive_roles_matches_phase1_generator(self):
        gen = load_module("_nl_tok_phase1_gen", GEN_PATH)
        expected = gen.build_option_roles(self.vocab, K_MAX)
        self.assertEqual(self.roles, expected)
        # and the generator's own validator accepts our roles
        self.assertTrue(gen.validate_option_roles(self.roles, self.vocab, K_MAX))

    def test_meta_validates_under_od_adapter_format(self):
        fmt = load_module("_nl_tok_format", FORMAT_PATH)
        self.assertTrue(fmt.validate_metadata(self.meta, self.vocab, K_MAX))
        self.assertTrue(fmt.validate_option_roles(self.meta["option_roles"],
                                                  self.vocab, K_MAX))
        # root special IDs preserved
        self.assertEqual([self.meta[k] for k in
                          ("pad_id", "unk_id", "cls_id", "sep_id", "decide_id")],
                         [0, 1, 2, 3, 4])
        self.assertEqual(self.meta["vocab_size"], len(self.vocab))
        self.assertEqual(self.meta["k_max"], K_MAX)

    def test_numeric_value_ids_exactly_force_atomic_numerics(self):
        expected = sorted(self.vocab[s] for s in ["-", "."] +
                          [str(d) for d in range(10)])
        self.assertEqual(self.roles["numeric_value_ids"], expected)
        # no namespaced piece is numeric
        for spelling in self.vocab:
            if spelling.startswith((nt.MID, nt.BYTE_NS)) or \
                    spelling.endswith(nt.END):
                self.assertFalse(nt._is_numeric_spelling(spelling), spelling)

    def test_canonical_role_json_matches_cpp_form(self):
        # byte-compatible with json.dumps(sort_keys, separators) per the C++
        # canonical_role_json contract comment in src/option_roles.h
        payload = {k: v for k, v in self.roles.items() if k != "role_image_sha256"}
        self.assertEqual(
            nt.canonical_role_json(self.roles),
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())

    def test_cpp_derive_roles_agrees(self):
        harness = compile_cpp_harness(self._tmp / "nl_tok_harness")
        if harness is None:
            self.skipTest("no working C++ toolchain")
        vocab_path = self._tmp / "fixture" / "vocab.json"
        r = subprocess.run([str(harness), "derive", str(vocab_path), str(K_MAX)],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        got = json.loads(r.stdout)
        self.assertEqual(got["role_image_sha256"], self.roles["role_image_sha256"])
        self.assertEqual(got["numeric_value_ids"], self.roles["numeric_value_ids"])
        self.assertEqual(got["vocab_size"], len(self.vocab))


# ---------------------------------------------------------------------------
# 4. Role-collision + validate_sequence_spans equivalence
# ---------------------------------------------------------------------------
class SpanEquivalenceTest(FixtureMixin, unittest.TestCase):
    def _role_table_ids(self):
        r = self.roles
        ids = set(r["option_keyword_ids"]) | set(r["colon_ids"])
        ids |= set(r["option_number_ids"].values())
        ids |= set(r["numeric_value_ids"])
        return ids

    def _role_subsequence(self, ids):
        role_ids = self._role_table_ids()
        return [i for i in ids if i in role_ids]

    def test_role_ids_only_at_whole_token_atomic_positions(self):
        role_ids = self._role_table_ids()
        texts = SPAN_BATTERY + self.lines[:300] + APPLY_BATTERY_EXTRA
        for text in texts:
            for base in nt.tokenize(text):
                for tid, kind, detail in self.tok.encode_token_spans(base):
                    if tid in role_ids:
                        self.assertEqual(kind, "atomic",
                                         f"{text[:30]!r} token {base!r}")
                        self.assertIn(detail, nt.FORCE_ATOMIC)
                        self.assertEqual(base, detail)

    def test_midword_role_collision_impossible(self):
        # role spellings glued inside words must never emit role IDs
        role_ids = self._role_table_ids()
        for base in ["options", "option1", "1option", "myoption", "aoption",
                     "x1y", "a1", "12", "optionx", "xoption", "9option9"]:
            ids = self.tok.encode_token(base)
            self.assertTrue(role_ids.isdisjoint(ids), base)
        # whole-token role spellings DO emit role IDs atomically
        for spelling in ["option", ":", "1", "8"]:
            self.assertEqual(self.tok.encode_token(spelling),
                             [self.vocab[spelling]])

    def test_span_equivalence_vs_reference_battery(self):
        """Span-guard equivalence vs the word-level reference.

        Where the ok flags agree, the error class must agree too (position
        indices are stripped: ID-space positions legitimately differ because
        subword encodings emit more IDs). Where they disagree, the divergence
        must be strictly permissive (reference fails closed, we accept) —
        pinned and reported as a known behavioral difference.
        """
        import re
        def err_class(e):
            return re.sub(r"\d+", "N", e)
        divergent = []
        for text in SPAN_BATTERY:
            my_ids = [nt.CLS_ID] + self.tok.encode_text(text) + [nt.SEP_ID]
            ref_ids = [nt.CLS_ID] + reference_role_encode(text, self.tok) + \
                [nt.SEP_ID]
            my_result = nt.py_validate_sequence_spans(self.roles, my_ids, K_MAX)
            ref_result = nt.py_validate_sequence_spans(self.roles, ref_ids, K_MAX)
            if my_result[0] != ref_result[0]:
                self.assertFalse(ref_result[0], text)
                self.assertTrue(my_result[0], text)
                divergent.append(text)
            else:
                self.assertEqual(err_class(my_result[1]),
                                 err_class(ref_result[1]), text)

    def test_span_canonical_rows_exactly_equivalent(self):
        """Canonical formatted rows (headers = adjacent role tokens) are
        exactly equivalent to the word-level reference, incl OOV words."""
        rows = [
            "option 1 : zzzqxx qjjv .",
            "option 1 : alpha option 2 : beta option 3 : gamma .",
            "option 1 : café 中文 🎉 .",
            "state zzzqxx option 1 : alpha option 2 : beta tail qjjv .",
        ]
        for text in rows:
            my_ids = [nt.CLS_ID] + self.tok.encode_text(text) + [nt.SEP_ID]
            ref_ids = [nt.CLS_ID] + reference_role_encode(text, self.tok) + \
                [nt.SEP_ID]
            my_result = nt.py_validate_sequence_spans(self.roles, my_ids, K_MAX)
            ref_result = nt.py_validate_sequence_spans(self.roles, ref_ids, K_MAX)
            self.assertEqual(my_result[0], ref_result[0], text)

    def test_span_role_subsequence_identical_to_reference(self):
        """P1: the role-table ID subsequence of our encoding is identical to
        the word-level reference on every input (no false/masked role IDs)."""
        rng = random.Random(31337)
        words = ["option", "options", "option1", "xy", "internationalization",
                 "a", "1", "2", ":", ".", "café", "中文", "zzzqxx", "optionx",
                 "-", "9", "01"]
        texts = list(SPAN_BATTERY)
        for _ in range(2000):
            texts.append(" ".join(rng.choice(words)
                                  for _ in range(rng.randrange(1, 12))))
        for text in texts:
            my_ids = self.tok.encode_text(text)
            ref_ids = reference_role_encode(text, self.tok)
            self.assertEqual(self._role_subsequence(my_ids),
                             self._role_subsequence(ref_ids), text)

    def test_span_safety_direction_never_stricter(self):
        """Mine never rejects a row the word-level reference accepts
        (divergence, when it exists, is strictly permissive)."""
        rng = random.Random(31337)
        words = ["option", "options", "option1", "xy", "internationalization",
                 "a", "1", "2", ":", ".", "café", "中文", "zzzqxx", "optionx"]
        divergences = 0
        for _ in range(3000):
            text = " ".join(rng.choice(words)
                            for _ in range(rng.randrange(1, 12)))
            my_ids = [nt.CLS_ID] + self.tok.encode_text(text) + [nt.SEP_ID]
            ref_ids = [nt.CLS_ID] + reference_role_encode(text, self.tok) + \
                [nt.SEP_ID]
            my_ok = nt.py_validate_sequence_spans(self.roles, my_ids, K_MAX)[0]
            ref_ok = nt.py_validate_sequence_spans(self.roles, ref_ids, K_MAX)[0]
            self.assertFalse(ref_ok and not my_ok,
                             f"mine stricter than reference: {text!r}")
            if my_ok != ref_ok:
                divergences += 1
                self.assertTrue(ref_ok is False and my_ok is True)
        # divergence exists and is characterized (permissive only)
        self.assertGreater(divergences, 0)

    def test_span_permissive_divergence_documented(self):
        """Pinned known behavioral difference vs the word-level reference
        (reported to lead as an ISSUES item): when a non-role base token
        emitting >=2 IDs sits between an option keyword and a following
        colon/number inside the guard's 2-token lookahead, the word-level
        reference fails closed (malformed header) while this tokenizer
        accepts the row (device-side fallback semantics apply). Canonical
        formatted headers (adjacent role tokens) are exactly equivalent."""
        multi = None
        for line in self.lines:
            for t in nt.tokenize(line):
                if t not in nt.FORCE_ATOMIC and \
                        len(self.tok.encode_token(t)) >= 2:
                    multi = t
                    break
            if multi:
                break
        self.assertIsNotNone(multi, "fixture needs a multi-ID base token")
        text = f"option {multi} : alpha ."
        my_ids = [nt.CLS_ID] + self.tok.encode_text(text) + [nt.SEP_ID]
        ref_ids = [nt.CLS_ID] + reference_role_encode(text, self.tok) + \
            [nt.SEP_ID]
        my_ok = nt.py_validate_sequence_spans(self.roles, my_ids, K_MAX)[0]
        ref_ok = nt.py_validate_sequence_spans(self.roles, ref_ids, K_MAX)[0]
        self.assertTrue(my_ok, text)
        self.assertFalse(ref_ok, text)

    def test_span_equivalence_random_differential_vs_cpp(self):
        harness = compile_cpp_harness(self._tmp / "nl_tok_harness")
        if harness is None:
            self.skipTest("no working C++ toolchain")
        rng = random.Random(777)
        role_ids = sorted(self._role_table_ids())
        sep_id = self.roles["sep_id"]
        vocab_size = len(self.vocab)
        cases = []
        # battery cases (my encoding and reference encoding)
        for text in SPAN_BATTERY:
            for ids in ([nt.CLS_ID] + self.tok.encode_text(text) + [nt.SEP_ID],
                        [nt.CLS_ID] + reference_role_encode(text, self.tok) +
                        [nt.SEP_ID]):
                ok, err = nt.py_validate_sequence_spans(self.roles, ids, K_MAX)
                cases.append({"ids": ids, "k": K_MAX,
                              "expect_ok": ok, "expect_error": err})
        # randomized differential cases (mirror vs production C++)
        for _ in range(400):
            n = rng.randrange(0, 40)
            ids = []
            for _ in range(n):
                roll = rng.random()
                if roll < 0.25:
                    ids.append(rng.choice(role_ids))
                elif roll < 0.35:
                    ids.append(sep_id)
                else:
                    ids.append(rng.randrange(vocab_size))
            k = rng.randrange(1, 9)
            ok, err = nt.py_validate_sequence_spans(self.roles, ids, k)
            cases.append({"ids": ids, "k": k, "expect_ok": ok,
                          "expect_error": err})
        cases_path = self._tmp / "span_cases.jsonl"
        with open(cases_path, "w", encoding="utf-8") as handle:
            for c in cases:
                handle.write(json.dumps(c, ensure_ascii=False) + "\n")
        r = subprocess.run(
            [str(harness), "span", str(self._tmp / "fixture" / "vocab.json"),
             str(self._tmp / "fixture" / "meta.json"), str(cases_path)],
            capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("SPAN PASS", r.stdout)
        self.assertIn(f"cases={len(cases)}", r.stdout)

    def test_cpp_load_roles_accepts_meta(self):
        # span mode loads through production load_roles, which recomputes
        # derive_roles and require_same-matches every meta option_roles field
        harness = compile_cpp_harness(self._tmp / "nl_tok_harness")
        if harness is None:
            self.skipTest("no working C++ toolchain")
        cases_path = self._tmp / "span_one.jsonl"
        ids = [nt.CLS_ID] + self.tok.encode_text("option 1 : alpha .") + \
            [nt.SEP_ID]
        ok, err = nt.py_validate_sequence_spans(self.roles, ids, K_MAX)
        cases_path.write_text(json.dumps(
            {"ids": ids, "k": K_MAX, "expect_ok": ok, "expect_error": err},
            ensure_ascii=False) + "\n", encoding="utf-8")
        r = subprocess.run(
            [str(harness), "span", str(self._tmp / "fixture" / "vocab.json"),
             str(self._tmp / "fixture" / "meta.json"), str(cases_path)],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_tampered_meta_option_roles_rejected_by_cpp(self):
        harness = compile_cpp_harness(self._tmp / "nl_tok_harness")
        if harness is None:
            self.skipTest("no working C++ toolchain")
        bad_meta = json.loads(json.dumps(self.meta))
        bad_meta["option_roles"]["sep_id"] = 0  # tamper
        bad_path = self._tmp / "bad_meta.json"
        bad_path.write_bytes(nt.canonical_meta_bytes(bad_meta))
        cases_path = self._tmp / "span_tamper.jsonl"
        cases_path.write_text(json.dumps(
            {"ids": [2, 5, 10, 6, 3], "k": K_MAX, "expect_ok": True,
             "expect_error": ""}, ensure_ascii=False) + "\n", encoding="utf-8")
        r = subprocess.run(
            [str(harness), "span", str(self._tmp / "fixture" / "vocab.json"),
             str(bad_path), str(cases_path)],
            capture_output=True, text=True, timeout=120)
        self.assertNotEqual(r.returncode, 0)


# ---------------------------------------------------------------------------
# 5. Native apply differential (C++ byte-level vs Python)
# ---------------------------------------------------------------------------
class NativeApplyDifferentialTest(FixtureMixin, unittest.TestCase):
    def test_cpp_apply_matches_python(self):
        harness = compile_cpp_harness(self._tmp / "nl_tok_harness")
        if harness is None:
            self.skipTest("no working C++ toolchain")
        tokens = set(APPLY_BATTERY_EXTRA)
        tokens |= set(self.vocab.keys())
        tokens = {t for t in tokens
                  if nt.TOKEN_RE.fullmatch(t) is not None
                  and not any(c in nt.FORBIDDEN_CHARS for c in t)}
        # add a deterministic sample of single chars across planes
        rng = random.Random(999)
        for _ in range(600):
            cp = rng.randrange(0x20, 0x110000)
            if 0xD800 <= cp <= 0xDFFF:
                continue
            ch = chr(cp)
            if ch in nt.FORBIDDEN_CHARS or ch.isspace():
                continue
            if nt.TOKEN_RE.fullmatch(ch) is not None:
                tokens.add(ch)
        tokens = sorted(tokens)
        tokens_path = self._tmp / "apply_tokens.jsonl"
        with open(tokens_path, "w", encoding="utf-8") as handle:
            for t in tokens:
                handle.write(json.dumps(t, ensure_ascii=False) + "\n")
        r = subprocess.run(
            [str(harness), "apply", str(self._tmp / "fixture" / "vocab.json"),
             str(tokens_path)],
            capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr)
        cpp_lines = r.stdout.strip().split("\n")
        self.assertEqual(len(cpp_lines), len(tokens))
        for line, t in zip(cpp_lines, tokens):
            self.assertEqual(json.loads(line), self.tok.encode_token(t),
                             f"token {t!r}")


# ---------------------------------------------------------------------------
# 6. Budget / contiguous IDs
# ---------------------------------------------------------------------------
class BudgetTest(FixtureMixin, unittest.TestCase):
    def test_contiguous_ids_within_budget(self):
        ids = sorted(self.vocab.values())
        self.assertEqual(ids, list(range(len(self.vocab))))
        self.assertLessEqual(len(self.vocab), nt.VOCAB_TARGET_DEFAULT)
        self.assertLessEqual(len(self.vocab), 65536)
        self.assertLessEqual(max(ids), 65535)

    def test_guaranteed_entries_present(self):
        for s in nt.SPECIAL_TOKENS + nt.FORCE_ATOMIC_ORDER:
            self.assertIn(s, self.vocab)
        for c in nt.ALNUM_SORTED:
            self.assertIn(nt.MID + c, self.vocab)
        for b in range(256):
            self.assertIn(nt.BYTE_NS + format(b, "02x"), self.vocab)
        self.assertEqual([self.vocab[s] for s in nt.SPECIAL_TOKENS],
                         [0, 1, 2, 3, 4])

    def test_deterministic_truncation_small_budget(self):
        from collections import Counter
        counts = Counter()
        mb = set()
        for line in self.lines:
            for tok in nt.tokenize(line):
                counts[tok] += 1
                for ch in tok:
                    if ord(ch) >= 0x80:
                        mb.add(ch)
        symbols, _ = nt.train_bpe(dict(counts), MAX_SYMBOLS)
        guaranteed = (len(nt.FORCE_ATOMIC_ORDER) + len(nt.ALNUM_SORTED)
                      + len(mb))
        small_target = 5 + 256 + guaranteed + 40  # 40 slots for BPE pieces
        v1 = nt.assemble_vocab(symbols, mb, small_target)
        v2 = nt.assemble_vocab(symbols, mb, small_target)
        self.assertEqual(v1, v2)
        self.assertLessEqual(len(v1), small_target)
        self.assertGreaterEqual(len(v1) - 5 - 256, guaranteed)
        self.assertLessEqual(len(v1) - 5 - 256, guaranteed + 40)
        tok = nt.NlTokenizer(v1, K_MAX, vocab_target=small_target)
        for text in SPAN_BATTERY:
            self.assertNotIn(tok.unk_id, tok.encode_text(text))

    def test_guaranteed_overflow_fails_closed(self):
        # more multi-byte chars than the piece budget allows -> STOP
        from collections import Counter
        counts = Counter({"a": 1})
        mb = {chr(0x80 + i) for i in range(0, 70)}  # 70 multibyte chars
        symbols, _ = nt.train_bpe(dict(counts), 10)
        with self.assertRaises(ValueError):
            nt.assemble_vocab(symbols, mb, 5 + 256 + 50)


# ---------------------------------------------------------------------------
# 7. Fail-closed behavior
# ---------------------------------------------------------------------------
class FailClosedTest(FixtureMixin, unittest.TestCase):
    def test_malformed_text_inputs(self):
        for bad in ["a\x01b", "\x02", "x\x03y", "\ud800", "a\udfffb"]:
            with self.assertRaises(ValueError):
                nt.tokenize(bad)
            with self.assertRaises(ValueError):
                self.tok.encode_text(bad)
        with self.assertRaises(TypeError):
            nt.tokenize(123)
        with self.assertRaises(TypeError):
            self.tok.encode_text(None)

    def test_malformed_base_tokens(self):
        for bad in ["", "a b", "éx", "A1", " ", "\t", "a\x01", "abc "]:
            with self.assertRaises(ValueError):
                self.tok.encode_token(bad)
        with self.assertRaises(ValueError):
            self.tok.encode_token(123)

    def _mutated_vocab(self, fn):
        vocab = dict(self.vocab)
        fn(vocab)
        return vocab

    def test_malformed_vocabs_rejected(self):
        def drop_byte(v):
            del v[nt.BYTE_NS + "ff"]
        def dup_id(v):
            v["[PAD]"] = v["[UNK]"]
        def noncontig(v):
            v["[PAD]"] = 99999
        def bad_special(v):
            v["[PAD]"], v["[UNK]"] = v["[UNK]"], v["[PAD]"]
        def drop_force(v):
            del v["option"]
        def bare_word(v):
            v["hello"] = len(v)
        def mid_forbidden(v):
            v[nt.MID + "a\x01b"] = len(v)
        def mid_nonalnum(v):
            v[nt.MID + "aé"] = len(v)
        def bad_byte_spelling(v):
            v[nt.BYTE_NS + "xyz"] = len(v)
        def drop_single(v):
            del v[nt.MID + "q"]
        for name, fn in [("drop_byte", drop_byte), ("dup_id", dup_id),
                         ("noncontig", noncontig), ("bad_special", bad_special),
                         ("drop_force", drop_force), ("bare_word", bare_word),
                         ("mid_forbidden", mid_forbidden),
                         ("mid_nonalnum", mid_nonalnum),
                         ("bad_byte_spelling", bad_byte_spelling),
                         ("drop_single", drop_single)]:
            with self.assertRaises(ValueError, msg=name):
                nt.NlTokenizer(self._mutated_vocab(fn), K_MAX)

    def test_oversized_vocab_rejected(self):
        vocab = dict(self.vocab)
        with self.assertRaises(ValueError):
            nt.NlTokenizer(vocab, K_MAX, vocab_target=len(vocab) - 1)

    def test_meta_mismatch_rejected(self):
        vocab_path = self._tmp / "fixture" / "vocab.json"
        meta_path = self._tmp / "fixture" / "meta.json"
        bad = json.loads(meta_path.read_bytes())
        bad["vocab_size"] += 1
        bad_path = self._tmp / "bad_meta2.json"
        bad_path.write_bytes(nt.canonical_meta_bytes(bad))
        with self.assertRaises(ValueError):
            nt.load_tokenizer(vocab_path, bad_path, k_max=K_MAX)
        bad2 = json.loads(meta_path.read_bytes())
        bad2["option_roles"]["colon_ids"] = [0]
        bad2_path = self._tmp / "bad_meta3.json"
        bad2_path.write_bytes(nt.canonical_meta_bytes(bad2))
        with self.assertRaises(ValueError):
            nt.load_tokenizer(vocab_path, bad2_path, k_max=K_MAX)

    def test_train_fail_closed(self):
        from collections import Counter
        with self.assertRaises(ValueError):
            nt.train_bpe({"a\x01b": 3}, 10)
        with self.assertRaises(ValueError):
            nt.train_bpe({}, 10)
        with self.assertRaises(ValueError):
            nt.train_bpe({"a": 1}, 0)
        with self.assertRaises(ValueError):
            nt.train_bpe({"a": 0}, 10)
        # max_symbols below the initial symbol set
        with self.assertRaises(ValueError):
            nt.train_bpe({"abcdef": 5}, 2)
        # out_dir exists
        corpus = self._tmp / "fc_corpus.txt"
        corpus.write_text("hello world .\n", encoding="utf-8")
        existing = self._tmp / "fc_existing"
        existing.mkdir()
        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "nl_tokenizer.py"), "train",
             "--corpus", str(corpus), "--out-dir", str(existing),
             "--max-symbols", "50"],
            cwd=REPO, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)

    def test_manifest_rehash_fail_closed(self):
        corpus = self._tmp / "man_corpus.txt"
        corpus.write_text("hello world .\n", encoding="utf-8")
        good_sha = __import__("hashlib").sha256(corpus.read_bytes()).hexdigest()
        manifest = self._tmp / "manifest.json"
        manifest.write_text(json.dumps({
            "format": nt.MANIFEST_FORMAT,
            "files": [{"path": str(corpus), "sha256": good_sha,
                       "bytes": corpus.stat().st_size}]}), encoding="utf-8")
        out = self._tmp / "man_out"
        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "nl_tokenizer.py"), "train",
             "--manifest", str(manifest), "--out-dir", str(out),
             "--max-symbols", "50"],
            cwd=REPO, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        # tamper the corpus -> rehash must fail closed
        corpus.write_text("hello world !\n", encoding="utf-8")
        out2 = self._tmp / "man_out2"
        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "nl_tokenizer.py"), "train",
             "--manifest", str(manifest), "--out-dir", str(out2),
             "--max-symbols", "50"],
            cwd=REPO, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("rehash", r.stderr)


# ---------------------------------------------------------------------------
# 8. Non-OD sequence-inflation harness
# ---------------------------------------------------------------------------
class InflationTest(FixtureMixin, unittest.TestCase):
    def test_stats_structure_and_ordering(self):
        docs = self.lines[:500]
        stats = nt.sequence_inflation_stats(self.tok, docs)
        for key in ("ratio_p50", "ratio_p95", "ratio_p99", "ratio_p999",
                    "ratio_max", "ratio_mean", "mean_units_per_base_token"):
            self.assertIn(key, stats)
        self.assertLessEqual(stats["ratio_p50"], stats["ratio_p95"])
        self.assertLessEqual(stats["ratio_p95"], stats["ratio_p99"])
        self.assertLessEqual(stats["ratio_p99"], stats["ratio_p999"])
        self.assertLessEqual(stats["ratio_p999"], stats["ratio_max"])
        self.assertGreaterEqual(stats["ratio_p50"], 1.0)
        self.assertEqual(stats["documents"], 500)
        self.assertGreater(stats["total_base_tokens"], 0)
        self.assertEqual(stats["total_ids"],
                         int(stats["mean_units_per_base_token"] *
                             stats["total_base_tokens"]))

    def test_empty_documents_skipped(self):
        stats = nt.sequence_inflation_stats(self.tok, ["", "  ", "hello ."])
        self.assertEqual(stats["documents"], 1)
        self.assertEqual(stats["skipped_empty_documents"], 2)
        with self.assertRaises(ValueError):
            nt.sequence_inflation_stats(self.tok, ["", "   "])

    def test_determinism(self):
        docs = self.lines[:200]
        a = nt.sequence_inflation_stats(self.tok, docs)
        b = nt.sequence_inflation_stats(self.tok, docs)
        self.assertEqual(a, b)

    def test_percentile_type7(self):
        self.assertEqual(nt.percentile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)
        self.assertEqual(nt.percentile([1.0, 2.0, 3.0, 4.0], 0.0), 1.0)
        self.assertEqual(nt.percentile([1.0, 2.0, 3.0, 4.0], 1.0), 4.0)
        self.assertEqual(nt.percentile([5.0], 0.99), 5.0)
        with self.assertRaises(ValueError):
            nt.percentile([], 0.5)

    def test_cli_inflate_and_od_refusal(self):
        corpus = self._tmp / "infl.txt"
        corpus.write_text("\n".join(self.lines[:300]) + "\n", encoding="utf-8")
        out = self._tmp / "infl_report.json"
        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "nl_tokenizer.py"), "inflate",
             "--vocab", str(self._tmp / "fixture" / "vocab.json"),
             "--meta", str(self._tmp / "fixture" / "meta.json"),
             "--k-max", str(K_MAX), "--input", str(corpus),
             "--out", str(out)],
            cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        stats = json.loads(out.read_bytes())
        self.assertTrue(stats["non_od_input_only"])
        self.assertEqual(stats["documents"], 300)
        # OD-named input refused
        od_path = self._tmp / "opendecisions.jsonl"
        od_path.write_text("x\n", encoding="utf-8")
        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "nl_tokenizer.py"), "inflate",
             "--vocab", str(self._tmp / "fixture" / "vocab.json"),
             "--input", str(od_path)],
            cwd=REPO, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)


# ---------------------------------------------------------------------------
# 9. pod-nl-native format_nl1.py tokenizer protocol (swap-in interface)
# ---------------------------------------------------------------------------
class ProtocolTest(FixtureMixin, unittest.TestCase):
    """The module must drop into pod-nl-native's format_nl1.py
    --tokenizer-module loader: build_tokenizer(vocab) -> object with .vocab
    .base_tokenize .encode_base_token .spellings_of_base_token .encode_text
    .spellings_of (their NL1-NATIVE-INTERFACE.md §4)."""

    PROTOCOL_ATTRS = ("vocab", "base_tokenize", "encode_base_token",
                      "spellings_of_base_token", "encode_text", "spellings_of")

    def test_build_tokenizer_none_reproduces_published_fixture_sha(self):
        import hashlib
        tok = nt.build_tokenizer()
        sha = hashlib.sha256(nt.canonical_vocab_bytes(tok.vocab)).hexdigest()
        self.assertEqual(
            sha, "890c3314c4f8b11be6daa81436cab5bf44f45f087485a86ab47b751a8c3d056a",
            "build_tokenizer(None) must reproduce the published fixture vocab")
        self.assertEqual(len(tok.vocab), 838)

    def test_build_tokenizer_dict_and_path(self):
        tok1 = nt.build_tokenizer(dict(self.vocab))
        self.assertEqual(tok1.vocab, self.vocab)
        path = self._tmp / "fixture" / "vocab.json"
        tok2 = nt.build_tokenizer(str(path))
        self.assertEqual(tok2.vocab, self.vocab)
        tok3 = nt.build_tokenizer(path)
        self.assertEqual(tok3.vocab, self.vocab)
        with self.assertRaises(ValueError):
            nt.build_tokenizer(123)

    def test_protocol_attrs_and_vocab_validation(self):
        fmt = load_module("_nl_tok_format_proto", FORMAT_PATH)
        tok = nt.build_tokenizer(dict(self.vocab))
        for attr in self.PROTOCOL_ATTRS:
            self.assertTrue(hasattr(tok, attr), attr)
        self.assertIsInstance(tok.vocab, dict)
        fmt._validate_od_vocab(tok.vocab)  # their loader's validation
        for attr in self.PROTOCOL_ATTRS[1:]:
            self.assertTrue(callable(getattr(tok, attr)), attr)

    def test_base_tokenize_byte_identical_to_format_py(self):
        fmt = load_module("_nl_tok_format_proto2", FORMAT_PATH)
        tok = nt.build_tokenizer(dict(self.vocab))
        battery = ["Hello World!", "İ ß ①②③", "café\u0301 h\u0308ello",
                   "a\x01b", "\U0001F600 x", "", "   ", "option 1 : x .",
                   "日本語のテキスト 🎉🎊", "ß œuf µω"]
        for text in battery:
            self.assertEqual(tok.base_tokenize(text), fmt.tokenize(text),
                             repr(text))
        with self.assertRaises(TypeError):
            tok.base_tokenize(123)

    def test_encode_base_token_fail_closed(self):
        tok = nt.build_tokenizer(dict(self.vocab))
        for bad in ["\x01", "a\x02b", "x\x03y", "\ud800", "", "a b", "éx",
                    "A1", " "]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                tok.encode_base_token(bad)
        with self.assertRaises(ValueError):
            tok.spellings_of_base_token("\x01")

    def test_spellings_aligned_with_ids_and_classified(self):
        tok = nt.build_tokenizer(dict(self.vocab))
        for text in ["option 1 : café 中文 🎉 zzzqxx .",
                     "the quick brown fox", "a1 x9z 12345",
                     "".join(chr(c) for c in range(0x20, 0x7F))]:
            ids = tok.encode_text(text)
            spellings = tok.spellings_of(text)
            self.assertEqual(len(ids), len(spellings), repr(text[:30]))
            for tid, s in zip(ids, spellings):
                self.assertEqual(tok.vocab[s], tid)
                cls = nt.classify_spelling(s)
                self.assertIn(cls, ("special", "atomic", "single", "mid",
                                    "end", "byte"))
                self.assertNotEqual(tid, tok.unk_id)
            # per-base-token alignment too
            for base in tok.base_tokenize(text):
                self.assertEqual(len(tok.encode_base_token(base)),
                                 len(tok.spellings_of_base_token(base)))

    def test_role_spelling_emission_matches_incumbent(self):
        """Their test_force_atomic_invariant_vs_incumbent logic: bare role
        spellings appear in output exactly where the incumbent word-level
        tokenizer emits them."""
        fmt = load_module("_nl_tok_format_proto3", FORMAT_PATH)
        tok = nt.build_tokenizer(dict(self.vocab))
        role_spellings = ({"option", ":", "-", "."}
                          | {str(d) for d in range(10)})
        battery = SPAN_BATTERY + [
            "option5", "5x", "x5", "a5", "5a", "option", "5", ":", "-", ".",
            "10", "123", "optionoption", "üoption", "café 日本語 🚀 option",
        ]
        for text in battery:
            base = fmt.tokenize(text)
            inc = [t for t in base if t in role_spellings]
            nl1 = [p for p in tok.spellings_of(text) if p in role_spellings]
            self.assertEqual(inc, nl1, repr(text))

    def test_arbitrary_unicode_deterministic_unk_free(self):
        tok = nt.build_tokenizer(dict(self.vocab))
        strs = ["café", "naïve", "日本語", "🚀", "έλληνικά", "h\u0308ello",
                "①②③", "µω", "Ünïcödé", "日本語のテキスト", "🎉🎊", "é", "ß",
                "œuf", "İ", "ﬃ", "𝑥𝑦𝑧"]
        for text in strs + ["".join(strs)]:
            ids1 = tok.encode_text(text)
            ids2 = tok.encode_text(text)
            self.assertEqual(ids1, ids2, repr(text))
            self.assertNotIn(tok.unk_id, ids1)
            self.assertTrue(ids1)
            self.assertEqual(len(tok.spellings_of(text)), len(ids1))

    def test_classify_spelling_fail_closed(self):
        for bad in ["", "hello", "<0x41>", "##ing", nt.MID, nt.MID + "",
                    nt.MID + "a b", nt.MID + "A1", nt.BYTE_NS + "FF",
                    nt.BYTE_NS + "fff", nt.END]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                nt.classify_spelling(bad)
        self.assertEqual(nt.classify_spelling("[PAD]"), "special")
        self.assertEqual(nt.classify_spelling("option"), "atomic")
        self.assertEqual(nt.classify_spelling(nt.MID + "q"), "single")
        self.assertEqual(nt.classify_spelling(nt.MID + "ing"), "mid")
        self.assertEqual(nt.classify_spelling("ing" + nt.END), "end")
        self.assertEqual(nt.classify_spelling(nt.byte_spelling(0x41)), "byte")
        with self.assertRaises(ValueError):
            nt.byte_spelling(256)
        with self.assertRaises(ValueError):
            nt.byte_spelling(-1)


# ---------------------------------------------------------------------------
# 10. Lead ruling: intersection row mask (reference guard) + numeric parsing
# ---------------------------------------------------------------------------
class ReferenceMaskTest(FixtureMixin, unittest.TestCase):
    """Lead ruling: NL1 must also run the word-level reference guard and
    reject every row it rejects (intersection row mask, A1-only, no prose
    escaping / fallback acceptance). Helpers: reference_row_mask,
    intersection_row_mask (tools/nl_tokenizer.py)."""

    def _mask(self, state, instructions="pick one .", options=("alpha .", "beta .")):
        return nt.reference_row_mask(state, instructions, list(options),
                                     self.tok, K_MAX)

    def test_reference_mask_accepts_canonical_rows(self):
        ok_states = [
            "the widget hums softly",
            "the zqxjkv blorptastic widget",           # OOV words
            "café 日本語 🚀 option",                     # unicode + bare keyword
            "the option widget hums",                   # keyword, no candidate
            "options: are fine",                        # plural, not keyword
            "a5 option",                                # digit inside word
            "no headers here at all .",
        ]
        for state in ok_states:
            self.assertTrue(self._mask(state), state)
        # well-formed sequential headers in the OPTIONS area (post-first-SEP)
        # are outside both guards' scan scope (A1-only, pre-SEP state scan)
        self.assertTrue(self._mask("the widget hums .", "pick one .",
                                   ("option 1 : alpha .", "option 2 : beta .")))

    def test_reference_mask_rejects_every_word_level_rejection(self):
        reject_states = [
            "option xy : z",                            # after_next colon
            "pick the option 5 widget",                 # next is option number
            "the option: chosen",                       # next is colon
            "option 9 : noncanonical",                  # after_next colon
            "option 01 : x",                            # noncanonical number
            "option 25 : x",                            # multi-digit number
            "option : x",                               # next is colon
            "option 1 : a option 3 : b",                # nonsequential
            "option 1 : a option 2 : b",                # well-formed pre-SEP
            "the option 1 : first option 2 : second",   # well-formed pre-SEP
        ]
        for state in reject_states:
            self.assertFalse(self._mask(state), state)

    def test_reference_mask_crosscheck_vs_real_incumbent_and_cpp(self):
        """Independent cross-check: producer part vs the REAL incumbent
        format.py validate_a1_state_for_option_roles; runtime part vs the
        PRODUCTION C++ validate_sequence_spans (harness) on the word-level
        reference encoding of the same A1 row."""
        fmt = load_module("_nl_tok_fmt_mask", FORMAT_PATH)
        harness = compile_cpp_harness(self._tmp / "nl_tok_harness")
        if harness is None:
            self.skipTest("no working C++ toolchain")
        states = ["the widget hums softly", "option xy : z", "pick the option 5 widget",
                  "the option: chosen", "option 9 : noncanonical", "option 01 : x",
                  "option 25 : x", "option : x", "option 1 : a option 3 : b",
                  "option 1 : a option 2 : b", "café 日本語 🚀 option",
                  "the zqxjkv blorptastic widget", "options: are fine",
                  "option 123 : x", "option 1234 : x", "option -5 : x",
                  "option - 5 : x", "option 0.5 : x", "option 5 : x",
                  "option 10 : x", "option 100 : x", "option 3.14 : x"]
        instructions, options = "pick one .", ["alpha .", "beta ."]
        # runtime part expectations via production C++ on reference rows
        cases = []
        for state in states:
            row = nt._a1_row_ids(lambda t: nt._reference_encode_text(t, self.vocab),
                                 state, instructions, options, self.vocab)
            ok, err = nt.py_validate_sequence_spans(self.roles, row, K_MAX)
            cases.append({"ids": row, "k": K_MAX, "expect_ok": ok,
                          "expect_error": err})
        cases_path = self._tmp / "ref_mask_cases.jsonl"
        with open(cases_path, "w", encoding="utf-8") as h:
            for c in cases:
                h.write(json.dumps(c, ensure_ascii=False) + "\n")
        r = subprocess.run([str(harness), "span",
                            str(self._tmp / "fixture" / "vocab.json"),
                            str(self._tmp / "fixture" / "meta.json"),
                            str(cases_path)],
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr)
        # full mask vs independent composition (real incumbent producer + C++)
        for state, case in zip(states, cases):
            item = {"id": "g", "state": state,
                    "question": {"type": "noul", "instructions": instructions,
                                 "criteria": {"true": "t", "false": "f"}},
                    "labels": ["no", "yes"]}
            try:
                fmt.validate_a1_state_for_option_roles(item, k_max=K_MAX)
                producer_ok = True
            except ValueError:
                producer_ok = False
            expected = producer_ok and case["expect_ok"]
            self.assertEqual(self._mask(state), expected,
                             f"mask mismatch for {state!r}")

    def test_intersection_mask_closes_the_permissive_divergence(self):
        """The ruled intersection mask rejects rows the piece-level guard
        alone would accept (the characterized permissive divergence)."""
        state = "option xy : z"
        instructions, options = "pick one .", ["alpha ."]
        # piece-level guard alone accepts this row with the real encoder
        row = nt._a1_row_ids(self.tok.encode_text, state, instructions,
                             options, self.vocab)
        piece_ok, _ = nt.py_validate_sequence_spans(self.roles, row, K_MAX)
        ref_ok = nt.reference_row_mask(state, instructions, options,
                                       self.tok, K_MAX)
        inter_ok = nt.intersection_row_mask(state, instructions, options,
                                            self.tok, K_MAX)
        self.assertFalse(ref_ok)
        self.assertFalse(inter_ok)
        self.assertEqual(inter_ok, ref_ok and piece_ok)
        # canonical rows pass the full intersection
        self.assertTrue(nt.intersection_row_mask(
            "the widget hums softly", instructions, options, self.tok, K_MAX))

    def test_helpers_robust_across_importlib_module_instances(self):
        """pod-nl-native loads this module via importlib under a different
        module name, creating a SECOND module instance; helpers must be
        duck-typed so objects built by one instance work with helpers called
        through the other (regression test for an isinstance-based failure)."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_nl1_tokenizer_module", REPO / "tools" / "nl_tokenizer.py")
        other = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(other)
        self.assertIsNot(other.NlTokenizer, nt.NlTokenizer)  # distinct classes
        tok_other = other.build_tokenizer(dict(self.vocab))   # built by instance A
        # helpers called through instance B (this module) must accept it
        self.assertTrue(nt.intersection_row_mask(
            "the widget hums softly", "pick one .", ["alpha ."],
            tok_other, K_MAX))
        self.assertFalse(nt.intersection_row_mask(
            "option xy : z", "pick one .", ["alpha ."], tok_other, K_MAX))
        self.assertTrue(nt.reference_row_mask(
            "the widget hums softly", "pick one .", ["alpha ."],
            tok_other, K_MAX))
        self.assertFalse(nt.numeric_mask_complete("25", tok_other, K_MAX))
        self.assertTrue(nt.numeric_mask_complete("-5", tok_other, K_MAX))
        # and the reverse direction
        tok_here = nt.build_tokenizer(dict(self.vocab))
        self.assertTrue(other.intersection_row_mask(
            "the widget hums softly", "pick one .", ["alpha ."],
            tok_here, K_MAX))
        with self.assertRaises(ValueError):
            nt.intersection_row_mask("x", "y", [], object(), K_MAX)

    def test_mask_scope_is_a1_pre_sep_state(self):
        """A1-only: both guards scan the pre-first-SEP state segment; the
        mask is invariant to instructions/options content."""
        state = "option xy : z"
        base = self._mask(state, "pick one .", ("alpha .",))
        for instructions, options in [("x", ()), ("option 9 : y", ("option 3 : z",)),
                                      ("", ("a", "b", "c"))]:
            self.assertEqual(self._mask(state, instructions, options), base)
        # fail-closed on degraded vocab / bad input types
        with self.assertRaises(ValueError):
            nt.reference_row_mask("x", "y", [], {"[PAD]": 0}, K_MAX)
        with self.assertRaises(TypeError):
            nt.reference_row_mask(123, "y", [], self.tok, K_MAX)


class NumericParsingTest(FixtureMixin, unittest.TestCase):
    """Lead ruling: multi-digit / decimal / negative numeric parsing tests
    (or fail-closed) before final vocab. Proves (a) lossless piece-level
    decodability of every numeric form, (b) exact numeric-mask membership
    characterization, (c) the fail-closed numeric_mask_complete helper."""

    MULTI_DIGIT = ["0", "7", "10", "25", "100", "2549", "123456", "007", "42"]
    DECIMALS = ["3.14", "0.5", "1.07", "0.72", "10.25", "0.0", "100.001"]
    NEGATIVES = ["-5", "-12", "-0.13", "-3.14", "-100", "-0"]

    def _decode_base_token(self, tok_id_list, id_to_spelling):
        """Reference piece-level decoder: ID -> spelling -> surface text.
        Proves the encoding is lossless (a piece-level numeric parser can
        reconstruct any numeric string exactly)."""
        out = []
        for tid in tok_id_list:
            s = id_to_spelling[tid]
            cls = nt.classify_spelling(s)
            if cls in ("special", "atomic"):
                out.append(s)
            elif cls == "single":
                out.append(s[len(nt.MID):])
            elif cls == "mid":
                out.append(s[len(nt.MID):])
            elif cls == "end":
                out.append(s[:-1])
            elif cls == "byte":
                out.append(chr(int(s[len(nt.BYTE_NS):], 16)))
            else:
                raise AssertionError(cls)
        return "".join(out)

    def test_numeric_roundtrip_lossless(self):
        id_to_spelling = {v: k for k, v in self.vocab.items()}
        battery = (self.MULTI_DIGIT + self.DECIMALS + self.NEGATIVES
                   + ["value 25 plus 3.14 minus -0.13 .", "x25y", "1,000"])
        for text in battery:
            ids1 = self.tok.encode_text(text)
            ids2 = self.tok.encode_text(text)
            self.assertEqual(ids1, ids2, repr(text))
            self.assertNotIn(self.tok.unk_id, ids1, repr(text))
            # per-base-token lossless round-trip through spellings
            for base in self.tok.base_tokenize(text):
                ids = self.tok.encode_base_token(base)
                spellings = self.tok.spellings_of_base_token(base)
                self.assertEqual(len(ids), len(spellings))
                decoded = self._decode_base_token(ids, id_to_spelling)
                self.assertEqual(decoded, base,
                                 f"lossy encode of {base!r} in {text!r}")

    def test_numeric_mask_membership_characterization(self):
        """Exact characterization: single-char numerics ('-', '.', '0'..'9')
        are atomic and mask-numeric; multi-digit runs emit namespaced pieces
        and are NOT mask-numeric under this vocab."""
        numeric_ids = set(self.roles["numeric_value_ids"])
        self.assertEqual(numeric_ids,
                         {self.vocab[s] for s in ["-", "."] +
                          [str(d) for d in range(10)]})
        for text, expected_complete in [
                ("5", True), ("-", True), (".", True), ("-5", True),
                ("0.5", True), ("-0.5", True), ("7 . 3", True),
                ("25", False), ("3.14", False), ("-0.13", False),
                ("100", False), ("10.25", False), ("value 25 .", False),
                ("no numerics here", True)]:
            got = nt.numeric_mask_complete(text, self.tok, K_MAX)
            self.assertEqual(got, expected_complete,
                             f"numeric_mask_complete({text!r})")
            # and the raw membership check agrees
            for base in self.tok.base_tokenize(text):
                if nt._is_numeric_spelling(base):
                    ids = self.tok.encode_base_token(base)
                    all_mask = all(i in numeric_ids for i in ids)
                    self.assertEqual(all_mask, expected_complete or
                                     not nt._is_numeric_spelling(base) or
                                     len(base) == 1, f"{base!r} in {text!r}")

    def test_numeric_mask_complete_fail_closed(self):
        with self.assertRaises(ValueError):
            nt.numeric_mask_complete("a\x01b", self.tok, K_MAX)
        with self.assertRaises(TypeError):
            nt.numeric_mask_complete(123, self.tok, K_MAX)
        # degraded vocab (byte entries removed, re-indexed) -> load fails closed
        degraded = {k: v for k, v in self.vocab.items()
                    if nt.classify_spelling(k) != "byte"}
        degraded = {k: i for i, k in enumerate(
            sorted(degraded, key=degraded.get))}
        with self.assertRaises(ValueError):
            nt.NlTokenizer(degraded, K_MAX, vocab_target=len(degraded))

    def test_noncanonical_numeric_headers_rejected_by_reference_mask(self):
        """Noncanonical option numbers that form guard candidates fail closed
        under the reference mask (ground truth: real incumbent producer
        function — see crosscheck test)."""
        for state in ["option 25 : x", "option 01 : x", "option 3.14 : x",
                      "option 123 : x", "option 1234 : x", "option 5 : x",
                      "option 10 : x", "option 100 : x"]:
            self.assertFalse(nt.reference_row_mask(
                state, "pick one .", ["alpha ."], self.tok, K_MAX), state)

    def test_numeric_header_forms_the_word_level_line_accepts(self):
        """Characterization (ground truth: real incumbent producer function,
        crosschecked below): these forms are NOT guard candidates on the
        word-level line either, so the reference mask accepts them — the mask
        mirrors the incumbent exactly, it does not invent new rejections."""
        for state in ["option -5 : x", "option - 5 : x", "option 0.5 : x"]:
            self.assertTrue(nt.reference_row_mask(
                state, "pick one .", ["alpha ."], self.tok, K_MAX), state)


# ---------------------------------------------------------------------------
# 11. Interchange JSON encoding guard (lead instruction: ensure_ascii=False /
# raw UTF-8 everywhere; C++ \u decoding is not Unicode-safe)
# ---------------------------------------------------------------------------
class InterchangeJsonGuardTest(FixtureMixin, unittest.TestCase):
    def test_guard_accepts_canonical_emissions(self):
        data = nt.canonical_vocab_bytes(self.vocab)
        nt.validate_interchange_json_bytes(data)
        nt.validate_interchange_json_bytes(nt.canonical_meta_bytes(self.meta))
        # namespace chars ride as \u0001..\u0003 (cp < 0x80: C++ decodes exactly)
        self.assertIn(b"\\u0001", data)
        self.assertIn(b"\\u0002", data)
        self.assertIn(b"\\u0003", data)
        nt.validate_interchange_json_bytes(data)
        # raw UTF-8 multibyte spellings present and allowed
        self.assertIn("é".encode("utf-8"), data)

    def test_guard_rejects_unsafe_u_escapes_and_loader_enforces(self):
        # simulate ensure_ascii=True output for non-ASCII spellings
        bad = json.dumps({"é": 5, "[PAD]": 0}, ensure_ascii=True).encode("utf-8")
        self.assertIn(b"\\u00e9", bad)
        with self.assertRaises(ValueError):
            nt.validate_interchange_json_bytes(bad)
        p = self._tmp / "bad_vocab.json"
        p.write_bytes(bad)
        with self.assertRaises(ValueError):
            nt.load_vocab(p)
        # surrogate-pair escapes (emoji) also rejected
        bad2 = json.dumps({"😀": 5}, ensure_ascii=True).encode("utf-8")
        with self.assertRaises(ValueError):
            nt.validate_interchange_json_bytes(bad2)
        p2 = self._tmp / "bad_meta.json"
        p2.write_bytes(bad2)
        with self.assertRaises(ValueError):
            nt.load_meta(p2)

    def test_guard_no_false_positive_on_escaped_backslash(self):
        # literal text "\u00e9" inside a string (escaped backslash) is not an escape
        data = json.dumps({"literal": "\\u00e9"}, ensure_ascii=False).encode("utf-8")
        nt.validate_interchange_json_bytes(data)
        # low escapes (cp < 0x80) are allowed — C++ decodes them exactly
        data2 = json.dumps({"a": "\x01\x02\x03"}, ensure_ascii=False).encode("utf-8")
        self.assertIn(b"\\u0001", data2)
        nt.validate_interchange_json_bytes(data2)

    def test_guard_rejects_invalid_utf8_and_non_bytes(self):
        with self.assertRaises(ValueError):  # UnicodeDecodeError subclasses ValueError
            nt.validate_interchange_json_bytes(b'{"a": "\xff"}')
        with self.assertRaises(TypeError):
            nt.validate_interchange_json_bytes("not bytes")
        with self.assertRaises(ValueError):
            nt.validate_interchange_json_bytes(b'{"a": "\\u12"}')  # truncated

    def test_all_cli_emitted_json_compliant(self):
        corpus = self._tmp / "guard_corpus.txt"
        corpus.write_text("\n".join(self.lines[:50]) + "\n", encoding="utf-8")
        out = self._tmp / "guard_train"
        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "nl_tokenizer.py"), "train",
             "--corpus", str(corpus), "--out-dir", str(out),
             "--max-symbols", "120", "--k-max", str(K_MAX)],
            cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        for f in ("vocab.json", "meta.json", "train_report.json"):
            nt.validate_interchange_json_bytes((out / f).read_bytes())
        infl = self._tmp / "guard_infl.json"
        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "nl_tokenizer.py"), "inflate",
             "--vocab", str(out / "vocab.json"), "--meta", str(out / "meta.json"),
             "--k-max", str(K_MAX), "--input", str(corpus), "--out", str(infl)],
            cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        nt.validate_interchange_json_bytes(infl.read_bytes())
        appl = self._tmp / "guard_apply.jsonl"
        r = subprocess.run(
            [sys.executable, str(REPO / "tools" / "nl_tokenizer.py"), "apply",
             "--vocab", str(out / "vocab.json"), "--meta", str(out / "meta.json"),
             "--k-max", str(K_MAX), "--input", str(corpus), "--out", str(appl)],
            cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        for line in appl.read_bytes().split(b"\n"):
            if line:
                nt.validate_interchange_json_bytes(line)


if __name__ == "__main__":
    unittest.main(verbosity=2)
