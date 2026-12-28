#!/usr/bin/env python3
"""test_nl1_json_encoding.py — Addendum C interchange-JSON encoding pins
(lead directive 2026-12-27: preserve ensure_ascii=False / raw UTF-8 in every
interchange JSON; the production C++ parser decodes \\uXXXX exactly only for
cp<0x80 and replaces cp>=0x80 with '?' — src/common.h
json_detail::Parser::string() ~:239-267; raw non-escape bytes are appended
as-is, so raw UTF-8 round-trips byte-exactly).

Proves (all CPU-only, synthetic fixtures, no OD):
  1. Producer writes raw UTF-8: format_nl1.write_vocab_json and the
     format_nl1.py main() CLI emit vocab.json/meta.json with cp>=0x80
     spellings as raw UTF-8 bytes (never \\u-escaped — the C++ parser would
     corrupt those to '?'); cp<0x20 control spellings are always \\u00XX-
     escaped by Python's json (spec) even with ensure_ascii=False, which is
     safe because the C++ parser decodes cp<0x80 escapes exactly (pinned by
     the round-trip test); nl1_synthetic_items.write_items_jsonl likewise
     writes item text raw.
  2. Production C++ parse round-trip (POSITIVE): the harness vocab-echo
     mode (production parse_json + validate_unique_keys + parse_vocab +
     derive_roles path) reproduces every PARSED spelling byte-exactly
     (per-ID content SHA256) from producer-written raw-UTF-8 vocab.json,
     incl. 2/3/4-byte UTF-8 sequences and a U+0001-namespaced spelling.
     Run under plain and ASan/UBSan builds.
  3. Hazard characterization (NEGATIVE pins): the same vocab written with
     ensure_ascii=True (default) corrupts cp>=0x80 spellings to '?' in the
     C++ parser SILENTLY (entry count and file SHA unchanged; ASCII
     entries and cp<0x80 \\u escapes still decode exactly — boundary
     pinned precisely), and an escaped collision pair ('é'/'è' -> '?')
     fails closed at validate_unique_keys (duplicate key), while the
     raw-UTF-8 form of the same vocab loads cleanly.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ADAPTER = HERE.parent / "od-adapter"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ADAPTER))

import format as fmt  # noqa: E402
import format_nl1 as f1  # noqa: E402
import nl1_mock_tokenizer as mock  # noqa: E402
import nl1_synthetic_items as si  # noqa: E402

GEN_CPP = HERE / "nl1_transfer_cpu_test.cpp"
K_MAX = 8
FINAL_VOCAB_DIR = os.environ.get("NL1_FINAL_VOCAB_DIR")
FINAL_TOKENIZER_MODULE = Path(os.environ.get(
    "NL1_TOKENIZER_MODULE") or
    "/home/carlid/dev/m5-rig/wt/pod-nl-tokenizer/tools/nl_tokenizer.py")

NON_ASCII = ["café", "①", "🚀", "naïve"]  # 2/3/4-byte UTF-8 sequences
CTRL_SPELLING = "\x01end"               # cp<0x80 control (reference convention)


def build_test_vocab(extra=()) -> dict:
    """Role-complete contiguous vocab (k_max=8) + non-ASCII spellings."""
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[DECIDE]": 4}
    nxt = 5

    def add(tok):
        nonlocal nxt
        vocab[tok] = nxt
        nxt += 1

    for tok in ["option", ":", "-", "."] + [str(d) for d in range(1, 9)]:
        add(tok)
    for tok in NON_ASCII + [CTRL_SPELLING]:
        add(tok)
    for tok in ["widget", "count", "is", "the", "pick", "yes", "no",
                "true", "false"]:
        add(tok)
    for tok in extra:
        add(tok)
    return vocab


def compile_cpp(src: Path, out: Path, sanitize: bool = False) -> None:
    base = ["-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
            "-I", str(REPO)]
    san = (["-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            "-fno-omit-frame-pointer"] if sanitize else [])
    last = ""
    for cxx in ("g++", "clang++"):
        p = subprocess.run([cxx] + base + san + [str(src), "-o", str(out)],
                           capture_output=True, text=True, timeout=300)
        if p.returncode == 0:
            return
        last = p.stderr[-300:]
    raise RuntimeError(f"build failed for {src}: {last}")


def run_echo(harness: Path, vocab_path: Path, san: bool = False):
    env = None
    if san:
        import os
        env = {"ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
               "UBSAN_OPTIONS": "halt_on_error=1", **os.environ}
    return subprocess.run([str(harness), "vocab-echo", str(vocab_path),
                           str(K_MAX)], capture_output=True, text=True,
                          timeout=120, env=env)


def parse_echo(stdout: str):
    size = sha = None
    entries = {}
    for line in stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "VOCAB_SIZE":
            size = int(parts[1])
        elif parts[0] == "VOCAB_SHA256":
            sha = parts[1]
        elif parts[0] == "VOCAB_ENTRY":
            entries[int(parts[1])] = parts[2]
    return size, sha, entries


def expected_entries(vocab: dict) -> dict:
    return {i: hashlib.sha256(s.encode("utf-8")).hexdigest()
            for s, i in vocab.items()}


def _load_module(path: Path):
    """Module-level access for the published interchange-JSON guard."""
    spec = importlib.util.spec_from_file_location("_nl1_json_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def corrupted_spelling(spelling: str) -> str:
    """What the C++ parser produces from an ensure_ascii=True encoding:
    each \\uXXXX escape with code>=0x80 becomes '?'; astral chars are
    emitted as a surrogate pair, i.e. two escapes -> two '?'."""
    out = []
    for ch in spelling:
        cp = ord(ch)
        if cp < 0x80:
            out.append(ch)
        elif cp <= 0xFFFF:
            out.append("?")
        else:
            out.append("??")
    return "".join(out)


class TestJsonEncoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="nl1-jsonenc-")
        cls.root = Path(cls._tmp.name)
        cls.harness = cls.root / "harness"
        cls.harness_san = cls.root / "harness_san"
        compile_cpp(GEN_CPP, cls.harness, sanitize=False)
        compile_cpp(GEN_CPP, cls.harness_san, sanitize=True)
        cls.vocab = build_test_vocab()
        cls.tok = mock.load_mock_tokenizer(cls.vocab)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _write_producer_vocab(self, name: str) -> Path:
        d = self.root / name
        d.mkdir(exist_ok=True)
        f1.write_vocab_json(self.tok, d)
        return d / "vocab.json"

    def test_producer_vocab_json_raw_utf8(self):
        path = self._write_producer_vocab("prod_vocab")
        data = path.read_bytes()
        # cp>=0x80 spellings MUST appear as raw UTF-8 bytes (never escaped:
        # the C++ parser would corrupt \uXXXX with code>=0x80 to '?').
        for spelling in NON_ASCII:
            self.assertIn(spelling.encode("utf-8"), data,
                          f"{spelling!r} not raw UTF-8 in vocab.json")
            escaped = json.dumps(spelling)[1:-1].encode("ascii")
            self.assertNotIn(escaped, data,
                             f"{spelling!r} must not appear \\u-escaped")
        # cp<0x20 control spellings are always \\u00XX-escaped by Python's
        # json (JSON spec) even with ensure_ascii=False — safe, because the
        # C++ parser decodes cp<0x80 escapes exactly (pinned by the
        # round-trip test below).
        self.assertIn(b"\\u0001end", data)
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         f1.write_vocab_json(self.tok, self.root / "prod_vocab"))

    def test_cpp_parse_roundtrip_raw_utf8(self):
        """POSITIVE: production C++ parse reproduces every parsed spelling
        byte-exactly from the producer-written raw-UTF-8 vocab.json."""
        path = self._write_producer_vocab("roundtrip")
        file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = expected_entries(self.vocab)
        for tag, harness, san in (("plain", self.harness, False),
                                  ("asan_ubsan", self.harness_san, True)):
            with self.subTest(build=tag):
                p = run_echo(harness, path, san=san)
                self.assertEqual(p.returncode, 0, p.stderr)
                size, sha, entries = parse_echo(p.stdout)
                self.assertEqual(size, len(self.vocab))
                self.assertEqual(sha, file_sha)
                self.assertEqual(entries, expected,
                                 f"{tag}: parsed spellings diverge from Python")

    def test_escaped_unicode_corrupts_silently_characterization(self):
        """NEGATIVE pin: ensure_ascii=True vocab.json corrupts cp>=0x80
        spellings to '?' in the C++ parser while entry count and file SHA
        stay consistent (silent at the load level); ASCII entries and
        cp<0x80 \\u escapes decode exactly (boundary pinned)."""
        d = self.root / "escaped"
        d.mkdir(exist_ok=True)
        path = d / "vocab.json"
        path.write_text(json.dumps(self.vocab), encoding="utf-8")  # default: escaped
        self.assertIn(b"\\u", path.read_bytes())
        p = run_echo(self.harness, path)
        self.assertEqual(p.returncode, 0, p.stderr)
        size, _sha, entries = parse_echo(p.stdout)
        self.assertEqual(size, len(self.vocab),
                         "corruption is silent at the entry-count level")
        expected = expected_entries(self.vocab)
        for spelling, vid in self.vocab.items():
            got = entries[vid]
            if all(ord(ch) < 0x80 for ch in spelling):
                self.assertEqual(got, expected[vid],
                                 f"ASCII/cp<0x80 spelling {spelling!r} must "
                                 "decode exactly even when escaped")
            else:
                corrupt = corrupted_spelling(spelling)
                self.assertNotEqual(corrupt, spelling)
                self.assertEqual(
                    got, hashlib.sha256(corrupt.encode("utf-8")).hexdigest(),
                    f"{spelling!r} should corrupt to {corrupt!r} when escaped")

    def test_escaped_collision_fails_closed(self):
        """NEGATIVE pin: an escaped collision pair ('é'/'è' both -> '?')
        fails closed at validate_unique_keys; the raw-UTF-8 form of the
        same vocab loads cleanly."""
        vocab2 = build_test_vocab(extra=["é", "è"])
        tok2 = mock.load_mock_tokenizer(vocab2)
        # raw UTF-8 form: loads cleanly, spellings byte-exact
        draw = self.root / "collision_raw"
        draw.mkdir(exist_ok=True)
        f1.write_vocab_json(tok2, draw)
        p = run_echo(self.harness, draw / "vocab.json")
        self.assertEqual(p.returncode, 0, p.stderr)
        _size, _sha, entries = parse_echo(p.stdout)
        self.assertEqual(entries, expected_entries(vocab2))
        # escaped form: both spellings corrupt to '?' -> duplicate key
        descape = self.root / "collision_escaped"
        descape.mkdir(exist_ok=True)
        (descape / "vocab.json").write_text(json.dumps(vocab2),
                                             encoding="utf-8")
        p = run_echo(self.harness, descape / "vocab.json")
        self.assertNotEqual(p.returncode, 0,
                            "escaped collision must fail closed")
        self.assertIn("duplicate", p.stderr.lower())

    def test_items_jsonl_raw_utf8(self):
        items = [{"id": "u1", "state": "café 🚀 count",
                  "question": {"type": "noul", "instructions": "pick",
                               "criteria": {"true": "yes", "false": "no"}},
                  "labels": ["no", "yes"]}]
        path = self.root / "items_unicode.jsonl"
        si.write_items_jsonl(items, path)
        data = path.read_bytes()
        self.assertIn("café 🚀 count".encode("utf-8"), data)
        self.assertNotIn(b"\\u", data)

    def test_main_cli_end_to_end_raw_utf8(self):
        """The real format_nl1.py CLI (--vocab swap-in) writes raw-UTF-8
        vocab.json/meta.json, and the produced data dir is natively
        consumable: C++ vocab-echo round-trips every spelling and the
        span-guard mode accepts the built rows."""
        vocab_path = self._write_producer_vocab("e2e_vocab")
        items = [{"id": "e1", "state": "widget count is the",
                  "question": {"type": "noul", "instructions": "pick",
                               "criteria": {"true": "yes", "false": "no"}},
                  "labels": ["no", "yes"]}]
        items_path = self.root / "e2e_items.jsonl"
        si.write_items_jsonl(items, items_path)
        out_dir = self.root / "e2e_out"
        cmd = [sys.executable, str(ADAPTER / "format_nl1.py"),
               "--items", str(items_path), "--out", str(out_dir),
               "--tokenizer-module", str(ADAPTER / "nl1_mock_tokenizer.py"),
               "--vocab", str(vocab_path),
               "--max-seq-len", "512", "--split", "val"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        self.assertEqual(p.returncode, 0, p.stderr)
        produced = (out_dir / "vocab.json").read_bytes()
        self.assertEqual(produced, vocab_path.read_bytes(),
                         "producer vocab.json must round-trip byte-identically")
        for spelling in NON_ASCII:
            self.assertIn(spelling.encode("utf-8"), produced)
            escaped = json.dumps(spelling)[1:-1].encode("ascii")
            self.assertNotIn(escaped, produced)
        meta_bytes = (out_dir / "meta.json").read_bytes()
        # meta.json carries only ints/hex SHAs — no spellings — so it must
        # contain no \u escapes at all.
        self.assertNotIn(b"\\u", meta_bytes)
        meta = json.loads(meta_bytes)
        self.assertEqual(meta["a1_pool_required"], 1)
        # consumer chain: C++ parse round-trip on the PRODUCED file
        p = run_echo(self.harness, out_dir / "vocab.json")
        self.assertEqual(p.returncode, 0, p.stderr)
        size, sha, entries = parse_echo(p.stdout)
        self.assertEqual(size, len(self.vocab))
        self.assertEqual(entries, expected_entries(self.vocab))
        self.assertEqual(sha, hashlib.sha256(produced).hexdigest())
        # and the built rows pass the production span guard
        p = subprocess.run([str(self.harness), "span-guard", str(out_dir),
                            "val"], capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("SPAN_GUARD_OK", p.stdout)


if FINAL_VOCAB_DIR:
    class TestFinalVocabJsonEncoding(unittest.TestCase):
        """Final-package Addendum C proof; enabled only by NL1_FINAL_VOCAB_DIR."""

        @classmethod
        def setUpClass(cls):
            cls.package = Path(FINAL_VOCAB_DIR)
            cls.vocab_path = cls.package / "build-a" / "vocab.json"
            cls.meta_path = cls.package / "build-a" / "meta.json"
            cls.vocab = json.loads(cls.vocab_path.read_bytes().decode("utf-8"))
            cls.module = _load_module(FINAL_TOKENIZER_MODULE)
            cls.tok = f1.load_tokenizer_module(FINAL_TOKENIZER_MODULE, cls.vocab)
            cls._tmp = tempfile.TemporaryDirectory(prefix="nl1-final-jsonenc-")
            cls.root = Path(cls._tmp.name)
            cls.harness = cls.root / "harness"
            cls.harness_san = cls.root / "harness_san"
            compile_cpp(GEN_CPP, cls.harness, sanitize=False)
            compile_cpp(GEN_CPP, cls.harness_san, sanitize=True)

        @classmethod
        def tearDownClass(cls):
            cls._tmp.cleanup()

        def _producer_vocab(self, name: str) -> Path:
            out = self.root / name
            f1.write_vocab_json(self.tok, out)
            return out / "vocab.json"

        def test_final_producer_bytes_meta_and_interchange_guard(self):
            path = self._producer_vocab("producer")
            data = path.read_bytes()
            self.assertEqual(data, self.vocab_path.read_bytes(),
                             "producer must reproduce final vocab bytes")
            expected_vocab_sha = os.environ.get("NL1_TOKENIZER_FIXTURE_SHA256")
            if expected_vocab_sha:
                self.assertEqual(hashlib.sha256(data).hexdigest(),
                                 expected_vocab_sha)
            self.assertEqual(self.module.validate_interchange_json_bytes(data),
                             data)
            meta_bytes = self.meta_path.read_bytes()
            self.assertEqual(self.module.validate_interchange_json_bytes(meta_bytes),
                             meta_bytes)
            expected_meta_sha = os.environ.get("NL1_TOKENIZER_META_SHA256")
            if expected_meta_sha:
                self.assertEqual(hashlib.sha256(meta_bytes).hexdigest(),
                                 expected_meta_sha)
            meta = json.loads(meta_bytes)
            self.assertEqual(meta["option_roles"],
                             fmt.build_option_roles(self.vocab, K_MAX))
            expected_role_sha = os.environ.get("NL1_TOKENIZER_ROLE_IMAGE_SHA256")
            if expected_role_sha:
                self.assertEqual(meta["option_roles"]["role_image_sha256"],
                                 expected_role_sha)
            non_ascii = [s for s in self.vocab
                         if any(ord(ch) >= 0x80 for ch in s)]
            self.assertTrue(non_ascii)
            # Byte identity + the guard cover every entry; pin representative
            # raw/escaped forms explicitly as a readable regression oracle.
            for spelling in non_ascii[:2] + non_ascii[-2:]:
                # cp<0x20 controls remain JSON-escaped even with
                # ensure_ascii=False; compare the complete encoded spelling
                # rather than requiring its raw bytes to be contiguous.
                raw_form = json.dumps(spelling, ensure_ascii=False)[1:-1].encode("utf-8")
                escaped_form = json.dumps(spelling, ensure_ascii=True)[1:-1].encode("ascii")
                self.assertTrue(raw_form in data,
                                f"raw UTF-8 form missing for {spelling!r}")
                self.assertTrue(escaped_form not in data,
                                f"non-ASCII escaped form present for {spelling!r}")
            print(f"\n[final-json] producer/guard PASS: {len(self.vocab)} entries, "
                  f"{len(non_ascii)} non-ASCII spellings")

        def test_final_cpp_echo_all_entries_plain_and_san(self):
            path = self._producer_vocab("echo")
            data = path.read_bytes()
            expected = expected_entries(self.vocab)
            for tag, harness, san in (("plain", self.harness, False),
                                      ("asan_ubsan", self.harness_san, True)):
                with self.subTest(build=tag):
                    p = run_echo(harness, path, san=san)
                    self.assertEqual(p.returncode, 0, p.stderr)
                    size, sha, entries = parse_echo(p.stdout)
                    self.assertEqual(size, len(self.vocab))
                    self.assertEqual(sha, hashlib.sha256(data).hexdigest())
                    self.assertEqual(entries, expected,
                                     f"{tag}: final vocab spelling mismatch")
            print(f"[final-json] C++ echo PASS: {len(expected)}/{len(self.vocab)} "
                  "spellings byte-exact (plain + ASan/UBSan)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
