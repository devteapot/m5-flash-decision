#!/usr/bin/env python3
"""Synthetic tests for the raw-LM data path. Execution needs a separate GO."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import time
import types
import unittest

CTX = None
EVIDENCE = {}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _vocab_bytes(vocab: dict[str, int]) -> bytes:
    return json.dumps(vocab, ensure_ascii=False).encode("utf-8")


def _record(**values: object) -> None:
    EVIDENCE.update(values)


class SyntheticDataPathTests(unittest.TestCase):
    def setUp(self) -> None:
        if CTX is None:
            raise RuntimeError("test context is not configured")
        self.dp = CTX["dp"]
        self.fmt = CTX["fmt"]
        self.a2 = CTX["a2"]
        self.runner = CTX["runner"]

    def make_vocab(self, extra=()) -> dict[str, int]:
        tokens = list(self.fmt.SPECIAL_TOKENS)
        for token in sorted(set(extra) | set(self.a2.FORCE_ATOMIC)):
            if token not in tokens:
                tokens.append(token)
        vocab = {token: index for index, token in enumerate(tokens)}
        self.fmt._validate_od_vocab(vocab)
        return vocab

    def pair(self, vocab: dict[str, int], max_entries: int = 2):
        reference = self.a2.SubwordTokenizer(vocab)
        bounded = self.dp.BoundedSubwordTokenizer(
            self.a2.SubwordTokenizer(vocab), max_entries,
            vocab_sha256=_sha(_vocab_bytes(vocab)),
            tokenizer_source_sha256=self.dp.ACCEPTED_TOKENIZER_IDENTITY["arm2_subword_sha256"],
        )
        return reference, bounded

    def article(self, base_tokens, vocab: dict[str, int], max_entries: int = 2):
        _reference, bounded = self.pair(vocab, max_entries)
        return self.dp.encode_base_tokens(base_tokens, bounded, len(vocab))

    def serialized(self, articles, vocab: dict[str, int], max_seq_len: int = 8):
        rows = self.dp.build_rows(articles, max_seq_len, len(vocab))
        return rows, self.dp.serialize_rows(rows, max_seq_len, len(vocab))

    def synthetic_identity(self, vocab: dict[str, int]) -> dict[str, str]:
        return {
            "format_sha256": self.dp.ACCEPTED_TOKENIZER_IDENTITY["format_sha256"],
            "arm2_subword_sha256": self.dp.ACCEPTED_TOKENIZER_IDENTITY["arm2_subword_sha256"],
            "vocab_sha256": _sha(_vocab_bytes(vocab)),
            "model_sha256": _sha(b"pod-oov-synthetic-model-fixture-v1"),
            "piece_sequence_sha256": _sha(_canonical(sorted(vocab))),
            "role_image_sha256": _sha(b"pod-oov-synthetic-role-fixture-v1"),
        }

    def meta_for(
        self, serialized, vocab: dict[str, int], max_seq_len: int = 8,
        split_name: str = "syn_a",
    ) -> dict:
        return self.dp.make_raw_meta(
            "synthetic-fixture", "synthetic-fixture",
            self.synthetic_identity(vocab), len(vocab), max_seq_len,
            {split_name: copy.deepcopy(serialized.stats)},
        )

    def assertCode(self, code: str, function, *args, **kwargs) -> None:
        with self.assertRaises(self.dp.DataPathError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)

    def assertRunnerCode(self, code: str, function, *args, **kwargs) -> None:
        with self.assertRaises(self.runner.RunnerError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)

    def manual_row(self, tokens, flags, payload_tokens=None, unk_count=None):
        start = 1 if flags & self.dp.FLAG_ARTICLE_START else 0
        end = len(tokens) - (1 if flags & self.dp.FLAG_ARTICLE_END else 0)
        payload = tokens[start:end]
        return self.dp.RawRow(
            tokens=tuple(tokens), flags=flags, article_index=0, row_index=0,
            payload_tokens=len(payload) if payload_tokens is None else payload_tokens,
            unk_count=sum(token == self.dp.UNK_ID for token in payload) if unk_count is None else unk_count,
        )

    def test_01_force_atomic_and_sentinel_fallbacks(self) -> None:
        vocab = self.make_vocab((
            "a", "b", "c", "x\x01", "ab", "ab\x01", "a\x01", "b\x01",
            "cd\x01", "-", ".",
        ))
        reference, bounded = self.pair(vocab)
        for token in sorted(self.a2.FORCE_ATOMIC):
            expected = [vocab[token]]
            self.assertEqual(reference.encode_token(token), expected)
            self.assertEqual(bounded.encode_token(token), expected)
            article = self.dp.encode_base_tokens([token], bounded, len(vocab))
            self.assertEqual(article.payload_ids, (vocab[token],))
            self.assertEqual(article.unk_positions, frozenset())
        cases = {
            "a": [vocab["a"]],
            "x": [vocab["x\x01"]],
            "y": None,
            "zz": None,
            "ab": [vocab["ab\x01"]],
            "cd": [vocab["cd\x01"]],
            "cb": [vocab["c"], vocab["b\x01"]],
            "ac": [vocab["a"], vocab["c"]],
        }
        for token, expected in cases.items():
            self.assertEqual(reference.encode_token(token), expected, token)
            self.assertEqual(bounded.encode_token(token), expected, token)
            article = self.dp.encode_base_tokens([token], bounded, len(vocab))
            if expected is None:
                self.assertEqual(article.payload_ids, (self.dp.UNK_ID,))
                self.assertEqual(article.unk_positions, frozenset((0,)))
            else:
                self.assertEqual(article.payload_ids, tuple(expected))
                self.assertEqual(article.unk_positions, frozenset())
        reference2, bounded2 = self.pair(vocab)
        for token, expected in cases.items():
            self.assertEqual(reference2.encode_token(token), expected)
            self.assertEqual(bounded2.encode_token(token), expected)
        _record(force_atomic_cases=len(self.a2.FORCE_ATOMIC), fallback_cases=len(cases))

    def test_02_bounded_cache_eviction_and_deterministic_repeat(self) -> None:
        vocab = self.make_vocab(("a", "b", "c", "d", "x\x01"))
        reference, bounded = self.pair(vocab, max_entries=2)
        self.assertIsInstance(reference._cache, dict)
        self.assertNotIsInstance(reference._cache, self.dp.BoundedCache)
        sequence = ("a", "b", "a", "c", "d", "b", "x", "y", "a")
        expected = [reference.encode_token(token) for token in sequence]
        actual = [bounded.encode_token(token) for token in sequence]
        self.assertEqual(actual, expected)
        self.assertLessEqual(len(bounded.cache), 2)
        self.assertGreater(bounded.cache.evictions, 0)
        first_stats = bounded.cache_stats()
        _reference2, bounded2 = self.pair(vocab, max_entries=2)
        self.assertEqual([bounded2.encode_token(token) for token in sequence], expected)
        self.assertEqual(bounded2.cache_stats(), first_stats)
        for invalid in (0, -1, True):
            self.assertCode("INVALID_MAX_ENTRIES", self.dp.BoundedCache, invalid)
        self.assertCode(
            "INVALID_MAX_ENTRIES", self.dp.BoundedSubwordTokenizer,
            self.a2.SubwordTokenizer(vocab), 0,
            vocab_sha256=_sha(_vocab_bytes(vocab)),
            tokenizer_source_sha256=self.dp.ACCEPTED_TOKENIZER_IDENTITY["arm2_subword_sha256"],
        )
        self.assertCode(
            "DOUBLE_CACHE_WRAP", self.dp.BoundedSubwordTokenizer,
            bounded._pinned, 2,
            vocab_sha256=_sha(_vocab_bytes(vocab)),
            tokenizer_source_sha256=self.dp.ACCEPTED_TOKENIZER_IDENTITY["arm2_subword_sha256"],
        )
        _record(cache_evictions=first_stats["evictions"], cache_max_entries=2)

    def test_03_empty_article_and_exact_chunk_boundaries(self) -> None:
        vocab = self.make_vocab(("a",))
        _reference, bounded = self.pair(vocab)
        self.assertCode("EMPTY_ENCODED_ARTICLE", self.dp.encode_base_tokens, [], bounded, len(vocab))
        self.assertCode("EMPTY_ENCODED_ARTICLE", self.dp.encode_text, "", bounded, self.fmt, len(vocab))
        self.assertCode("EMPTY_ENCODED_ARTICLE", self.dp.build_rows, [], 8, len(vocab))
        with self.assertRaises(self.dp.EmptyArticleError):
            self.dp.EncodedArticle((), frozenset(), 1)
        boundary_cases = 1
        for max_seq_len, lengths in (
            (8, (1, 5, 6, 7, 12, 13)),
            (1024, (1, 1021, 1022, 1023, 2044, 2045)),
        ):
            capacity = max_seq_len - 2
            for length in lengths:
                boundary_cases += 1
                article = self.dp.encode_base_tokens(["a"] * length, bounded, len(vocab))
                rows = self.dp.segment_article(article, max_seq_len, len(vocab))
                self.assertEqual(len(rows), math.ceil(length / capacity))
                self.assertEqual(
                    tuple(token for row in rows for token in self.dp._payload_from_row(row)),
                    article.payload_ids,
                )
                self.assertTrue(rows[0].flags & self.dp.FLAG_ARTICLE_START)
                self.assertTrue(rows[-1].flags & self.dp.FLAG_ARTICLE_END)
                for row in rows[1:-1]:
                    self.assertEqual(row.flags, 0)
                self.assertTrue(all(len(row.tokens) <= max_seq_len for row in rows))
                if length == 1:
                    self.assertEqual(self.dp.row_statistics(rows)["predicted_positions"], 2)
                serialized = self.dp.serialize_rows(rows, max_seq_len, len(vocab))
                self.assertEqual(
                    len(serialized.tokens), 2 * sum(len(row.tokens) for row in rows)
                )
                parsed, stats = self.dp.parse_serialized_split(
                    serialized, max_seq_len, len(vocab), serialized.stats
                )
                self.assertEqual(parsed, rows)
                self.assertEqual(stats, serialized.stats)
        empty_row = self.manual_row((self.dp.BOS_ID, self.dp.EOS_ID), 3)
        self.assertCode(
            "EMPTY_ENCODED_ARTICLE", self.dp.validate_rows, [empty_row], 8, len(vocab)
        )
        _record(boundary_cases=boundary_cases)

    def test_04_special_id_and_unk_provenance_guards(self) -> None:
        vocab = self.make_vocab(("a",))
        size = len(vocab)
        a = vocab["a"]
        valid = self.manual_row((self.dp.BOS_ID, a, self.dp.EOS_ID), 3)
        self.dp.validate_rows([valid], 8, size)
        cases = (
            ("BOS_FLAG_MISMATCH", self.manual_row((self.dp.BOS_ID, a, self.dp.EOS_ID), 0)),
            ("BOS_FLAG_MISMATCH", self.manual_row((a, a, self.dp.EOS_ID), 1)),
            ("EOS_FLAG_MISMATCH", self.manual_row((self.dp.BOS_ID, a, a), 3)),
            ("FORBIDDEN_SPECIAL_PAYLOAD_ID", self.manual_row((self.dp.BOS_ID, self.dp.PAD_ID, self.dp.EOS_ID), 3)),
            ("FORBIDDEN_SPECIAL_PAYLOAD_ID", self.manual_row((self.dp.BOS_ID, 4, self.dp.EOS_ID), 3)),
            ("FORBIDDEN_SPECIAL_PAYLOAD_ID", self.manual_row((self.dp.BOS_ID, self.dp.BOS_ID, self.dp.EOS_ID), 3)),
            ("FORBIDDEN_SPECIAL_PAYLOAD_ID", self.manual_row((self.dp.BOS_ID, self.dp.EOS_ID, self.dp.EOS_ID), 3)),
            ("FLAGS_OUT_OF_RANGE", self.manual_row((a,), 4)),
            ("ROW_UNK_COUNT_MISMATCH", self.manual_row((self.dp.BOS_ID, self.dp.UNK_ID, self.dp.EOS_ID), 3, unk_count=0)),
        )
        for code, row in cases:
            self.assertCode(code, self.dp.validate_rows, [row], 8, size)
        unk_row = self.manual_row((self.dp.BOS_ID, self.dp.UNK_ID, self.dp.EOS_ID), 3)
        self.dp.validate_rows([unk_row], 8, size)
        self.assertCode(
            "UNK_PROVENANCE_MISMATCH", self.dp.EncodedArticle,
            (self.dp.UNK_ID,), frozenset(), 1,
        )
        article = self.dp.EncodedArticle((self.dp.UNK_ID,), frozenset((0,)), 1)
        self.assertEqual(len(self.dp.segment_article(article, 8, size)), 1)

        class SuccessfulSpecial:
            def __init__(self, token_id, vocab):
                self.token_id = token_id
                self.vocab = vocab
                self.unk_id = 1

            def encode_token(self, token):
                return [self.token_id]

        for token_id in (self.dp.UNK_ID, self.dp.BOS_ID, self.dp.EOS_ID, 4, self.dp.PAD_ID):
            self.assertCode(
                "SPECIAL_ID_IN_SUCCESSFUL_TOKENIZER_RESULT",
                self.dp.encode_base_tokens, ["a"], SuccessfulSpecial(token_id, vocab), size,
            )
        _reference, bounded = self.pair(vocab)
        self.assertCode(
            "SPECIAL_SPELLING_AS_BASE_TOKEN", self.dp.encode_base_tokens,
            ["[PAD]"], bounded, size,
        )
        self.assertCode(
            "FORBIDDEN_BASE_TOKEN_CHARACTER", self.dp.encode_base_tokens,
            ["a\x01"], bounded, size,
        )
        _rows, serialized = self.serialized([self.article(["a"], vocab)], vocab)
        meta = self.meta_for(serialized, vocab)
        meta["output_side_special_mask"] = True
        self.assertCode("OUTPUT_SIDE_SPECIAL_MASK_FORBIDDEN", self.dp.validate_raw_meta, meta)
        _record(special_guard_cases=len(cases) + 11)

    def test_05_malformed_offsets_lengths_flags_and_cross_pack(self) -> None:
        vocab = self.make_vocab(("a", "b"))
        articles_a = [self.article(["a"] * 7, vocab), self.article(["b"], vocab)]
        articles_b = [self.article(["b"] * 2, vocab)]
        rows_a, serialized_a = self.serialized(articles_a, vocab)
        _rows_b, serialized_b = self.serialized(articles_b, vocab)
        parsed, _stats = self.dp.parse_serialized_split(
            serialized_a, 8, len(vocab), serialized_a.stats
        )
        self.assertEqual(parsed, rows_a)

        def with_offsets(values):
            return self.dp.SerializedSplit(
                serialized_a.tokens,
                struct.pack("<" + "Q" * len(values), *values),
                serialized_a.lengths, serialized_a.flags, serialized_a.stats,
            )

        offset_count = len(serialized_a.offsets) // 8
        good_offsets = list(struct.unpack("<" + "Q" * offset_count, serialized_a.offsets))
        bad_first = [1] + good_offsets[1:]
        self.assertCode(
            "OFFSET_TOKEN_COUNT_MISMATCH", self.dp.parse_serialized_split,
            with_offsets(bad_first), 8, len(vocab),
        )
        nonstrict = list(good_offsets)
        nonstrict[1] = 0
        self.assertCode(
            "OFFSETS_NOT_STRICTLY_INCREASING", self.dp.parse_serialized_split,
            with_offsets(nonstrict), 8, len(vocab),
        )
        bad_final = list(good_offsets)
        bad_final[-1] += 1
        self.assertCode(
            "OFFSET_TOKEN_COUNT_MISMATCH", self.dp.parse_serialized_split,
            with_offsets(bad_final), 8, len(vocab),
        )
        overflow = [0, self.dp.MAX_SPLIT_TOKENS + 1] + good_offsets[2:]
        self.assertCode(
            "SPLIT_TOKEN_COUNT_OVERFLOW", self.dp.parse_serialized_split,
            with_offsets(overflow), 8, len(vocab),
        )
        lengths = list(struct.unpack("<" + "i" * (len(serialized_a.lengths) // 4), serialized_a.lengths))
        lengths[0] += 1
        bad_lengths = self.dp.SerializedSplit(
            serialized_a.tokens, serialized_a.offsets,
            struct.pack("<" + "i" * len(lengths), *lengths),
            serialized_a.flags, serialized_a.stats,
        )
        self.assertCode(
            "LENGTH_OFFSET_MISMATCH", self.dp.parse_serialized_split,
            bad_lengths, 8, len(vocab),
        )
        flags = bytearray(serialized_a.flags)
        flags[0] = 4
        bad_flags = self.dp.SerializedSplit(
            serialized_a.tokens, serialized_a.offsets, serialized_a.lengths,
            bytes(flags), serialized_a.stats,
        )
        self.assertCode(
            "FLAGS_OUT_OF_RANGE", self.dp.parse_serialized_split,
            bad_flags, 8, len(vocab),
        )
        flags[0] = 0
        missing_start = self.dp.SerializedSplit(
            serialized_a.tokens, serialized_a.offsets, serialized_a.lengths,
            bytes(flags), serialized_a.stats,
        )
        self.assertCode(
            "ARTICLE_START_MISSING", self.dp.parse_serialized_split,
            missing_start, 8, len(vocab),
        )
        self.assertCode(
            "SERIALIZED_STATS_MISMATCH", self.dp.parse_serialized_split,
            serialized_a, 8, len(vocab), serialized_b.stats,
        )
        mixed = self.dp.SerializedSplit(
            serialized_b.tokens, serialized_a.offsets,
            serialized_a.lengths, serialized_a.flags, serialized_a.stats,
        )
        self.assertCode(
            "OFFSET_TOKEN_COUNT_MISMATCH", self.dp.parse_serialized_split,
            mixed, 8, len(vocab),
        )
        padded = self.dp.SerializedSplit(
            serialized_a.tokens + b"\x00\x00", serialized_a.offsets,
            serialized_a.lengths, serialized_a.flags, serialized_a.stats,
        )
        self.assertCode(
            "OFFSET_TOKEN_COUNT_MISMATCH", self.dp.parse_serialized_split,
            padded, 8, len(vocab),
        )
        _record(malformed_cases=10)

    def test_06_meta_and_real_decision_cross_rejection(self) -> None:
        vocab = self.make_vocab(("a", "-", "."))
        _rows, serialized = self.serialized([self.article(["a"] * 7, vocab)], vocab)
        meta = self.meta_for(serialized, vocab)
        self.dp.validate_raw_meta(meta)
        for field in ("k_max", "option_roles", "decide_id"):
            changed = copy.deepcopy(meta)
            changed[field] = 8 if field == "k_max" else {}
            self.assertCode("DECISION_FIELD_IN_RAW_META", self.dp.validate_raw_meta, changed)
        with self.assertRaises(ValueError) as caught:
            self.fmt.validate_metadata(meta, vocab)
        self.assertIn("k_max", str(caught.exception))
        decision_meta = self.fmt.build_metadata({"max_seq_len": 8}, vocab)
        self.assertTrue(self.fmt.validate_metadata(decision_meta, vocab))
        self.assertCode("DECISION_FIELD_IN_RAW_META", self.dp.validate_raw_meta, decision_meta)

        wrong_identity = copy.deepcopy(meta)
        wrong_identity["data_class"] = "pmc-derived"
        wrong_identity["vocab_size"] = self.dp.ACCEPTED_VOCAB_SIZE
        wrong_identity["tokenizer_identity"]["identity_class"] = "accepted-candidate"
        self.assertCode(
            "ACCEPTED_TOKENIZER_IDENTITY_MISMATCH", self.dp.validate_raw_meta, wrong_identity
        )
        real_meta = copy.deepcopy(meta)
        real_meta["data_class"] = "pmc-derived"
        real_meta["vocab_size"] = self.dp.ACCEPTED_VOCAB_SIZE
        real_meta["tokenizer_identity"] = dict(self.dp.ACCEPTED_TOKENIZER_IDENTITY)
        real_meta["tokenizer_identity"]["identity_class"] = "accepted-candidate"
        real_meta["tokenizer_identity"]["apply_rule"] = self.dp.APPLY_RULE
        real_meta["splits"] = {}
        for name, count in self.dp.EXPECTED_SPLIT_ARTICLES.items():
            stats = copy.deepcopy(serialized.stats)
            stats["articles"] = count
            real_meta["splits"][name] = stats
        self.dp.validate_raw_meta(real_meta)
        self.assertCode(
            "REAL_PACK_EXECUTION_HELD", self.dp.require_synthetic_execution, real_meta
        )
        real_meta["splits"]["train"]["articles"] -= 1
        self.assertCode(
            "REAL_SPLIT_ARTICLE_COUNT_MISMATCH", self.dp.validate_raw_meta, real_meta
        )
        _record(decision_cross_rejection_cases=5, real_split_guard_cases=3)

    def write_pack(self, root: Path, meta: dict, serialized, split_name: str = "syn_a") -> None:
        root.mkdir(mode=0o700)
        os.chmod(root, 0o700)
        meta_bytes = (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode("utf-8")
        self.dp.write_oexcl(root / "meta.json", meta_bytes)
        for suffix in ("tokens", "offsets", "lengths", "flags"):
            self.dp.write_oexcl(
                root / f"{split_name}_{suffix}.bin", getattr(serialized, suffix)
            )

    def test_07_file_set_modes_hashes_and_oexcl(self) -> None:
        vocab = self.make_vocab(("a",))
        _rows, serialized = self.serialized([self.article(["a"] * 7, vocab)], vocab)
        meta = self.meta_for(serialized, vocab)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "pack"
            self.write_pack(root, meta, serialized)
            loaded_meta, loaded = self.dp.load_pack(root)
            self.assertEqual(loaded_meta, meta)
            self.assertEqual(loaded["syn_a"].tokens, serialized.tokens)

            extra = base / "extra"
            self.write_pack(extra, meta, serialized)
            self.dp.write_oexcl(extra / "syn_a_target.bin", b"")
            self.assertCode("PACK_FILE_SET_MISMATCH", self.dp.load_pack, extra)

            missing = base / "missing"
            self.write_pack(missing, meta, serialized)
            os.unlink(missing / "syn_a_flags.bin")
            self.assertCode("PACK_FILE_SET_MISMATCH", self.dp.load_pack, missing)

            wrong_mode = base / "wrong-mode"
            self.write_pack(wrong_mode, meta, serialized)
            os.chmod(wrong_mode / "syn_a_tokens.bin", 0o644)
            self.assertCode("PRIVATE_FILE_MODE_MISMATCH", self.dp.load_pack, wrong_mode)

            wrong_root = base / "wrong-root"
            self.write_pack(wrong_root, meta, serialized)
            os.chmod(wrong_root, 0o755)
            self.assertCode("PACK_ROOT_MODE_OR_TYPE_MISMATCH", self.dp.load_pack, wrong_root)

            tampered = base / "tampered"
            self.write_pack(tampered, meta, serialized)
            path = tampered / "syn_a_tokens.bin"
            data = bytearray(path.read_bytes())
            data[0] ^= 1
            path.write_bytes(data)
            os.chmod(path, 0o600)
            self.assertCode("BINARY_SHA256_MISMATCH", self.dp.load_pack, tampered)

            linked = base / "linked"
            self.write_pack(linked, meta, serialized)
            target = linked / "syn_a_flags.bin"
            target.unlink()
            target.symlink_to(linked / "syn_a_lengths.bin")
            self.assertCode("PACK_ENTRY_TYPE_MISMATCH", self.dp.load_pack, linked)

            absent_meta = base / "absent-meta"
            absent_meta.mkdir(mode=0o700)
            self.assertCode("PRIVATE_FILE_READ_FAILED", self.dp.load_pack, absent_meta)

            output = base / "record.json"
            self.dp.write_oexcl(output, b"first")
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                self.dp.write_oexcl(output, b"second")
            self.assertEqual(output.read_bytes(), b"first")
            os.chmod(base, 0o755)
            self.assertCode("PRIVATE_DIR_MODE_MISMATCH", self.dp.require_private_dir, base)
        _record(file_guard_cases=10)

    def test_07b_root_and_size_guards(self) -> None:
        vocab = self.make_vocab(("a",))
        _rows, serialized = self.serialized([self.article(["a"] * 7, vocab)], vocab)
        meta = self.meta_for(serialized, vocab)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            self.assertCode(
                "PACK_ROOT_UNREADABLE", self.dp.load_pack, base / "missing-root"
            )
            root = base / "pack"
            self.write_pack(root, meta, serialized)
            link = base / "pack-link"
            link.symlink_to(root, target_is_directory=True)
            self.assertCode("PACK_ROOT_MODE_OR_TYPE_MISMATCH", self.dp.load_pack, link)
            path = root / "syn_a_tokens.bin"
            with path.open("ab") as handle:
                handle.write(b"\x00")
            os.chmod(path, 0o600)
            self.assertCode("PRIVATE_FILE_SIZE_MISMATCH", self.dp.load_pack, root)

    def test_08_corpus_token_weighted_metric(self) -> None:
        metric = self.dp.TokenWeightedNLL()
        metric.add_batch(1.0, 1, 2)
        metric.add_batch(8.0, 3, 4)
        result = metric.finalize()
        self.assertEqual(result["cross_entropy_sum"], 9.0)
        self.assertEqual(result["predicted_positions"], 4)
        self.assertEqual(result["ignored_boundary_positions"], 6)
        self.assertEqual(result["val_lm_nll"], 2.25)
        self.assertEqual(result["perplexity"], math.exp(2.25))
        self.assertEqual(result["split_name"], "val")
        self.assertCode("METRIC_SPLIT_NOT_VAL", metric.finalize, split_name="test")
        mean_of_batch_means = (1.0 + 8.0 / 3.0) / 2.0
        self.assertNotEqual(result["val_lm_nll"], mean_of_batch_means)
        repeat = self.dp.TokenWeightedNLL()
        repeat.add_batch(1.0, 1, 2)
        repeat.add_batch(8.0, 3, 4)
        self.assertEqual(repeat.finalize(), result)
        self.assertCode("CE_WITHOUT_PREDICTED_POSITIONS", metric.add_batch, 1.0, 0, 0)
        self.assertCode("INVALID_CE_SUM", metric.add_batch, float("nan"), 1, 0)
        self.assertCode("INVALID_CE_SUM", metric.add_batch, -1.0, 1, 0)
        self.assertCode("INVALID_CE_SUM", metric.add_batch, 1, 1, 0)
        empty = self.dp.TokenWeightedNLL()
        self.assertCode("NO_PREDICTED_POSITIONS", empty.finalize)
        _record(
            metric_numerator=result["cross_entropy_sum"],
            metric_predicted_positions=result["predicted_positions"],
            metric_ignored_boundary_positions=result["ignored_boundary_positions"],
            metric_val_lm_nll=result["val_lm_nll"],
            metric_perplexity=result["perplexity"],
        )

    def test_09_fixture_input_output_hashes_and_repeat(self) -> None:
        vocab = self.make_vocab(("a", "b", "x\x01"))
        fixture = {
            "articles": (("a",) * 7, ("b", "y"), ("x",)),
            "max_seq_len": 8,
            "vocab": vocab,
        }
        fixture_sha = _sha(_canonical(fixture))
        input_sha = _sha(_vocab_bytes(vocab))
        articles = [
            self.article(list(base_tokens), vocab)
            for base_tokens in fixture["articles"]
        ]
        rows, serialized = self.serialized(articles, vocab)
        parsed, stats = self.dp.parse_serialized_split(
            serialized, 8, len(vocab), serialized.stats
        )
        self.assertEqual(parsed, rows)
        articles_repeat = [
            self.article(list(base_tokens), vocab)
            for base_tokens in fixture["articles"]
        ]
        rows_repeat, serialized_repeat = self.serialized(articles_repeat, vocab)
        repeat_ok = rows_repeat == rows and serialized_repeat == serialized
        self.assertTrue(repeat_ok)
        _record(
            fixture_sha256=fixture_sha,
            input_sha256=input_sha,
            output_tokens_sha256=stats["files"]["tokens"]["sha256"],
            output_offsets_sha256=stats["files"]["offsets"]["sha256"],
            output_lengths_sha256=stats["files"]["lengths"]["sha256"],
            output_flags_sha256=stats["files"]["flags"]["sha256"],
            roundtrip_rows=stats["rows"],
            roundtrip_articles=stats["articles"],
            predicted_positions=stats["predicted_positions"],
            row_final_ignored=stats["row_final_ignored"],
            nonfinal_row_boundary_ignored=stats["nonfinal_row_boundary_ignored"],
            nonfirst_row_context_ignored=stats["nonfirst_row_context_ignored"],
            unk_count=stats["unk_count"],
            deterministic_repeat=repeat_ok,
        )


    def test_10_loader_capacity_parser_and_bool_guards(self) -> None:
        vocab = self.make_vocab(("a", "b", "c", "d", "e", "f"))
        size = len(vocab)
        a = vocab["a"]
        b = vocab["b"]
        mid = self.dp.RawRow((a,) * 8, 0, 0, 0, 8, 0)
        self.assertCode("PAYLOAD_CAPACITY_EXCEEDED", self.dp._validate_row, mid, 8, size)
        first = self.dp.RawRow((self.dp.BOS_ID, a, a, a), 1, 0, 0, 3, 0)
        second = self.dp.RawRow((b, b, b, b, self.dp.EOS_ID), 2, 0, 1, 4, 0)
        self.assertCode(
            "NONFINAL_PAYLOAD_CAPACITY_MISMATCH",
            self.dp.validate_rows, [first, second], 8, size,
        )
        valid = self.manual_row((self.dp.BOS_ID, a, self.dp.EOS_ID), 3)
        bad_payload_type = self.dp.RawRow(valid.tokens, 3, 0, 0, True, 0)
        self.assertCode(
            "INVALID_PAYLOAD_TOKENS", self.dp.validate_rows, [bad_payload_type], 8, size
        )
        bad_unk_type = self.dp.RawRow(valid.tokens, 3, 0, 0, 1, True)
        self.assertCode(
            "INVALID_UNK_COUNT", self.dp.validate_rows, [bad_unk_type], 8, size
        )
        _rows, serialized = self.serialized([self.article(["a"] * 7, vocab)], vocab)
        self.assertCode(
            "INVALID_MAX_SEQ_LEN", self.dp.parse_serialized_split, serialized, None, size
        )
        self.assertCode(
            "INVALID_VOCAB_SIZE", self.dp.parse_serialized_split, serialized, 8, True
        )
        self.assertCode(
            "VOCAB_SIZE_OUT_OF_RANGE", self.dp.parse_serialized_split, serialized, 8, 4
        )
        meta = self.meta_for(serialized, vocab)
        meta["special_ids"]["pad_id"] = False
        self.assertCode("INVALID_PAD_ID", self.dp.validate_raw_meta, meta)
        meta = self.meta_for(serialized, vocab)
        meta["segmentation"]["payload_capacity"] = True
        self.assertCode(
            "INVALID_SEGMENTATION_PAYLOAD_CAPACITY", self.dp.validate_raw_meta, meta
        )
        identity = self.synthetic_identity(vocab)
        identity["identity_class"] = "accepted-candidate"
        self.assertCode(
            "IDENTITY_CLASS_CONFLICT", self.dp.make_raw_meta,
            "synthetic-fixture", "synthetic-fixture", identity, size, 8,
            {"syn_a": copy.deepcopy(serialized.stats)},
        )
        identity = self.synthetic_identity(vocab)
        identity["apply_rule"] = "wrong"
        self.assertCode(
            "APPLY_RULE_MISMATCH", self.dp.make_raw_meta,
            "synthetic-fixture", "synthetic-fixture", identity, size, 8,
            {"syn_a": copy.deepcopy(serialized.stats)},
        )
        self.assertCode("INVALID_JSON_CONSTANT", self.dp.parse_json_bytes, b'{"x":NaN}')
        self.assertCode("DUPLICATE_JSON_KEY", self.dp.parse_json_bytes, b'{"x":1,"x":2}')

    def test_11_build_count_caps_and_wrapper_identity(self) -> None:
        vocab = self.make_vocab(("a", "b"))
        size = len(vocab)
        articles = [self.article(["a"] * 7, vocab), self.article(["b"], vocab)]
        rows = self.dp.build_rows(articles, 8, size, expected_articles=2)
        self.assertEqual(self.dp.row_statistics(rows)["articles"], 2)
        self.assertCode(
            "REAL_SPLIT_ARTICLE_COUNT_MISMATCH", self.dp.build_rows,
            articles, 8, size, expected_articles=3,
        )
        self.assertEqual(self.dp.expected_split_article_count("train"), 62123)
        self.assertEqual(self.dp.expected_split_article_count("val"), 7836)
        self.assertEqual(self.dp.expected_split_article_count("test"), 7853)
        self.assertCode("UNKNOWN_REAL_SPLIT", self.dp.expected_split_article_count, "syn")
        old_rows = self.dp.MAX_SPLIT_ROWS
        self.dp.MAX_SPLIT_ROWS = 1
        try:
            self.assertCode("BUILD_CAP_EXCEEDED", self.dp.build_rows, articles, 8, size)
        finally:
            self.dp.MAX_SPLIT_ROWS = old_rows
        old_tokens = self.dp.MAX_SPLIT_TOKENS
        self.dp.MAX_SPLIT_TOKENS = 2
        try:
            self.assertCode("BUILD_CAP_EXCEEDED", self.dp.build_rows, articles[:1], 8, size)
        finally:
            self.dp.MAX_SPLIT_TOKENS = old_tokens
        rows, _serialized = self.serialized(articles[:1], vocab)
        old_binary = self.dp.MAX_BINARY_BYTES
        self.dp.MAX_BINARY_BYTES = 1
        try:
            self.assertCode("BINARY_BYTES_EXCEEDED", self.dp.serialize_rows, rows, 8, size)
        finally:
            self.dp.MAX_BINARY_BYTES = old_binary

        source_sha = self.dp.ACCEPTED_TOKENIZER_IDENTITY["arm2_subword_sha256"]
        vocab_sha = _sha(_vocab_bytes(vocab))
        self.assertCode(
            "PINNED_TOKENIZER_SOURCE_MISMATCH", self.dp.BoundedSubwordTokenizer,
            self.a2.SubwordTokenizer(vocab), 2,
            vocab_sha256=vocab_sha, tokenizer_source_sha256="0" * 64,
        )
        self.assertCode(
            "TOKENIZER_VOCAB_SHA256_MISMATCH", self.dp.BoundedSubwordTokenizer,
            self.a2.SubwordTokenizer(vocab), 2,
            vocab_sha256="0" * 64, tokenizer_source_sha256=source_sha,
        )
        bad_vocab = dict(vocab)
        bad_vocab["[UNK]"] = 99
        self.assertCode(
            "TOKENIZER_SPECIAL_ID_MISMATCH", self.dp.BoundedSubwordTokenizer,
            self.a2.SubwordTokenizer(bad_vocab), 2,
            vocab_sha256=_sha(_vocab_bytes(bad_vocab)), tokenizer_source_sha256=source_sha,
        )

    def test_12_metric_binding_and_overflow(self) -> None:
        vocab = self.make_vocab(("a",))
        _rows, serialized = self.serialized([self.article(["a"] * 7, vocab)], vocab)
        stats = serialized.stats
        metric = self.dp.TokenWeightedNLL()
        metric.add_batch(1.0, stats["predicted_positions"], stats["row_final_ignored"])
        result = metric.finalize(expected_stats=stats)
        self.assertEqual(result["split_name"], "val")
        self.assertEqual(result["predicted_positions"], stats["predicted_positions"])
        self.assertCode("INVALID_EXPECTED_STATS", metric.finalize, expected_stats=[])
        wrong_ignored = self.dp.TokenWeightedNLL()
        wrong_ignored.add_batch(
            1.0, stats["predicted_positions"], stats["row_final_ignored"] + 1
        )
        self.assertCode(
            "METRIC_IGNORED_COUNT_MISMATCH", wrong_ignored.finalize, expected_stats=stats
        )
        wrong_predicted = self.dp.TokenWeightedNLL()
        wrong_predicted.add_batch(
            1.0, stats["predicted_positions"] - 1, stats["row_final_ignored"]
        )
        self.assertCode(
            "METRIC_PREDICTED_COUNT_MISMATCH", wrong_predicted.finalize, expected_stats=stats
        )
        overflow = self.dp.TokenWeightedNLL()
        overflow.add_batch(1000.0, 1, 0)
        self.assertCode("PERPLEXITY_OVERFLOW", overflow.finalize)
        numerator = self.dp.TokenWeightedNLL()
        numerator.add_batch(1e308, 1, 0)
        self.assertCode("METRIC_NUMERATOR_OVERFLOW", numerator.add_batch, 1e308, 1, 0)


    def test_13_streaming_and_article_sequence_guards(self) -> None:
        vocab = self.make_vocab(("a", "ab", "ab\x01", "b\x01", "c", "x\x01"))
        reference, bounded = self.pair(vocab, max_entries=1)
        text = "ab cb x y zz"
        reference_ids = reference.encode_text(text, self.fmt)
        bounded_article = self.dp.encode_text(text, bounded, self.fmt, len(vocab))
        reference_article = self.dp.encode_text(text, reference, self.fmt, len(vocab))
        self.assertEqual(bounded_article.payload_ids, tuple(reference_ids))
        self.assertEqual(reference_article.payload_ids, tuple(reference_ids))
        self.assertEqual(bounded_article.unk_positions, reference_article.unk_positions)
        self.assertGreater(bounded.cache.evictions, 0)
        self.assertLessEqual(len(bounded.cache), 1)
        _reference2, bounded2 = self.pair(vocab, max_entries=1)
        repeat = self.dp.encode_text(text, bounded2, self.fmt, len(vocab))
        self.assertEqual(repeat, bounded_article)

        simple_vocab = self.make_vocab(("a", "b"))
        size = len(simple_vocab)
        a = simple_vocab["a"]
        start = self.dp.RawRow(
            (self.dp.BOS_ID,) + (a,) * 6, 1, 0, 0, 6, 0
        )
        self.assertCode(
            "ARTICLE_END_MISSING", self.dp.validate_rows, [start], 8, size
        )
        nested = self.dp.RawRow(
            (self.dp.BOS_ID,) + (a,) * 6, 1, 0, 1, 6, 0
        )
        self.assertCode(
            "NESTED_ARTICLE_START", self.dp.validate_rows, [start, nested], 8, size
        )
        wrong_order = self.dp.RawRow(
            (self.dp.BOS_ID, a, self.dp.EOS_ID), 3, 1, 0, 1, 0
        )
        self.assertCode(
            "ARTICLE_ROW_ORDER_MISMATCH", self.dp.validate_rows, [wrong_order], 8, size
        )
        wrong_payload_count = self.dp.RawRow(
            (self.dp.BOS_ID, a, self.dp.EOS_ID), 3, 0, 0, 2, 0
        )
        self.assertCode(
            "PAYLOAD_COUNT_MISMATCH", self.dp.validate_rows, [wrong_payload_count], 8, size
        )
        empty_tokens = self.dp.RawRow((), 0, 0, 0, 0, 0)
        self.assertCode(
            "ROW_LENGTH_OUT_OF_RANGE", self.dp.validate_rows, [empty_tokens], 8, size
        )
        too_long = self.dp.RawRow(
            (self.dp.BOS_ID, a, a, self.dp.EOS_ID), 3, 0, 0, 2, 0
        )
        self.assertCode(
            "ROW_LENGTH_OUT_OF_RANGE", self.dp.validate_rows, [too_long], 3, size
        )
        out_of_vocab = self.dp.RawRow(
            (self.dp.BOS_ID, size, self.dp.EOS_ID), 3, 0, 0, 1, 0
        )
        self.assertCode(
            "ROW_TOKEN_ID_OUT_OF_RANGE", self.dp.validate_rows, [out_of_vocab], 8, size
        )

    def test_14_meta_and_byte_mutation_matrix(self) -> None:
        vocab = self.make_vocab(("a", "b"))
        size = len(vocab)
        _rows, serialized = self.serialized([self.article(["a"] * 7, vocab)], vocab)
        meta = self.meta_for(serialized, vocab)
        mutations = []
        changed = copy.deepcopy(meta)
        changed["schema"] = "wrong"
        mutations.append(("RAW_SCHEMA_OR_INTERFACE_MISMATCH", changed))
        changed = copy.deepcopy(meta)
        changed["extra"] = 1
        mutations.append(("INVALID_RAW_META_KEYS", changed))
        changed = copy.deepcopy(meta)
        changed["special_ids"]["pad_id"] = 5
        mutations.append(("SPECIAL_ID_MAPPING_MISMATCH", changed))
        changed = copy.deepcopy(meta)
        changed["payload_capacity"] += 1
        mutations.append(("PAYLOAD_CAPACITY_MISMATCH", changed))
        changed = copy.deepcopy(meta)
        changed["segmentation"]["name"] = "wrong"
        mutations.append(("SEGMENTATION_RULE_MISMATCH", changed))
        changed = copy.deepcopy(meta)
        changed["tokenizer_identity"]["identity_class"] = "accepted-candidate"
        mutations.append(("SYNTHETIC_IDENTITY_CLASS_MISMATCH", changed))
        changed = copy.deepcopy(meta)
        changed["splits"] = {}
        mutations.append(("INVALID_SPLITS", changed))
        changed = copy.deepcopy(meta)
        changed["splits"] = {"Bad-Name": copy.deepcopy(serialized.stats)}
        mutations.append(("INVALID_SPLIT_NAME", changed))
        for code, changed in mutations:
            self.assertCode(code, self.dp.validate_raw_meta, changed)

        accepted = copy.deepcopy(meta)
        accepted["data_class"] = "pmc-derived"
        accepted["vocab_size"] = self.dp.ACCEPTED_VOCAB_SIZE - 1
        accepted["tokenizer_identity"] = dict(self.dp.ACCEPTED_TOKENIZER_IDENTITY)
        accepted["tokenizer_identity"]["identity_class"] = "accepted-candidate"
        accepted["tokenizer_identity"]["apply_rule"] = self.dp.APPLY_RULE
        self.assertCode("ACCEPTED_VOCAB_SIZE_MISMATCH", self.dp.validate_raw_meta, accepted)
        accepted["vocab_size"] = self.dp.ACCEPTED_VOCAB_SIZE
        self.assertCode("REAL_SPLIT_SET_MISMATCH", self.dp.validate_raw_meta, accepted)

        self.assertCode(
            "INVALID_TOKENS_BYTE_SIZE", self.dp.parse_serialized_split,
            self.dp.SerializedSplit(b"\x00", serialized.offsets, serialized.lengths, serialized.flags, serialized.stats),
            8, size,
        )
        self.assertCode(
            "INVALID_OFFSETS_BYTE_SIZE", self.dp.parse_serialized_split,
            self.dp.SerializedSplit(serialized.tokens, b"\x00", serialized.lengths, serialized.flags, serialized.stats),
            8, size,
        )
        self.assertCode(
            "OFFSET_LENGTH_FLAG_COUNT_MISMATCH", self.dp.parse_serialized_split,
            self.dp.SerializedSplit(serialized.tokens, serialized.offsets, serialized.lengths, b"", serialized.stats),
            8, size,
        )
        self.assertCode(
            "META_BYTES_EXCEEDED", self.dp.parse_json_bytes,
            b" " * (self.dp.MAX_META_BYTES + 1),
        )
        old_cap = self.dp.MAX_BINARY_BYTES
        self.dp.MAX_BINARY_BYTES = 1
        try:
            self.assertCode(
                "BINARY_BYTES_EXCEEDED", self.dp.parse_serialized_split,
                serialized, 8, size,
            )
        finally:
            self.dp.MAX_BINARY_BYTES = old_cap

    def test_15_base_token_guard_matrix(self) -> None:
        vocab = self.make_vocab(("a",))
        _reference, bounded = self.pair(vocab)
        for spelling in sorted(self.dp.SPECIAL_SPELLINGS):
            self.assertCode(
                "SPECIAL_SPELLING_AS_BASE_TOKEN", self.dp.encode_base_tokens,
                [spelling], bounded, len(vocab),
            )
        for char in ("\x00", "\x01", "\x1f", "\u2581", "\n", "\r"):
            self.assertCode(
                "FORBIDDEN_BASE_TOKEN_CHARACTER", self.dp.encode_base_tokens,
                ["a" + char], bounded, len(vocab),
            )


    def test_16_runner_contract_guards(self) -> None:
        runner = self.runner
        self.assertEqual(runner._error_code(SystemExit(2)), "INVALID_ARGV")
        identity = runner._argv_identity((
            "--out", "/tmp/result.json", "--expected-argv-sha256", "abc",
            "--wall-cap-seconds", "600",
        ))
        self.assertEqual(identity, ["--out", "/tmp/result.json", "--wall-cap-seconds", "600"])
        self.assertRunnerCode("INVALID_ARGV", runner._argv_identity, ["--expected-argv-sha256"])
        self.assertRunnerCode(
            "INVALID_ARGV_HASH_ARGUMENT", runner._argv_identity, ["--out", "x"]
        )
        self.assertRunnerCode(
            "INVALID_ARGV_HASH_ARGUMENT", runner._argv_identity,
            ["--expected-argv-sha256", "a", "--expected-argv-sha256", "b"],
        )
        runner._assert_aggregate({
            "schema": runner.RESULT_SCHEMA, "aggregate_only": True,
            "unk_count": 1, "metric_val_lm_nll": 1.0,
        })
        aggregate_cases = (
            ("AGGREGATE_LIST_FORBIDDEN", {"evidence": []}),
            ("NON_AGGREGATE_STRING", {"status": "raw token"}),
            ("NON_AGGREGATE_KEY", {"pmcid": 1}),
            ("AGGREGATE_INT_TYPE_MISMATCH", {"unk_count": True}),
            ("AGGREGATE_FLOAT_TYPE_MISMATCH", {"metric_val_lm_nll": 1}),
            ("AGGREGATE_BOOL_TYPE_MISMATCH", {"aggregate_only": 1}),
        )
        for code, value in aggregate_cases:
            self.assertRunnerCode(code, runner._assert_aggregate, value)
        deep = {"evidence": {}}
        cursor = deep
        for _ in range(14):
            cursor["evidence"] = {"evidence": {}}
            cursor = cursor["evidence"]
        self.assertRunnerCode("AGGREGATE_DEPTH_EXCEEDED", runner._assert_aggregate, deep)

        self.assertEqual(runner._scope_bytes("8G"), 8589934592)
        self.assertEqual(runner._scope_bytes("2G"), 2147483648)
        self.assertRunnerCode("SCOPE_ENV_MISMATCH", runner._scope_bytes, "8GB")
        keys = ("M5_BG_MEM_MAX", "M5_BG_SWAP_MAX", "RAWLM_WALL_CAP_SECONDS")
        old_env = {key: os.environ.get(key) for key in keys}
        try:
            os.environ["M5_BG_MEM_MAX"] = "8G"
            os.environ["M5_BG_SWAP_MAX"] = "2G"
            os.environ["RAWLM_WALL_CAP_SECONDS"] = "600"
            args = types.SimpleNamespace(
                memory_max_bytes=8589934592, swap_max_bytes=2147483648,
                wall_cap_seconds=600, scope_env_verified=False,
            )
            runner._validate_cap_arguments(args)
            self.assertTrue(args.scope_env_verified)
            bad_memory = types.SimpleNamespace(
                memory_max_bytes=1, swap_max_bytes=2147483648, wall_cap_seconds=600
            )
            self.assertRunnerCode(
                "MEMORY_SCOPE_ARG_MISMATCH", runner._validate_cap_arguments, bad_memory
            )
            bad_swap = types.SimpleNamespace(
                memory_max_bytes=8589934592, swap_max_bytes=1, wall_cap_seconds=600
            )
            self.assertRunnerCode(
                "SWAP_SCOPE_ARG_MISMATCH", runner._validate_cap_arguments, bad_swap
            )
            bad_wall = types.SimpleNamespace(
                memory_max_bytes=8589934592, swap_max_bytes=2147483648, wall_cap_seconds=0
            )
            self.assertRunnerCode(
                "INVALID_CAP_VALUES", runner._validate_cap_arguments, bad_wall
            )
            os.environ["RAWLM_WALL_CAP_SECONDS"] = "601"
            wrong_wall = types.SimpleNamespace(
                memory_max_bytes=8589934592, swap_max_bytes=2147483648, wall_cap_seconds=600
            )
            self.assertRunnerCode(
                "WALL_SCOPE_ARG_MISMATCH", runner._validate_cap_arguments, wrong_wall
            )
        finally:
            for key, value in old_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            out = base / "result.json"
            runner._require_output_parent(out)
            out.write_bytes(b"")
            self.assertRunnerCode("OUTPUT_PATH_EXISTS", runner._require_output_parent, out)
            out.unlink()
            os.chmod(base, 0o755)
            self.assertRunnerCode(
                "OUTPUT_PARENT_MODE_MISMATCH", runner._require_output_parent, out
            )
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            actual = base / "actual"
            actual.mkdir(mode=0o700)
            os.chmod(actual, 0o700)
            link = base / "link"
            link.symlink_to(actual, target_is_directory=True)
            self.assertRunnerCode(
                "OUTPUT_PARENT_SYMLINK", runner._require_output_parent, link / "result.json"
            )
        self.assertRunnerCode(
            "INVALID_OUTPUT_PATH", runner._require_output_parent, Path("relative.json")
        )


def run_suite(deadline: float | None = None) -> tuple[dict, dict]:
    """Run the configured suite and stop scheduling tests at the deadline."""
    global EVIDENCE
    EVIDENCE = {}
    import io

    class DeadlineResult(unittest.TextTestResult):
        def _check_deadline(self) -> None:
            if deadline is not None and time.monotonic() >= deadline:
                self.stop()

        def startTest(self, test) -> None:
            super().startTest(test)
            self._check_deadline()

        def addSuccess(self, test) -> None:
            super().addSuccess(test)
            self._check_deadline()

        def addFailure(self, test, err) -> None:
            super().addFailure(test, err)
            self._check_deadline()

        def addError(self, test, err) -> None:
            super().addError(test, err)
            self._check_deadline()

        def addSkip(self, test, reason) -> None:
            super().addSkip(test, reason)
            self._check_deadline()

    suite = unittest.TestLoader().loadTestsFromTestCase(SyntheticDataPathTests)
    result = unittest.TextTestRunner(
        stream=io.StringIO(), verbosity=0, resultclass=DeadlineResult
    ).run(suite)
    deadline_exceeded = bool(
        deadline is not None and (result.shouldStop or time.monotonic() >= deadline)
    )
    summary = {
        "status": "PASS" if result.wasSuccessful() else "FAIL",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "deadline_exceeded": deadline_exceeded,
    }
    if not result.wasSuccessful():
        summary["error_code"] = "SYNTHETIC_TEST_FAILURE"
    return summary, dict(EVIDENCE)
