#!/usr/bin/env python3
"""Synthetic-only raw-LM data path under lead ruling 5a96772b.

This module implements no model, trainer, checkpoint writer, or real-corpus
reader. Its pack functions operate on caller-supplied synthetic rows or bytes.
Execution requires a separate exact-SHA lead GO.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from typing import Iterable, Iterator

PACK_SCHEMA = "pod-oov-stage1-rawlm-pack-v1"
MODEL_INTERFACE = "MODEL_INTERFACE_RAWLM_V1"
SEGMENTATION_NAME = "contiguous-nonoverlapping-c-t-minus-2-v1"
APPLY_RULE = "arm2-greedy-longest-match-v1"

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
REJECTED_DECIDE_ID = 4
FLAG_ARTICLE_START = 1
FLAG_ARTICLE_END = 2
FLAG_MASK = FLAG_ARTICLE_START | FLAG_ARTICLE_END

MAX_SEQ_LEN = 65535
MAX_VOCAB_SIZE = 65536
INT32_MAX = (1 << 31) - 1
MAX_META_BYTES = 1024 * 1024
MAX_BINARY_BYTES = 256 * 1024 * 1024
MAX_SPLIT_TOKENS = MAX_BINARY_BYTES // 2  # Below INT32_MAX after the byte cap.
MAX_SPLIT_ROWS = MAX_BINARY_BYTES // 8 - 1
EXPECTED_SPLIT_ARTICLES = {"train": 62123, "val": 7836, "test": 7853}
ACCEPTED_VOCAB_SIZE = 16374
ACCEPTED_TOKENIZER_IDENTITY = {
    "format_sha256": "f043c57c35a1433f4a6386d6f337deb346d8505bc0330ed07b052d197ff11a9e",
    "arm2_subword_sha256": "f9aa106ebb23b66cb34ee7ae946037aadd1290b01448ef5393bac27d5f1e16e5",
    "vocab_sha256": "fb4e0399e85d833d01b53d5d59fb107fedb8e49a6b1b33704929082e6557c565",
    "model_sha256": "c19c4e267797011dce19ad730163c2dea8e62e9925f771a88c4c5fd8a3c23be3",
    "piece_sequence_sha256": "d4bfdc1871cdd19a61a9f543744ea2076276358b5b3d8ac32b259a4c9d60316f",
    "role_image_sha256": "eb51a67e19e3eea9a2c5d6075681d6b562679609dbd228ffcc8b54553c24c207",
}
FORBIDDEN_PAYLOAD_IDS = frozenset((PAD_ID, BOS_ID, EOS_ID, REJECTED_DECIDE_ID))
DECISION_META_KEYS = frozenset((
    "k", "k_max", "option_roles", "decide_id", "cls_id", "sep_id",
    "target", "targets", "outcome", "outcomes",
))
SPECIAL_SPELLINGS = frozenset(("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"))
FORBIDDEN_BASE_CHARS = frozenset(("\x00", "\x01", "\x1f", "\u2581", "\n", "\r"))
SPLIT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class DataPathError(ValueError):
    """A fail-closed data-path error with a stable aggregate error code."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class EmptyArticleError(DataPathError):
    """An encoded article has no payload and requires a lead ruling."""

    def __init__(self):
        super().__init__("EMPTY_ENCODED_ARTICLE")


def _integer(value: object, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DataPathError("INVALID_" + name.upper())
    if not minimum <= value <= maximum:
        raise DataPathError(name.upper() + "_OUT_OF_RANGE")
    return value


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _json_without_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise DataPathError("DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def _invalid_json_constant(value: str) -> None:
    raise DataPathError("INVALID_JSON_CONSTANT")


def parse_json_bytes(data: bytes) -> object:
    if len(data) > MAX_META_BYTES:
        raise DataPathError("META_BYTES_EXCEEDED")
    try:
        return json.loads(
            data.decode("utf-8"), object_pairs_hook=_json_without_duplicate_keys,
            parse_constant=_invalid_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataPathError("INVALID_JSON") from exc


def _require_exact_keys(value: object, keys: set[str], name: str) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        raise DataPathError("INVALID_" + name.upper() + "_KEYS")
    return value


def _require_sha(value: object, name: str) -> str:
    if not isinstance(value, str) or not HEX64_RE.fullmatch(value):
        raise DataPathError("INVALID_" + name.upper() + "_SHA256")
    return value


def _reject_decision_keys(value: object) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in DECISION_META_KEYS:
                raise DataPathError("DECISION_FIELD_IN_RAW_META")
            _reject_decision_keys(child)
    elif isinstance(value, list):
        for child in value:
            _reject_decision_keys(child)


class BoundedCache:
    """A deterministic LRU mapping for the pinned tokenizer cache slot."""

    def __init__(self, max_entries: int):
        if (isinstance(max_entries, bool) or not isinstance(max_entries, int)
                or not 1 <= max_entries <= 1_000_000):
            raise DataPathError("INVALID_MAX_ENTRIES")
        self.max_entries = max_entries
        self._values: OrderedDict[str, object] = OrderedDict()
        self.evictions = 0

    def __contains__(self, key: str) -> bool:
        return key in self._values

    def __getitem__(self, key: str) -> object:
        value = self._values[key]
        self._values.move_to_end(key)
        return value

    def __setitem__(self, key: str, value: object) -> None:
        if key in self._values:
            self._values[key] = value
            self._values.move_to_end(key)
            return
        self._values[key] = value
        if len(self._values) > self.max_entries:
            self._values.popitem(last=False)
            self.evictions += 1

    def __len__(self) -> int:
        return len(self._values)

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self),
            "evictions": self.evictions,
            "max_entries": self.max_entries,
        }


def _tokenizer_vocab(tokenizer: object, vocab_size: int | None = None) -> dict:
    vocab = getattr(tokenizer, "vocab", None)
    if not isinstance(vocab, dict):
        raise DataPathError("TOKENIZER_VOCAB_MISSING")
    if vocab_size is not None and len(vocab) != vocab_size:
        raise DataPathError("TOKENIZER_VOCAB_SIZE_MISMATCH")
    expected = {
        "[PAD]": PAD_ID, "[UNK]": UNK_ID, "[CLS]": BOS_ID,
        "[SEP]": EOS_ID, "[DECIDE]": REJECTED_DECIDE_ID,
    }
    for spelling, token_id in expected.items():
        actual = _integer(vocab.get(spelling), "special_id", 0, MAX_VOCAB_SIZE - 1)
        if actual != token_id:
            raise DataPathError("TOKENIZER_SPECIAL_ID_MISMATCH")
    unk_id = _integer(getattr(tokenizer, "unk_id", None), "unk_id", 0, MAX_VOCAB_SIZE - 1)
    if unk_id != UNK_ID:
        raise DataPathError("TOKENIZER_UNK_ID_MISMATCH")
    return vocab


class BoundedSubwordTokenizer:
    """Copy the pinned tokenizer and bound only the copy's memoization cache."""

    def __init__(
        self, pinned_tokenizer: object, max_entries: int, *,
        vocab_sha256: str, tokenizer_source_sha256: str,
    ):
        if not callable(getattr(pinned_tokenizer, "encode_token", None)):
            raise DataPathError("INVALID_PINNED_TOKENIZER")
        if not hasattr(pinned_tokenizer, "_cache"):
            raise DataPathError("PINNED_TOKENIZER_CACHE_SLOT_MISSING")
        if isinstance(pinned_tokenizer._cache, BoundedCache):
            raise DataPathError("DOUBLE_CACHE_WRAP")
        if type(pinned_tokenizer).__name__ != "SubwordTokenizer":
            raise DataPathError("PINNED_TOKENIZER_CLASS_MISMATCH")
        _require_sha(vocab_sha256, "vocab")
        _require_sha(tokenizer_source_sha256, "tokenizer_source")
        if tokenizer_source_sha256 != ACCEPTED_TOKENIZER_IDENTITY["arm2_subword_sha256"]:
            raise DataPathError("PINNED_TOKENIZER_SOURCE_MISMATCH")
        try:
            source_path = inspect.getsourcefile(type(pinned_tokenizer))
        except TypeError as exc:
            raise DataPathError("PINNED_TOKENIZER_SOURCE_MISMATCH") from exc
        if not source_path or sha256_file(Path(source_path)) != tokenizer_source_sha256:
            raise DataPathError("PINNED_TOKENIZER_SOURCE_MISMATCH")
        vocab = _tokenizer_vocab(pinned_tokenizer)
        actual_vocab_sha = _sha256(json.dumps(vocab, ensure_ascii=False).encode("utf-8"))
        if actual_vocab_sha != vocab_sha256:
            raise DataPathError("TOKENIZER_VOCAB_SHA256_MISMATCH")
        self._pinned = copy.copy(pinned_tokenizer)
        self.cache = BoundedCache(max_entries)
        self._pinned._cache = self.cache
        self.vocab = self._pinned.vocab
        self.unk_id = self._pinned.unk_id

    def encode_token(self, token: str):
        return self._pinned.encode_token(token)

    def cache_stats(self) -> dict[str, int]:
        return self.cache.stats()


@dataclass(frozen=True)
class EncodedArticle:
    payload_ids: tuple[int, ...]
    unk_positions: frozenset[int]
    base_token_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.payload_ids, tuple) or not isinstance(self.unk_positions, frozenset):
            raise DataPathError("INVALID_ENCODED_ARTICLE_TYPES")
        if not self.payload_ids:
            raise EmptyArticleError()
        _integer(self.base_token_count, "base_token_count", 1, INT32_MAX)
        for token_id in self.payload_ids:
            _integer(token_id, "payload_id", 0, MAX_VOCAB_SIZE - 1)
            if token_id in FORBIDDEN_PAYLOAD_IDS:
                raise DataPathError("FORBIDDEN_SPECIAL_PAYLOAD_ID")
        actual_unk = frozenset(
            index for index, token_id in enumerate(self.payload_ids)
            if token_id == UNK_ID
        )
        if actual_unk != self.unk_positions:
            raise DataPathError("UNK_PROVENANCE_MISMATCH")


@dataclass(frozen=True)
class RawRow:
    tokens: tuple[int, ...]
    flags: int
    article_index: int
    row_index: int
    payload_tokens: int
    unk_count: int


@dataclass(frozen=True)
class SerializedSplit:
    tokens: bytes
    offsets: bytes
    lengths: bytes
    flags: bytes
    stats: dict


def _validate_base_token(token: object) -> str:
    if not isinstance(token, str) or not token:
        raise DataPathError("INVALID_BASE_TOKEN")
    if token in SPECIAL_SPELLINGS:
        raise DataPathError("SPECIAL_SPELLING_AS_BASE_TOKEN")
    if any(char in FORBIDDEN_BASE_CHARS for char in token):
        raise DataPathError("FORBIDDEN_BASE_TOKEN_CHARACTER")
    return token


def encode_base_tokens(
    base_tokens: Iterable[str], tokenizer: object, vocab_size: int
) -> EncodedArticle:
    """Encode base tokens and record only arm2 UNK-result positions."""
    _integer(vocab_size, "vocab_size", 5, MAX_VOCAB_SIZE)
    _tokenizer_vocab(tokenizer, vocab_size)
    _integer(UNK_ID, "unk_id", 0, vocab_size - 1)
    tokens = list(base_tokens)
    if not tokens:
        raise EmptyArticleError()
    payload: list[int] = []
    unk_positions: set[int] = set()
    for token in tokens:
        token = _validate_base_token(token)
        encoded = tokenizer.encode_token(token)
        if encoded is None:
            unk_positions.add(len(payload))
            payload.append(UNK_ID)
            continue
        if not isinstance(encoded, (list, tuple)) or not encoded:
            raise DataPathError("INVALID_TOKENIZER_RESULT")
        for token_id in encoded:
            _integer(token_id, "tokenizer_id", 0, vocab_size - 1)
            if token_id in FORBIDDEN_PAYLOAD_IDS or token_id == UNK_ID:
                raise DataPathError("SPECIAL_ID_IN_SUCCESSFUL_TOKENIZER_RESULT")
            payload.append(token_id)
    return EncodedArticle(tuple(payload), frozenset(unk_positions), len(tokens))


def encode_text(
    text: str, tokenizer: object, fmt: object, vocab_size: int
) -> EncodedArticle:
    if not isinstance(text, str):
        raise DataPathError("INVALID_TEXT_TYPE")
    base_tokens = fmt.tokenize(text)
    if not isinstance(base_tokens, (list, tuple)):
        raise DataPathError("INVALID_BASE_TOKEN_SEQUENCE")
    if not base_tokens:
        raise EmptyArticleError()
    return encode_base_tokens(base_tokens, tokenizer, vocab_size)


def _payload_from_row(row: RawRow) -> tuple[int, ...]:
    start = 1 if row.flags & FLAG_ARTICLE_START else 0
    end = len(row.tokens) - (1 if row.flags & FLAG_ARTICLE_END else 0)
    return row.tokens[start:end]


def _validate_row(row: RawRow, max_seq_len: int, vocab_size: int) -> None:
    if not isinstance(row, RawRow) or not isinstance(row.tokens, (tuple, list)):
        raise DataPathError("INVALID_ROW_TYPES")
    _integer(row.flags, "flags", 0, FLAG_MASK)
    _integer(row.article_index, "article_index", 0, INT32_MAX)
    _integer(row.row_index, "row_index", 0, INT32_MAX)
    _integer(row.payload_tokens, "payload_tokens", 0, INT32_MAX)
    _integer(row.unk_count, "unk_count", 0, INT32_MAX)
    length = len(row.tokens)
    if not 1 <= length <= max_seq_len:
        raise DataPathError("ROW_LENGTH_OUT_OF_RANGE")
    for token_id in row.tokens:
        _integer(token_id, "row_token_id", 0, vocab_size - 1)
    start = bool(row.flags & FLAG_ARTICLE_START)
    end = bool(row.flags & FLAG_ARTICLE_END)
    if start != (row.tokens[0] == BOS_ID):
        raise DataPathError("BOS_FLAG_MISMATCH")
    if end != (row.tokens[-1] == EOS_ID):
        raise DataPathError("EOS_FLAG_MISMATCH")
    payload = _payload_from_row(row)
    if not payload:
        raise EmptyArticleError()
    capacity = max_seq_len - 2
    if len(payload) > capacity:
        raise DataPathError("PAYLOAD_CAPACITY_EXCEEDED")
    if not end and len(payload) != capacity:
        raise DataPathError("NONFINAL_PAYLOAD_CAPACITY_MISMATCH")
    if row.payload_tokens != len(payload):
        raise DataPathError("PAYLOAD_COUNT_MISMATCH")
    unk_count = 0
    for token_id in payload:
        if token_id in FORBIDDEN_PAYLOAD_IDS:
            raise DataPathError("FORBIDDEN_SPECIAL_PAYLOAD_ID")
        if token_id == UNK_ID:
            unk_count += 1
    if row.unk_count != unk_count:
        raise DataPathError("ROW_UNK_COUNT_MISMATCH")


def segment_article(
    article: EncodedArticle, max_seq_len: int, vocab_size: int
) -> list[RawRow]:
    """Split one encoded article into ruled C=T-2 row-local chunks."""
    _integer(max_seq_len, "max_seq_len", 3, MAX_SEQ_LEN)
    _integer(vocab_size, "vocab_size", 5, MAX_VOCAB_SIZE)
    capacity = max_seq_len - 2
    for token_id in article.payload_ids:
        _integer(token_id, "payload_id", 0, vocab_size - 1)
        if token_id in FORBIDDEN_PAYLOAD_IDS:
            raise DataPathError("FORBIDDEN_SPECIAL_PAYLOAD_ID")
    chunks = [
        article.payload_ids[offset:offset + capacity]
        for offset in range(0, len(article.payload_ids), capacity)
    ]
    rows = []
    for row_index, chunk in enumerate(chunks):
        first = row_index == 0
        last = row_index == len(chunks) - 1
        flags = (FLAG_ARTICLE_START if first else 0) | (FLAG_ARTICLE_END if last else 0)
        tokens = ((BOS_ID,) if first else ()) + chunk + ((EOS_ID,) if last else ())
        if not 1 <= len(tokens) <= max_seq_len:
            raise DataPathError("SEGMENT_LENGTH_INVARIANT_FAILED")
        rows.append(RawRow(
            tokens=tokens,
            flags=flags,
            article_index=0,
            row_index=row_index,
            payload_tokens=len(chunk),
            unk_count=sum(token_id == UNK_ID for token_id in chunk),
        ))
    validate_rows(rows, max_seq_len, vocab_size)
    return rows


def expected_split_article_count(split_name: str) -> int:
    if split_name not in EXPECTED_SPLIT_ARTICLES:
        raise DataPathError("UNKNOWN_REAL_SPLIT")
    return EXPECTED_SPLIT_ARTICLES[split_name]


def build_rows(
    articles: Iterable[EncodedArticle], max_seq_len: int, vocab_size: int, *,
    expected_articles: int | None = None,
) -> list[RawRow]:
    _integer(max_seq_len, "max_seq_len", 3, MAX_SEQ_LEN)
    _integer(vocab_size, "vocab_size", 5, MAX_VOCAB_SIZE)
    if expected_articles is not None:
        _integer(expected_articles, "expected_articles", 1, INT32_MAX)
    rows: list[RawRow] = []
    total_tokens = 0
    for article_index, article in enumerate(articles):
        for row in segment_article(article, max_seq_len, vocab_size):
            rows.append(replace(row, article_index=article_index))
            total_tokens += len(row.tokens)
            if len(rows) > MAX_SPLIT_ROWS or total_tokens > MAX_SPLIT_TOKENS:
                raise DataPathError("BUILD_CAP_EXCEEDED")
    if not rows:
        raise EmptyArticleError()
    stats = validate_rows(rows, max_seq_len, vocab_size)
    if expected_articles is not None and stats["articles"] != expected_articles:
        raise DataPathError("REAL_SPLIT_ARTICLE_COUNT_MISMATCH")
    return rows


def row_statistics(rows: list[RawRow]) -> dict[str, int]:
    """Count row-local labels and disclose the two context-boundary sides.

    `predicted_positions + row_final_ignored == valid_tokens`. The nonfinal
    and nonfirst counters describe different context boundaries and are never
    added to the metric denominator or to each other.
    """
    articles = 1 + max((row.article_index for row in rows), default=-1)
    nonfinal = sum(not bool(row.flags & FLAG_ARTICLE_END) for row in rows)
    nonfirst = sum(not bool(row.flags & FLAG_ARTICLE_START) for row in rows)
    return {
        "articles": articles,
        "rows": len(rows),
        "valid_tokens": sum(len(row.tokens) for row in rows),
        "payload_tokens": sum(row.payload_tokens for row in rows),
        "predicted_positions": sum(len(row.tokens) - 1 for row in rows),
        "row_final_ignored": len(rows),
        "nonfinal_row_boundary_ignored": nonfinal,
        "nonfirst_row_context_ignored": nonfirst,
        "unk_count": sum(row.unk_count for row in rows),
        "bos_count": sum(bool(row.flags & FLAG_ARTICLE_START) for row in rows),
        "eos_count": sum(bool(row.flags & FLAG_ARTICLE_END) for row in rows),
    }


def validate_rows(rows: list[RawRow], max_seq_len: int, vocab_size: int) -> dict[str, int]:
    """Validate row, article-order, special-ID, and offset-window invariants."""
    _integer(max_seq_len, "max_seq_len", 3, MAX_SEQ_LEN)
    _integer(vocab_size, "vocab_size", 5, MAX_VOCAB_SIZE)
    if not rows:
        raise EmptyArticleError()
    active = False
    article_index = -1
    row_index = 0
    for row in rows:
        _validate_row(row, max_seq_len, vocab_size)
        start = bool(row.flags & FLAG_ARTICLE_START)
        end = bool(row.flags & FLAG_ARTICLE_END)
        if not active:
            if not start:
                raise DataPathError("ARTICLE_START_MISSING")
            article_index += 1
            row_index = 0
            active = True
        else:
            if start:
                raise DataPathError("NESTED_ARTICLE_START")
            row_index += 1
        if row.article_index != article_index or row.row_index != row_index:
            raise DataPathError("ARTICLE_ROW_ORDER_MISMATCH")
        if end:
            active = False
    if active:
        raise DataPathError("ARTICLE_END_MISSING")
    return row_statistics(rows)


def serialize_rows(rows: list[RawRow], max_seq_len: int, vocab_size: int) -> SerializedSplit:
    stats = validate_rows(rows, max_seq_len, vocab_size)
    token_ids = [token_id for row in rows for token_id in row.tokens]
    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + len(row.tokens))
    lengths = [len(row.tokens) for row in rows]
    flags = [row.flags for row in rows]
    if offsets[-1] > MAX_SPLIT_TOKENS or len(rows) > MAX_SPLIT_ROWS:
        raise DataPathError("SPLIT_TOKEN_COUNT_OVERFLOW")
    tokens = struct.pack("<" + "H" * len(token_ids), *token_ids)
    offsets_bytes = struct.pack("<" + "Q" * len(offsets), *offsets)
    lengths_bytes = struct.pack("<" + "i" * len(lengths), *lengths)
    flags_bytes = struct.pack("<" + "B" * len(flags), *flags)
    for data in (tokens, offsets_bytes, lengths_bytes, flags_bytes):
        if len(data) > MAX_BINARY_BYTES:
            raise DataPathError("BINARY_BYTES_EXCEEDED")
    files = {
        "tokens": {"sha256": _sha256(tokens), "bytes": len(tokens)},
        "offsets": {"sha256": _sha256(offsets_bytes), "bytes": len(offsets_bytes)},
        "lengths": {"sha256": _sha256(lengths_bytes), "bytes": len(lengths_bytes)},
        "flags": {"sha256": _sha256(flags_bytes), "bytes": len(flags_bytes)},
    }
    stats["files"] = files
    return SerializedSplit(tokens, offsets_bytes, lengths_bytes, flags_bytes, stats)


def _unpack(fmt: str, data: bytes, name: str) -> tuple:
    size = struct.calcsize(fmt)
    if len(data) % size:
        raise DataPathError("INVALID_" + name.upper() + "_BYTE_SIZE")
    return struct.unpack("<" + fmt * (len(data) // size), data)


def parse_serialized_split(
    split: SerializedSplit, max_seq_len: int, vocab_size: int,
    expected_stats: dict | None = None,
) -> tuple[list[RawRow], dict[str, int]]:
    """Parse and validate synthetic bytes with token-index offsets."""
    _integer(max_seq_len, "max_seq_len", 3, MAX_SEQ_LEN)
    _integer(vocab_size, "vocab_size", 5, MAX_VOCAB_SIZE)
    for data in (split.tokens, split.offsets, split.lengths, split.flags):
        if len(data) > MAX_BINARY_BYTES:
            raise DataPathError("BINARY_BYTES_EXCEEDED")
    token_ids = _unpack("H", split.tokens, "tokens")
    offsets = _unpack("Q", split.offsets, "offsets")
    lengths = _unpack("i", split.lengths, "lengths")
    flags = _unpack("B", split.flags, "flags")
    row_count = len(lengths)
    if row_count < 1 or len(flags) != row_count or len(offsets) != row_count + 1:
        raise DataPathError("OFFSET_LENGTH_FLAG_COUNT_MISMATCH")
    if any(offset > MAX_SPLIT_TOKENS for offset in offsets):
        raise DataPathError("SPLIT_TOKEN_COUNT_OVERFLOW")
    if offsets[0] != 0 or offsets[-1] != len(token_ids):
        raise DataPathError("OFFSET_TOKEN_COUNT_MISMATCH")
    rows: list[RawRow] = []
    article_index = -1
    row_index = 0
    active = False
    for index in range(row_count):
        offset = offsets[index]
        next_offset = offsets[index + 1]
        if next_offset <= offset:
            raise DataPathError("OFFSETS_NOT_STRICTLY_INCREASING")
        length = next_offset - offset
        if length != lengths[index] or not 1 <= length <= max_seq_len:
            raise DataPathError("LENGTH_OFFSET_MISMATCH")
        row_flags = flags[index]
        _integer(row_flags, "flags", 0, FLAG_MASK)
        start = bool(row_flags & FLAG_ARTICLE_START)
        end = bool(row_flags & FLAG_ARTICLE_END)
        if not active:
            if not start:
                raise DataPathError("ARTICLE_START_MISSING")
            article_index += 1
            row_index = 0
            active = True
        else:
            if start:
                raise DataPathError("NESTED_ARTICLE_START")
            row_index += 1
        tokens = tuple(token_ids[offset:next_offset])
        payload_start = 1 if start else 0
        payload_end = len(tokens) - (1 if end else 0)
        payload = tokens[payload_start:payload_end]
        rows.append(RawRow(
            tokens=tokens,
            flags=row_flags,
            article_index=article_index,
            row_index=row_index,
            payload_tokens=len(payload),
            unk_count=sum(token_id == UNK_ID for token_id in payload),
        ))
        if end:
            active = False
    if active:
        raise DataPathError("ARTICLE_END_MISSING")
    stats = validate_rows(rows, max_seq_len, vocab_size)
    actual_files = {
        "tokens": {"sha256": _sha256(split.tokens), "bytes": len(split.tokens)},
        "offsets": {"sha256": _sha256(split.offsets), "bytes": len(split.offsets)},
        "lengths": {"sha256": _sha256(split.lengths), "bytes": len(split.lengths)},
        "flags": {"sha256": _sha256(split.flags), "bytes": len(split.flags)},
    }
    stats["files"] = actual_files
    if (expected_stats is not None
            and canonical_json_bytes(stats) != canonical_json_bytes(expected_stats)):
        raise DataPathError("SERIALIZED_STATS_MISMATCH")
    return rows, stats


RAW_META_KEYS = {
    "schema", "model_interface", "data_class", "vocab_size", "max_seq_len",
    "payload_capacity", "special_ids", "segmentation", "tokenizer_identity",
    "output_side_special_mask", "splits",
}
SPLIT_STAT_KEYS = {
    "articles", "rows", "valid_tokens", "payload_tokens", "predicted_positions",
    "row_final_ignored", "nonfinal_row_boundary_ignored",
    "nonfirst_row_context_ignored", "unk_count", "bos_count", "eos_count", "files",
}
FILE_STAT_KEYS = {"sha256", "bytes"}
TOKENIZER_IDENTITY_KEYS = {
    "identity_class", "apply_rule", "format_sha256", "arm2_subword_sha256",
    "vocab_sha256", "model_sha256", "piece_sequence_sha256", "role_image_sha256",
}


def validate_raw_meta(meta: object) -> dict:
    """Validate the raw schema and reject every decision-meta field."""
    if not isinstance(meta, dict):
        raise DataPathError("RAW_META_ROOT_INVALID")
    _reject_decision_keys(meta)
    _require_exact_keys(meta, RAW_META_KEYS, "raw_meta")
    if meta["schema"] != PACK_SCHEMA or meta["model_interface"] != MODEL_INTERFACE:
        raise DataPathError("RAW_SCHEMA_OR_INTERFACE_MISMATCH")
    if meta["data_class"] not in ("synthetic-fixture", "pmc-derived"):
        raise DataPathError("INVALID_DATA_CLASS")
    vocab_size = _integer(meta["vocab_size"], "vocab_size", 5, MAX_VOCAB_SIZE)
    max_seq_len = _integer(meta["max_seq_len"], "max_seq_len", 3, MAX_SEQ_LEN)
    capacity = _integer(meta["payload_capacity"], "payload_capacity", 1, MAX_SEQ_LEN)
    if capacity != max_seq_len - 2:
        raise DataPathError("PAYLOAD_CAPACITY_MISMATCH")
    special = _require_exact_keys(
        meta["special_ids"],
        {"pad_id", "unk_id", "bos_id", "eos_id", "rejected_decide_id"},
        "special_ids",
    )
    expected_special = {
        "pad_id": PAD_ID, "unk_id": UNK_ID, "bos_id": BOS_ID,
        "eos_id": EOS_ID, "rejected_decide_id": REJECTED_DECIDE_ID,
    }
    for key, expected in expected_special.items():
        actual = _integer(special[key], key, 0, MAX_VOCAB_SIZE - 1)
        if actual != expected:
            raise DataPathError("SPECIAL_ID_MAPPING_MISMATCH")
    segmentation = _require_exact_keys(
        meta["segmentation"],
        {"name", "payload_capacity", "bos_on_first", "eos_on_last", "row_local_context_only"},
        "segmentation",
    )
    segmentation_capacity = _integer(
        segmentation["payload_capacity"], "segmentation_payload_capacity", 1, MAX_SEQ_LEN
    )
    if (segmentation["name"] != SEGMENTATION_NAME
            or segmentation_capacity != capacity
            or segmentation["bos_on_first"] is not True
            or segmentation["eos_on_last"] is not True
            or segmentation["row_local_context_only"] is not True):
        raise DataPathError("SEGMENTATION_RULE_MISMATCH")
    if meta["output_side_special_mask"] is not False:
        raise DataPathError("OUTPUT_SIDE_SPECIAL_MASK_FORBIDDEN")
    identity = _require_exact_keys(
        meta["tokenizer_identity"], TOKENIZER_IDENTITY_KEYS, "tokenizer_identity"
    )
    if identity["identity_class"] not in ("synthetic-fixture", "accepted-candidate"):
        raise DataPathError("INVALID_TOKENIZER_IDENTITY_CLASS")
    if identity["apply_rule"] != APPLY_RULE:
        raise DataPathError("APPLY_RULE_MISMATCH")
    for key in TOKENIZER_IDENTITY_KEYS - {"identity_class", "apply_rule"}:
        _require_sha(identity[key], key)
    if meta["data_class"] == "pmc-derived" and identity["identity_class"] != "accepted-candidate":
        raise DataPathError("REAL_DATA_REQUIRES_ACCEPTED_CANDIDATE")
    if meta["data_class"] == "synthetic-fixture" and identity["identity_class"] != "synthetic-fixture":
        raise DataPathError("SYNTHETIC_IDENTITY_CLASS_MISMATCH")
    if identity["identity_class"] == "accepted-candidate":
        if vocab_size != ACCEPTED_VOCAB_SIZE:
            raise DataPathError("ACCEPTED_VOCAB_SIZE_MISMATCH")
        for key, expected in ACCEPTED_TOKENIZER_IDENTITY.items():
            if identity[key] != expected:
                raise DataPathError("ACCEPTED_TOKENIZER_IDENTITY_MISMATCH")
    splits = meta["splits"]
    if not isinstance(splits, dict) or not splits:
        raise DataPathError("INVALID_SPLITS")
    if meta["data_class"] == "pmc-derived" and set(splits) != set(EXPECTED_SPLIT_ARTICLES):
        raise DataPathError("REAL_SPLIT_SET_MISMATCH")
    for name, split in splits.items():
        if not isinstance(name, str) or not SPLIT_NAME_RE.fullmatch(name):
            raise DataPathError("INVALID_SPLIT_NAME")
        _require_exact_keys(split, SPLIT_STAT_KEYS, "split_stats")
        for key in SPLIT_STAT_KEYS - {"files"}:
            _integer(split[key], key, 0, INT32_MAX)
        if split["articles"] < 1 or split["rows"] < 1:
            raise DataPathError("EMPTY_SPLIT")
        if meta["data_class"] == "pmc-derived" and split["articles"] != EXPECTED_SPLIT_ARTICLES[name]:
            raise DataPathError("REAL_SPLIT_ARTICLE_COUNT_MISMATCH")
        files = _require_exact_keys(
            split["files"], {"tokens", "offsets", "lengths", "flags"}, "split_files"
        )
        for file_name, file_stat in files.items():
            _require_exact_keys(file_stat, FILE_STAT_KEYS, "file_stat")
            _require_sha(file_stat["sha256"], file_name)
            _integer(file_stat["bytes"], file_name + "_bytes", 0, MAX_BINARY_BYTES)
    return meta


def expected_pack_files(meta: dict) -> set[str]:
    validate_raw_meta(meta)
    files = {"meta.json"}
    for split in meta["splits"]:
        for suffix in ("tokens", "offsets", "lengths", "flags"):
            files.add(f"{split}_{suffix}.bin")
    return files


def validate_pack_file_set(root: Path, meta: dict) -> None:
    """Reject missing, extra, symlinked, or non-file pack entries."""
    expected = expected_pack_files(meta)
    try:
        entries = list(os.scandir(root))
    except OSError as exc:
        raise DataPathError("PACK_ROOT_UNREADABLE") from exc
    actual = {entry.name for entry in entries}
    if actual != expected:
        raise DataPathError("PACK_FILE_SET_MISMATCH")
    for entry in entries:
        if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
            raise DataPathError("PACK_ENTRY_TYPE_MISMATCH")


def _read_private_file(
    path: Path, expected_bytes: int | None,
    max_bytes: int = MAX_BINARY_BYTES,
) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            actual_bytes = info.st_size
            if stat.S_IMODE(info.st_mode) != 0o600:
                raise DataPathError("PRIVATE_FILE_MODE_MISMATCH")
            if expected_bytes is not None and actual_bytes != expected_bytes:
                raise DataPathError("PRIVATE_FILE_SIZE_MISMATCH")
            if actual_bytes > max_bytes:
                raise DataPathError("PRIVATE_FILE_BYTES_EXCEEDED")
            data = handle.read(actual_bytes + 1)
    except OSError as exc:
        raise DataPathError("PRIVATE_FILE_READ_FAILED") from exc
    expected = actual_bytes if expected_bytes is None else expected_bytes
    if len(data) != expected:
        raise DataPathError("PRIVATE_FILE_SIZE_MISMATCH")
    return data


def require_synthetic_execution(meta: dict) -> None:
    """Keep every real pack and real-data class outside this package."""
    validate_raw_meta(meta)
    if meta["data_class"] != "synthetic-fixture":
        raise DataPathError("REAL_PACK_EXECUTION_HELD")


def load_pack(root: Path) -> tuple[dict, dict[str, SerializedSplit]]:
    """Load a synthetic pack after meta, file-set, mode, size, and SHA gates."""
    root = Path(root)
    try:
        root_info = os.lstat(root)
    except OSError as exc:
        raise DataPathError("PACK_ROOT_UNREADABLE") from exc
    if (stat.S_ISLNK(root_info.st_mode) or not stat.S_ISDIR(root_info.st_mode)
            or stat.S_IMODE(root_info.st_mode) != 0o700):
        raise DataPathError("PACK_ROOT_MODE_OR_TYPE_MISMATCH")
    meta_bytes = _read_private_file(root / "meta.json", None, MAX_META_BYTES)
    meta = parse_json_bytes(meta_bytes)
    require_synthetic_execution(meta)
    validate_pack_file_set(root, meta)
    loaded: dict[str, SerializedSplit] = {}
    for split_name, split_meta in meta["splits"].items():
        binaries = {}
        for suffix in ("tokens", "offsets", "lengths", "flags"):
            file_meta = split_meta["files"][suffix]
            path = root / f"{split_name}_{suffix}.bin"
            data = _read_private_file(path, file_meta["bytes"])
            if _sha256(data) != file_meta["sha256"]:
                raise DataPathError("BINARY_SHA256_MISMATCH")
            binaries[suffix] = data
        serialized = SerializedSplit(
            binaries["tokens"], binaries["offsets"], binaries["lengths"], binaries["flags"],
            split_meta,
        )
        parse_serialized_split(
            serialized, meta["max_seq_len"], meta["vocab_size"], split_meta
        )
        loaded[split_name] = serialized
    return meta, loaded


def make_raw_meta(
    data_class: str, identity_class: str, tokenizer_identity: dict,
    vocab_size: int, max_seq_len: int, splits: dict[str, dict],
) -> dict:
    """Build a schema candidate; callers must still pass validate_raw_meta."""
    identity = dict(tokenizer_identity)
    if "identity_class" in identity and identity["identity_class"] != identity_class:
        raise DataPathError("IDENTITY_CLASS_CONFLICT")
    if "apply_rule" in identity and identity["apply_rule"] != APPLY_RULE:
        raise DataPathError("APPLY_RULE_MISMATCH")
    identity["identity_class"] = identity_class
    identity["apply_rule"] = APPLY_RULE
    meta = {
        "schema": PACK_SCHEMA,
        "model_interface": MODEL_INTERFACE,
        "data_class": data_class,
        "vocab_size": vocab_size,
        "max_seq_len": max_seq_len,
        "payload_capacity": max_seq_len - 2,
        "special_ids": {
            "pad_id": PAD_ID, "unk_id": UNK_ID, "bos_id": BOS_ID,
            "eos_id": EOS_ID, "rejected_decide_id": REJECTED_DECIDE_ID,
        },
        "segmentation": {
            "name": SEGMENTATION_NAME,
            "payload_capacity": max_seq_len - 2,
            "bos_on_first": True,
            "eos_on_last": True,
            "row_local_context_only": True,
        },
        "tokenizer_identity": identity,
        "output_side_special_mask": False,
        "splits": splits,
    }
    return validate_raw_meta(meta)


def _fsync_parent(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(path, flags)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        raise DataPathError("OUTPUT_WRITE_FAILED") from exc


def write_oexcl(path: Path, data: bytes) -> None:
    """Create one private output and never retry an existing path."""
    path = Path(path)
    require_private_dir(path.parent)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError:
        raise
    except OSError as exc:
        raise DataPathError("OUTPUT_WRITE_FAILED") from exc
    try:
        with os.fdopen(fd, "wb") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise DataPathError("OUTPUT_WRITE_FAILED") from exc
    _fsync_parent(path.parent)


def require_private_dir(path: Path) -> None:
    path = Path(path)
    try:
        info = os.lstat(path)
        real_path = os.path.realpath(path)
    except OSError as exc:
        raise DataPathError("PRIVATE_DIR_UNREADABLE") from exc
    if (stat.S_ISLNK(info.st_mode) or real_path != str(path)
            or not stat.S_ISDIR(info.st_mode)):
        raise DataPathError("PRIVATE_DIR_MISSING_OR_SYMLINK")
    if stat.S_IMODE(info.st_mode) != 0o700:
        raise DataPathError("PRIVATE_DIR_MODE_MISMATCH")


class TokenWeightedNLL:
    """Fixed-order val-split micro average, never a mean of row/batch means."""

    def __init__(self):
        self.numerator = 0.0
        self.predicted_positions = 0
        self.ignored_boundary_positions = 0

    def add_batch(self, cross_entropy_sum: float, predicted: int, ignored: int) -> None:
        if isinstance(cross_entropy_sum, bool) or not isinstance(cross_entropy_sum, float):
            raise DataPathError("INVALID_CE_SUM")
        if not math.isfinite(cross_entropy_sum) or cross_entropy_sum < 0:
            raise DataPathError("INVALID_CE_SUM")
        predicted = _integer(predicted, "predicted", 0, INT32_MAX)
        ignored = _integer(ignored, "ignored", 0, INT32_MAX)
        if predicted == 0 and cross_entropy_sum != 0.0:
            raise DataPathError("CE_WITHOUT_PREDICTED_POSITIONS")
        self.numerator += cross_entropy_sum
        self.predicted_positions += predicted
        self.ignored_boundary_positions += ignored
        if not math.isfinite(self.numerator):
            raise DataPathError("METRIC_NUMERATOR_OVERFLOW")
        if self.predicted_positions > INT32_MAX or self.ignored_boundary_positions > INT32_MAX:
            raise DataPathError("METRIC_COUNT_OVERFLOW")

    def finalize(
        self, expected_stats: dict | None = None, split_name: str = "val"
    ) -> dict[str, float | int | str]:
        if split_name != "val":
            raise DataPathError("METRIC_SPLIT_NOT_VAL")
        if self.predicted_positions < 1:
            raise DataPathError("NO_PREDICTED_POSITIONS")
        if expected_stats is not None and not isinstance(expected_stats, dict):
            raise DataPathError("INVALID_EXPECTED_STATS")
        if expected_stats is not None:
            expected_predicted = _integer(
                expected_stats.get("predicted_positions"), "expected_predicted", 0, INT32_MAX
            )
            expected_ignored = _integer(
                expected_stats.get("row_final_ignored"), "expected_ignored", 0, INT32_MAX
            )
            expected_valid = _integer(
                expected_stats.get("valid_tokens"), "expected_valid", 0, INT32_MAX
            )
            if expected_predicted + expected_ignored != expected_valid:
                raise DataPathError("METRIC_ACCOUNTING_MISMATCH")
            if self.predicted_positions != expected_predicted:
                raise DataPathError("METRIC_PREDICTED_COUNT_MISMATCH")
            if self.ignored_boundary_positions != expected_ignored:
                raise DataPathError("METRIC_IGNORED_COUNT_MISMATCH")
        value = self.numerator / self.predicted_positions
        try:
            perplexity = math.exp(value)
        except OverflowError as exc:
            raise DataPathError("PERPLEXITY_OVERFLOW") from exc
        return {
            "split_name": split_name,
            "cross_entropy_sum": self.numerator,
            "predicted_positions": self.predicted_positions,
            "ignored_boundary_positions": self.ignored_boundary_positions,
            "val_lm_nll": value,
            "perplexity": perplexity,
        }
