#!/usr/bin/env python3
"""nl1_mock_tokenizer.py — MOCK fixture for the planned pod-nl-tokenizer (NL1) interface.

STATUS: MOCK / SYNTHETIC FIXTURE ONLY. The final tokenizer is owned by seat
`pod-nl-tokenizer` (Stage-0 package C) and has NOT published its interface yet.
This module implements the interface described in
/home/carlid/dev/m5-rig/private/lead-newline-v1/PLAN.md §2 and the
pod-nl-tokenizer seat mission so the native/format seat (package D) can build
and test against it. When the final module lands, replace this file's
implementation behind the same protocol (see format_nl1.py) and re-run
evals/od-adapter/test_format_nl1.py.

Planned NL1 interface implemented here (all synthetic, no OD/external data):
  - Pinned regex pretokenization: base tokens are verbatim format.py
    TOKEN_RE = [a-z0-9]+|[^\\sa-z0-9] over text.lower() (PLAN: "deterministic
    char-BPE over the pinned regex pretokenization").
  - Deterministic char-BPE with a total-order merge rule over a synthetic
    mock corpus (pair choice by (-count, pair spelling)); merges never
    combine digit characters (mock simplification: keeps the numeric role
    table exactly {"-", ".", "0".."9"}).
  - FORCE_ATOMIC role spellings: "option", ":", "-", ".", "0".."9" are
    emitted as single atomic tokens when a base token equals them exactly,
    and are NEVER emitted as pieces of a longer base token (this preserves
    the option-header span guard semantics; see format_nl1.py).
  - Sentinel-namespaced mid-word pieces: any piece continuing a base token
    (position > 0) is spelled with the SENTINEL prefix ("##", mock choice,
    WordPiece-style), so mid-word pieces can never collide with bare role
    spellings, whole-word entries, or byte-fallback entries.
  - All 256 UTF-8 byte values as atomic fallback entries, spelled
    "<0x00>".."<0xFF>" (ASCII-safe: the native minimal JSON parser replaces
    non-ASCII \\u escapes with '?', src/option_roles.h parse_json; vocab.json
    is written raw UTF-8 ensure_ascii=False).
  - Specials IDs 0-4 preserved with exact spellings
    [PAD],[UNK],[CLS],[SEP],[DECIDE].
  - Apply: deterministic greedy longest-match per base token with fallback
    chain subword piece -> single char -> UTF-8 byte. [UNK] is unreachable
    by construction; encode_base_token raises (fail-closed) on a degraded
    vocab instead of emitting UNK, and asserts UNK never appears.
  - Contiguous uint16 IDs from 0; mock vocab far below the
    16384+256+specials target.

Tokenizer protocol consumed by format_nl1.py (the published native-seat
interface requirement):
  vocab: dict[str, int]                     token spelling -> id
  base_tokenize(text) -> list[str]          pinned regex pretokenization
  encode_base_token(tok) -> list[int]       ids; raises ValueError if unencodable
  spellings_of_base_token(tok) -> list[str] piece spellings aligned with encode
  encode_text(text) -> list[int]
  spellings_of(text) -> list[str]
"""

from __future__ import annotations

from collections import Counter

import format as fmt  # evals/od-adapter/format.py (same directory)

# ---------------------------------------------------------------------------
# Mock interface constants
# ---------------------------------------------------------------------------

SENTINEL = "##"          # mock mid-word namespace prefix (WordPiece-style)
BYTE_SPELLING = "<0x%02X>"  # mock byte-fallback spelling (ASCII-safe)
EOW = "\x01"             # internal end-of-word marker for BPE training only

SPECIAL_TOKENS = list(fmt.SPECIAL_TOKENS)  # ["[PAD]","[UNK]","[CLS]","[SEP]","[DECIDE]"]
PAD_ID, UNK_ID, CLS_ID, SEP_ID, DECIDE_ID = range(5)

# FORCE_ATOMIC role spellings: emitted atomically on exact base-token match,
# never as pieces of longer base tokens. Digits 0-9 cover option numbers
# 1..k_max for any k_max <= 10 (K_MAX=8) and keep the numeric role table
# exactly {"-", ".", "0".."9"}.
FORCE_ATOMIC = frozenset(["option", ":", "-", "."] + [str(d) for d in range(10)])
FORCE_ATOMIC_ORDER = ["option", ":", "-", "."] + [str(d) for d in range(10)]

# Synthetic mock corpus: invented widget/gadget prose. No OD rows, no
# external data, no real-world text.
MOCK_CORPUS = [
    "the widget gadget sprocket clicks whirrs and hums softly .",
    "a gadget widget clicks twice then the sprocket hums .",
    "the soft hum of the widget gadget fills the quiet workshop .",
    "sprocket widget gadget clicks hums whirrs clicks .",
    "the workshop hums with widget clicks and gadget whirrs .",
    "quiet soft clicks from the gadget widget sprocket .",
    "the humming widget and the clicking gadget share the workshop .",
    "soft whirrs and quiet hums from every widget gadget .",
]

MOCK_NUM_MERGES = 24  # small deterministic merge count for the fixture


def base_tokenize(text: str) -> list[str]:
    """Pinned regex pretokenization (verbatim format.py tokenizer input)."""
    return fmt.TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------------------
# Deterministic mock char-BPE trainer (total-order merges)
# ---------------------------------------------------------------------------

def train_mock_symbols(corpus_texts: list[str], num_merges: int) -> list[str]:
    """Train deterministic char-BPE merges over base tokens of the corpus.

    Total order: pair choice by (-weighted count, pair spelling). Digit
    characters are never merged (mock simplification). Returns learned
    multi-char symbols in learn order (end-of-word-marked symbols keep the
    EOW marker; it is stripped at vocab assembly).
    """
    if isinstance(num_merges, bool) or not isinstance(num_merges, int) or num_merges < 0:
        raise ValueError(f"invalid num_merges {num_merges!r}")
    counts = Counter()
    for text in corpus_texts:
        counts.update(base_tokenize(text))
    # words: tuple of chars + EOW marker, weighted by corpus count
    words = []
    for tok, count in sorted(counts.items()):
        if any(ch.isdigit() for ch in tok):
            continue  # digits stay atomic (mock simplification)
        words.append((tuple(tok) + (EOW,), count))

    def pair_stats():
        stats = Counter()
        for word, count in words:
            for i in range(len(word) - 1):
                stats[(word[i], word[i + 1])] += count
        return stats

    symbols = []
    for _ in range(num_merges):
        stats = pair_stats()
        if not stats:
            break
        # Total order: highest count, then lexicographically smallest pair.
        best = min(stats.items(), key=lambda kv: (-kv[1], kv[0]))
        (left, right), _ = best
        merged = left + right
        symbols.append(merged)
        new_words = []
        for word, count in words:
            out = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == left and word[i + 1] == right:
                    out.append(merged)
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            new_words.append((tuple(out), count))
        words = new_words
    return symbols


def _strip_eow(symbol: str) -> str:
    return symbol.replace(EOW, "")


def build_mock_vocab(corpus_texts: list[str] | None = None,
                     num_merges: int = MOCK_NUM_MERGES) -> dict[str, int]:
    """Assemble the mock NL1 vocab: specials 0-4, FORCE_ATOMIC spellings,
    bare word-start pieces, sentinel-namespaced continuation pieces, and all
    256 byte-fallback entries. Contiguous IDs from 0.

    Deterministic: same corpus + num_merges -> byte-identical vocab.json.
    """
    corpus = list(MOCK_CORPUS if corpus_texts is None else corpus_texts)
    symbols = train_mock_symbols(corpus, num_merges)

    vocab: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}

    def add(spelling: str) -> None:
        if spelling not in vocab:
            vocab[spelling] = len(vocab)

    for tok in FORCE_ATOMIC_ORDER:
        add(tok)

    # Character inventory of the corpus (word-start bare + continuation).
    chars = sorted({ch for text in corpus for tok in base_tokenize(text)
                    for ch in tok if not ch.isdigit()})
    # Word-start bare pieces: single chars, then learned symbols that start a
    # base token in the corpus (EOW-stripped), in learn order.
    starter_symbols = []
    for text in corpus:
        for tok in base_tokenize(text):
            if any(ch.isdigit() for ch in tok):
                continue
            for sym in symbols:
                stripped = _strip_eow(sym)
                if stripped and tok.startswith(stripped) and stripped not in starter_symbols:
                    starter_symbols.append(stripped)
    for ch in chars:
        add(ch)
    for sym in starter_symbols:
        if sym not in FORCE_ATOMIC:
            add(sym)
    # Continuation pieces: sentinel-namespaced single chars and learned
    # symbols (EOW-stripped), in learn order. Never bare, so they cannot
    # collide with role spellings.
    for ch in chars:
        add(SENTINEL + ch)
    for sym in symbols:
        stripped = _strip_eow(sym)
        if stripped:
            add(SENTINEL + stripped)
    # All 256 UTF-8 byte values as atomic fallback entries.
    for byte in range(256):
        add(BYTE_SPELLING % byte)

    fmt._validate_od_vocab(vocab)
    return vocab


def byte_spelling(byte: int) -> str:
    if not 0 <= byte <= 255:
        raise ValueError(f"byte out of range: {byte!r}")
    return BYTE_SPELLING % byte


# ---------------------------------------------------------------------------
# Mock apply: deterministic greedy longest-match with fallback chain
# ---------------------------------------------------------------------------

class MockNl1Tokenizer:
    """Mock NL1 apply implementing the format_nl1.py tokenizer protocol.

    Invariant (span-guard preservation): a bare role spelling (FORCE_ATOMIC)
    is emitted ONLY when the whole base token equals it exactly. Word-start
    candidates exclude FORCE_ATOMIC spellings; continuation pieces are
    sentinel-namespaced; byte-fallback spellings are ASCII "<0xXX>" forms.
    Therefore bare role spellings appear in the output exactly where the
    incumbent word-level tokenizer emits them, which keeps the option-header
    span guard decisions equivalent (proved and tested in
    evals/od-adapter/test_format_nl1.py).
    """

    def __init__(self, vocab: dict[str, int], sentinel: str = SENTINEL):
        fmt._validate_od_vocab(vocab)
        self.vocab = dict(vocab)
        self.sentinel = sentinel
        self.unk_id = vocab["[UNK]"]
        # Word-start candidates: bare pieces excluding specials spellings and
        # FORCE_ATOMIC spellings (those match only via exact base-token rule).
        # Continuation candidates are keyed by the first char of the STRIPPED
        # symbol (the sentinel prefix is a spelling namespace, not text).
        self._start = {}
        self._cont = {}
        for spelling in vocab:
            if spelling in SPECIAL_TOKENS:
                continue
            if spelling.startswith(sentinel):
                stripped = spelling[len(sentinel):]
                if stripped:
                    self._cont.setdefault(stripped[0], []).append((stripped, spelling))
            elif spelling not in FORCE_ATOMIC:
                self._start.setdefault(spelling[0], []).append((spelling, spelling))
        for table in (self._start, self._cont):
            for first in table:
                # Greedy longest match; deterministic tie-break by spelling.
                table[first].sort(key=lambda pair: (-len(pair[0]), pair[1]))
        self._cache: dict[str, list[str]] = {}

    # -- protocol ---------------------------------------------------------
    def base_tokenize(self, text: str) -> list[str]:
        return base_tokenize(text)

    def spellings_of_base_token(self, tok: str) -> list[str]:
        """Piece spellings for one base token; raises ValueError if the vocab
        cannot encode it (degraded vocab -> fail closed, never UNK)."""
        if tok in self._cache:
            return list(self._cache[tok])
        result = self._encode_uncached(tok)
        self._cache[tok] = list(result)
        return result

    def encode_base_token(self, tok: str) -> list[int]:
        spellings = self.spellings_of_base_token(tok)
        ids = [self.vocab[s] for s in spellings]
        if self.unk_id in ids:
            raise AssertionError("UNK emitted: byte fallback must make OOV unreachable")
        return ids

    def encode_text(self, text: str) -> list[int]:
        ids = []
        for tok in self.base_tokenize(text):
            ids.extend(self.encode_base_token(tok))
        return ids

    def spellings_of(self, text: str) -> list[str]:
        out = []
        for tok in self.base_tokenize(text):
            out.extend(self.spellings_of_base_token(tok))
        return out

    # -- internals --------------------------------------------------------
    def _encode_uncached(self, tok: str) -> list[str]:
        if not tok:
            raise ValueError("empty base token")
        # Rule 1: FORCE_ATOMIC exact match -> single atomic token.
        if tok in FORCE_ATOMIC:
            if tok not in self.vocab:
                raise ValueError(f"FORCE_ATOMIC spelling {tok!r} missing from vocab")
            return [tok]
        out: list[str] = []
        i = 0
        n = len(tok)
        while i < n:
            matched = None  # (surface form, vocab spelling)
            if i == 0:
                for surface, spelling in self._start.get(tok[0], ()):
                    if tok.startswith(surface, 0):
                        matched = (surface, spelling)
                        break
                if matched is None:
                    # Single-char word-start fallback: bare char only when it
                    # is not a role spelling (role spellings stay atomic-only).
                    ch = tok[0]
                    if ch in self.vocab and ch not in FORCE_ATOMIC:
                        matched = (ch, ch)
            else:
                for surface, spelling in self._cont.get(tok[i], ()):
                    if tok.startswith(surface, i):
                        matched = (surface, spelling)
                        break
                if matched is None:
                    ch = tok[i]
                    variant = self.sentinel + ch
                    if variant in self.vocab:
                        matched = (ch, variant)
            if matched is None:
                # UTF-8 byte fallback for the single character at position i.
                ch = tok[i]
                encoded = ch.encode("utf-8")
                pieces = []
                for byte in encoded:
                    spelling = byte_spelling(byte)
                    if spelling not in self.vocab:
                        raise ValueError(
                            f"byte fallback entry {spelling!r} missing from vocab "
                            f"(degraded vocab): cannot encode {ch!r} in {tok!r}")
                    pieces.append(spelling)
                out.extend(pieces)
                i += 1
                continue
            out.append(matched[1])
            i += len(matched[0])
        return out


def load_mock_tokenizer(vocab: dict[str, int] | None = None) -> MockNl1Tokenizer:
    """Build the default mock tokenizer (deterministic)."""
    return MockNl1Tokenizer(build_mock_vocab() if vocab is None else vocab)


def build_tokenizer(vocab: dict[str, int] | None = None) -> MockNl1Tokenizer:
    """Standardized entry point required by format_nl1.py's tokenizer protocol:
    the final pod-nl-tokenizer module must expose the same signature."""
    return load_mock_tokenizer(vocab)
