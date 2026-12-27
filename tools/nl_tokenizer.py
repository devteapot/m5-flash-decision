#!/usr/bin/env python3
"""tools/nl_tokenizer.py — NL1 Stage-0 package C: deterministic tokenizer
trainer + apply (CPU-only, non-OD inputs only).

New module for the NL1 line (PLAN.md package C). Prior art
(evals/od-repr/arm2_subword.py) was read for conventions only; this module
shares no vocab, checkpoint, or code with it.

Pinned design (all hyperparameters frozen at train time, recorded in the
train report):

  Pretokenization   prepare.py TOKEN_RE verbatim: [a-z0-9]+|[^\\sa-z0-9]
                    over text.lower() (Python 3 str semantics, Unicode \\s).
                    Multi-char base tokens are therefore pure [a-z0-9];
                    any other regex-reachable char is a single-char token.
  Training          deterministic char-BPE over base-token strings with an
                    end-of-token sentinel; pair selection is a total order:
                    max weighted count, ties by (left, right) code-point
                    order; merges applied left-to-right non-overlapping.
  Vocab classes     five mutually disjoint spelling classes (disjoint by
                    control-char structure, so the native seat can classify
                    any spelling unambiguously):
                      bare      specials IDs 0-4 + FORCE_ATOMIC role
                                spellings ("option", ":", "-", ".", "0".."9")
                      mid       MID+content, content len>=2 (BPE piece,
                                strictly interior positions only)
                      single    MID+c, c in [a-z0-9] (level-2 single-char
                                fallback, any position)
                      end       content+END (BPE piece consuming through the
                                token end; also guaranteed for trained
                                multi-byte chars)
                      byte      BYTE_NS+2 lowercase hex, all 256 values
                                (level-3 UTF-8 byte fallback)
                    END="\\x01", MID="\\x02", BYTE_NS="\\x03"; all three are
                    fail-closed-forbidden in input text and corpora.
  Role safety       role-table IDs (option/colon/option-numbers) are bare
                    FORCE_ATOMIC entries and are emitted ONLY when the whole
                    base token equals the role spelling; every mid-word
                    emission is sentinel-namespaced, so mid-word role
                    collision is impossible by construction.
  Apply             per base token: FORCE_ATOMIC atomic shortcut, then
                    deterministic greedy longest-match (level 1: end piece
                    covering the whole remaining suffix, or mid piece at a
                    strictly interior position; the longest match is unique
                    because equal-length matches are identical strings),
                    then level-2 single-char (MID+c), then level-3 UTF-8
                    bytes. UNK is unreachable by construction (all 256 byte
                    entries are mandatory at load) and an explicit assertion
                    guards every encode.
  Budget            total vocab <= 16384 + 256 + 5 specials = 16645 and
                    <= 65536 (uint16); IDs contiguous from 0.

Subcommands: train, apply, inflate, verify. See docs/nl1-tokenizer-interface.md
for the native-seat interface spec.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import re
import sys

# ---------------------------------------------------------------------------
# Pinned constants
# ---------------------------------------------------------------------------
END = "\x01"        # end-of-token sentinel (suffix of end-piece spellings)
MID = "\x02"        # mid-word namespace prefix (mid pieces + single-char fallback)
BYTE_NS = "\x03"    # byte-entry namespace prefix
FORBIDDEN_CHARS = frozenset({END, MID, BYTE_NS})

TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")  # verbatim prepare.py pin

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"]
PAD_ID, UNK_ID, CLS_ID, SEP_ID, DECIDE_ID = range(5)

# FORCE_ATOMIC role spellings, in fixed assembly order. "1".."8" (k_max=8)
# are covered by the digit entries; derive_roles requires "1"..str(k_max).
FORCE_ATOMIC_ORDER = ["option", ":", "-", "."] + [str(d) for d in range(10)]
FORCE_ATOMIC = frozenset(FORCE_ATOMIC_ORDER)

ALNUM_SORTED = sorted("0123456789abcdefghijklmnopqrstuvwxyz")  # code-point order

K_MAX_DEFAULT = 8
UINT16_VOCAB_MAX = 65536
VOCAB_TARGET_DEFAULT = 16384 + 256 + len(SPECIAL_TOKENS)  # 16645
MAX_SEQ_LEN_DEFAULT = 4096  # placeholder pin; finalized from non-OD stats at GO

MANIFEST_FORMAT = "nl1-tokenizer-input-manifest-v1"

# ---------------------------------------------------------------------------
# Deterministic synthetic fixture corpus (non-OD; for tests and for the
# native seat's interface dry-run — rebuild with `synthetic-fixture`)
# ---------------------------------------------------------------------------
def synthetic_fixture_lines() -> list[str]:
    """Deterministic synthetic non-OD corpus exercising role headers, rich
    word interiors, digits, punctuation and multi-byte characters."""
    import random
    rng = random.Random(20261227)
    onsets = ["un", "re", "in", "over", "under", "counter", "pre", "post"]
    stems = ["believ", "characteriz", "internationaliz", "comput", "decision",
             "option", "measure", "assess", "evaluat", "predict", "classif"]
    codas = ["able", "ation", "ing", "ed", "es", "ity", "ive", "or", "ism"]
    attrs = ["speed", "reliability", "cost", "durability", "safety", "comfort"]
    lines = [
        "option 1 : the cat sat on the mat .",
        "option 2 : café naïve résumé → € 42",
        "option 3 : 3.14 -5 100 2549 numeric values .",
        "the options are option 1 : first and option 2 : second .",
        "myoption 1 : not a header option1 : also not option 01 : noncanonical",
        "prose with option : colon and option 9 : out of range number",
        "unicode 中文 日本語 한국어 emoji 🎉🚀 and accents àéîõü",
        "punctuation ! ? , ; : ' \" ( ) [ ] { } - . / \\ | @ # $ % ^ & *",
        "a1 b2 c3 x9z option7 7option 12 123 1234 12345",
    ]
    for _ in range(1500):
        kind = rng.randrange(6)
        if kind == 0:
            k = rng.randrange(1, 9)
            lines.append(f"option {k} : " + " ".join(
                rng.choice(attrs) for _ in range(rng.randrange(1, 5))) + " .")
        elif kind == 1:
            word = (rng.choice(onsets) + rng.choice(stems) + rng.choice(codas))
            lines.append(f"the {word} {word}ly {word}ness appears .")
        elif kind == 2:
            lines.append("value " + str(rng.randrange(0, 100000)) + " plus " +
                         str(rng.randrange(0, 100)) + " . " +
                         str(rng.randrange(0, 10)) + "." +
                         str(rng.randrange(0, 100)))
        elif kind == 3:
            lines.append(" ".join(rng.choice(stems) + rng.choice(codas)
                                  for _ in range(rng.randrange(2, 8))) + " .")
        elif kind == 4:
            lines.append(rng.choice(["café", "naïve", "résumé", "über", "señor",
                                     "中文", "日本語", "🎉", "→", "€", "£"])
                         + " " + rng.choice(stems) + rng.choice(codas) + " .")
        else:
            lines.append("state " + "".join(rng.choice("abcdefghij")
                                            for _ in range(rng.randrange(1, 12)))
                         + " : measure " + str(rng.randrange(0, 1000)) + " .")
    return lines


# ---------------------------------------------------------------------------
# Fail-closed input validation
# ---------------------------------------------------------------------------
def _check_text(text: str, what: str = "text") -> str:
    if not isinstance(text, str):
        raise TypeError(f"{what} must be a str, got {type(text).__name__}")
    for ch in text:
        if ch in FORBIDDEN_CHARS:
            raise ValueError(
                f"{what} contains forbidden namespace char U+{ord(ch):04X}")
        if 0xD800 <= ord(ch) <= 0xDFFF:
            raise ValueError(f"{what} contains a lone surrogate U+{ord(ch):04X}")
    return text


def tokenize(text: str) -> list[str]:
    """Pinned base pretokenization: TOKEN_RE over text.lower()."""
    _check_text(text)
    return TOKEN_RE.findall(text.lower())


def _check_token(tok: str, what: str = "base token") -> str:
    if not isinstance(tok, str) or not tok:
        raise ValueError(f"{what} must be a non-empty str")
    _check_text(tok, what)
    return tok


def _check_base_token(tok: str) -> str:
    """Fail-closed unless tok is a regex-reachable base token.

    Multi-char base tokens are pure [a-z0-9] (lowercase ASCII), so byte-level
    and code-point-level matching coincide everywhere; single-char base tokens
    are any non-whitespace char outside [a-z0-9]."""
    _check_token(tok)
    if TOKEN_RE.fullmatch(tok) is None:
        raise ValueError(f"not a regex-reachable base token: {tok!r}")
    return tok


# ---------------------------------------------------------------------------
# Deterministic char-BPE (total-order merges)
# ---------------------------------------------------------------------------
def train_bpe(token_counts: dict, max_symbols: int, end: str = END):
    """Deterministic character-level BPE over base-token strings.

    Pair selection is a total order: highest weighted count wins; ties break
    by (left, right) in code-point order. Merges replace left-to-right
    non-overlapping occurrences in every stream. Returns
    (symbols_in_learn_order, merges) where symbols_in_learn_order is the
    sorted initial symbol set followed by merged symbols in learn order, and
    merges is a list of (left, right, merged) in learn order.
    """
    if isinstance(max_symbols, bool) or not isinstance(max_symbols, int) \
            or max_symbols < 1:
        raise ValueError("max_symbols must be a positive int")
    if not isinstance(token_counts, dict) or not token_counts:
        raise ValueError("token_counts must be a non-empty dict")
    for tok, w in token_counts.items():
        _check_token(tok, "corpus token")
        if isinstance(w, bool) or not isinstance(w, int) or w < 1:
            raise ValueError(f"corpus count for {tok!r} must be a positive int")

    word_syms = {}
    pair_counts = Counter()
    pair_words = defaultdict(set)
    for tok in sorted(token_counts):
        syms = list(tok) + [end]
        word_syms[tok] = syms
        w = token_counts[tok]
        for i in range(len(syms) - 1):
            pair = (syms[i], syms[i + 1])
            pair_counts[pair] += w
            pair_words[pair].add(tok)

    initial = sorted({s for syms in word_syms.values() for s in syms})
    if len(initial) > max_symbols:
        raise ValueError(
            f"initial symbol set {len(initial)} exceeds max_symbols {max_symbols}")
    symbols = list(initial)
    merges = []
    heap = [(-c, p[0], p[1]) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    while heap and len(symbols) < max_symbols:
        negc, left, right = heapq.heappop(heap)
        pair = (left, right)
        count = -negc
        if count <= 0 or pair_counts.get(pair, 0) != count:
            continue  # stale heap entry (lazy deletion)
        merged = left + right
        for tok in sorted(pair_words.get(pair, ())):
            syms = word_syms[tok]
            if not any(syms[i] == left and syms[i + 1] == right
                       for i in range(len(syms) - 1)):
                pair_words[pair].discard(tok)
                continue
            w = token_counts[tok]
            new_syms = []
            i = 0
            while i < len(syms):
                if i < len(syms) - 1 and syms[i] == left and syms[i + 1] == right:
                    new_syms.append(merged)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            for j in range(len(syms) - 1):
                old = (syms[j], syms[j + 1])
                pair_counts[old] -= w
                if pair_counts[old] <= 0:
                    del pair_counts[old]
            for j in range(len(new_syms) - 1):
                new = (new_syms[j], new_syms[j + 1])
                pair_counts[new] += w
                pair_words[new].add(tok)
                heapq.heappush(heap, (-pair_counts[new], new[0], new[1]))
            word_syms[tok] = new_syms
        pair_counts.pop(pair, None)
        pair_words.pop(pair, None)
        symbols.append(merged)
        merges.append((left, right, merged))
    return symbols, merges


# ---------------------------------------------------------------------------
# Vocab assembly (ID order is pinned; see module docstring)
# ---------------------------------------------------------------------------
def assemble_vocab(symbols, multibyte_chars, vocab_target: int = VOCAB_TARGET_DEFAULT):
    """Assemble the vocab in pinned ID order.

    Order: specials 0-4; FORCE_ATOMIC bare spellings; MID+c single-char
    fallback for all [a-z0-9]; guaranteed end pieces for trained multi-byte
    chars (code-point order); BPE pieces in learn order (end pieces keep
    their symbol spelling, mid pieces get the MID prefix; bare-END and
    length-1 no-END symbols are skipped); then all 256 byte entries.

    Enforces: guaranteed entries never truncated (fail-closed STOP on
    overflow); BPE pieces truncated deterministically at the budget; total
    <= vocab_target and <= 65536; IDs contiguous from 0.
    """
    if isinstance(vocab_target, bool) or not isinstance(vocab_target, int) \
            or not (1 <= vocab_target <= UINT16_VOCAB_MAX):
        raise ValueError("vocab_target outside uint16 contract")
    reserved = len(SPECIAL_TOKENS) + 256
    if vocab_target <= reserved:
        raise ValueError("vocab_target too small for specials + byte entries")
    piece_budget = vocab_target - reserved  # cap for all non-special non-byte entries

    vocab = {}

    def add(spelling: str) -> None:
        if spelling in vocab:
            raise ValueError(f"duplicate spelling during assembly: {spelling!r}")
        vocab[spelling] = len(vocab)

    for s in SPECIAL_TOKENS:
        add(s)
    for s in FORCE_ATOMIC_ORDER:
        add(s)
    for c in ALNUM_SORTED:
        add(MID + c)
    for c in sorted(set(multibyte_chars)):
        _check_token(c, "multi-byte corpus char")
        if ord(c) < 0x80:
            raise ValueError("multibyte_chars must contain only cp>=0x80 chars")
        add(c + END)

    guaranteed_pieces = len(vocab) - len(SPECIAL_TOKENS)
    if guaranteed_pieces > piece_budget:
        raise ValueError(
            f"guaranteed entries {guaranteed_pieces} exceed piece budget "
            f"{piece_budget}: STOP (reduce corpus char diversity or raise "
            "vocab_target via lead ruling)")

    for sym in symbols:
        if not isinstance(sym, str) or not sym:
            raise ValueError("BPE symbol must be a non-empty str")
        if MID in sym or BYTE_NS in sym:
            raise ValueError("BPE symbol contains a namespace char")
        if END in sym and not sym.endswith(END):
            raise ValueError("BPE symbol contains END away from the end")
        if sym == END:
            continue  # bare sentinel is never emitted
        if sym.endswith(END):
            spelling = sym                      # end piece
        elif len(sym) >= 2:
            spelling = MID + sym                # mid piece
        else:
            continue  # length-1 no-END initial symbol: covered by guarantees
        if spelling in vocab:
            continue
        if len(vocab) - len(SPECIAL_TOKENS) >= piece_budget:
            break  # deterministic truncation of BPE pieces at the budget
        add(spelling)

    for b in range(256):
        add(BYTE_NS + format(b, "02x"))

    ids = sorted(vocab.values())
    if ids != list(range(len(vocab))):
        raise ValueError("assembled vocab IDs are not contiguous from 0")
    if len(vocab) > vocab_target or len(vocab) > UINT16_VOCAB_MAX:
        raise ValueError("assembled vocab exceeds budget")
    for required in SPECIAL_TOKENS + FORCE_ATOMIC_ORDER:
        if required not in vocab:
            raise ValueError(f"required spelling missing after assembly: {required!r}")
    for c in ALNUM_SORTED:
        if MID + c not in vocab:
            raise ValueError(f"single-char fallback missing for {c!r}")
    for b in range(256):
        if BYTE_NS + format(b, "02x") not in vocab:
            raise ValueError(f"byte entry missing for 0x{b:02x}")
    return vocab


# ---------------------------------------------------------------------------
# Role derivation (mirror of src/option_roles.h derive_roles and
# tasks/phase1/gen.py build_option_roles; byte-identical canonical JSON)
# ---------------------------------------------------------------------------
def _is_numeric_spelling(tok: str) -> bool:
    if tok in ("-", "."):
        return True
    return bool(tok) and all("0" <= ch <= "9" for ch in tok)


def _canonical_role_payload(roles: dict) -> dict:
    return {k: v for k, v in roles.items() if k != "role_image_sha256"}


def canonical_role_json(roles: dict) -> bytes:
    """Byte-compatible with C++ canonical_role_json and gen.py's canonical
    json.dumps(roles, sort_keys=True, separators=(",", ":"))."""
    return json.dumps(_canonical_role_payload(roles), sort_keys=True,
                     separators=(",", ":")).encode("utf-8")


def derive_roles(vocab: dict, k_max: int = K_MAX_DEFAULT) -> dict:
    """Derive the option_roles v1 contract from the vocab (fail-closed)."""
    if isinstance(k_max, bool) or not isinstance(k_max, int) \
            or not (1 <= k_max <= 4096):
        raise ValueError(f"invalid k_max {k_max!r}")
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("vocab must be a non-empty dict")

    def require(tok, role):
        if tok not in vocab:
            raise ValueError(f"required token {tok!r} missing for {role}")
        return vocab[tok]

    option_number_ids = {}
    option_number_values = {}
    for k in range(1, k_max + 1):
        tok = str(k)
        vid = require(tok, f"option_number[{k}]")
        option_number_ids[tok] = vid
        option_number_values[str(vid)] = k
    roles = {
        "version": 1,
        "vocab_size": len(vocab),
        "sep_id": require("[SEP]", "sep_id"),
        "decide_id": require("[DECIDE]", "decide_id"),
        "option_keyword_ids": [require("option", "option_keyword_ids")],
        "colon_ids": [require(":", "colon_ids")],
        "option_number_ids": option_number_ids,
        "option_number_values": option_number_values,
        "numeric_value_ids": sorted(
            vid for tok, vid in vocab.items() if _is_numeric_spelling(tok)),
    }
    if not roles["numeric_value_ids"]:
        raise ValueError("numeric_value_ids is empty")
    roles["role_image_sha256"] = hashlib.sha256(
        canonical_role_json(roles)).hexdigest()
    return roles


def build_meta(vocab: dict, k_max: int = K_MAX_DEFAULT,
               max_seq_len: int = MAX_SEQ_LEN_DEFAULT,
               roles: dict | None = None) -> dict:
    """Emit the meta.json root (format.py validate_metadata-compatible)."""
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) \
            or not (1 <= max_seq_len <= 65535):
        raise ValueError(f"invalid max_seq_len {max_seq_len!r}")
    roles = roles if roles is not None else derive_roles(vocab, k_max)
    return {
        "vocab_size": len(vocab),
        "k_max": k_max,
        "pad_id": PAD_ID,
        "unk_id": UNK_ID,
        "cls_id": CLS_ID,
        "sep_id": SEP_ID,
        "decide_id": DECIDE_ID,
        "max_seq_len": max_seq_len,
        "option_roles": roles,
    }


def canonical_vocab_bytes(vocab: dict) -> bytes:
    """Canonical vocab.json bytes: json.dumps ensure_ascii=False (raw UTF-8;
    the C++ JSON parser round-trips raw UTF-8 bytes and \\u00XX escapes for
    cp<0x80 exactly, but corrupts \\u escapes >=0x80 — hence ensure_ascii=False)
    in ID order (insertion order == ID order by assembly)."""
    return json.dumps(vocab, ensure_ascii=False).encode("utf-8")


def canonical_meta_bytes(meta: dict) -> bytes:
    return json.dumps(meta, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# Apply: deterministic greedy longest-match with 3-level fallback
# ---------------------------------------------------------------------------
class NlTokenizer:
    """Vocab-self-contained deterministic apply (see module docstring)."""

    def __init__(self, vocab: dict, k_max: int = K_MAX_DEFAULT,
                 vocab_target: int = VOCAB_TARGET_DEFAULT):
        self._validate_and_index(vocab, k_max, vocab_target)
        self.vocab = dict(vocab)
        self.k_max = k_max
        self.unk_id = vocab["[UNK]"]
        self.roles = derive_roles(vocab, k_max)

    # -- load-time fail-closed validation ----------------------------------
    def _validate_and_index(self, vocab, k_max, vocab_target):
        if not isinstance(vocab, dict) or not vocab:
            raise ValueError("vocab must be a non-empty dict")
        ids = []
        for tok, vid in vocab.items():
            if not isinstance(tok, str):
                raise ValueError(f"non-string vocab token {tok!r}")
            if isinstance(vid, bool) or not isinstance(vid, int) or vid < 0:
                raise ValueError(f"invalid ID {vid!r} for {tok!r}")
            ids.append(vid)
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate token IDs")
        if sorted(ids) != list(range(len(vocab))):
            raise ValueError("token IDs not contiguous from 0")
        if len(vocab) > UINT16_VOCAB_MAX:
            raise ValueError("vocab exceeds uint16 interface")
        if len(vocab) > vocab_target:
            raise ValueError(f"vocab size {len(vocab)} exceeds target {vocab_target}")
        for i, s in enumerate(SPECIAL_TOKENS):
            if vocab.get(s) != i:
                raise ValueError(f"special {s} must have ID {i}")
        for s in FORCE_ATOMIC_ORDER:
            if s not in vocab:
                raise ValueError(f"FORCE_ATOMIC spelling missing: {s!r}")

        self.end_ids = {}      # end-piece spelling -> id
        self.mid_ids = {}      # mid-piece spelling (content len>=2) -> id
        self.single_ids = {}   # char -> id (MID-namespace, content len 1)
        self.byte_ids = [None] * 256
        byte_seen = set()
        for spelling, tid in vocab.items():
            cls = classify_spelling(spelling)
            if cls in ("special", "atomic"):
                continue  # bare class
            if cls == "byte":
                b = int(spelling[len(BYTE_NS):], 16)
                if b in byte_seen:
                    raise ValueError(f"duplicate byte entry for 0x{b:02x}")
                byte_seen.add(b)
                self.byte_ids[b] = tid
                continue
            if cls == "single":
                content = spelling[len(MID):]
                if content in self.single_ids:
                    raise ValueError(f"duplicate single-char entry {content!r}")
                self.single_ids[content] = tid
                continue
            if cls == "mid":
                self.mid_ids[spelling] = tid
                continue
            # cls == "end"
            self.end_ids[spelling] = tid
        if any(b is None for b in self.byte_ids) or len(byte_seen) != 256:
            raise ValueError("all 256 byte entries are mandatory (UNK-unreachable "
                             "construction guarantee)")
        derive_roles(vocab, k_max)  # fail-closed role derivability

    # -- apply ---------------------------------------------------------------
    def _encode_items(self, tok: str) -> list[tuple[int, str, str, str]]:
        """Single source of truth: list of (id, spelling, kind, detail).

        kind is 'atomic'|'end'|'mid'|'single'|'byte'; detail is the matched
        surface content. Fail-closed unless tok is a regex-reachable base
        token; UNK unreachable (explicit assertion)."""
        _check_base_token(tok)
        vocab = self.vocab
        if tok in FORCE_ATOMIC:
            return [(vocab[tok], tok, "atomic", tok)]  # guaranteed present
        out = []
        i = 0
        n = len(tok)
        end_ids = self.end_ids
        mid_ids = self.mid_ids
        single_ids = self.single_ids
        byte_ids = self.byte_ids
        while i < n:
            # Level 1a: end piece covering the whole remaining suffix.
            sp = tok[i:] + END
            pid = end_ids.get(sp)
            if pid is not None:
                out.append((pid, sp, "end", tok[i:]))
                i = n
                break
            # Level 1b: mid piece, longest first (unique longest match: equal-
            # length matches are identical strings, so no tie-break is needed).
            matched = False
            for L in range(n - i - 1, 1, -1):
                content = tok[i:i + L]
                sp = MID + content
                pid = mid_ids.get(sp)
                if pid is not None:
                    out.append((pid, sp, "mid", content))
                    i += L
                    matched = True
                    break
            if matched:
                continue
            # Level 2: single-char fallback (MID+c, guaranteed for [a-z0-9]).
            c = tok[i]
            sid = single_ids.get(c)
            if sid is not None:
                out.append((sid, MID + c, "single", c))
                i += 1
                continue
            # Level 3: UTF-8 byte fallback (all 256 byte entries mandatory).
            for b in c.encode("utf-8"):
                out.append((byte_ids[b], byte_spelling(b), "byte", c))
            i += 1
        assert self.unk_id not in [x[0] for x in out], \
            "UNK unreachable by construction"
        return out

    def encode_token(self, tok: str) -> list[int]:
        """Encode one base token; UNK is unreachable (explicit assertion).

        Fail-closed unless tok is a regex-reachable base token."""
        return [x[0] for x in self._encode_items(tok)]

    # -- pod-nl-native format_nl1.py tokenizer protocol ----------------------
    # (see docs/nl1-tokenizer-interface.md §4 and their
    # evals/od-adapter/NL1-NATIVE-INTERFACE.md §4)
    def base_tokenize(self, text: str) -> list[str]:
        """Pinned regex pretokenization, byte-identical to format.py
        `tokenize` for ALL inputs (pure TOKEN_RE over text.lower(); does not
        raise). Fail-closed validation happens in encode_base_token."""
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        return TOKEN_RE.findall(text.lower())

    def encode_base_token(self, tok: str) -> list[int]:
        """Protocol alias of encode_token: raises ValueError on unencodable
        input (fail-closed, never silent UNK)."""
        return self.encode_token(tok)

    def spellings_of_base_token(self, tok: str) -> list[str]:
        """Piece spellings aligned 1:1 with encode_base_token IDs."""
        return [x[1] for x in self._encode_items(tok)]

    def spellings_of(self, text: str) -> list[str]:
        out = []
        for tok in self.base_tokenize(text):
            out.extend(self.spellings_of_base_token(tok))
        return out

    def encode_text(self, text: str) -> list[int]:
        """Base-tokenize (pinned regex) then encode each base token."""
        out = []
        for tok in self.base_tokenize(text):
            out.extend(self.encode_base_token(tok))
        assert self.unk_id not in out, "UNK unreachable by construction"
        return out

    def encode_token_spans(self, tok: str):
        """encode_token plus per-ID provenance: list of (id, kind, detail)
        where kind is 'atomic'|'end'|'mid'|'single'|'byte'. Test/support API
        used to prove role IDs appear only at whole-token atomic positions."""
        return [(x[0], x[2], x[3]) for x in self._encode_items(tok)]


def validate_interchange_json_bytes(data) -> bytes:
    """Fail-closed guard for every interchange JSON (lead instruction:
    "Preserve ensure_ascii=False/raw UTF-8 in every interchange JSON; C++ \\u
    decoding is not Unicode-safe").

    The native C++ JSON parser (src/common.h) decodes \\uXXXX escapes exactly
    only for code points < 0x80 and replaces cp >= 0x80 with '?' — so any
    interchange JSON carrying non-ASCII content MUST be raw UTF-8
    (json.dumps(..., ensure_ascii=False)). This guard rejects bytes containing
    a \\u escape with code point >= 0x80 (string-aware scan; escaped
    backslashes handled correctly, so a literal "\\u00e9" text inside a string
    is NOT a false positive) and bytes that are not valid UTF-8. Escapes with
    cp < 0x80 (e.g. \\u0001 for the namespace chars) are allowed — the C++
    parser decodes those exactly. Returns data unchanged when compliant.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("interchange JSON must be bytes")
    data = bytes(data)
    data.decode("utf-8")  # strict: fail closed on invalid UTF-8
    i, n = 0, len(data)
    in_str = False
    while i < n:
        c = data[i]
        if not in_str:
            if c == 0x22:  # '"'
                in_str = True
            i += 1
            continue
        if c == 0x22:
            in_str = False
            i += 1
            continue
        if c == 0x5C:  # backslash
            if i + 1 >= n:
                raise ValueError("truncated escape in interchange JSON")
            e = data[i + 1]
            if e == 0x75:  # 'u'
                hex4 = data[i + 2:i + 6]
                if len(hex4) != 4:
                    raise ValueError("bad \\u escape in interchange JSON")
                try:
                    cp = int(hex4.decode("ascii"), 16)
                except (ValueError, UnicodeDecodeError):
                    raise ValueError("bad \\u escape hex in interchange JSON")
                if cp >= 0x80:
                    raise ValueError(
                        f"unsafe \\u{cp:04x} escape (cp >= 0x80): the native C++ "
                        "JSON parser is not Unicode-safe (decodes it as '?'); "
                        "write every interchange JSON with ensure_ascii=False "
                        "(raw UTF-8)")
                i += 6
                continue
            i += 2  # any other single-char escape (\\ \" \/ \b \f \n \r \t)
            continue
        i += 1
    return data


def load_vocab(path) -> dict:
    data = Path(path).read_bytes()
    validate_interchange_json_bytes(data)
    vocab = json.loads(data.decode("utf-8"))
    if not isinstance(vocab, dict):
        raise ValueError("vocab.json root must be an object")
    return vocab


def load_meta(path) -> dict:
    data = Path(path).read_bytes()
    validate_interchange_json_bytes(data)
    meta = json.loads(data.decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("meta.json root must be an object")
    return meta


def load_tokenizer(vocab_path, meta_path=None, k_max: int = K_MAX_DEFAULT,
                   vocab_target: int = VOCAB_TARGET_DEFAULT) -> NlTokenizer:
    vocab = load_vocab(vocab_path)
    if meta_path is not None:
        meta = load_meta(meta_path)
        if meta.get("vocab_size") != len(vocab):
            raise ValueError("meta vocab_size mismatch")
        if meta.get("k_max") != k_max:
            raise ValueError("meta k_max mismatch")
        roles = meta.get("option_roles")
        if not isinstance(roles, dict):
            raise ValueError("meta missing option_roles")
        expected = derive_roles(vocab, k_max)
        if roles != expected:
            raise ValueError("meta option_roles do not match vocab-derived contract")
    return NlTokenizer(vocab, k_max=k_max, vocab_target=vocab_target)


# ---------------------------------------------------------------------------
# pod-nl-native format_nl1.py protocol entry point
# ---------------------------------------------------------------------------
FIXTURE_MAX_SYMBOLS = 600  # pinned synthetic-fixture BPE budget (non-OD)


def build_fixture_vocab(max_symbols: int = FIXTURE_MAX_SYMBOLS) -> dict:
    """Deterministic synthetic-fixture vocab (non-OD; NOT for training).

    With the pinned defaults this reproduces the published fixture vocab
    byte-identically (see docs/nl1-tokenizer-interface.md §6 SHAs)."""
    from collections import Counter
    counts = Counter()
    multibyte = set()
    for line in synthetic_fixture_lines():
        for tok in tokenize(line):
            counts[tok] += 1
            for ch in tok:
                if ord(ch) >= 0x80:
                    multibyte.add(ch)
    if not counts:
        raise ValueError("fixture corpus produced no base tokens")
    symbols, _merges = train_bpe(dict(counts), max_symbols)
    return assemble_vocab(symbols, multibyte)


def build_tokenizer(vocab=None, k_max: int = K_MAX_DEFAULT,
                    vocab_target: int = VOCAB_TARGET_DEFAULT) -> NlTokenizer:
    """Standardized entry point required by pod-nl-native's format_nl1.py
    tokenizer protocol (`--tokenizer-module`): build_tokenizer(vocab) ->
    object exposing .vocab .base_tokenize .encode_base_token
    .spellings_of_base_token .encode_text .spellings_of.

    vocab: dict spelling->id, a path to a vocab.json, or None. None builds
    the deterministic SYNTHETIC FIXTURE vocab (pinned FIXTURE_MAX_SYMBOLS;
    for interface testing only — the final NL1 vocab is produced by
    `train` on lead's approved non-OD manifest and passed in explicitly).
    """
    if vocab is None:
        vocab = build_fixture_vocab()
    elif isinstance(vocab, (str, Path)):
        vocab = load_vocab(vocab)
    if not isinstance(vocab, dict):
        raise ValueError("vocab must be a dict, a path to vocab.json, or None")
    return NlTokenizer(vocab, k_max=k_max, vocab_target=vocab_target)


# ---------------------------------------------------------------------------
# Lead ruling (intersection row mask, A1-only): reference-guard helpers
# ---------------------------------------------------------------------------
def _vocab_and_roles(vocab_or_tok, k_max: int):
    """Duck-typed (robust across importlib module instances, which is how
    pod-nl-native's format_nl1.py loads this module): accept any object with
    a dict `.vocab`, or a plain vocab dict. Roles are always re-derived from
    vocab+k_max (never trusted from the object)."""
    vocab = getattr(vocab_or_tok, "vocab", None)
    if isinstance(vocab, dict):
        return vocab, derive_roles(vocab, k_max)
    if isinstance(vocab_or_tok, dict):
        return vocab_or_tok, derive_roles(vocab_or_tok, k_max)
    raise ValueError("expected a tokenizer object with .vocab or a vocab dict")


def _as_tokenizer(vocab_or_tok, k_max: int):
    """Duck-typed tokenizer resolution for helpers that must encode."""
    if isinstance(getattr(vocab_or_tok, "vocab", None), dict) and \
            callable(getattr(vocab_or_tok, "encode_token", None)):
        return vocab_or_tok
    if isinstance(vocab_or_tok, dict):
        return NlTokenizer(vocab_or_tok, k_max=k_max)
    raise ValueError("expected a tokenizer object or a vocab dict")


def _reference_encode_text(text: str, vocab: dict) -> list[int]:
    """Word-level reference encoding: FORCE_ATOMIC role spellings map to their
    vocab IDs; every other base token maps to [UNK] (mirrors the incumbent
    word-level line's role-table behavior exactly; UNK is in no role table).
    Pure pinned regex (byte-identical to format.py tokenize)."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    unk = vocab["[UNK]"]
    out = []
    for t in TOKEN_RE.findall(text.lower()):
        if t in FORCE_ATOMIC:
            if t not in vocab:
                raise ValueError(f"FORCE_ATOMIC spelling {t!r} missing from vocab")
            out.append(vocab[t])
        else:
            out.append(unk)
    return out


def _a1_row_ids(encode, state_text, instructions_text, option_texts, vocab):
    """A1 row layout mirror of format_nl1.format_a1_row / format.py:
    [CLS] state [SEP] instructions [SEP] (option [SEP])*K [DECIDE]."""
    cls_id, sep_id, dec_id = vocab["[CLS]"], vocab["[SEP]"], vocab["[DECIDE]"]
    ids = [cls_id]
    ids.extend(encode(state_text))
    ids.append(sep_id)
    ids.extend(encode(instructions_text))
    ids.append(sep_id)
    for opt in option_texts:
        ids.extend(encode(opt))
        ids.append(sep_id)
    ids.append(dec_id)
    return ids


def reference_row_mask(state_text: str, instructions_text: str,
                       option_texts, vocab_or_tok,
                       k_max: int = K_MAX_DEFAULT) -> bool:
    """Word-level reference guard mask (lead ruling: intersection row mask,
    A1-only). Returns True iff the word-level reference line would ACCEPT
    this A1 row:

      (a) incumbent producer guard — the any-candidate rule on STATE base
          tokens, mirroring format.py validate_a1_state_for_option_roles
          (reject when an "option" token is followed by ":", an option
          number 1..k_max, or has ":" two positions later); and
      (b) the production runtime guard — validate_sequence_spans over the
          word-level reference encoding of the full A1 row (role spellings
          -> role IDs, all other base tokens -> [UNK]).

    NL1 must reject every row for which this returns False (intersection row
    mask; no prose escaping, no fallback acceptance). Raises ValueError on
    degraded vocabs or out-of-domain input (namespace chars / surrogates —
    fail-closed)."""
    vocab, roles = _vocab_and_roles(vocab_or_tok, k_max)
    if not isinstance(state_text, str) or not isinstance(instructions_text, str):
        raise TypeError("state/instructions must be str")
    option_texts = list(option_texts)
    _check_text(state_text, "state text")
    _check_text(instructions_text, "instructions text")
    for opt in option_texts:
        if not isinstance(opt, str):
            raise TypeError("option texts must be str")
        _check_text(opt, "option text")
    # (a) producer-level any-candidate rule on state base tokens
    number_tokens = frozenset(str(k) for k in range(1, k_max + 1))
    tokens = TOKEN_RE.findall(state_text.lower())
    for index, token in enumerate(tokens):
        if token != "option":
            continue
        nxt = tokens[index + 1] if index + 1 < len(tokens) else None
        aft = tokens[index + 2] if index + 2 < len(tokens) else None
        if nxt == ":" or nxt in number_tokens or aft == ":":
            return False
    # (b) runtime span guard over the word-level reference encoding
    row = _a1_row_ids(lambda t: _reference_encode_text(t, vocab),
                      state_text, instructions_text, option_texts, vocab)
    ok, _err = py_validate_sequence_spans(roles, row, k_max)
    return bool(ok)


def intersection_row_mask(state_text: str, instructions_text: str,
                          option_texts, tok,
                          k_max: int = K_MAX_DEFAULT) -> bool:
    """Full intersection row mask (lead ruling, A1-only): True iff BOTH the
    word-level reference guard (reference_row_mask) and the NL1 piece-level
    guard (production validate_sequence_spans over the NL1 encoding of the
    same A1 row) accept the row. Drop-in for format_nl1.py: reject the row
    when this returns False. Raises ValueError on unencodable input
    (fail-closed). Duck-typed: accepts any tokenizer object exposing .vocab
    and .encode_text (robust across importlib module instances)."""
    if not isinstance(getattr(tok, "vocab", None), dict) or \
            not callable(getattr(tok, "encode_text", None)):
        raise ValueError("intersection_row_mask requires a tokenizer object "
                         "with .vocab and .encode_text")
    if not reference_row_mask(state_text, instructions_text, option_texts,
                             tok, k_max):
        return False
    vocab, roles = _vocab_and_roles(tok, k_max)
    row = _a1_row_ids(tok.encode_text, state_text, instructions_text,
                     option_texts, vocab)
    ok, _err = py_validate_sequence_spans(roles, row, k_max)
    return bool(ok)


def numeric_mask_complete(text: str, vocab_or_tok,
                          k_max: int = K_MAX_DEFAULT) -> bool:
    """Fail-closed numeric-mask helper. Returns True iff every numeric-
    spelling base token in text (spellings "-", ".", or ASCII [0-9]+) encodes
    entirely to numeric_value_ids members — i.e. is mask-readable exactly
    like the incumbent word-level line. Under this vocab, multi-digit numeric
    runs emit sentinel-namespaced pieces (not mask-numeric), so this returns
    False for any text containing a multi-digit numeric base token; single-
    char numerics ("-", ".", "0".."9") are atomic and mask-numeric. Consumers
    that rely on the numeric mask must reject rows where this is False (or
    the model must parse numerics piece-level — see interface spec §7).
    Raises ValueError on unencodable input (fail-closed)."""
    vocab, roles = _vocab_and_roles(vocab_or_tok, k_max)
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    _check_text(text, "text")  # fail-closed on namespace chars / surrogates
    tok = _as_tokenizer(vocab_or_tok, k_max)
    numeric_ids = set(roles["numeric_value_ids"])
    for t in TOKEN_RE.findall(text.lower()):
        if not _is_numeric_spelling(t):
            continue
        for tid in tok.encode_token(t):
            if tid not in numeric_ids:
                return False
    return True


# ---------------------------------------------------------------------------
# Python mirror of production validate_sequence_spans (src/option_roles.h)
# ---------------------------------------------------------------------------
def py_validate_sequence_spans(roles: dict, tokens: list[int], k: int):
    """Exact port of option_roles_detail::validate_sequence_spans.

    Returns (ok, error). Differential-tested against the production C++
    function via tools/nl_tokenizer_span_cpu_test.cpp.
    """
    del k  # count mismatch remains a device-side fallback, as in the control
    sep_id = roles["sep_id"]
    sep = -1
    for t in range(1, len(tokens)):
        if tokens[t] == sep_id:
            sep = t
            break
    if sep < 0:
        return True, ""
    kw = set(roles["option_keyword_ids"])
    colon = set(roles["colon_ids"])
    id_to_value = {int(i): v for i, v in roles["option_number_values"].items()}

    def number_value(tok):
        return id_to_value.get(tok, 0)

    def header_number(t):
        if t < 0 or t + 2 >= sep:
            return 0
        if tokens[t] not in kw:
            return 0
        value = number_value(tokens[t + 1])
        if value <= 0:
            return 0
        if tokens[t + 2] not in colon:
            return 0
        return value

    header_count = 0
    for t in range(1, sep):
        if tokens[t] not in kw:
            continue
        has_number = t + 1 < sep
        has_colon = t + 2 < sep
        candidate = has_number and (
            tokens[t + 1] in colon or number_value(tokens[t + 1]) > 0)
        if has_colon and tokens[t + 2] in colon:
            candidate = True
        if not candidate:
            continue
        if not has_colon:
            return False, f"truncated option header at token {t}"
        value = header_number(t)
        if value <= 0:
            return False, f"malformed or noncanonical option header at token {t}"
        header_count += 1
        if value != header_count:
            return False, (f"nonsequential option header at token {t}: "
                           f"expected {header_count}, got {value}")
    return True, ""


# ---------------------------------------------------------------------------
# Non-OD sequence-inflation measurement harness
# ---------------------------------------------------------------------------
def percentile(sorted_values: list[float], p: float) -> float:
    """Type-7 linear-interpolation percentile over sorted values (p in [0,1])."""
    if not sorted_values:
        raise ValueError("percentile of empty sequence")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p outside [0,1]")
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    h = (n - 1) * p
    lo = int(h)
    frac = h - lo
    if lo + 1 >= n:
        return float(sorted_values[-1])
    return float(sorted_values[lo] + frac * (sorted_values[lo + 1] - sorted_values[lo]))


def sequence_inflation_stats(tok: NlTokenizer, documents: list[str]) -> dict:
    """Per-document sequence inflation vs the word-level reference (1 ID per
    base token). Non-OD text only. Empty documents are skipped and counted.

    Returns aggregate stats: per-document ratio n_ids/n_base percentiles
    (p50/p95/p99/p99.9/max, type-7 interpolation), mean ratio, and totals.
    """
    ratios = []
    total_base = 0
    total_ids = 0
    skipped_empty = 0
    for doc in documents:
        base = tokenize(doc)
        if not base:
            skipped_empty += 1
            continue
        n_ids = 0
        for t in base:
            n_ids += len(tok.encode_token(t))
        total_base += len(base)
        total_ids += n_ids
        ratios.append(n_ids / len(base))
    ratios.sort()
    if not ratios:
        raise ValueError("no non-empty documents")
    return {
        "documents": len(ratios),
        "skipped_empty_documents": skipped_empty,
        "total_base_tokens": total_base,
        "total_ids": total_ids,
        "mean_units_per_base_token": total_ids / total_base,
        "ratio_p50": percentile(ratios, 0.50),
        "ratio_p95": percentile(ratios, 0.95),
        "ratio_p99": percentile(ratios, 0.99),
        "ratio_p999": percentile(ratios, 0.999),
        "ratio_max": float(ratios[-1]),
        "ratio_mean": sum(ratios) / len(ratios),
        "percentile_method": "type-7 linear interpolation over per-document "
                             "n_ids/n_base ratios, sorted ascending",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def byte_spelling(b: int) -> str:
    """Canonical spelling of the byte-fallback entry for byte value b."""
    if isinstance(b, bool) or not isinstance(b, int) or not 0 <= b <= 255:
        raise ValueError(f"byte out of range: {b!r}")
    return BYTE_NS + format(b, "02x")


def classify_spelling(spelling: str) -> str:
    """Classify a vocab spelling: 'special' | 'atomic' | 'single' | 'mid' |
    'end' | 'byte'. Fail-closed on malformed or unclassifiable bare
    spellings (the role-collision guard: only specials and FORCE_ATOMIC role
    spellings may be bare). Single source of truth shared by load validation
    and the published spelling conventions."""
    if not isinstance(spelling, str) or not spelling:
        raise ValueError(f"invalid spelling {spelling!r}")
    if spelling in SPECIAL_TOKENS:
        return "special"
    if spelling in FORCE_ATOMIC:
        return "atomic"
    if spelling.startswith(BYTE_NS):
        hexs = spelling[len(BYTE_NS):]
        if len(hexs) != 2 or any(c not in "0123456789abcdef" for c in hexs):
            raise ValueError(f"malformed byte-entry spelling {spelling!r}")
        return "byte"
    if spelling.startswith(MID):
        content = spelling[len(MID):]
        if not content:
            raise ValueError("empty mid-namespace content")
        _check_text(content, "mid-namespace content")
        if len(content.encode("utf-8")) == 1:
            if content.isspace():
                raise ValueError("single-char fallback entry is whitespace")
            return "single"
        if not all("0" <= c <= "9" or "a" <= c <= "z" for c in content):
            raise ValueError(f"mid-piece content not pure [a-z0-9]: {content!r}")
        return "mid"
    if spelling.endswith(END):
        content = spelling[:-1]
        if not content:
            raise ValueError("empty end-piece content")
        _check_text(content, "end-piece content")
        return "end"
    raise ValueError(
        f"unclassifiable bare spelling {spelling!r}: only specials and "
        "FORCE_ATOMIC role spellings may be bare (role-collision guard)")


def _read_corpus_files(paths) -> tuple[list[str], list[dict]]:
    """Read UTF-8 text files fail-closed; one document per line."""
    documents = []
    file_records = []
    for p in paths:
        path = Path(p)
        data = path.read_bytes()
        text = data.decode("utf-8")  # fail-closed on invalid UTF-8
        _check_text(text, f"corpus file {path}")
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        documents.extend(lines)
        file_records.append({
            "path": str(path),
            "sha256": _sha256_bytes(data),
            "bytes": len(data),
            "lines": len(lines),
        })
    return documents, file_records


def _load_manifest(path) -> list[dict]:
    data = Path(path).read_bytes()
    manifest = json.loads(data.decode("utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"manifest format must be {MANIFEST_FORMAT!r}")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("manifest files must be a non-empty list")
    for rec in files:
        if not isinstance(rec, dict):
            raise ValueError("manifest file record must be an object")
        for field in ("path", "sha256", "bytes"):
            if field not in rec:
                raise ValueError(f"manifest file record missing {field!r}")
    return files


def cmd_train(args) -> int:
    if args.manifest:
        files = _load_manifest(args.manifest)
        paths = []
        for rec in files:
            p = Path(rec["path"])
            data = p.read_bytes()
            if _sha256_bytes(data) != rec["sha256"]:
                raise ValueError(f"manifest rehash mismatch: {p}")
            if len(data) != rec["bytes"]:
                raise ValueError(f"manifest byte-count mismatch: {p}")
            paths.append(p)
        manifest_sha = _sha256_bytes(Path(args.manifest).read_bytes())
    else:
        if not args.corpus:
            raise ValueError("train requires --manifest or --corpus")
        paths = [Path(p) for p in args.corpus]
        manifest_sha = None

    documents, file_records = _read_corpus_files(paths)
    counts = Counter()
    multibyte_chars = set()
    for doc in documents:
        for tok in tokenize(doc):
            counts[tok] += 1
            for ch in tok:
                if ord(ch) >= 0x80:
                    multibyte_chars.add(ch)
    if not counts:
        raise ValueError("corpus produced no base tokens")

    symbols, merges = train_bpe(dict(counts), args.max_symbols)
    vocab = assemble_vocab(symbols, multibyte_chars, args.vocab_target)
    roles = derive_roles(vocab, args.k_max)
    meta = build_meta(vocab, args.k_max, args.max_seq_len, roles)

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        raise ValueError(f"out_dir already exists (fail-closed): {out_dir}")
    out_dir.mkdir(parents=True)

    vocab_bytes = canonical_vocab_bytes(vocab)
    meta_bytes = canonical_meta_bytes(meta)
    (out_dir / "vocab.json").write_bytes(vocab_bytes)
    (out_dir / "meta.json").write_bytes(meta_bytes)

    merge_seq_sha = _sha256_bytes(json.dumps(merges).encode("utf-8"))
    report = {
        "stage": "nl1-tokenizer-train",
        "deterministic": True,
        "non_od_input_only": True,
        "hyperparameters": {
            "vocab_target": args.vocab_target,
            "max_symbols": args.max_symbols,
            "k_max": args.k_max,
            "max_seq_len": args.max_seq_len,
            "token_re": TOKEN_RE.pattern,
            "lowercase": "python-str-lower",
            "sentinel_end": f"U+{ord(END):04X}",
            "sentinel_mid": f"U+{ord(MID):04X}",
            "byte_namespace": f"U+{ord(BYTE_NS):04X}",
            "pair_order": "(-weighted_count, left, right) code-point order",
            "merge_application": "left-to-right non-overlapping",
            "percentile_method": "type-7 linear interpolation",
        },
        "manifest_sha256": manifest_sha,
        "input_files": file_records,
        "corpus_token_occurrences": sum(counts.values()),
        "corpus_unique_tokens": len(counts),
        "corpus_multibyte_chars": len(multibyte_chars),
        "initial_symbols": len(symbols) - len(merges),
        "merges_learned": len(merges),
        "merge_sequence_sha256": merge_seq_sha,
        "symbols_total": len(symbols),
        "vocab_size": len(vocab),
        "vocab_sha256": _sha256_bytes(vocab_bytes),
        "vocab_file_sha256": _sha256_bytes((out_dir / "vocab.json").read_bytes()),
        "meta_sha256": _sha256_bytes(meta_bytes),
        "meta_file_sha256": _sha256_bytes((out_dir / "meta.json").read_bytes()),
        "role_image_sha256": roles["role_image_sha256"],
        "numeric_value_ids": roles["numeric_value_ids"],
    }
    report_bytes = json.dumps(report, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":")).encode("utf-8")
    (out_dir / "train_report.json").write_bytes(report_bytes)
    print(json.dumps({
        "vocab_size": len(vocab),
        "vocab_sha256": report["vocab_sha256"],
        "meta_sha256": report["meta_sha256"],
        "role_image_sha256": report["role_image_sha256"],
        "merges_learned": len(merges),
        "train_report_sha256": _sha256_bytes(report_bytes),
    }, indent=1))
    return 0


def cmd_apply(args) -> int:
    tok = load_tokenizer(args.vocab, args.meta, k_max=args.k_max)
    documents, _ = _read_corpus_files([args.input])
    out_path = Path(args.out)
    if out_path.exists():
        raise ValueError(f"out already exists (fail-closed): {out_path}")
    with open(out_path, "w", encoding="utf-8") as handle:
        for doc in documents:
            handle.write(json.dumps(tok.encode_text(doc),
                                    ensure_ascii=False) + "\n")
    print(json.dumps({"documents": len(documents),
                      "out_sha256": _sha256_bytes(out_path.read_bytes())}, indent=1))
    return 0


def cmd_inflate(args) -> int:
    if "opendecisions" in str(args.input).lower():
        raise ValueError("refusing OD-named input: non-OD text only")
    tok = load_tokenizer(args.vocab, args.meta, k_max=args.k_max)
    documents, file_records = _read_corpus_files([args.input])
    stats = sequence_inflation_stats(tok, documents)
    stats["input_files"] = file_records
    stats["non_od_input_only"] = True
    out_bytes = json.dumps(stats, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")).encode("utf-8")
    if args.out:
        out_path = Path(args.out)
        if out_path.exists():
            raise ValueError(f"out already exists (fail-closed): {out_path}")
        out_path.write_bytes(out_bytes)
    print(json.dumps(stats, indent=1))
    return 0


def cmd_verify(args) -> int:
    tok = load_tokenizer(args.vocab, args.meta, k_max=args.k_max)
    vocab_bytes = Path(args.vocab).read_bytes()
    meta_bytes = Path(args.meta).read_bytes() if args.meta else b""
    print(json.dumps({
        "vocab_size": len(tok.vocab),
        "vocab_sha256": _sha256_bytes(vocab_bytes),
        "meta_sha256": _sha256_bytes(meta_bytes) if meta_bytes else None,
        "role_image_sha256": tok.roles["role_image_sha256"],
        "numeric_value_ids": tok.roles["numeric_value_ids"],
        "k_max": tok.k_max,
        "load_validation": "PASS",
    }, indent=1))
    return 0


def cmd_synthetic_fixture(args) -> int:
    out = Path(args.out)
    if out.exists():
        raise ValueError(f"out already exists (fail-closed): {out}")
    data = ("\n".join(synthetic_fixture_lines()) + "\n").encode("utf-8")
    out.write_bytes(data)
    print(json.dumps({"lines": len(synthetic_fixture_lines()),
                      "bytes": len(data),
                      "sha256": _sha256_bytes(data)}, indent=1))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train")
    p.add_argument("--manifest", default=None,
                   help=f"JSON input manifest (format {MANIFEST_FORMAT!r}); "
                        "rehashed fail-closed before any training")
    p.add_argument("--corpus", nargs="*", default=None,
                   help="plain UTF-8 text files (synthetic fixtures only)")
    p.add_argument("--out-dir", required=True, help="NEW output directory")
    p.add_argument("--vocab-target", type=int, default=VOCAB_TARGET_DEFAULT)
    p.add_argument("--max-symbols", type=int, required=True)
    p.add_argument("--k-max", type=int, default=K_MAX_DEFAULT)
    p.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN_DEFAULT)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("apply")
    p.add_argument("--vocab", required=True)
    p.add_argument("--meta", default=None)
    p.add_argument("--k-max", type=int, default=K_MAX_DEFAULT)
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("inflate")
    p.add_argument("--vocab", required=True)
    p.add_argument("--meta", default=None)
    p.add_argument("--k-max", type=int, default=K_MAX_DEFAULT)
    p.add_argument("--input", required=True, help="non-OD text, one document per line")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_inflate)

    p = sub.add_parser("verify")
    p.add_argument("--vocab", required=True)
    p.add_argument("--meta", default=None)
    p.add_argument("--k-max", type=int, default=K_MAX_DEFAULT)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("synthetic-fixture")
    p.add_argument("--out", required=True,
                   help="NEW file for the deterministic synthetic non-OD corpus")
    p.set_defaults(func=cmd_synthetic_fixture)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
