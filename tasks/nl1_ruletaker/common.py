#!/usr/bin/env python3
"""Shared utilities for the NL1 RuleTaker Stage-0 package (CPU-only).

Deterministic helpers: rig tokenizer, normalization, hashing, secure writes,
and a parser for the official RuleTaker meta-file lisp representations.

Representation grammar (from the official zip README, verified against data):
  literal  := "(" qstr qstr qstr qstr ")"          (arg1 rel arg2 polarity)
  rule     := "(" "(" literal* ")" "->" literal ")"
  polarity := "+" | "-" | "~"   ('~' = negation-as-failure, lhs only)
  rel "is" := attribute predicate: pred=arg2, args=[arg1]
  else     := relation predicate:  pred=rel,  args=[arg1, arg2]
Variables (grounded over rulebase constants): "something", "someone".
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

DATA_ROOT = Path("/home/carlid/dev/m5-external-data/nl1-ruletaker-20261227")
EXTRACTED = DATA_ROOT / "extracted"
OD_CACHE = Path(
    "/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/"
    "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl"
)
OD_SHA256 = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
SCORE_PY_SHA256 = "478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377"
ZIP_SHA256 = "080c8bca836603d9fea040e5a242bbd281f631255ca83428b7141ebf7f3deb0c"
REPO_COMMIT = "abaacec9364992eff5ec4555b837e20fee2f2ff0"
LICENSE_BLOB = "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64"
README_BLOB = "3e7a26e7f562638b6d5448b003ae4ec0534664a1"

TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")
VARIABLES = frozenset({"something", "someone"})
PACK_VARIANTS = ("depth-0", "depth-1")
SPLITS = ("train", "dev", "test")
SPLIT_SEED = "nl1-rt-split-v1"

CWA_INSTR = "Given the rulebase, is the following statement true or false? Statement: "
OWA_INSTR = "Given the rulebase, is the following statement true, false, or unknown? Statement: "
CWA_CRITERIA = {"1": "true", "2": "false"}
OWA_CRITERIA = {"1": "true", "2": "false", "3": "unknown"}


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def norm(text: str) -> str:
    return " ".join(tokenize(text))


def alpha_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t.isalpha()]


def shingles(tokens: list[str], n: int = 12) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def secure_write(path: Path, data: bytes) -> None:
    """Write a file 0600, failing rather than following symlinks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    os.chmod(path, 0o600)


def secure_write_text(path: Path, text: str) -> None:
    secure_write(path, text.encode("utf-8"))


def iter_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


# ---------------------------------------------------------------------------
# Lisp representation parser (official meta files)
# ---------------------------------------------------------------------------

class RepParseError(ValueError):
    pass


def _tokenize_rep(s: str) -> list[str]:
    """Tokenize a representation string: parens, ->, and quoted strings."""
    tokens: list[str] = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
        elif c in "()":
            tokens.append(c)
            i += 1
        elif s.startswith("->", i):
            tokens.append("->")
            i += 2
        elif c == '"':
            j = i + 1
            buf = []
            while j < n:
                if s[j] == "\\" and j + 1 < n:
                    buf.append(s[j + 1])
                    j += 2
                elif s[j] == '"':
                    break
                else:
                    buf.append(s[j])
                    j += 1
            if j >= n:
                raise RepParseError("unterminated string")
            tokens.append("".join(buf))
            i = j + 1
        else:
            raise RepParseError(f"unexpected char {c!r} at {i}")
    return tokens


def _parse_sexp(tokens: list[str], pos: int):
    """Parse one sexp starting at pos; returns (node, next_pos).

    node is either a str (atom) or a list (list)."""
    if pos >= len(tokens):
        raise RepParseError("unexpected end")
    tok = tokens[pos]
    if tok == "(":
        items = []
        pos += 1
        while True:
            if pos >= len(tokens):
                raise RepParseError("unclosed paren")
            if tokens[pos] == ")":
                return items, pos + 1
            node, pos = _parse_sexp(tokens, pos)
            items.append(node)
    elif tok == ")":
        raise RepParseError("unexpected )")
    else:
        return tok, pos + 1


def parse_rep(s: str):
    tokens = _tokenize_rep(s)
    node, pos = _parse_sexp(tokens, 0)
    if pos != len(tokens):
        raise RepParseError("trailing tokens")
    return node


def literal_from_sexp(node) -> "Literal":
    """('arg1' 'rel' 'arg2' 'pol') -> Literal."""
    if not isinstance(node, list) or len(node) != 4 or any(
            not isinstance(x, str) for x in node):
        raise RepParseError(f"bad literal: {node!r}")
    arg1, rel, arg2, pol = node
    if pol not in ("+", "-", "~"):
        raise RepParseError(f"bad polarity {pol!r}")
    if rel == "is":
        pred, args = arg2, (arg1,)
    else:
        pred, args = rel, (arg1, arg2)
    return Literal(pred=pred, args=args, sign=pol)


class Literal:
    """A signed ground-able literal: pred(args) with sign +/- ( ~ = NAF lhs)."""

    __slots__ = ("pred", "args", "sign")

    def __init__(self, pred: str, args: tuple[str, ...], sign: str):
        self.pred = pred
        self.args = args
        self.sign = sign

    def key(self) -> tuple:
        return (self.pred, self.args, self.sign)

    def atom_key(self) -> tuple:
        """Positive-atom identity ignoring sign (for NAF checks)."""
        return (self.pred, self.args)

    def ground(self, mapping: dict[str, str]) -> "Literal":
        return Literal(self.pred,
                       tuple(mapping.get(a, a) for a in self.args),
                       self.sign)

    def __repr__(self):
        return f"Literal({self.pred},{self.args},{self.sign})"

    def __eq__(self, other):
        return isinstance(other, Literal) and self.key() == other.key()

    def __hash__(self):
        return hash(self.key())


def parse_rule_rep(s: str) -> tuple[list[Literal], Literal]:
    """Parse a rule representation -> (lhs literals, rhs literal)."""
    node = parse_rep(s)
    # shape: ( (lhs...) -> rhs )  — outer list may be [lhs_list, "->", rhs]
    # or [ [ [lit...] , "->", rhs ] ] depending on nesting; normalize:
    def find_arrow(node):
        if isinstance(node, list):
            for i, item in enumerate(node):
                if item == "->":
                    return node, i
                res = find_arrow(item)
                if res is not None:
                    return res
        return None

    found = find_arrow(node)
    if found is None:
        raise RepParseError("no -> in rule")
    container, arrow_idx = found
    lhs_node = container[arrow_idx - 1]
    rhs_node = container[arrow_idx + 1]
    # Normalize lhs shapes: [lit], [[lit, lit]], [lit_sexp], or double-wrapped.
    if (isinstance(lhs_node, list) and len(lhs_node) == 4
            and all(isinstance(x, str) for x in lhs_node)):
        lhs_sexps = [lhs_node]                      # bare literal sexp
    elif (isinstance(lhs_node, list) and len(lhs_node) == 1
            and isinstance(lhs_node[0], list)
            and all(isinstance(x, list) for x in lhs_node[0])):
        lhs_sexps = lhs_node[0]                     # double-wrapped list
    elif isinstance(lhs_node, list):
        lhs_sexps = lhs_node                        # list of literal sexps
    else:
        raise RepParseError("bad lhs")
    lhs = [literal_from_sexp(x) for x in lhs_sexps]
    rhs = literal_from_sexp(rhs_node)
    return lhs, rhs


def parse_literal_rep(s: str) -> Literal:
    return literal_from_sexp(parse_rep(s))
