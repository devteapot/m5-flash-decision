#!/usr/bin/env python3
"""incumbent_wordlevel_tokenizer.py — incumbent-control arm tokenizer module.

Exposes the format_nl1 tokenizer protocol (build_tokenizer(vocab)) backed by
the INCUMBENT word-level producer semantics: pinned regex pretokenization
(byte-identical to format.py tokenize) and vocab lookup with OOV -> [UNK],
i.e. exactly format_nl1.WordLevelTokenizer / the legacy format.py encoder.

Used only as the matched incumbent control arm for the P0 final data track
(P0-FINAL-ASSIGNMENT.md); the treatment arm loads the published reference
module tools/nl_tokenizer.py @31b1f46 through the same loader path.
"""
from __future__ import annotations

import sys
from pathlib import Path

_OD_ADAPTER = Path(__file__).resolve().parents[2] / "evals" / "od-adapter"
if str(_OD_ADAPTER) not in sys.path:
    sys.path.insert(0, str(_OD_ADAPTER))

import format_nl1 as _f1  # noqa: E402


def build_tokenizer(vocab=None):
    """Protocol entry point: word-level incumbent tokenizer over `vocab`."""
    if vocab is None:
        raise ValueError("incumbent-control requires an explicit vocab")
    return _f1.WordLevelTokenizer(vocab)
