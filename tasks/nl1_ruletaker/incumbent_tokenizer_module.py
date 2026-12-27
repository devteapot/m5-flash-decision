#!/usr/bin/env python3
"""Incumbent word-level tokenizer module for format_nl1 CLI scans.

Exposes build_tokenizer(vocab) returning the pinned native producer's
WordLevelTokenizer (legacy format.py word-level tokenize, OOV -> [UNK]),
so the matched incumbent control arm can be scanned through the exact
native CLI `format_nl1.py --reject-yield-json` with the pinned production
V=16384 word vocab. The native format_nl1.py is loaded from the exact
read-only detached worktree owned by seat pod-nl-rule-final (path via
NL1_NATIVE_ADAPTER_DIR) and SHA-verified fail-closed before use.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

NATIVE_ADAPTER = Path(os.environ.get(
    "NL1_NATIVE_ADAPTER_DIR",
    "/home/carlid/dev/m5-rig/wt/pod-nl-rule-final-native-28a8ab1e/evals/od-adapter"))
FMT_NL1_SHA = "5c6c70fec62dff04eb837126cb738e3c9545ef4302742965e6a76441f29ea2e4"
FMT_SHA = "f043c57c35a1433f4a6386d6f337deb346d8505bc0330ed07b052d197ff11a9e"


def _load_pinned_format_nl1():
    fmt_path = NATIVE_ADAPTER / "format.py"
    fnl_path = NATIVE_ADAPTER / "format_nl1.py"
    for path, expected in ((fmt_path, FMT_SHA), (fnl_path, FMT_NL1_SHA)):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{path}: SHA256 {actual} != pinned {expected}")
    if str(NATIVE_ADAPTER) not in sys.path:
        sys.path.insert(0, str(NATIVE_ADAPTER))
    spec = importlib.util.spec_from_file_location("_fnl_incumbent_control", fnl_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {fnl_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_tokenizer(vocab=None):
    """format_nl1 tokenizer-module protocol entry point (incumbent arm)."""
    if vocab is None:
        raise ValueError("incumbent control requires --vocab (pinned word vocab)")
    fnl = _load_pinned_format_nl1()
    tok = fnl.WordLevelTokenizer(vocab)
    fnl.validate_tokenizer_protocol(tok)
    return tok
