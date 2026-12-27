#!/usr/bin/env python3
"""nl1_tokenizer_adapter.py — adapter wrapping pod-nl-tokenizer's published
NL1 tokenizer module (Stage-0 package C) behind the format_nl1.py tokenizer
protocol.

Reference module: tools/nl_tokenizer.py on branch rig/pod-nl-tokenizer,
commit 42b37a739cb307fc2c36e67f19bd40b92713dcce (interface spec:
docs/nl1-tokenizer-interface.md). The adapter is deliberately thin: the
reference module already implements the pinned regex pretokenization,
FORCE_ATOMIC atomic-only role spellings, sentinel-namespaced mid-word
pieces (U+0001 end / U+0002 mid / U+0003 byte namespaces), all 256 UTF-8
byte fallback entries, specials 0-4, and UNK-unreachable apply with
explicit assertion — exactly the semantics NL1-NATIVE-INTERFACE.md §1/§4
requires. Native consumability of its vocab.json/meta.json is proven in
evals/od-adapter/test_nl1_tokenizer_integration.py (production C++
parse_vocab/derive_roles reproduce the published fixture SHAs exactly).

Usage:
  import nl1_tokenizer_adapter as ad
  tok = ad.build_tokenizer(vocab)            # vocab from their vocab.json
  tok = ad.build_tokenizer()                 # loads their synthetic fixture
                                             # vocab (env-overridable paths)

Environment overrides (evidence integrity):
  NL1_TOKENIZER_MODULE   path to their tools/nl_tokenizer.py
  NL1_TOKENIZER_FIXTURE  path to their synthetic fixture vocab.json
  NL1_TOKENIZER_COMMIT   expected git commit of their worktree (verified
                         by the integration test, not by this module)
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

DEFAULT_MODULE = Path(
    "/home/carlid/dev/m5-rig/wt/pod-nl-tokenizer/tools/nl_tokenizer.py")
DEFAULT_FIXTURE_VOCAB = Path(
    "/home/carlid/dev/m5-rig/private/pod-nl-tokenizer-v1/"
    "fixture-synthetic/build-a/vocab.json")
PINNED_COMMIT = "42b37a739cb307fc2c36e67f19bd40b92713dcce"
PINNED_FIXTURE_VOCAB_SHA256 = (
    "890c3314c4f8b11be6daa81436cab5bf44f45f087485a86ab47b751a8c3d056a")
PINNED_FIXTURE_ROLE_IMAGE_SHA256 = (
    "fce46c083f6ed1158287d4197259bc549ce503743d8ff570d36a708a7435e4dd")

K_MAX = 8


def load_reference_module(module_path: str | Path | None = None):
    """Load pod-nl-tokenizer's reference module from an explicit path."""
    path = Path(module_path or os.environ.get("NL1_TOKENIZER_MODULE")
                or DEFAULT_MODULE).resolve()
    if not path.is_file():
        raise ValueError(f"reference tokenizer module not found: {path}")
    spec = importlib.util.spec_from_file_location("_nl1_reference_tokenizer", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load reference module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for attr in ("NlTokenizer", "tokenize", "load_vocab"):
        if not hasattr(module, attr):
            raise ValueError(f"reference module {path} missing {attr!r}")
    return module


class ReferenceNlTokenizerAdapter:
    """format_nl1.py protocol wrapper around the reference NlTokenizer.

    Piece spellings are recovered from the vocab inverse map (IDs are unique
    and contiguous), so the full optional protocol surface is provided
    without depending on reference-internal APIs beyond encode_token /
    encode_text / tokenize / .vocab.
    """

    def __init__(self, module, vocab: dict, k_max: int = K_MAX):
        self._module = module
        self._nl = module.NlTokenizer(vocab, k_max=k_max)
        self.vocab = dict(self._nl.vocab)
        self._inv = {v: k for k, v in self.vocab.items()}
        if len(self._inv) != len(self.vocab):
            raise ValueError("vocab IDs not unique; inverse map ambiguous")

    # -- required protocol --------------------------------------------------
    def base_tokenize(self, text: str) -> list[str]:
        return self._module.tokenize(text)

    def encode_text(self, text: str) -> list[int]:
        return self._nl.encode_text(text)

    # -- optional protocol (test tooling) ------------------------------------
    def encode_base_token(self, tok: str) -> list[int]:
        return self._nl.encode_token(tok)

    def spellings_of_base_token(self, tok: str) -> list[str]:
        return [self._inv[i] for i in self._nl.encode_token(tok)]

    def spellings_of(self, text: str) -> list[str]:
        return [self._inv[i] for i in self._nl.encode_text(text)]

    # -- reference-provenance access (integration tests) ---------------------
    def encode_token_spans(self, tok: str):
        """Exposes the reference module's per-ID provenance API
        (kind in atomic|end|mid|single|byte) for role-position proofs."""
        return self._nl.encode_token_spans(tok)

    @property
    def reference(self):
        return self._nl


def build_tokenizer(vocab: dict | None = None,
                    module_path: str | Path | None = None,
                    k_max: int = K_MAX) -> ReferenceNlTokenizerAdapter:
    """format_nl1.py protocol entry point for the reference tokenizer.

    With vocab=None, loads the reference synthetic-fixture vocab (env
    NL1_TOKENIZER_FIXTURE override) after verifying its pinned SHA256.
    """
    module = load_reference_module(module_path)
    if vocab is None:
        import hashlib
        fixture = Path(os.environ.get("NL1_TOKENIZER_FIXTURE")
                       or DEFAULT_FIXTURE_VOCAB)
        data = fixture.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        expected = os.environ.get("NL1_TOKENIZER_FIXTURE_SHA256",
                                  PINNED_FIXTURE_VOCAB_SHA256)
        if sha != expected:
            raise ValueError(
                f"reference fixture vocab SHA mismatch: got {sha} "
                f"expected {expected} (re-verify before use)")
        vocab = json.loads(data.decode("utf-8"))
    return ReferenceNlTokenizerAdapter(module, vocab, k_max=k_max)
