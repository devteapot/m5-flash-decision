#!/usr/bin/env python3
"""Tests for the parameterized word-vocab builder (wordvocab_control_build.py).

Hermetic synthetic tests (tempfile + unittest.mock only; no OD/external data,
no real vocab strings persisted, every binary writer mocked) plus ONE
read-only real-data integration test gated behind RUN_REAL_DATA_TESTS=1.

Covers the lead-review B1 resubmission requirements:
  - default config equals the C0 roots exactly (existing behavior unchanged);
  - P1-style roots are accepted when the supplied vocab dict's computed
    SHA-256/size/role image match the configured expectations (expectations
    computed at runtime via ac.vocab_sha256_of + fmt.build_option_roles);
  - every wrong identity (vocab SHA, size, role image, checkpoint identity,
    tokenizer/manifest labels, input split-item identity, manifest identity)
    is rejected fail-closed;
  - manifest identity binding captures the configured (P1) roots with the
    binary writer mocked;
  - strict-T over-T rows still raise and write nothing;
  - the 2 GiB disk-signoff stop triggers on the pre-build byte estimate.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import armcommon as ac  # noqa: E402
import arm2_build_binaries as abb  # noqa: E402
import wordvocab_control_build as wvoc  # noqa: E402

fmt = ac.load_format()
gen = ac.load_gen()

# P1 identity roots (proposal 2026-12-23; verified by the gated integration
# test below against a real in-memory rebuild — never persisted here).
P1_VOCAB_SHA256 = "70903b51e8afadcf208315e8cb480779822dbc303f9abce5c890b47cad9b871d"
P1_VOCAB_SIZE = 37880
P1_ROLE_IMAGE_SHA256 = "f02ece97ef6df503c9bd28b50920f58fc0e62c33e9c7831a60e904aacd3eeb8b"
# Checkpoint identity is vocab-derived (m5-checkpoint-identity-v1); this is
# abb.checkpoint_identity_sha256(P1_ROLE_IMAGE_SHA256, P1_VOCAB_SHA256).
P1_CHECKPOINT_IDENTITY_SHA256 = (
    "53953e74ada16fb49b7e0803d5230645bc2b309fdf28a5bb3700711e3e3755bf")
P1_VOCAB_TARGET = 65536
# P1-specific labels, distinct from the C0 defaults (which stay default).
P1_TOKENIZER_LABEL = "word-level-p1-v1"
P1_TOKENIZER_RULE = "word_level_p1"
P1_MANIFEST_SCHEMA = "wordvocab-p1-manifest-v1"
P1_PROBE_LABEL = "wordvocab_p1"
# Pinned split input identity (same rows as the arm-2 plan reproduction).
P1_ITEMS_SHA256 = {
    "train": "67b2c3afcf909d2691ae80286c2321244ad78741971d2841e0f0a92129b37e98",
    "val": "2cc82937416ea2607b97b21dc6e1e5dd151b46053d81c7071259c3e59ef7db6b",
    "test": "a813b905cf9a91929458f0f3f55cd02f40a8416fcc45076b263aa359020ec0bc",
}

RUN_REAL = os.environ.get("RUN_REAL_DATA_TESTS") == "1"


# ---------------------------------------------------------------------------
# Synthetic fixtures (hermetic; no external data)
# ---------------------------------------------------------------------------
def _synthetic_role_vocab() -> dict:
    """Minimal role-complete contiguous vocab (specials + option roles + digits)."""
    return {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[DECIDE]": 4,
            "option": 5, ":": 6, "1": 7, "2": 8, "3": 9, "4": 10, "5": 11,
            "6": 12, "7": 13, "8": 14, "a": 15, "b": 16}


def _make_item(state="alpha beta", instructions="pick one", criteria=None):
    if criteria is None:
        criteria = {"a": "alpha 1", "b": "beta 2"}
    return {"state": state,
            "question": {"type": "choice", "instructions": instructions,
                         "criteria": criteria}}


def _role_complete_vocab(items) -> dict:
    vocab = fmt.build_vocab(items, include_option_roles=True, k_max=ac.K_MAX)
    return fmt.complete_option_roles_vocab(vocab, k_max=ac.K_MAX)


def _runtime_roots(vocab: dict):
    """Identity roots computed AT RUNTIME from a supplied vocab dict."""
    roles = fmt.build_option_roles(vocab, ac.K_MAX)
    vocab_sha = ac.vocab_sha256_of(vocab)
    role_sha = roles["role_image_sha256"]
    ckpt = abb.checkpoint_identity_sha256(role_sha, vocab_sha)
    return vocab_sha, len(vocab), role_sha, ckpt, roles


def _p1_config(vocab: dict, **overrides) -> wvoc.IdentityConfig:
    """Config with runtime-computed roots + P1 labels, dict vocab source."""
    vocab_sha, size, role_sha, ckpt, _roles = _runtime_roots(vocab)
    base = dataclasses.replace(
        wvoc.default_identity_config(),
        vocab_sha256=vocab_sha, vocab_size=size, role_image_sha256=role_sha,
        checkpoint_identity_sha256=ckpt,
        tokenizer_label=P1_TOKENIZER_LABEL, tokenizer_rule=P1_TOKENIZER_RULE,
        manifest_schema=P1_MANIFEST_SCHEMA, probe_label=P1_PROBE_LABEL,
        vocab_mode="dict", vocab_dict=vocab)
    return dataclasses.replace(base, **overrides) if overrides else base


def _paths_config(vocab: dict, paths, **overrides) -> wvoc.IdentityConfig:
    cfg = _p1_config(vocab, **overrides)
    return dataclasses.replace(cfg, vocab_mode="paths", vocab_dict=None,
                               vocab_candidate_paths=tuple(paths))


def _build_synthetic_dir(tmp: Path, config, vocab: dict, items_sha,
                         max_seq_len: int = 64):
    """Build a synthetic output dir under an explicit config (tempdir only)."""
    roles = gen.build_option_roles(vocab, ac.K_MAX)
    split_metas = {s: {"num_examples": 2, "max_observed_len": 10,
                       "min_observed_len": 5, "k_values": [2, 3]}
                   for s in abb.SPLITS}
    meta = wvoc.build_control_meta(fmt, gen, vocab, roles, split_metas,
                                   max_seq_len, config)
    (tmp / "vocab.json").write_bytes(ac.canonical_vocab_bytes(vocab))
    (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (tmp / "train_tokens.bin").write_bytes(b"\x00" * 8)
    manifest = wvoc.write_manifest(tmp, items_sha, max_seq_len, config)
    return meta, manifest


def _fake_plan(split_items, items_sha):
    split_targets = {s: [[0.5, 0.5]] * len(v) for s, v in split_items.items()}
    split_outcomes = {s: [0] * len(v) for s, v in split_items.items()}
    return ({"fake": True}, {}, split_items, split_targets, split_outcomes,
            {"pinned_plan": True}, items_sha)


def _fake_split(items, targets, outcomes, tok, fmt_, max_seq_len, split,
                out_dir, k_max=None):
    """Mocked binary writer: returns aggregate meta, writes NO files."""
    return ({"num_examples": len(items), "max_observed_len": 10,
             "min_observed_len": 5, "k_values": [2]}, {"rows": len(items)})


def _run_main(argv, plan=None, split_side_effect=None, emit_record=None):
    """Run wvoc.main with the git-ignore gate and (optionally) the pinned-plan
    reproduction, binary writer, and record writer mocked. Nothing is written
    outside tempdir; a mocked emit_record persists no record anywhere."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(
            abb, "_require_git_ignored", lambda path: None))
        if plan is not None:
            stack.enter_context(mock.patch.object(
                abb, "reproduce_pinned_plan", return_value=plan))
        if split_side_effect is not None:
            stack.enter_context(mock.patch.object(
                abb, "build_split_arm2", side_effect=split_side_effect))
        if emit_record is not None:
            stack.enter_context(mock.patch.object(ac, "emit_record", emit_record))
        with contextlib.redirect_stdout(io.StringIO()):
            return wvoc.main(argv)


def _identity_argv(vocab: dict, items_sha, extra=()) -> list:
    vocab_sha, size, role_sha, ckpt, _roles = _runtime_roots(vocab)
    return (["--vocab-sha256", vocab_sha, "--vocab-size", str(size),
             "--role-image-sha256", role_sha,
             "--checkpoint-identity-sha256", ckpt,
             "--tokenizer-label", P1_TOKENIZER_LABEL,
             "--tokenizer-rule", P1_TOKENIZER_RULE,
             "--manifest-schema", P1_MANIFEST_SCHEMA,
             "--probe-label", P1_PROBE_LABEL,
             "--items-sha256-train", items_sha["train"],
             "--items-sha256-val", items_sha["val"],
             "--items-sha256-test", items_sha["test"]] + list(extra))


def _verify_argv(data_dir: Path, vocab: dict, items_sha, t=None, extra=()) -> list:
    argv = ["verify", "--data-dir", str(data_dir)]
    if t is not None:
        argv += ["--t", str(t)]
    return argv + _identity_argv(vocab, items_sha, extra)


def _build_argv(out_dir: Path, vocab_path: Path, vocab: dict, items_sha,
                 t: int = 64, extra=(), out=None) -> list:
    argv = ["build", "--shard-dir", "unused", "--t", str(t),
            "--out-dir", str(out_dir),
            "--vocab-path", str(vocab_path)]
    if out is not None:
        argv += ["--out", out]
    return argv + _identity_argv(vocab, items_sha, extra)


# ---------------------------------------------------------------------------
# Default config == C0 roots
# ---------------------------------------------------------------------------
class TestDefaultConfigC0Roots(unittest.TestCase):
    def test_default_config_equals_c0_roots(self):
        cfg = wvoc.default_identity_config()
        cfg.validate()  # must not raise
        self.assertEqual(cfg.vocab_sha256, ac.TRAIN_VOCAB_SHA256)
        self.assertEqual(cfg.vocab_sha256, wvoc.BASELINE_VOCAB_SHA256)
        self.assertEqual(cfg.vocab_size, ac.TRAIN_VOCAB_SIZE)
        self.assertEqual(cfg.role_image_sha256, ac.TRAIN_ROLE_IMAGE_SHA256)
        self.assertEqual(cfg.role_image_sha256, wvoc.BASELINE_ROLE_IMAGE_SHA256)
        # checkpoint identity derives to the delivered C0 k8 pin
        self.assertIsNone(cfg.checkpoint_identity_sha256)
        self.assertEqual(cfg.effective_checkpoint_identity(),
                         wvoc.BASELINE_K8_CHECKPOINT_IDENTITY_PIN)
        self.assertEqual(cfg.tokenizer_label, "word-level-baseline-v1")
        self.assertEqual(cfg.tokenizer_label, wvoc.CONTROL_TOKENIZER)
        self.assertEqual(cfg.tokenizer_rule, "word_level_baseline")
        self.assertEqual(cfg.manifest_schema, "wordvocab-control-manifest-v1")
        self.assertEqual(cfg.probe_label, "wordvocab_control")
        self.assertEqual(cfg.arm_label, "control")
        self.assertEqual(cfg.control_of_label, "arm2")
        self.assertEqual(cfg.vocab_mode, "paths")
        self.assertEqual(cfg.vocab_candidate_paths,
                         tuple(wvoc.BASELINE_VOCAB_CANDIDATE_PATHS))
        self.assertIsNone(cfg.vocab_dict)
        self.assertIsNone(cfg.vocab_target)
        self.assertEqual(cfg.effective_vocab_target(), ac.TRAIN_VOCAB_SIZE)
        self.assertIsNone(cfg.expected_items_sha256)
        self.assertIsNone(cfg.expected_max_seq_len)

    def test_default_manifest_matches_original_c0_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "a.bin").write_bytes(b"abc")
            m = wvoc.write_manifest(tmp, "f" * 64, 1024)  # legacy call, no config
            self.assertEqual(m["schema"], "wordvocab-control-manifest-v1")
            self.assertEqual(m["tokenizer"], "word-level-baseline-v1")
            self.assertEqual(m["vocab_sha256"], wvoc.BASELINE_VOCAB_SHA256)
            self.assertEqual(m["role_image_sha256"],
                             wvoc.BASELINE_ROLE_IMAGE_SHA256)
            self.assertEqual(m["checkpoint_identity_sha256"],
                             wvoc.BASELINE_K8_CHECKPOINT_IDENTITY_PIN)
            self.assertEqual(m["arm"], "control")
            self.assertEqual(m["control_of"], "arm2")

    def test_p1_constants_distinct_from_c0_and_internally_consistent(self):
        self.assertNotEqual(P1_VOCAB_SHA256, wvoc.BASELINE_VOCAB_SHA256)
        self.assertNotEqual(P1_ROLE_IMAGE_SHA256, wvoc.BASELINE_ROLE_IMAGE_SHA256)
        self.assertNotEqual(P1_CHECKPOINT_IDENTITY_SHA256,
                            wvoc.BASELINE_K8_CHECKPOINT_IDENTITY_PIN)
        self.assertNotEqual(P1_TOKENIZER_LABEL, wvoc.CONTROL_TOKENIZER)
        self.assertNotEqual(P1_MANIFEST_SCHEMA, wvoc.CONTROL_MANIFEST_SCHEMA)
        # checkpoint identity is vocab-derived: the P1 pin must equal the
        # derivation from the P1 role-image + vocab roots
        self.assertEqual(
            abb.checkpoint_identity_sha256(P1_ROLE_IMAGE_SHA256, P1_VOCAB_SHA256),
            P1_CHECKPOINT_IDENTITY_SHA256)


# ---------------------------------------------------------------------------
# P1-style roots accepted (expectations computed at runtime)
# ---------------------------------------------------------------------------
class TestParameterizedRootsAccepted(unittest.TestCase):
    def test_dict_entry_point_accepts_matching_roots(self):
        vocab = _synthetic_role_vocab()
        cfg = _p1_config(vocab)
        cfg.validate()
        got = wvoc.load_vocab(fmt, gen, cfg)
        self.assertEqual(got, vocab)
        vocab_sha, size, role_sha, ckpt, roles = _runtime_roots(vocab)
        ident = wvoc.verify_vocab_identity(vocab, roles, cfg)
        self.assertEqual(ident["vocab_sha256"], vocab_sha)
        self.assertEqual(ident["vocab_size"], size)
        self.assertEqual(ident["role_image_sha256"], role_sha)
        self.assertEqual(ident["checkpoint_identity_sha256"], ckpt)

    def test_build_control_meta_accepts_matching_roots_and_p1_labels(self):
        vocab = _synthetic_role_vocab()
        cfg = _p1_config(vocab)
        _vs, _sz, _rs, _ck, roles = _runtime_roots(vocab)
        split_metas = {s: {"num_examples": 2, "max_observed_len": 10,
                           "min_observed_len": 5, "k_values": [2, 3]}
                       for s in abb.SPLITS}
        meta = wvoc.build_control_meta(fmt, gen, vocab, roles, split_metas,
                                       64, cfg)
        self.assertEqual(meta["tokenizer"]["name"], P1_TOKENIZER_LABEL)
        self.assertEqual(meta["tokenizer"]["rule"], P1_TOKENIZER_RULE)
        vocab_sha, _size, role_sha, ckpt, _r = _runtime_roots(vocab)
        self.assertEqual(meta["vocab_sha256"], vocab_sha)
        self.assertEqual(meta["role_image_sha256"], role_sha)
        self.assertEqual(meta["checkpoint_identity_sha256"], ckpt)

    def test_paths_mode_accepts_verified_candidate(self):
        vocab = _synthetic_role_vocab()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            good = tmp / "good.json"
            good.write_bytes(ac.canonical_vocab_bytes(vocab))
            bad = tmp / "bad.json"
            bad.write_bytes(b"{}")
            cfg = _paths_config(vocab, [tmp / "missing.json", bad, good])
            got = wvoc.load_vocab(fmt, gen, cfg)
            self.assertEqual(got, vocab)

    def test_rebuild_mode_accepts_matching_roots(self):
        producer = ac.load_producer()
        items = [_make_item(), _make_item(state="gamma delta"),
                 _make_item(state="epsilon zeta")]
        vocab, _roles, _base = producer.build_train_vocab(items, 256, ac.K_MAX)
        vocab_sha, size, role_sha, ckpt, _r = _runtime_roots(vocab)
        cfg = dataclasses.replace(
            wvoc.default_identity_config(),
            vocab_sha256=vocab_sha, vocab_size=size, role_image_sha256=role_sha,
            checkpoint_identity_sha256=ckpt,
            tokenizer_label=P1_TOKENIZER_LABEL, tokenizer_rule=P1_TOKENIZER_RULE,
            manifest_schema=P1_MANIFEST_SCHEMA, probe_label=P1_PROBE_LABEL,
            vocab_mode="rebuild", vocab_target=256)
        got = wvoc.load_vocab(fmt, gen, cfg, train_items=items, producer=producer)
        self.assertEqual(got, vocab)
        # rebuild mode without train_items/producer fails closed
        with self.assertRaises(ValueError):
            wvoc.load_vocab(fmt, gen, cfg)


# ---------------------------------------------------------------------------
# Wrong identity rejected fail-closed
# ---------------------------------------------------------------------------
class TestWrongIdentityRejected(unittest.TestCase):
    def setUp(self):
        self.vocab = _synthetic_role_vocab()
        self.cfg = _p1_config(self.vocab)
        self._vs, self._sz, self._rs, self._ck, self.roles = _runtime_roots(self.vocab)

    def test_wrong_vocab_sha_rejected(self):
        bad = dataclasses.replace(self.cfg, vocab_sha256="0" * 64,
                                  checkpoint_identity_sha256=None)
        bad.validate()  # internally consistent config...
        with self.assertRaises(ValueError):
            wvoc.load_vocab(fmt, gen, bad)  # ...but wrong vs the actual vocab
        with self.assertRaises(ValueError):
            wvoc.verify_vocab_identity(self.vocab, self.roles, bad)

    def test_wrong_vocab_size_rejected(self):
        bad = dataclasses.replace(self.cfg, vocab_size=len(self.vocab) + 1)
        with self.assertRaises(ValueError):
            wvoc.load_vocab(fmt, gen, bad)
        with self.assertRaises(ValueError):
            wvoc.verify_vocab_identity(self.vocab, self.roles, bad)

    def test_wrong_role_image_rejected(self):
        bad = dataclasses.replace(self.cfg, role_image_sha256="1" * 64,
                                  checkpoint_identity_sha256=None)
        bad.validate()
        with self.assertRaises(ValueError):
            wvoc.load_vocab(fmt, gen, bad)
        with self.assertRaises(ValueError):
            wvoc.verify_vocab_identity(self.vocab, self.roles, bad)

    def test_wrong_checkpoint_identity_rejected(self):
        # pin inconsistent with the role/vocab roots -> config validation raises
        bad = dataclasses.replace(self.cfg, checkpoint_identity_sha256="2" * 64)
        with self.assertRaises(ValueError):
            bad.validate()
        with self.assertRaises(ValueError):
            wvoc.load_vocab(fmt, gen, bad)
        with self.assertRaises(ValueError):
            wvoc.verify_vocab_identity(self.vocab, self.roles, bad)

    def test_wrong_labels_rejected_at_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _meta, _m = _build_synthetic_dir(tmp, self.cfg, self.vocab, "e" * 64)
            # same roots, C0 labels -> label binding must reject
            c0_labels = dataclasses.replace(
                self.cfg, tokenizer_label=wvoc.CONTROL_TOKENIZER,
                tokenizer_rule=wvoc.CONTROL_TOKENIZER_RULE,
                manifest_schema=wvoc.CONTROL_MANIFEST_SCHEMA,
                probe_label=wvoc.CONTROL_PROBE_LABEL)
            with self.assertRaises(ValueError):
                wvoc.verify_dir(tmp, fmt, gen, c0_labels)

    def test_wrong_input_identity_rejected_at_verify(self):
        items_sha = {"train": "a" * 64, "val": "b" * 64, "test": "c" * 64}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _meta, _m = _build_synthetic_dir(tmp, self.cfg, self.vocab, items_sha)
            good = dataclasses.replace(self.cfg, expected_items_sha256=items_sha)
            result = wvoc.verify_dir(tmp, fmt, gen, good)
            self.assertEqual(result["identity_roots"], "PASS")
            wrong = dataclasses.replace(
                self.cfg, expected_items_sha256={"train": "d" * 64,
                                                 "val": "b" * 64,
                                                 "test": "c" * 64})
            with self.assertRaises(ValueError):
                wvoc.verify_dir(tmp, fmt, gen, wrong)

    def test_wrong_manifest_identity_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _meta, manifest = _build_synthetic_dir(tmp, self.cfg, self.vocab,
                                                    "e" * 64)
            # accept with the matching config
            result = wvoc.verify_dir(tmp, fmt, gen, self.cfg)
            self.assertEqual(result["identity_roots"], "PASS")
            # tamper the manifest vocab root -> reject
            manifest["vocab_sha256"] = "0" * 64
            (tmp / "manifest.json").write_text(
                json.dumps(manifest, indent=1, sort_keys=True) + "\n",
                encoding="utf-8")
            with self.assertRaises(ValueError):
                wvoc.verify_dir(tmp, fmt, gen, self.cfg)
            # direct binding check also rejects
            with self.assertRaises(ValueError):
                wvoc.verify_manifest_identity(manifest, self.cfg)

    def test_wrong_meta_checkpoint_root_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            meta, _m = _build_synthetic_dir(tmp, self.cfg, self.vocab, "e" * 64)
            meta["checkpoint_identity_sha256"] = "3" * 64
            (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                wvoc.verify_dir(tmp, fmt, gen, self.cfg)

    def test_verify_rejects_c0_roots_on_p1_built_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _meta, _m = _build_synthetic_dir(tmp, self.cfg, self.vocab, "e" * 64)
            c0_roots = dataclasses.replace(
                self.cfg, vocab_sha256=wvoc.BASELINE_VOCAB_SHA256,
                vocab_size=ac.TRAIN_VOCAB_SIZE,
                role_image_sha256=wvoc.BASELINE_ROLE_IMAGE_SHA256,
                checkpoint_identity_sha256=None)
            with self.assertRaises(ValueError):
                wvoc.verify_dir(tmp, fmt, gen, c0_roots)


# ---------------------------------------------------------------------------
# Config validation fail-closed
# ---------------------------------------------------------------------------
class TestConfigValidation(unittest.TestCase):
    def test_bad_hex_roots_rejected(self):
        cfg = wvoc.default_identity_config()
        with self.assertRaises(ValueError):
            dataclasses.replace(cfg, vocab_sha256="xyz").validate()
        with self.assertRaises(ValueError):
            dataclasses.replace(cfg, role_image_sha256="AB" * 32).validate()

    def test_dict_mode_requires_vocab_dict(self):
        cfg = dataclasses.replace(wvoc.default_identity_config(),
                                  vocab_mode="dict")
        with self.assertRaises(ValueError):
            cfg.validate()

    def test_paths_mode_requires_candidates(self):
        cfg = dataclasses.replace(wvoc.default_identity_config(),
                                  vocab_candidate_paths=())
        with self.assertRaises(ValueError):
            cfg.validate()

    def test_bad_vocab_mode_rejected(self):
        cfg = dataclasses.replace(wvoc.default_identity_config(),
                                  vocab_mode="bogus")
        with self.assertRaises(ValueError):
            cfg.validate()

    def test_expected_items_sha256_shape_enforced(self):
        cfg = wvoc.default_identity_config()
        with self.assertRaises(ValueError):
            dataclasses.replace(cfg, expected_items_sha256={"train": "a" * 64}).validate()
        with self.assertRaises(ValueError):
            dataclasses.replace(cfg, expected_items_sha256={
                "train": "a" * 64, "val": "b" * 64, "test": "not-hex"}).validate()


# ---------------------------------------------------------------------------
# Hermetic cmd_build: manifest binding captures P1 roots (writers mocked)
# ---------------------------------------------------------------------------
class TestCmdBuildHermetic(unittest.TestCase):
    def _setup(self, tmp: Path):
        vocab = _synthetic_role_vocab()
        vocab_path = tmp / "vocab_src.json"
        vocab_path.write_bytes(ac.canonical_vocab_bytes(vocab))
        split_items = {"train": [_make_item(), _make_item(state="gamma")],
                       "val": [_make_item()],
                       "test": [_make_item(state="delta")]}
        items_sha = {"train": "a" * 64, "val": "b" * 64, "test": "c" * 64}
        return vocab, vocab_path, split_items, items_sha

    def test_build_captures_p1_roots_with_writers_mocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            vocab, vocab_path, split_items, items_sha = self._setup(tmp)
            out_dir = tmp / "out"
            rc = _run_main(
                _build_argv(out_dir, vocab_path, vocab, items_sha),
                plan=_fake_plan(split_items, items_sha),
                split_side_effect=_fake_split)
            self.assertEqual(rc, 0)
            # binary writer was mocked: no payload binaries exist
            names = sorted(p.name for p in out_dir.iterdir())
            self.assertEqual(names, ["manifest.json", "meta.json", "vocab.json"])
            vocab_sha, size, role_sha, ckpt, _r = _runtime_roots(vocab)
            manifest = json.loads((out_dir / "manifest.json").read_text())
            self.assertEqual(manifest["schema"], P1_MANIFEST_SCHEMA)
            self.assertEqual(manifest["tokenizer"], P1_TOKENIZER_LABEL)
            self.assertEqual(manifest["vocab_sha256"], vocab_sha)
            self.assertEqual(manifest["role_image_sha256"], role_sha)
            self.assertEqual(manifest["checkpoint_identity_sha256"], ckpt)
            self.assertEqual(manifest["arm"], "control")
            self.assertEqual(manifest["control_of"], "arm2")
            self.assertEqual(manifest["k_max"], ac.K_MAX)
            self.assertEqual(manifest["items_sha256"], items_sha)
            self.assertEqual(set(manifest["files"]), {"meta.json", "vocab.json"})
            meta = json.loads((out_dir / "meta.json").read_text())
            self.assertEqual(meta["tokenizer"]["name"], P1_TOKENIZER_LABEL)
            self.assertEqual(meta["tokenizer"]["rule"], P1_TOKENIZER_RULE)
            self.assertEqual(meta["vocab_sha256"], vocab_sha)
            self.assertEqual(meta["role_image_sha256"], role_sha)
            self.assertEqual(meta["checkpoint_identity_sha256"], ckpt)
            # independent strict verify: accepts P1 config, rejects C0 roots
            cfg = _paths_config(vocab, [vocab_path],
                                expected_items_sha256=items_sha)
            result = wvoc.verify_dir(out_dir, fmt, gen, cfg)
            self.assertEqual(result["identity_roots"], "PASS")
            self.assertEqual(result["meta_contract"], "PASS")
            c0_roots = dataclasses.replace(
                cfg, vocab_sha256=wvoc.BASELINE_VOCAB_SHA256,
                vocab_size=ac.TRAIN_VOCAB_SIZE,
                role_image_sha256=wvoc.BASELINE_ROLE_IMAGE_SHA256,
                checkpoint_identity_sha256=None,
                expected_items_sha256=None)
            with self.assertRaises(ValueError):
                wvoc.verify_dir(out_dir, fmt, gen, c0_roots)

    def test_build_rejects_wrong_input_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            vocab, vocab_path, split_items, items_sha = self._setup(tmp)
            out_dir = tmp / "out"
            wrong_sha = dict(items_sha, train="d" * 64)
            with self.assertRaises(ValueError):
                _run_main(
                    _build_argv(out_dir, vocab_path, vocab, wrong_sha),
                    plan=_fake_plan(split_items, items_sha),
                    split_side_effect=_fake_split)
            self.assertEqual(list(out_dir.iterdir()), [])  # nothing published

    def test_build_rejects_wrong_vocab_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            vocab, vocab_path, split_items, items_sha = self._setup(tmp)
            out_dir = tmp / "out"
            _vs, _sz, role_sha, _ck, _r = _runtime_roots(vocab)
            wrong_vocab_sha = "0" * 64
            wrong_ckpt = abb.checkpoint_identity_sha256(role_sha, wrong_vocab_sha)
            extra = ["--vocab-sha256", wrong_vocab_sha,
                     "--checkpoint-identity-sha256", wrong_ckpt]
            with self.assertRaises(ValueError):
                _run_main(
                    _build_argv(out_dir, vocab_path, vocab, items_sha,
                                extra=extra),
                    plan=_fake_plan(split_items, items_sha),
                    split_side_effect=_fake_split)
            self.assertEqual(list(out_dir.iterdir()), [])

    def test_disk_signoff_stop_on_estimate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            vocab, vocab_path, split_items, items_sha = self._setup(tmp)
            # tiny threshold, no sign-off -> stop before any payload write
            out_dir = tmp / "out_stop"
            with self.assertRaises(ValueError):
                _run_main(
                    _build_argv(out_dir, vocab_path, vocab, items_sha,
                                extra=["--max-total-bytes", "1"]),
                    plan=_fake_plan(split_items, items_sha),
                    split_side_effect=_fake_split)
            self.assertEqual(list(out_dir.iterdir()), [])
            # same threshold with explicit sign-off -> proceeds
            out_dir2 = tmp / "out_go"
            rc = _run_main(
                _build_argv(out_dir2, vocab_path, vocab, items_sha,
                            extra=["--max-total-bytes", "1", "--disk-signoff"]),
                plan=_fake_plan(split_items, items_sha),
                split_side_effect=_fake_split)
            self.assertEqual(rc, 0)

    def test_estimate_total_bytes_formula(self):
        vocab = _synthetic_role_vocab()
        split_items = {"train": [1, 2], "val": [1], "test": [1, 2, 3]}
        per_row = 2 * 64 + 12 + 4 * ac.K_MAX
        expected = (6 * per_row + len(ac.canonical_vocab_bytes(vocab))
                    + wvoc.META_MANIFEST_OVERHEAD_ALLOWANCE)
        self.assertEqual(wvoc.estimate_total_bytes(split_items, 64, vocab),
                         expected)


# ---------------------------------------------------------------------------
# Strict-T over-T still raises (fail-closed, nothing written)
# ---------------------------------------------------------------------------
class TestStrictTOverTRaises(unittest.TestCase):
    def test_format_level_over_t_raises(self):
        item = _make_item(state="alpha beta gamma " * 40)
        vocab = _role_complete_vocab([item])
        enc = wvoc.WordVocabEncoder(vocab)
        with self.assertRaises(ValueError) as ctx:
            abb.format_a1_tokens_arm2(item, enc, fmt, 16)
        self.assertIn("strict-T", str(ctx.exception))

    def test_build_split_over_t_raises_and_writes_nothing(self):
        item = _make_item(state="alpha beta gamma " * 40)
        vocab = _role_complete_vocab([item])
        enc = wvoc.WordVocabEncoder(vocab)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                abb.build_split_arm2([item], [[0.5, 0.5]], [0], enc, fmt, 16,
                                     "train", tmp, k_max=ac.K_MAX)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_cmd_build_over_t_raises_end_to_end(self):
        """Through the parameterized builder with the REAL binary writer."""
        over_t = _make_item(state="alpha beta gamma " * 40)
        ok = _make_item()
        items = [over_t, ok]
        vocab = _role_complete_vocab(items)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            vocab_path = tmp / "vocab_src.json"
            vocab_path.write_bytes(ac.canonical_vocab_bytes(vocab))
            split_items = {"train": [over_t], "val": [ok], "test": [ok]}
            items_sha = {"train": "a" * 64, "val": "b" * 64, "test": "c" * 64}
            out_dir = tmp / "out"
            with self.assertRaises(ValueError):
                _run_main(
                    _build_argv(out_dir, vocab_path, vocab, items_sha, t=16),
                    plan=_fake_plan(split_items, items_sha))
            # fail-closed: strict-T raise happened before any payload write
            self.assertEqual(list(out_dir.iterdir()), [])


# ---------------------------------------------------------------------------
# Verify-dir parameterized accept/reject (hermetic dirs)
# ---------------------------------------------------------------------------
class TestVerifyDirParameterized(unittest.TestCase):
    def test_accept_then_tamper_file_fails(self):
        vocab = _synthetic_role_vocab()
        cfg = _p1_config(vocab)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _meta, _m = _build_synthetic_dir(tmp, cfg, vocab, "e" * 64)
            result = wvoc.verify_dir(tmp, fmt, gen, cfg)
            self.assertEqual(result["files_verified"], 3)
            self.assertEqual(result["meta_contract"], "PASS")
            self.assertEqual(result["identity_roots"], "PASS")
            self.assertEqual(result["role_image_recompute"], "PASS")
            (tmp / "train_tokens.bin").write_bytes(b"\xff" * 8)
            with self.assertRaises(ValueError):
                wvoc.verify_dir(tmp, fmt, gen, cfg)

    def test_legacy_no_config_path_unchanged(self):
        """verify_dir without config keeps the legacy C0 behavior."""
        vocab = _synthetic_role_vocab()
        _vs, _sz, role_sha, _ck, _r = _runtime_roots(vocab)
        vocab_sha = ac.vocab_sha256_of(vocab)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # legacy call path: no explicit config anywhere (like the C0 tests)
            _meta, _m = _build_synthetic_dir(tmp, None, vocab, "e" * 64)
            with mock.patch.object(wvoc, "BASELINE_VOCAB_SHA256", vocab_sha), \
                 mock.patch.object(wvoc, "BASELINE_ROLE_IMAGE_SHA256", role_sha):
                result = wvoc.verify_dir(tmp, fmt, gen)
                self.assertEqual(result["identity_roots"], "PASS")


# ---------------------------------------------------------------------------
# Targeted regressions for lead review 7e05549c: V1, F1, F2, F7, C1
# ---------------------------------------------------------------------------
class TestV1VerifyBindsVocabSize(unittest.TestCase):
    """V1 (BUILD_BLOCKER): verify_dir must reject a wrong configured
    vocab_size even when every other root matches."""

    def test_verify_dir_rejects_wrong_configured_vocab_size(self):
        """Lead's WRONG_SIZE_ACCEPTED repro: valid dir, all other roots match,
        vocab_size = len(vocab) + 1."""
        vocab = _synthetic_role_vocab()
        cfg = _p1_config(vocab)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _meta, _m = _build_synthetic_dir(tmp, cfg, vocab, "e" * 64)
            self.assertEqual(wvoc.verify_dir(tmp, fmt, gen, cfg)["identity_roots"],
                             "PASS")  # sanity: matching config passes
            wrong = dataclasses.replace(cfg, vocab_size=len(vocab) + 1)
            wrong.validate()  # internally consistent config...
            with self.assertRaises(ValueError) as ctx:
                wvoc.verify_dir(tmp, fmt, gen, wrong)  # ...but wrong vs dir
            self.assertIn("size", str(ctx.exception))

    def test_build_cli_rejects_wrong_vocab_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            vocab = _synthetic_role_vocab()
            vocab_path = tmp / "vocab_src.json"
            vocab_path.write_bytes(ac.canonical_vocab_bytes(vocab))
            split_items = {"train": [_make_item()], "val": [_make_item()],
                           "test": [_make_item()]}
            items_sha = {"train": "a" * 64, "val": "b" * 64, "test": "c" * 64}
            out_dir = tmp / "out"
            with self.assertRaises(ValueError):
                _run_main(_build_argv(out_dir, vocab_path, vocab, items_sha,
                                      extra=["--vocab-size", str(len(vocab) + 1)]),
                          plan=_fake_plan(split_items, items_sha),
                          split_side_effect=_fake_split)
            self.assertEqual(list(out_dir.iterdir()), [])  # nothing published

    def test_verify_cli_rejects_wrong_vocab_size(self):
        vocab = _synthetic_role_vocab()
        cfg = _p1_config(vocab)
        items_sha = {"train": "a" * 64, "val": "b" * 64, "test": "c" * 64}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _meta, _m = _build_synthetic_dir(tmp, cfg, vocab, items_sha)
            with self.assertRaises(ValueError):
                _run_main(_verify_argv(tmp, vocab, items_sha, t=64,
                                       extra=["--vocab-size", str(len(vocab) + 1)]))
            # sanity: the correct size passes through main()
            self.assertEqual(_run_main(_verify_argv(tmp, vocab, items_sha, t=64)), 0)


class TestF1VerifyBindsT(unittest.TestCase):
    """F1 (BUILD_BLOCKER): verify must bind T/max_seq_len fail-closed."""

    def test_verify_dir_rejects_wrong_expected_t(self):
        vocab = _synthetic_role_vocab()
        cfg = dataclasses.replace(_p1_config(vocab), expected_max_seq_len=64)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _meta, _m = _build_synthetic_dir(tmp, cfg, vocab, "e" * 64,
                                             max_seq_len=64)
            self.assertEqual(wvoc.verify_dir(tmp, fmt, gen, cfg)["identity_roots"],
                             "PASS")  # sanity
            wrong_t = dataclasses.replace(cfg, expected_max_seq_len=128)
            with self.assertRaises(ValueError) as ctx:
                wvoc.verify_dir(tmp, fmt, gen, wrong_t)
            self.assertIn("max_seq_len", str(ctx.exception))

    def test_manifest_t_tamper_rejected(self):
        vocab = _synthetic_role_vocab()
        cfg = dataclasses.replace(_p1_config(vocab), expected_max_seq_len=64)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _meta, manifest = _build_synthetic_dir(tmp, cfg, vocab, "e" * 64,
                                                   max_seq_len=64)
            manifest["max_seq_len"] = 128  # in validate_metadata's range
            (tmp / "manifest.json").write_text(
                json.dumps(manifest, indent=1, sort_keys=True) + "\n",
                encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                wvoc.verify_dir(tmp, fmt, gen, cfg)
            self.assertIn("max_seq_len", str(ctx.exception))

    def test_meta_t_tamper_rejected(self):
        vocab = _synthetic_role_vocab()
        cfg = dataclasses.replace(_p1_config(vocab), expected_max_seq_len=64)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            meta, _m = _build_synthetic_dir(tmp, cfg, vocab, "e" * 64,
                                            max_seq_len=64)
            meta["max_seq_len"] = 128  # in validate_metadata's range
            (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            _m2 = wvoc.write_manifest(tmp, "e" * 64, 64, cfg)  # refresh file SHAs
            with self.assertRaises(ValueError) as ctx:
                wvoc.verify_dir(tmp, fmt, gen, cfg)
            self.assertIn("max_seq_len", str(ctx.exception))

    def test_verify_cli_rejects_wrong_t(self):
        vocab = _synthetic_role_vocab()
        cfg = _p1_config(vocab)
        items_sha = {"train": "a" * 64, "val": "b" * 64, "test": "c" * 64}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _meta, _m = _build_synthetic_dir(tmp, cfg, vocab, items_sha,
                                             max_seq_len=64)
            self.assertEqual(_run_main(_verify_argv(tmp, vocab, items_sha, t=64)), 0)
            with self.assertRaises(ValueError):
                _run_main(_verify_argv(tmp, vocab, items_sha, t=128))

    def test_build_cli_binds_t(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            vocab = _synthetic_role_vocab()
            vocab_path = tmp / "vocab_src.json"
            vocab_path.write_bytes(ac.canonical_vocab_bytes(vocab))
            split_items = {"train": [_make_item()], "val": [_make_item()],
                           "test": [_make_item()]}
            items_sha = {"train": "a" * 64, "val": "b" * 64, "test": "c" * 64}
            out_dir = tmp / "out"
            rc = _run_main(_build_argv(out_dir, vocab_path, vocab, items_sha, t=64),
                           plan=_fake_plan(split_items, items_sha),
                           split_side_effect=_fake_split)
            self.assertEqual(rc, 0)  # internal strict verify binds T=64
            manifest = json.loads((out_dir / "manifest.json").read_text())
            meta = json.loads((out_dir / "meta.json").read_text())
            self.assertEqual(manifest["max_seq_len"], 64)
            self.assertEqual(meta["max_seq_len"], 64)

    def test_config_rejects_invalid_expected_t(self):
        cfg = wvoc.default_identity_config()
        with self.assertRaises(ValueError):
            dataclasses.replace(cfg, expected_max_seq_len=0).validate()
        with self.assertRaises(ValueError):
            dataclasses.replace(cfg, expected_max_seq_len=-5).validate()
        with self.assertRaises(ValueError):
            dataclasses.replace(cfg, expected_max_seq_len=True).validate()


class TestF2EvidenceOutPath(unittest.TestCase):
    """F2 (BUILD_BLOCKER): evidence records only via the ABSOLUTE shared logs
    path; relative or worktree-local --out is rejected fail-closed."""

    def _setup(self, tmp: Path):
        vocab = _synthetic_role_vocab()
        vocab_path = tmp / "vocab_src.json"
        vocab_path.write_bytes(ac.canonical_vocab_bytes(vocab))
        split_items = {"train": [_make_item()], "val": [_make_item()],
                       "test": [_make_item()]}
        items_sha = {"train": "a" * 64, "val": "b" * 64, "test": "c" * 64}
        return vocab, vocab_path, split_items, items_sha

    def test_out_path_relative_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            vocab, vocab_path, split_items, items_sha = self._setup(tmp)
            out_dir = tmp / "out"
            with self.assertRaises(ValueError) as ctx:
                _run_main(_build_argv(out_dir, vocab_path, vocab, items_sha,
                                      out="logs/record.json"),
                          plan=_fake_plan(split_items, items_sha),
                          split_side_effect=_fake_split)
            self.assertIn("ABSOLUTE", str(ctx.exception))
            self.assertFalse(out_dir.exists())  # rejected before any write

    def test_out_path_outside_shared_logs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            vocab, vocab_path, split_items, items_sha = self._setup(tmp)
            bad_paths = [str(tmp / "record.json"),  # absolute but outside
                         "/home/carlid/dev/m5-rig/wt/pod-oov/logs/record.json"]
            for i, bad in enumerate(bad_paths):
                out_dir = tmp / f"out_{i}"
                with self.assertRaises(ValueError):
                    _run_main(_build_argv(out_dir, vocab_path, vocab, items_sha,
                                          out=bad),
                              plan=_fake_plan(split_items, items_sha),
                              split_side_effect=_fake_split)
                self.assertFalse(out_dir.exists())

    def test_out_path_absolute_shared_logs_accepted(self):
        record_path = (wvoc.SHARED_EVIDENCE_LOGS_DIR
                       / "pod-oov-p1-builder-selftest-DO-NOT-PERSIST.json")
        self.assertFalse(record_path.exists())
        captured = []

        def fake_emit(result, validate, out_path):
            captured.append(out_path)
            result = dict(result)
            result["aggregate_only"] = True
            result["raw_rows_ids_or_token_strings_in_report"] = False
            result["code_commit"] = "0" * 40
            result["code_dirty"] = False
            validate(result)  # record still passes the aggregate-only validator
            return result

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            vocab, vocab_path, split_items, items_sha = self._setup(tmp)
            out_dir = tmp / "out"
            rc = _run_main(_build_argv(out_dir, vocab_path, vocab, items_sha,
                                       out=str(record_path)),
                           plan=_fake_plan(split_items, items_sha),
                           split_side_effect=_fake_split,
                           emit_record=fake_emit)
            self.assertEqual(rc, 0)
            self.assertEqual(captured, [record_path.resolve()])
            self.assertFalse(record_path.exists())  # mocked writer: nothing persisted


class TestF7TokenizerSubblockRoots(unittest.TestCase):
    """F7: verify must bind the meta tokenizer sub-block's vocab_sha256 and
    role_image_sha256 copies to the configured identity."""

    def _tampered_dir(self, tmp: Path, field: str, value: str):
        vocab = _synthetic_role_vocab()
        cfg = _p1_config(vocab)
        meta, _m = _build_synthetic_dir(tmp, cfg, vocab, "e" * 64)
        meta["tokenizer"][field] = value
        (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        manifest = wvoc.write_manifest(tmp, "e" * 64, 64, cfg)  # refresh file SHAs
        return vocab, cfg, meta, manifest

    def test_meta_tokenizer_vocab_root_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _vocab, cfg, meta, manifest = self._tampered_dir(
                tmp, "vocab_sha256", "0" * 64)
            with self.assertRaises(ValueError) as ctx:
                wvoc.verify_dir(tmp, fmt, gen, cfg)
            self.assertIn("tokenizer vocab_sha256", str(ctx.exception))
            with self.assertRaises(ValueError):
                wvoc.verify_manifest_identity(manifest, cfg, meta)

    def test_meta_tokenizer_role_root_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _vocab, cfg, meta, manifest = self._tampered_dir(
                tmp, "role_image_sha256", "1" * 64)
            with self.assertRaises(ValueError) as ctx:
                wvoc.verify_dir(tmp, fmt, gen, cfg)
            self.assertIn("tokenizer role_image_sha256", str(ctx.exception))
            with self.assertRaises(ValueError):
                wvoc.verify_manifest_identity(manifest, cfg, meta)


class TestC1MainRebuildEndToEnd(unittest.TestCase):
    """C1 (COVERAGE_REQUIRED): the exact production --vocab-mode rebuild path
    end-to-end through main(), hermetic — plan reproduction and the binary
    writer mocked, real deterministic producer.build_train_vocab on synthetic
    items; proves no payload is persisted and all P1 roots/labels bind."""

    def test_main_rebuild_mode_build_and_verify(self):
        producer = ac.load_producer()
        train_items = [_make_item(), _make_item(state="gamma delta"),
                       _make_item(state="epsilon zeta")]
        split_items = {"train": train_items,
                       "val": [_make_item(state="eta theta")],
                       "test": [_make_item(state="iota kappa")]}
        items_sha = {"train": "a" * 64, "val": "b" * 64, "test": "c" * 64}
        target = 256
        # expected deterministic rebuild -> identity roots for the argv
        vocab, _roles, _base = producer.build_train_vocab(
            train_items, target, ac.K_MAX)
        vocab_sha, size, role_sha, ckpt, _r = _runtime_roots(vocab)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out_dir = tmp / "out"
            build_argv = (["build", "--shard-dir", "unused", "--t", "64",
                           "--out-dir", str(out_dir),
                           "--vocab-mode", "rebuild",
                           "--vocab-target", str(target)]
                          + _identity_argv(vocab, items_sha))
            rc = _run_main(build_argv, plan=_fake_plan(split_items, items_sha),
                           split_side_effect=_fake_split)
            self.assertEqual(rc, 0)
            # no payload persisted: binary writer mocked; only JSON text files
            names = sorted(p.name for p in out_dir.iterdir())
            self.assertEqual(names, ["manifest.json", "meta.json", "vocab.json"])
            self.assertEqual(list(out_dir.glob("*.bin")), [])
            # the rebuilt vocab is exactly what verification bound
            self.assertEqual((out_dir / "vocab.json").read_bytes(),
                             ac.canonical_vocab_bytes(vocab))
            manifest = json.loads((out_dir / "manifest.json").read_text())
            self.assertEqual(manifest["schema"], P1_MANIFEST_SCHEMA)
            self.assertEqual(manifest["tokenizer"], P1_TOKENIZER_LABEL)
            self.assertEqual(manifest["vocab_sha256"], vocab_sha)
            self.assertEqual(manifest["role_image_sha256"], role_sha)
            self.assertEqual(manifest["checkpoint_identity_sha256"], ckpt)
            self.assertEqual(manifest["max_seq_len"], 64)
            self.assertEqual(manifest["items_sha256"], items_sha)
            meta = json.loads((out_dir / "meta.json").read_text())
            self.assertEqual(meta["tokenizer"]["name"], P1_TOKENIZER_LABEL)
            self.assertEqual(meta["tokenizer"]["rule"], P1_TOKENIZER_RULE)
            self.assertEqual(meta["tokenizer"]["vocab_sha256"], vocab_sha)
            self.assertEqual(meta["tokenizer"]["role_image_sha256"], role_sha)
            self.assertEqual(meta["vocab_sha256"], vocab_sha)
            self.assertEqual(meta["role_image_sha256"], role_sha)
            self.assertEqual(meta["checkpoint_identity_sha256"], ckpt)
            self.assertEqual(meta["max_seq_len"], 64)
            self.assertEqual(meta["vocab_size"], size)
            # verify end-to-end through main() with matching T and roots
            self.assertEqual(
                _run_main(_verify_argv(out_dir, vocab, items_sha, t=64)), 0)
            # wrong T rejected (F1), wrong size rejected (V1), C0 roots rejected
            with self.assertRaises(ValueError):
                _run_main(_verify_argv(out_dir, vocab, items_sha, t=128))
            with self.assertRaises(ValueError):
                _run_main(_verify_argv(out_dir, vocab, items_sha, t=64,
                                       extra=["--vocab-size", str(size + 1)]))
            c0_extra = ["--vocab-sha256", wvoc.BASELINE_VOCAB_SHA256,
                        "--vocab-size", str(ac.TRAIN_VOCAB_SIZE),
                        "--role-image-sha256", wvoc.BASELINE_ROLE_IMAGE_SHA256,
                        "--checkpoint-identity-sha256",
                        wvoc.BASELINE_K8_CHECKPOINT_IDENTITY_PIN,
                        "--tokenizer-label", wvoc.CONTROL_TOKENIZER,
                        "--tokenizer-rule", wvoc.CONTROL_TOKENIZER_RULE,
                        "--manifest-schema", wvoc.CONTROL_MANIFEST_SCHEMA,
                        "--probe-label", wvoc.CONTROL_PROBE_LABEL]
            with self.assertRaises(ValueError):
                _run_main(_verify_argv(out_dir, vocab, items_sha, t=64,
                                       extra=c0_extra))


# ---------------------------------------------------------------------------
# Integration test: read-only on real pinned inputs (gated)
# ---------------------------------------------------------------------------
@unittest.skipUnless(RUN_REAL, "set RUN_REAL_DATA_TESTS=1 to run the "
                               "read-only real-data integration test")
class TestP1RealDataIntegration(unittest.TestCase):
    def test_p1_vocab_rebuild_in_memory_and_builder_verification(self):
        producer = ac.load_producer()
        db = ac.load_decisionbank()
        (_plan, _idx, split_items, _targets, _outcomes, checks,
         items_sha) = abb.reproduce_pinned_plan(
            fmt, producer, db, ac.DECISIONBANK_SHARD_DIR)
        self.assertTrue(all(checks.values()))
        # input identity pins (same rows as the arm-2 plan reproduction)
        self.assertEqual(items_sha, P1_ITEMS_SHA256)

        # P1 vocab rebuilt IN MEMORY from the pinned train split only
        vocab, _roles_producer, _base = producer.build_train_vocab(
            split_items["train"], P1_VOCAB_TARGET, ac.K_MAX)
        self.assertEqual(len(vocab), P1_VOCAB_SIZE)
        self.assertEqual(ac.vocab_sha256_of(vocab), P1_VOCAB_SHA256)
        roles_fmt = fmt.build_option_roles(vocab, ac.K_MAX)
        self.assertEqual(roles_fmt["role_image_sha256"], P1_ROLE_IMAGE_SHA256)
        roles_gen = gen.build_option_roles(vocab, ac.K_MAX)
        self.assertEqual(roles_gen["role_image_sha256"], P1_ROLE_IMAGE_SHA256)
        self.assertEqual(
            abb.checkpoint_identity_sha256(P1_ROLE_IMAGE_SHA256, P1_VOCAB_SHA256),
            P1_CHECKPOINT_IDENTITY_SHA256)

        # builder verification ACCEPTS the in-memory dict with P1 roots
        p1_config = dataclasses.replace(
            wvoc.default_identity_config(),
            vocab_sha256=P1_VOCAB_SHA256, vocab_size=P1_VOCAB_SIZE,
            role_image_sha256=P1_ROLE_IMAGE_SHA256,
            checkpoint_identity_sha256=P1_CHECKPOINT_IDENTITY_SHA256,
            tokenizer_label=P1_TOKENIZER_LABEL, tokenizer_rule=P1_TOKENIZER_RULE,
            manifest_schema=P1_MANIFEST_SCHEMA, probe_label=P1_PROBE_LABEL,
            vocab_mode="dict", vocab_dict=vocab,
            expected_items_sha256=P1_ITEMS_SHA256)
        p1_config.validate()
        got = wvoc.load_vocab(fmt, gen, p1_config)
        self.assertEqual(got, vocab)
        ident = wvoc.verify_vocab_identity(vocab, roles_gen, p1_config)
        self.assertEqual(ident["vocab_sha256"], P1_VOCAB_SHA256)
        self.assertEqual(ident["vocab_size"], P1_VOCAB_SIZE)
        self.assertEqual(ident["role_image_sha256"], P1_ROLE_IMAGE_SHA256)
        self.assertEqual(ident["checkpoint_identity_sha256"],
                         P1_CHECKPOINT_IDENTITY_SHA256)

        # builder verification REJECTS the same dict with C0 roots
        c0_config = dataclasses.replace(wvoc.default_identity_config(),
                                        vocab_mode="dict", vocab_dict=vocab)
        with self.assertRaises(ValueError):
            wvoc.load_vocab(fmt, gen, c0_config)
        with self.assertRaises(ValueError):
            wvoc.verify_vocab_identity(vocab, roles_gen, c0_config)

        # ---- estimated-bytes components (aggregate numbers only) ----
        p1_vocab_bytes = len(ac.canonical_vocab_bytes(vocab))
        per_row = 2 * 1024 + 12 + 4 * ac.K_MAX
        binaries = sum(len(v) * per_row for v in split_items.values())
        estimate = {
            "rows_total": sum(len(v) for v in split_items.values()),
            "per_row_bytes_t1024_k8": per_row,
            "binaries_bytes_exact": binaries,
            "p1_vocab_json_bytes_exact": p1_vocab_bytes,
        }
        c0_dir = ac.REPO / "data" / "control-t1024-f1c176f"
        if c0_dir.is_dir():
            c0_vocab_path = c0_dir / "vocab.json"
            ac.verified_bytes(c0_vocab_path, ac.TRAIN_VOCAB_SHA256,
                              "c0 control vocab")
            c0_vocab = fmt.load_vocab_json(c0_vocab_path)
            c0_roles = gen.build_option_roles(c0_vocab, ac.K_MAX)
            c0_meta_raw = (c0_dir / "meta.json").read_bytes()
            c0_manifest_raw = (c0_dir / "manifest.json").read_bytes()
            c0_meta = json.loads(c0_meta_raw.decode("utf-8"))
            c0_manifest = json.loads(c0_manifest_raw.decode("utf-8"))
            # sanity: the C0 meta embeds exactly the generator role image
            self.assertEqual(c0_meta["option_roles"], c0_roles)

            def _nested(d):
                return len(json.dumps(d, indent=2,
                                      ensure_ascii=False).encode("utf-8"))

            p1_roles = gen.build_option_roles(vocab, ac.K_MAX)
            delta_roles = (_nested({"option_roles": p1_roles})
                           - _nested({"option_roles": c0_roles}))
            p1_tok = {"name": P1_TOKENIZER_LABEL, "rule": P1_TOKENIZER_RULE,
                      "external_train_only": True, "deterministic": True,
                      "vocab_sha256": P1_VOCAB_SHA256,
                      "role_image_sha256": P1_ROLE_IMAGE_SHA256}
            delta_tok = (_nested({"tokenizer": p1_tok})
                         - _nested({"tokenizer": c0_meta["tokenizer"]}))
            est_meta = len(c0_meta_raw) + delta_roles + delta_tok

            def _m(d):
                return len(json.dumps(d, indent=1, sort_keys=True).encode("utf-8"))

            delta_labels = (
                _m({"schema": P1_MANIFEST_SCHEMA, "tokenizer": P1_TOKENIZER_LABEL})
                - _m({"schema": wvoc.CONTROL_MANIFEST_SCHEMA,
                      "tokenizer": wvoc.CONTROL_TOKENIZER}))
            c0_files = c0_manifest["files"]
            digits_delta = (
                (len(str(p1_vocab_bytes))
                 - len(str(c0_files["vocab.json"]["bytes"])))
                + (len(str(est_meta))
                   - len(str(c0_files["meta.json"]["bytes"]))))
            est_manifest = len(c0_manifest_raw) + delta_labels + digits_delta
            estimate.update({
                "c0_meta_json_bytes_actual": len(c0_meta_raw),
                "c0_manifest_json_bytes_actual": len(c0_manifest_raw),
                "delta_option_roles_bytes": delta_roles,
                "delta_tokenizer_block_bytes": delta_tok,
                "est_meta_json_bytes": est_meta,
                "est_manifest_json_bytes": est_manifest,
                "est_total_bytes": (binaries + p1_vocab_bytes
                                    + est_meta + est_manifest),
            })
        print("P1_ESTIMATE_COMPONENTS " + json.dumps(estimate, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
