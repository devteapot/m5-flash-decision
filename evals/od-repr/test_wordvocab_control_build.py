#!/usr/bin/env python3
"""Unit tests for wordvocab_control_build (synthetic only; no OD/external data)."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import armcommon as ac  # noqa: E402
import arm2_build_binaries as abb  # noqa: E402
import wordvocab_control_build as wvoc  # noqa: E402


def _synthetic_role_vocab() -> dict:
    """Minimal role-complete contiguous vocab (specials + option roles + digits)."""
    return {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[DECIDE]": 4,
            "option": 5, ":": 6, "1": 7, "2": 8, "3": 9, "4": 10, "5": 11,
            "6": 12, "7": 13, "8": 14, "a": 15, "b": 16}


class TestWordVocabEncoder(unittest.TestCase):
    def test_interface(self):
        vocab = {"[UNK]": 1, "a": 5, "b": 6}
        enc = wvoc.WordVocabEncoder(vocab)
        self.assertEqual(enc.unk_id, 1)
        self.assertEqual(enc.encode_token("a"), [5])
        self.assertIsNone(enc.encode_token("zz"))  # OOV -> machinery emits one [UNK]


class TestLoadBaselineVocab(unittest.TestCase):
    def _write(self, path: Path, token: str) -> str:
        vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3,
                 "[DECIDE]": 4, token: 5}
        path.write_text(json.dumps(vocab), encoding="utf-8")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_candidates_skip_missing_and_wrong_sha(self):
        fmt = ac.load_format()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            good, bad = tmp / "good.json", tmp / "bad.json"
            good_sha = self._write(good, "a")
            self._write(bad, "b")
            with mock.patch.object(wvoc, "BASELINE_VOCAB_CANDIDATE_PATHS",
                                   [tmp / "missing.json", bad, good]), \
                 mock.patch.object(wvoc, "BASELINE_VOCAB_SHA256", good_sha), \
                 mock.patch.object(ac, "TRAIN_VOCAB_SIZE", 6):
                vocab = wvoc.load_baseline_vocab(fmt)
                self.assertIn("a", vocab)

    def test_all_bad_raises_fail_closed(self):
        fmt = ac.load_format()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bad = tmp / "bad.json"
            self._write(bad, "b")
            with mock.patch.object(wvoc, "BASELINE_VOCAB_CANDIDATE_PATHS",
                                   [tmp / "missing.json", bad]), \
                 mock.patch.object(wvoc, "BASELINE_VOCAB_SHA256", "0" * 64), \
                 mock.patch.object(ac, "TRAIN_VOCAB_SIZE", 6):
                with self.assertRaises(ValueError):
                    wvoc.load_baseline_vocab(fmt)


class TestIdentityPin(unittest.TestCase):
    def test_baseline_k8_checkpoint_identity_matches_delivered_pin(self):
        # Cross-check against the delivered k_max=8 pins record
        # (logs/od-repr-kmax16-role-pins-212c1c9.json): the word-vocab control
        # must carry exactly the baseline k8 checkpoint identity.
        got = abb.checkpoint_identity_sha256(
            wvoc.BASELINE_ROLE_IMAGE_SHA256, wvoc.BASELINE_VOCAB_SHA256)
        self.assertEqual(got, wvoc.BASELINE_K8_CHECKPOINT_IDENTITY_PIN)


class TestWriteManifest(unittest.TestCase):
    def test_manifest_entries_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "a.bin").write_bytes(b"abc")
            (tmp / "vocab.json").write_bytes(b"{}")
            m = wvoc.write_manifest(tmp, "f" * 64, 2304)
            self.assertEqual(m["schema"], "wordvocab-control-manifest-v1")
            self.assertEqual(m["arm"], "control")
            self.assertEqual(m["control_of"], "arm2")
            self.assertEqual(m["tokenizer"], wvoc.CONTROL_TOKENIZER)
            self.assertEqual(m["max_seq_len"], 2304)
            self.assertEqual(m["k_max"], ac.K_MAX)
            self.assertEqual(set(m["files"]), {"a.bin", "vocab.json"})
            self.assertEqual(m["files"]["a.bin"]["bytes"], 3)
            self.assertEqual(m["files"]["a.bin"]["sha256"],
                             hashlib.sha256(b"abc").hexdigest())
            on_disk = json.loads((tmp / "manifest.json").read_text())
            self.assertEqual(on_disk["files"], m["files"])
            # re-running skips manifest.json itself
            m2 = wvoc.write_manifest(tmp, "f" * 64, 2304)
            self.assertEqual(set(m2["files"]), {"a.bin", "vocab.json"})


class TestVerifyDir(unittest.TestCase):
    def _build_synthetic_dir(self, tmp: Path):
        fmt = ac.load_format()
        gen = ac.load_gen()
        vocab = _synthetic_role_vocab()
        roles = gen.build_option_roles(vocab, ac.K_MAX)
        vocab_sha = ac.vocab_sha256_of(vocab)
        role_sha = roles["role_image_sha256"]
        split_metas = {s: {"num_examples": 2, "max_observed_len": 10,
                           "min_observed_len": 5, "k_values": [2, 3]}
                       for s in abb.SPLITS}
        meta = wvoc.build_control_meta(fmt, gen, vocab, roles, split_metas, 2304)
        (tmp / "vocab.json").write_bytes(ac.canonical_vocab_bytes(vocab))
        (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (tmp / "train_tokens.bin").write_bytes(b"\\x00" * 8)
        manifest = wvoc.write_manifest(tmp, "e" * 64, 2304)
        return vocab_sha, role_sha, manifest

    def test_verify_pass_then_tamper_fails(self):
        fmt = ac.load_format()
        gen = ac.load_gen()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            vocab_sha, role_sha, _m = self._build_synthetic_dir(tmp)
            with mock.patch.object(wvoc, "BASELINE_VOCAB_SHA256", vocab_sha), \
                 mock.patch.object(wvoc, "BASELINE_ROLE_IMAGE_SHA256", role_sha):
                result = wvoc.verify_dir(tmp, fmt, gen)
                self.assertEqual(result["meta_contract"], "PASS")
                self.assertEqual(result["identity_roots"], "PASS")
                # tamper -> fail closed
                (tmp / "train_tokens.bin").write_bytes(b"\\xff" * 8)
                with self.assertRaises(ValueError):
                    wvoc.verify_dir(tmp, fmt, gen)


if __name__ == "__main__":
    unittest.main()
