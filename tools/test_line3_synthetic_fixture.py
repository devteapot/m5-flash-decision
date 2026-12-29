#!/usr/bin/env python3
"""Synthetic CPU tests for tools/line3_synthetic_fixture.py. NO real OD
content anywhere: items are generated from a fixed synthetic word list.
Coverage:

  - item schema validity for score.py + format.py (choice/noul/score,
    tiers, labels/expected consistency, noul label order)
  - determinism (same seed -> identical bytes; different seed -> different)
  - vocab covers every item token (0 UNK by construction under the
    word-level tokenizer) + role tokens present
  - arm meta contract (mirrors the Line-3 training pack meta shape)
  - gold_option_index per question type
  - synthetic emission writer: M5LPEMIT1 format (17 + 12*count), strictly
    ascending (row,t), full 0..len-2 coverage per row, fp32 quantization,
    gold bonus applied ONLY at gold description scoring positions,
    determinism
  - CLI: file set, 0700/0600 modes, O_EXCL, report authority block

Run: python3 tools/test_line3_synthetic_fixture.py -v
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C
import line3_synthetic_fixture as F

fmt, fnl, adapter_mod, ADAPTER_DIR = C.load_formatter(WORKTREE, verify_pins=False)


def file_mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


class ItemSchemaTest(unittest.TestCase):
    def setUp(self):
        self.items = F.generate_items(6, 6, 6, seed=42)

    def test_counts_and_ids(self):
        self.assertEqual(len(self.items), 18)
        ids = [it["id"] for it in self.items]
        self.assertEqual(len(set(ids)), 18)
        for it in self.items:
            self.assertTrue(it["id"].startswith("syn3-"))
            self.assertFalse(it["id"].startswith("jb16-"))  # never OD ids

    def test_tiers_valid(self):
        for it in self.items:
            self.assertIn(it["tier"], ("easy", "standard", "judge", "hard"))

    def test_choice_schema(self):
        for it in self.items:
            if it["question"]["type"] != "choice":
                continue
            labels = it["labels"]
            self.assertEqual(labels, list(it["question"]["criteria"].keys()))
            self.assertIn(it["expected"], labels)
            self.assertGreaterEqual(len(labels), 2)
            self.assertLessEqual(len(labels), fmt.K_MAX)

    def test_noul_schema(self):
        for it in self.items:
            if it["question"]["type"] != "noul":
                continue
            self.assertEqual(it["labels"], ["no", "yes"])
            self.assertIn(it["expected"], ("yes", "no"))
            self.assertEqual(sorted(it["question"]["criteria"].keys()),
                             ["false", "true"])

    def test_score_schema(self):
        for it in self.items:
            if it["question"]["type"] != "score":
                continue
            k = len(it["question"]["criteria"])
            self.assertEqual(it["labels"], [str(j) for j in range(k)])
            self.assertIsInstance(it["expected"], int)
            self.assertGreaterEqual(it["expected"], 0)
            self.assertLess(it["expected"], k)

    def test_options_labels_alignment(self):
        """fmt.options() count must equal len(labels) for every item (the
        adapter mapping position i <-> labels[i] depends on it)."""
        for it in self.items:
            opts = fmt.options(it["question"])
            self.assertEqual(len(opts), len(it["labels"]), it["id"])

    def test_determinism(self):
        a = F.generate_items(4, 4, 4, seed=7)
        b = F.generate_items(4, 4, 4, seed=7)
        c = F.generate_items(4, 4, 4, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


class VocabTest(unittest.TestCase):
    def setUp(self):
        self.items = F.generate_items(6, 6, 6, seed=42)
        self.vocab = F.build_synthetic_vocab(self.items)

    def test_zero_unk_by_construction(self):
        tok = fnl.WordLevelTokenizer(self.vocab)
        for it in self.items:
            texts = [fmt.state_text(it["state"]),
                     str(it["question"]["instructions"])]
            texts += [o["description"] for o in fmt.options(it["question"])]
            for text in texts:
                ids = tok.encode_text(text)
                self.assertNotIn(C.UNK_ID, ids,
                                 f"UNK in {it['id']}: {text!r}")

    def test_specials_and_roles_present(self):
        for i, t in enumerate(fmt.SPECIAL_TOKENS):
            self.assertEqual(self.vocab[t], i)
        roles = fmt.build_option_roles(self.vocab, fmt.K_MAX)
        self.assertIn("role_image_sha256", roles)
        # contiguous ids from 0
        self.assertEqual(sorted(self.vocab.values()),
                         list(range(len(self.vocab))))

    def test_arm_meta_contract(self):
        roles = fmt.build_option_roles(self.vocab, fmt.K_MAX)
        meta = F.build_arm_meta(self.vocab, roles, trained_max_t=1024)
        self.assertEqual(meta["max_seq_len"], 1024)
        self.assertEqual(meta["lm_mode_required"], 1)
        self.assertEqual(meta["vocab_size"], len(self.vocab))
        self.assertEqual(meta["unk_token"], 1)
        self.assertEqual(meta["pad_token"], 0)
        self.assertEqual(meta["k_max"], fmt.K_MAX)
        self.assertEqual(meta["option_roles"], roles)


class GoldIndexTest(unittest.TestCase):
    def test_gold_option_index_per_qtype(self):
        items = F.generate_items(4, 4, 4, seed=5)
        for it in items:
            idx = F.gold_option_index(it)
            opts = fmt.options(it["question"])
            self.assertGreaterEqual(idx, 0)
            self.assertLess(idx, len(opts))
            qtype = it["question"]["type"]
            if qtype == "choice":
                self.assertEqual(opts[idx]["id"], it["expected"])
            elif qtype == "noul":
                want = 0 if it["expected"] == "yes" else 1
                self.assertEqual(idx, want)
            else:
                self.assertEqual(idx, int(it["expected"]))


class EmissionWriterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="l3fix-emit-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.items = F.generate_items(3, 3, 3, seed=13)
        self.vocab = F.build_synthetic_vocab(self.items)
        self.roles = fmt.build_option_roles(self.vocab, fmt.K_MAX)
        self.tok = fnl.WordLevelTokenizer(self.vocab)
        # build a pack via the pack builder library path
        import line3_eval_pack as lp
        self.eval_t = 128
        records = [lp.build_full_row_record(it, i, fmt, fnl, self.tok,
                                            self.roles, 1, 0)
                   for i, it in enumerate(self.items)]
        self.lens = [r["valid_len"] for r in records]
        padded = [lp.emit_row_at_t(r, self.items[r["index"]], self.eval_t,
                                   fmt, fnl, self.tok, 0) for r in records]
        self.pack = self.tmp / "pack"
        self.pack.mkdir()
        arm_meta = F.build_arm_meta(self.vocab, self.roles, 64)
        vocab_bytes = json.dumps(self.vocab, sort_keys=True).encode()
        meta = lp.build_pack_meta(
            arm_meta, vocab_sha256=C.sha256_file(self._write_vocab(vocab_bytes)),
            role_image_sha256=self.roles["role_image_sha256"],
            eval_t=self.eval_t, num_examples=len(self.items), split="odreal")
        (self.pack / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n")
        (self.pack / "vocab.json").write_bytes(vocab_bytes)
        buf = b"".join(struct.pack(f"<{self.eval_t}H", *row) for row in padded)
        (self.pack / "odreal_tokens.bin").write_bytes(buf)
        (self.pack / "odreal_len.bin").write_bytes(
            struct.pack(f"<{len(self.lens)}i", *self.lens))

    def _write_vocab(self, data: bytes) -> Path:
        p = self.tmp / "vocab.json"
        p.write_bytes(data)
        return p

    def write_emit(self, name="emission.bin", seed=13, gold_bonus=0.0):
        out = self.tmp / name
        info = F.write_synthetic_emission(
            self.pack, self.items, out, seed=seed, gold_bonus=gold_bonus,
            tok=self.tok, roles=self.roles)
        return out, info

    def test_format_and_coverage(self):
        out, info = self.write_emit()
        data = out.read_bytes()
        self.assertEqual(data[:9], C.EMISSION_MAGIC)
        (count,) = struct.unpack_from("<Q", data, 9)
        self.assertEqual(len(data), 17 + 12 * count)
        expected = sum(l - 1 for l in self.lens)
        self.assertEqual(count, expected)
        self.assertEqual(info["positions"], expected)
        # strictly ascending (row, t), full coverage per row
        prev = None
        seen = set()
        for i in range(count):
            row, t = struct.unpack_from("<ii", data, 17 + i * 12)
            if prev is not None:
                self.assertGreater((row, t), prev)
            prev = (row, t)
            seen.add((row, t))
        for row, l in enumerate(self.lens):
            for t in range(l - 1):
                self.assertIn((row, t), seen)

    def test_fp32_quantization_and_determinism(self):
        out1, info1 = self.write_emit("e1.bin", seed=13, gold_bonus=3.0)
        out2, info2 = self.write_emit("e2.bin", seed=13, gold_bonus=3.0)
        out3, info3 = self.write_emit("e3.bin", seed=14, gold_bonus=3.0)
        self.assertEqual(out1.read_bytes(), out2.read_bytes())
        self.assertEqual(info1["emission_sha256"], info2["emission_sha256"])
        self.assertNotEqual(info1["emission_sha256"], info3["emission_sha256"])
        # every stored lp is exactly fp32-representable
        data = out1.read_bytes()
        (count,) = struct.unpack_from("<Q", data, 9)
        for i in range(count):
            (lp,) = struct.unpack_from("<f", data, 17 + i * 12 + 8)
            self.assertEqual(lp, struct.unpack("<f", struct.pack("<f", lp))[0])
            self.assertTrue(-100.0 < lp < 100.0)

    def test_gold_bonus_only_at_gold_positions(self):
        bonus = 5.0
        out_bonus, _ = self.write_emit("eb.bin", seed=13, gold_bonus=bonus)
        out_base, _ = self.write_emit("e0.bin", seed=13, gold_bonus=0.0)
        db = out_bonus.read_bytes()
        d0 = out_base.read_bytes()
        (count,) = struct.unpack_from("<Q", db, 9)
        # compute gold scoring positions per row independently
        tokens_raw = (self.pack / "odreal_tokens.bin").read_bytes()
        gold_pos = set()
        for row, item in enumerate(self.items):
            valid_len = self.lens[row]
            row_tokens = list(struct.unpack_from(
                f"<{self.eval_t}H", tokens_raw, row * self.eval_t * 2))
            spans = fnl.a1_option_spans(item, self.tok, row_tokens, valid_len,
                                        self.roles)
            ds, de = spans[F.gold_option_index(item)]["description_span"]
            for t in range(ds - 1, de - 1):
                gold_pos.add((row, t))
        diffs = 0
        for i in range(count):
            row, t = struct.unpack_from("<ii", db, 17 + i * 12)
            (lp_b,) = struct.unpack_from("<f", db, 17 + i * 12 + 8)
            (lp_0,) = struct.unpack_from("<f", d0, 17 + i * 12 + 8)
            if (row, t) in gold_pos:
                self.assertAlmostEqual(lp_b - lp_0, bonus, places=5)
                diffs += 1
            else:
                self.assertEqual(lp_b, lp_0)
        self.assertGreater(diffs, 0)

    def test_synthetic_logprob_finite_deterministic(self):
        a = F.synthetic_logprob(1, 2, 3, set(), 0.0)
        b = F.synthetic_logprob(1, 2, 3, set(), 0.0)
        self.assertEqual(a, b)
        self.assertTrue(-8.0 <= a < -1.0 + 1e-6)
        c = F.synthetic_logprob(1, 2, 3, {3}, 4.0)
        self.assertAlmostEqual(c - a, 4.0, places=5)


class FixtureCliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="l3fix-cli-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def run_cli(self, out_dir, extra=()):
        return subprocess.run(
            [sys.executable, str(TOOLS_DIR / "line3_synthetic_fixture.py"),
             "--out-dir", str(out_dir), "--items", "12", "--seed", "99",
             *extra],
            capture_output=True, text=True, cwd=str(WORKTREE))

    def test_cli_writes_files_and_modes(self):
        out_dir = self.tmp / "fx"
        r = self.run_cli(out_dir)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(sorted(os.listdir(out_dir)),
                         ["arm_meta.json", "fixture_report.json",
                          "items.jsonl", "synth_tokenizer.py", "vocab.json"])
        self.assertEqual(file_mode(out_dir), 0o700)
        for f in os.listdir(out_dir):
            self.assertEqual(file_mode(out_dir / f), 0o600, f)
        rep = json.loads((out_dir / "fixture_report.json").read_text())
        self.assertEqual(rep["verdict"], "PASS__SYNTHETIC_FIXTURE_BUILT")
        self.assertFalse(rep["real_od_content"])
        self.assertEqual(rep["items"], 12)
        auth = rep["authority"]
        self.assertFalse(auth["gpu_used"])
        self.assertFalse(auth["modal_used"])
        self.assertFalse(auth["submit_authorized"])
        self.assertFalse(auth["real_od_read"])
        self.assertFalse(auth["promotion"])

    def test_cli_oexcl(self):
        out_dir = self.tmp / "fx2"
        self.assertEqual(self.run_cli(out_dir).returncode, 0)
        r = self.run_cli(out_dir)
        self.assertNotEqual(r.returncode, 0)

    def test_cli_items_split(self):
        out_dir = self.tmp / "fx3"
        r = self.run_cli(out_dir)
        self.assertEqual(r.returncode, 0, r.stderr)
        rep = json.loads((out_dir / "fixture_report.json").read_text())
        self.assertEqual(sum(rep["items_by_type"].values()), 12)
        self.assertEqual(rep["items_by_type"]["choice"], 4)
        self.assertEqual(rep["items_by_type"]["noul"], 4)
        self.assertEqual(rep["items_by_type"]["score"], 4)


if __name__ == "__main__":
    unittest.main()
