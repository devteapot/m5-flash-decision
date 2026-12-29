#!/usr/bin/env python3
"""Synthetic CPU tests for tools/line3_lm_gold_aggregate.py (Line-3 V16645
LM-gold aggregator). NO real OD access: every fixture is generated in a
tempdir; emissions are synthetic (hash-derived or hand-written M5LPEMIT1
files). Coverage:

  - emission parser fail-closed: magic, truncation, size != 17+12*count,
    non-finite lp, negative/duplicate/misordered (row,t)
  - aggregation math vs an independent test-owned mirror (float64
    fixed-order mean, subtract-max softmax, adapter noul swap) — exact
  - pack SHA argv pins enforced in every mode; pack-dir purity gate
    (exactly four LM pack files)
  - T cross-checks (argv vs pack meta vs token-array vs max valid len)
  - emission completeness (count == sum(len-1), no row gaps, full
    0..len-2 coverage), --expect-* enforcement
  - row<->item mapping cross-check (tampered pack tokens abort)
  - valid-region UNK count enforced 0
  - evidence class: synthetic overrides / lp-provenance synthetic always
    label non_official_synthetic
  - O_EXCL outputs; score.py pin verified (hashed, never invoked)

Run: python3 tools/test_line3_lm_gold_aggregate.py -v
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
AGG = TOOLS_DIR / "line3_lm_gold_aggregate.py"
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C
import line3_synthetic_fixture as F

fmt, fnl, adapter_mod, ADAPTER_DIR = C.load_formatter(WORKTREE, verify_pins=False)

# Test-owned mirror of the pinned word-level pretokenization (used to
# hand-compute expectations; NOT imported from format.py).
TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def tok_text(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def fp32(x: float) -> float:
    """Exact fp32 round-trip, widened to float64 (mirrors emission storage)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def write_emission(path: Path, records: list[tuple[int, int, float]]) -> None:
    """Hand-write an M5LPEMIT1 emission (records must be ascending)."""
    body = b"".join(struct.pack("<iif", r, t, fp32(lp)) for r, t, lp in records)
    image = C.EMISSION_MAGIC + struct.pack("<Q", len(records)) + body
    path.write_bytes(image)
    os.chmod(path, 0o600)


def run_agg(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(AGG), *args],
                          capture_output=True, text=True, cwd=str(WORKTREE))


class Env:
    """Hermetic synthetic env: fixture + pack + pack SHAs."""

    def __init__(self, root: Path, items, eval_t=128, trained_max_t=64,
                 lp_fn=None, gold_bonus=0.0, seed=5):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.items = items
        self.eval_t = eval_t
        fx = self.root / "fixture"
        fx.mkdir(parents=True)
        vocab = F.build_synthetic_vocab(items)
        roles = fmt.build_option_roles(vocab, fmt.K_MAX)
        arm_meta = F.build_arm_meta(vocab, roles, trained_max_t)
        self.items_path = fx / "items.jsonl"
        with self.items_path.open("w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it, sort_keys=True) + "\n")
        self.vocab_path = fx / "vocab.json"
        self.vocab_path.write_text(json.dumps(vocab, sort_keys=True), encoding="utf-8")
        self.arm_meta_path = fx / "arm_meta.json"
        self.arm_meta_path.write_text(json.dumps(arm_meta, sort_keys=True),
                                     encoding="utf-8")
        self.tok_path = fx / "synth_tokenizer.py"
        self.tok_path.write_text(F.SYNTH_TOKENIZER_SRC, encoding="utf-8")
        self.vocab = vocab
        self.roles = roles
        self.tok = fnl.load_tokenizer_module(self.tok_path, vocab)

        # pack via the real pack builder CLI
        self.pack = self.root / "pack"
        self.pack_report = self.root / "pack_report.json"
        r = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "line3_eval_pack.py"),
             "--synthetic", "--eval-T", str(eval_t),
             "--items", str(self.items_path),
             "--vocab", str(self.vocab_path),
             "--arm-meta", str(self.arm_meta_path),
             "--word-level",
             "--out-dir", str(self.pack),
             "--report", str(self.pack_report)],
            capture_output=True, text=True, cwd=str(WORKTREE))
        assert r.returncode == 0, r.stderr
        self.pack_shas = json.loads(r.stdout)["file_sha256"]

        # emission
        self.emission = self.root / "emission.bin"
        if lp_fn is None:
            info = F.write_synthetic_emission(
                self.pack, items, self.emission, seed=seed,
                gold_bonus=gold_bonus, tok=self.tok, roles=roles)
            self.positions = info["positions"]
        else:
            lens = self._lens()
            records = []
            for row, l in enumerate(lens):
                for t in range(l - 1):
                    records.append((row, t, lp_fn(row, t)))
            write_emission(self.emission, records)
            self.positions = len(records)

    def _lens(self):
        raw = (self.pack / "odreal_len.bin").read_bytes()
        return list(struct.unpack(f"<{len(raw) // 4}i", raw))

    def agg_argv(self, out_dir, report, extra=()):
        return ["--worktree", str(WORKTREE),
                "--emission", str(self.emission),
                "--pack", str(self.pack),
                "--items", str(self.items_path),
                "--eval-T", str(self.eval_t),
                "--out-dir", str(out_dir),
                "--report", str(report),
                "--vocab", str(self.vocab_path),
                "--arm-meta", str(self.arm_meta_path),
                "--tokenizer", str(self.tok_path),
                "--lp-provenance", "synthetic",
                "--line3-pack-meta-sha256", self.pack_shas["meta.json"],
                "--line3-pack-tokens-sha256", self.pack_shas["odreal_tokens.bin"],
                "--line3-pack-len-sha256", self.pack_shas["odreal_len.bin"],
                "--line3-pack-vocab-sha256", self.pack_shas["vocab.json"],
                *extra]


class EmissionParserTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="l3agg-parse-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def parse(self, data: bytes):
        p = self.tmp / "e.bin"
        p.write_bytes(data)
        sys.path.insert(0, str(TOOLS_DIR))
        import line3_lm_gold_aggregate as G
        return G.parse_emission(p)

    def test_valid_roundtrip(self):
        recs = [(0, 0, -0.5), (0, 1, -1.0), (1, 0, -0.25)]
        p = self.tmp / "e.bin"
        write_emission(p, recs)
        import line3_lm_gold_aggregate as G
        got = G.parse_emission(p)
        self.assertEqual([(r, t) for r, t, _ in got], [(0, 0), (0, 1), (1, 0)])
        self.assertEqual(got[0][2], fp32(-0.5))

    def test_bad_magic(self):
        with self.assertRaises(SystemExit):
            self.parse(b"XXXXXXXXX" + struct.pack("<Q", 0))

    def test_truncated_header(self):
        with self.assertRaises(SystemExit):
            self.parse(b"M5LP")

    def test_size_mismatch(self):
        data = C.EMISSION_MAGIC + struct.pack("<Q", 2) + b"\x00" * 12
        with self.assertRaises(SystemExit):
            self.parse(data)

    def test_non_finite_lp(self):
        data = (C.EMISSION_MAGIC + struct.pack("<Q", 1)
                + struct.pack("<iif", 0, 0, float("nan")))
        with self.assertRaises(SystemExit):
            self.parse(data)

    def test_duplicate_or_misordered(self):
        for recs in ([(0, 1, -1.0), (0, 0, -1.0)],      # misordered t
                     [(0, 0, -1.0), (0, 0, -2.0)],      # duplicate
                     [(1, 0, -1.0), (0, 0, -1.0)]):     # misordered row
            p = self.tmp / "e.bin"
            write_emission(p, recs)
            import line3_lm_gold_aggregate as G
            with self.assertRaises(SystemExit):
                G.parse_emission(p)

    def test_negative_row_t(self):
        data = (C.EMISSION_MAGIC + struct.pack("<Q", 1)
                + struct.pack("<iif", -1, 0, -1.0))
        with self.assertRaises(SystemExit):
            self.parse(data)


class AggregationMathTest(unittest.TestCase):
    """Aggregator output must match an independent test-owned mirror of the
    mathematical path exactly (float64 fixed-order)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="l3agg-math-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.items = F.generate_items(2, 2, 2, seed=3)
        # deterministic exact-fp32 log-probs
        self.lp_fn = lambda row, t: -0.25 * (((t + 2 * row) % 4) + 1)
        self.env = Env(self.tmp / "env", self.items, eval_t=128,
                       trained_max_t=64, lp_fn=self.lp_fn)

    def mirror_predict(self, item, row):
        """Independent mirror: spans via formatter, scores/softmax/adapter
        re-implemented here in fixed order."""
        lens = self.env._lens()
        valid_len = lens[row]
        tokens_raw = (self.env.pack / "odreal_tokens.bin").read_bytes()
        T = self.env.eval_t
        row_tokens = list(struct.unpack_from(f"<{T}H", tokens_raw, row * T * 2))
        spans = fnl.a1_option_spans(item, self.env.tok, row_tokens, valid_len,
                                    self.env.roles)
        lp_by_t = [fp32(self.lp_fn(row, t)) for t in range(valid_len - 1)]
        out = {}
        for key, span_key, reducer in (("mean_description", "description_span", "mean"),
                                       ("sum_description", "description_span", "sum"),
                                       ("mean_fullline", "line_span", "mean")):
            scores = []
            for s in spans:
                ds, de = s[span_key]
                pos = list(range(ds - 1, de - 1))
                total = 0.0
                for t in pos:
                    total += lp_by_t[t]
                scores.append(total / len(pos) if reducer == "mean" else total)
            m = max(scores)
            exps = [math.exp(s - m) for s in scores]
            tot = sum(exps)
            probs = [e / tot for e in exps]
            out[key] = adapter_mod.position_probs_to_label_probs(item, probs)
        return out

    def test_predictions_match_mirror_exactly(self):
        out_dir = self.tmp / "agg"
        report = self.tmp / "agg_report.json"
        r = run_agg(self.env.agg_argv(out_dir, report))
        self.assertEqual(r.returncode, 0, r.stderr)
        files = {
            "mean_description": "predictions_official_mean_description.jsonl",
            "sum_description": "predictions_SENSITIVITY_sum_description_nonofficial.jsonl",
            "mean_fullline": "predictions_SENSITIVITY_mean_fullline_nonofficial.jsonl",
        }
        for key, fname in files.items():
            got_lines = (out_dir / fname).read_text().strip().split("\n")
            self.assertEqual(len(got_lines), len(self.items))
            for row, (line, item) in enumerate(zip(got_lines, self.items)):
                got = json.loads(line)
                want = self.mirror_predict(item, row)
                self.assertEqual(got["id"], item["id"])
                for lab, p in want[key].items():
                    self.assertEqual(got["probs"][lab], p,
                                     f"{key} row={row} label={lab}")

    def test_noul_adapter_swap(self):
        # noul: labels ["no","yes"]; positions [true,false]; P(yes)=pos0
        out_dir = self.tmp / "agg2"
        report = self.tmp / "agg2_report.json"
        r = run_agg(self.env.agg_argv(out_dir, report))
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = (out_dir / "predictions_official_mean_description.jsonl") \
            .read_text().strip().split("\n")
        for line, item in zip(lines, self.items):
            got = json.loads(line)
            if item["question"]["type"] != "noul":
                continue
            self.assertEqual(sorted(got["probs"].keys()), ["no", "yes"])
            self.assertAlmostEqual(got["probs"]["no"] + got["probs"]["yes"], 1.0)
            want = self.mirror_predict(item, self.items.index(item))
            self.assertEqual(got["probs"]["yes"], want["mean_description"]["yes"])
            self.assertEqual(got["probs"]["no"], want["mean_description"]["no"])

    def test_report_fields(self):
        out_dir = self.tmp / "agg3"
        report = self.tmp / "agg3_report.json"
        r = run_agg(self.env.agg_argv(out_dir, report))
        self.assertEqual(r.returncode, 0, r.stderr)
        rep = json.loads(report.read_text())
        self.assertEqual(rep["line"], "line3")
        self.assertEqual(rep["evidence_class"], "non_official_synthetic")
        self.assertEqual(rep["lp_provenance"], "synthetic")
        self.assertFalse(rep["official_eval_authorized"])
        self.assertEqual(rep["rows"], len(self.items))
        self.assertEqual(rep["emission_positions"], self.env.positions)
        self.assertEqual(rep["valid_region_unk_count"], 0)
        self.assertEqual(rep["arm_unk_token"], 1)
        self.assertEqual(rep["score_py_sha256"], C.SCORE_PY_SHA256)
        self.assertEqual(rep["eval_T"], 128)
        self.assertEqual(rep["token_array_T"], 128)
        self.assertTrue(rep["aggregate_only"])
        blob = json.dumps(rep)
        for it in self.items:
            self.assertNotIn(it["id"], blob)


class AggregatorFailClosedTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="l3agg-fail-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.items = F.generate_items(2, 2, 2, seed=9)
        self.env = Env(self.tmp / "env", self.items, eval_t=128,
                       trained_max_t=64, gold_bonus=2.0)

    def run_expect_fail(self, extra=(), mutate=None, fragment=None):
        out_dir = self.tmp / "agg_fail"
        report = self.tmp / "agg_fail_report.json"
        if mutate:
            mutate()
        r = run_agg(self.env.agg_argv(out_dir, report, extra))
        self.assertNotEqual(r.returncode, 0, r.stdout)
        if fragment:
            self.assertIn(fragment, r.stderr + r.stdout)
        return r

    def test_wrong_pack_sha(self):
        self.run_expect_fail(extra=[
            "--line3-pack-tokens-sha256", "0" * 64], fragment="SHA mismatch")

    def test_pack_purity_gate(self):
        def mutate():
            (self.env.pack / "row_map.json").write_text("{}")
        self.run_expect_fail(mutate=mutate, fragment="exactly the four")

    def test_eval_T_mismatch_vs_pack(self):
        self.run_expect_fail(extra=["--eval-T", "256"], fragment="!= ")

    def test_expect_rows_mismatch(self):
        self.run_expect_fail(extra=["--expect-rows", "999"],
                             fragment="--expect-rows")

    def test_expect_positions_mismatch(self):
        self.run_expect_fail(extra=["--expect-positions", "1"],
                             fragment="--expect-positions")

    def test_emission_count_mismatch(self):
        def mutate():
            # drop the last record -> count != sum(len-1)
            data = self.env.emission.read_bytes()
            self.env.emission.write_bytes(data[:-12])
        self.run_expect_fail(mutate=mutate)

    def test_emission_row_gap(self):
        def mutate():
            lens = self.env._lens()
            records = []
            for row, l in enumerate(lens):
                if row == 1:
                    continue                     # gap: row 1 missing
                for t in range(l - 1):
                    records.append((row, t, -1.0))
            write_emission(self.env.emission, records)
        self.run_expect_fail(mutate=mutate)

    def test_mapping_mismatch_tampered_pack(self):
        def mutate():
            # flip one valid token in row 0 (keep PAD-right intact)
            p = self.env.pack / "odreal_tokens.bin"
            data = bytearray(p.read_bytes())
            lens = self.env._lens()
            T = self.env.eval_t
            off = 2 * 5                       # row 0, token index 5 (valid)
            assert 5 < lens[0]
            data[off] ^= 0xFF
            p.write_bytes(bytes(data))
            # re-pin the tampered file so the SHA gate passes and the
            # mapping cross-check is what fires
            self.env.pack_shas["odreal_tokens.bin"] = C.sha256_file(p)
        self.run_expect_fail(mutate=mutate, fragment="mapping mismatch")

    def test_valid_region_unk_enforced(self):
        """Hand-craft a pack whose rows legitimately contain UNK=1 (item
        text has an OOV word under the agg vocab, so rebuild == pack and
        the mapping check passes) — the UNK gate itself must fire."""
        root = self.tmp / "unk_env"
        root.mkdir()
        item = {
            "id": "syn3-choice-unk", "family": "synthetic", "tier": "easy",
            "language": "en", "state": "alpha epsilon beta",
            "question": {"type": "choice", "instructions": "choose",
                         "criteria": {"a": "alpha one", "b": "beta two"}},
            "labels": ["a", "b"], "expected": "a",
        }
        # vocab WITHOUT "epsilon" (OOV -> UNK=1 under word-level encode)
        vocab = {t: i for i, t in enumerate(fmt.SPECIAL_TOKENS)}
        for w in ("alpha", "beta", "choose", "one", "two", "a", "b"):
            if w not in vocab:
                vocab[w] = len(vocab)
        for d in range(10):
            if str(d) not in vocab:
                vocab[str(d)] = len(vocab)
        vocab = fmt.complete_option_roles_vocab(vocab, fmt.K_MAX)
        roles = fmt.build_option_roles(vocab, fmt.K_MAX)
        arm_meta = F.build_arm_meta(vocab, roles, 64)
        items_path = root / "items.jsonl"
        items_path.write_text(json.dumps(item, sort_keys=True) + "\n",
                              encoding="utf-8")
        vocab_path = root / "vocab.json"
        vocab_path.write_text(json.dumps(vocab, sort_keys=True), encoding="utf-8")
        arm_meta_path = root / "arm_meta.json"
        arm_meta_path.write_text(json.dumps(arm_meta, sort_keys=True),
                                 encoding="utf-8")
        tok_path = root / "synth_tokenizer.py"
        tok_path.write_text(F.SYNTH_TOKENIZER_SRC, encoding="utf-8")
        tok = fnl.load_tokenizer_module(tok_path, vocab)

        # hand-write the pack (the pack builder would refuse this pack;
        # the aggregator must catch the UNK itself)
        eval_t = 64
        ids, valid_len = fnl.format_a1_row(item, tok, eval_t)
        self.assertIn(1, ids[:valid_len], "fixture must contain UNK=1")
        pack = root / "pack"
        pack.mkdir()
        meta = {
            "vocab_size": len(vocab), "max_seq_len": eval_t,
            "k_max": fmt.K_MAX, "pad_token": 0, "sep_token": 3,
            "decide_token": 4, "unk_token": 1, "lm_mode_required": 1,
            "option_roles": roles,
            "vocab_sha256": C.sha256_file(vocab_path),
            "role_image_sha256": roles["role_image_sha256"],
            "num_examples": 1, "split": "odreal",
        }
        (pack / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        (pack / "vocab.json").write_bytes(vocab_path.read_bytes())
        (pack / "odreal_tokens.bin").write_bytes(
            struct.pack(f"<{eval_t}H", *ids))
        (pack / "odreal_len.bin").write_bytes(struct.pack("<i", valid_len))
        emission = root / "emission.bin"
        write_emission(emission, [(0, t, -1.0) for t in range(valid_len - 1)])

        out_dir = self.tmp / "agg_unk"
        report = self.tmp / "agg_unk_report.json"
        r = run_agg([
            "--worktree", str(WORKTREE),
            "--emission", str(emission), "--pack", str(pack),
            "--items", str(items_path), "--eval-T", str(eval_t),
            "--out-dir", str(out_dir), "--report", str(report),
            "--vocab", str(vocab_path), "--arm-meta", str(arm_meta_path),
            "--tokenizer", str(tok_path), "--lp-provenance", "synthetic",
            "--line3-pack-meta-sha256", C.sha256_file(pack / "meta.json"),
            "--line3-pack-tokens-sha256", C.sha256_file(pack / "odreal_tokens.bin"),
            "--line3-pack-len-sha256", C.sha256_file(pack / "odreal_len.bin"),
            "--line3-pack-vocab-sha256", C.sha256_file(pack / "vocab.json"),
        ])
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertIn("valid-region UNK count", r.stderr + r.stdout)

    def test_oexcl_outputs(self):
        out_dir = self.tmp / "agg_oexcl"
        report = self.tmp / "agg_oexcl_report.json"
        r = run_agg(self.env.agg_argv(out_dir, report))
        self.assertEqual(r.returncode, 0, r.stderr)
        r2 = run_agg(self.env.agg_argv(out_dir, report))
        self.assertNotEqual(r2.returncode, 0)

    def test_missing_emission(self):
        def mutate():
            self.env.emission.unlink()
        self.run_expect_fail(mutate=mutate, fragment="missing emission")


if __name__ == "__main__":
    unittest.main()
