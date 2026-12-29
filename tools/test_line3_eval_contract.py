#!/usr/bin/env python3
"""test_line3_eval_contract.py — brief item-2 contract tests for the Line-3
eval pack/aggregator (lead brief EVAL-RUNNER-BRIEF.md sha ed3710e1… item 2):
physical-newline JSONL handling (U+2028/U+2029), padding, row order,
K-scaled probability-sum tolerance vs unmodified score.py, missing/extra
rows, and marker mismatch. Hermetic tempdirs; synthetic items only.

Run: python3 tools/test_line3_eval_contract.py -v
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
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
import line3_eval_pack as lp

fmt, fnl, adapter_mod, ADAPTER_DIR = C.load_formatter(WORKTREE, verify_pins=False)

PACK = TOOLS_DIR / "line3_eval_pack.py"
AGG = TOOLS_DIR / "line3_lm_gold_aggregate.py"


def run_py(script, args, **kw):
    return subprocess.run([sys.executable, str(script), *args],
                          capture_output=True, text=True, cwd=str(WORKTREE), **kw)


class ContractEnv:
    """Hermetic synthetic env: items + vocab + arm meta + tokenizer + pack."""

    def __init__(self, root: Path, items, eval_t=256, trained_max_t=64):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.items = items
        self.eval_t = eval_t
        vocab = F.build_synthetic_vocab(items)
        roles = fmt.build_option_roles(vocab, fmt.K_MAX)
        arm_meta = F.build_arm_meta(vocab, roles, trained_max_t)
        self.items_path = self.root / "items.jsonl"
        with self.items_path.open("w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it, sort_keys=True, ensure_ascii=False) + "\n")
        self.vocab_path = self.root / "vocab.json"
        self.vocab_path.write_text(json.dumps(vocab, sort_keys=True), encoding="utf-8")
        self.arm_meta_path = self.root / "arm_meta.json"
        self.arm_meta_path.write_text(json.dumps(arm_meta, sort_keys=True),
                                      encoding="utf-8")
        self.tok_path = self.root / "synth_tokenizer.py"
        self.tok_path.write_text(F.SYNTH_TOKENIZER_SRC, encoding="utf-8")
        self.tok = fnl.load_tokenizer_module(self.tok_path, vocab)
        self.roles = roles
        self.pack = self.root / "pack"
        self.pack_report = self.root / "pack_report.json"
        r = run_py(PACK, ["--synthetic", "--eval-T", str(eval_t),
                          "--items", str(self.items_path),
                          "--vocab", str(self.vocab_path),
                          "--arm-meta", str(self.arm_meta_path),
                          "--tokenizer", str(self.tok_path),
                          "--out-dir", str(self.pack),
                          "--report", str(self.pack_report)])
        assert r.returncode == 0, r.stderr
        self.pack_shas = json.loads(r.stdout)["file_sha256"]
        self.positions = json.loads(r.stdout)["predicted_positions"]

    def agg_argv(self, out_dir, report, emission, extra=()):
        return ["--worktree", str(WORKTREE),
                "--emission", str(emission), "--pack", str(self.pack),
                "--items", str(self.items_path),
                "--eval-T", str(self.eval_t),
                "--out-dir", str(out_dir), "--report", str(report),
                "--vocab", str(self.vocab_path),
                "--arm-meta", str(self.arm_meta_path),
                "--tokenizer", str(self.tok_path),
                "--lp-provenance", "synthetic",
                "--line3-pack-meta-sha256", self.pack_shas["meta.json"],
                "--line3-pack-tokens-sha256", self.pack_shas["odreal_tokens.bin"],
                "--line3-pack-len-sha256", self.pack_shas["odreal_len.bin"],
                "--line3-pack-vocab-sha256", self.pack_shas["vocab.json"],
                *extra]

    def write_emission(self, path, records):
        body = b"".join(struct.pack("<iif", r, t, lp) for r, t, lp in records)
        path.write_bytes(C.EMISSION_MAGIC + struct.pack("<Q", len(records)) + body)

    def lens(self):
        raw = (self.pack / "odreal_len.bin").read_bytes()
        return list(struct.unpack(f"<{len(raw) // 4}i", raw))


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="l3contract-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.items = F.generate_items(3, 3, 3, seed=77)
        self.env = ContractEnv(self.tmp / "env", self.items)

    def test_u2028_u2029_physical_newline_jsonl(self):
        """JSONL is read by physical newline iteration only: U+2028/U+2029
        inside JSON strings must not split rows (never str.splitlines)."""
        items = [dict(self.items[0]), dict(self.items[1])]
        items[0]["state"] = "alpha\u2028beta\u2029gamma"   # line/paragraph seps
        items[1]["question"]["instructions"] = "choose\u2028carefully"
        # vocab must cover the words (U+2028/2029 are not word chars; the
        # word-level tokenizer splits on them as punctuation? TOKEN_RE:
        # [a-z0-9]+|[^\sa-z0-9] — U+2028 is not \s in Python re? It IS
        # whitespace for str.isspace but re \s matches [ \t\n\r\f\v] plus
        # unicode whitespace with re.UNICODE (default for str). U+2028 IS
        # matched by \s in Python 3 re for str patterns. So it is skipped.)
        env = ContractEnv(self.tmp / "env_u2028", items)
        rows = C.load_jsonl(env.items_path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["state"], "alpha\u2028beta\u2029gamma")
        # pack built over the U+2028-containing items without row splits
        rep = json.loads(env.pack_report.read_text())
        self.assertEqual(rep["rows"], 2)
        self.assertEqual(rep["population_rows"], 2)

    def test_row_order_pack_matches_items(self):
        """Pack row i must correspond to items[i] (order preserved)."""
        env = self.env
        raw = (env.pack / "odreal_tokens.bin").read_bytes()
        lens = env.lens()
        T = env.eval_t
        for i, it in enumerate(env.items):
            ids, vl = fnl.format_a1_row(it, env.tok, T)
            self.assertEqual(vl, lens[i], f"row {i} valid_len order")
            row = struct.unpack_from(f"<{T}H", raw, i * T * 2)
            self.assertEqual(list(row[:vl]), ids[:vl], f"row {i} tokens order")

    def test_padding_pad_right_all_rows(self):
        env = self.env
        raw = (env.pack / "odreal_tokens.bin").read_bytes()
        lens = env.lens()
        T = env.eval_t
        for i, l in enumerate(lens):
            row = struct.unpack_from(f"<{T}H", raw, i * T * 2)
            self.assertTrue(all(t == 0 for t in row[l:]),
                            f"row {i} not PAD-right")
            self.assertEqual(row[0], fmt.CLS_ID)
            self.assertEqual(row[l - 1], fmt.DECIDE_ID)

    def test_k_scaled_probability_sum_tolerance_vs_score_py(self):
        """Aggregator label probs must satisfy score.py's normalization
        (sum over the item's labels within 0.01) for every K in 2..8, and
        score.py must reject a prediction whose sum is outside tolerance."""
        # items with K = 2..8 (choice type)
        items = []
        for k in range(2, 9):
            criteria = {chr(ord("a") + j): f"alpha word{j}" for j in range(k)}
            items.append({
                "id": f"syn3-k{k}", "family": "synthetic", "tier": "hard",
                "language": "en", "state": "alpha beta gamma",
                "question": {"type": "choice", "instructions": "choose",
                             "criteria": criteria},
                "labels": list(criteria.keys()), "expected": "a",
            })
        env = ContractEnv(self.tmp / "env_k", items, eval_t=256)
        # synthetic emission
        emission = self.tmp / "em_k.bin"
        info = F.write_synthetic_emission(env.pack, items, emission, seed=5,
                                         gold_bonus=3.0, tok=env.tok,
                                         roles=env.roles)
        agg_out = self.tmp / "agg_k"
        agg_report = self.tmp / "agg_k_report.json"
        r = run_py(AGG, env.agg_argv(agg_out, agg_report, emission))
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        preds = (agg_out / "predictions_official_mean_description.jsonl") \
            .read_text().strip().split("\n")
        self.assertEqual(len(preds), len(items))
        # every prediction sums to 1 within score.py's 0.01 tolerance, per K
        for line, it in zip(preds, items):
            probs = json.loads(line)["probs"]
            k = len(it["labels"])
            self.assertEqual(sorted(probs.keys()), sorted(it["labels"]))
            total = sum(probs[lab] for lab in it["labels"])
            self.assertAlmostEqual(total, 1.0, places=6,
                                   msg=f"K={k} sum {total}")
            self.assertLessEqual(abs(total - 1.0), 0.01)
        # score.py accepts the predictions (normalization gate passes)
        r = subprocess.run([sys.executable, str(C.SCORE_PY_PATH),
                            str(agg_out / "predictions_official_mean_description.jsonl"),
                            "--data", str(env.items_path), "--json"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-300:])
        result = json.loads(r.stdout)
        self.assertEqual(result["predicted"], len(items))
        # score.py REJECTS an out-of-tolerance prediction (fail-closed gate)
        bad = self.tmp / "bad_preds.jsonl"
        with bad.open("w") as fh:
            for it in items:
                probs = {lab: 0.5 for lab in it["labels"]}  # sums to K*0.5 != 1
                fh.write(json.dumps({"id": it["id"], "probs": probs}) + "\n")
        r = subprocess.run([sys.executable, str(C.SCORE_PY_PATH), str(bad),
                            "--data", str(env.items_path), "--json"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("sum", r.stderr + r.stdout)

    def test_missing_rows_fail_closed(self):
        """Pack row count != item count must abort the aggregator."""
        env = self.env
        emission = self.tmp / "em_missing.bin"
        lens = env.lens()
        records = []
        for row, l in enumerate(lens):
            for t in range(l - 1):
                records.append((row, t, -1.0))
        env.write_emission(emission, records)
        # drop one item from the items file -> pack rows != items
        short_items = self.tmp / "items_short.jsonl"
        with short_items.open("w") as fh:
            for it in self.items[:-1]:
                fh.write(json.dumps(it, sort_keys=True) + "\n")
        argv = env.agg_argv(self.tmp / "agg_m", self.tmp / "agg_m_report.json",
                            emission)
        # replace --items path
        argv[argv.index("--items") + 1] = str(short_items)
        r = run_py(AGG, argv)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("pack rows", r.stderr + r.stdout)

    def test_extra_emission_rows_fail_closed(self):
        """Emission records beyond the pack row count must abort."""
        env = self.env
        emission = self.tmp / "em_extra.bin"
        lens = env.lens()
        records = []
        for row, l in enumerate(lens):
            for t in range(l - 1):
                records.append((row, t, -1.0))
        n_rows = len(lens)
        records.append((n_rows, 0, -1.0))     # extra row index == n_rows
        records.sort()
        env.write_emission(emission, records)
        r = run_py(AGG, env.agg_argv(self.tmp / "agg_x",
                                     self.tmp / "agg_x_report.json", emission))
        self.assertNotEqual(r.returncode, 0)

    def test_marker_mismatch_magic_fail_closed(self):
        """Wrong emission magic must abort (marker mismatch)."""
        env = self.env
        emission = self.tmp / "em_bad_magic.bin"
        lens = env.lens()
        records = []
        for row, l in enumerate(lens):
            for t in range(l - 1):
                records.append((row, t, -1.0))
        env.write_emission(emission, records)
        data = bytearray(emission.read_bytes())
        data[0:9] = b"M5LPEMIT2"          # wrong magic marker
        emission.write_bytes(bytes(data))
        r = run_py(AGG, env.agg_argv(self.tmp / "agg_mm",
                                     self.tmp / "agg_mm_report.json", emission))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("magic", r.stderr + r.stdout)

    def test_emission_count_marker_mismatch(self):
        """Header count marker != actual records must abort (size gate)."""
        env = self.env
        emission = self.tmp / "em_count.bin"
        lens = env.lens()
        records = []
        for row, l in enumerate(lens):
            for t in range(l - 1):
                records.append((row, t, -1.0))
        env.write_emission(emission, records)
        data = bytearray(emission.read_bytes())
        struct.pack_into("<Q", data, 9, len(records) + 1)  # lying count marker
        emission.write_bytes(bytes(data))
        r = run_py(AGG, env.agg_argv(self.tmp / "agg_cm",
                                     self.tmp / "agg_cm_report.json", emission))
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
