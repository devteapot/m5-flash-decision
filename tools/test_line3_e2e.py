#!/usr/bin/env python3
"""End-to-end CPU test of the Line-3 V16645 official score.py eval path
(pod-eval-line3). Runs the FULL chain hermetically in a tempdir, exactly
as a device run would, minus the CUDA forward pass (replaced by the
deterministic synthetic emission, lp_provenance=synthetic):

  fixture (synthetic OD-format items + vocab + arm meta + tokenizer module)
    -> line3_eval_pack.py        (4-file LM pack, strict T)
    -> synthetic emission        (M5LPEMIT1; stands in for --lm-gold-eval)
    -> line3_lm_gold_aggregate.py (emission -> predictions JSONL x3)
    -> line3_score_driver.py     (UNMODIFIED score.py 478d14ae -> metrics)

Also covers: the matched pad-probe pattern at two eval T values (probe pack
+ row map + aggregate at each T), negative controls (over-T, wrong pack
SHA, tampered emission, score.py pin mismatch), output permissions
(0700/0600), evidence-class labeling (synthetic can never be canonical),
and the hard invariants (no GPU/Modal/submit; score.py unmodified;
official_eval_authorized false everywhere).

Run: python3 tools/test_line3_e2e.py -v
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

FIXTURE = TOOLS_DIR / "line3_synthetic_fixture.py"
PACK = TOOLS_DIR / "line3_eval_pack.py"
AGG = TOOLS_DIR / "line3_lm_gold_aggregate.py"
SCORER = TOOLS_DIR / "line3_score_driver.py"


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *cmd], capture_output=True,
                          text=True, cwd=str(WORKTREE))


def file_mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="l3e2e-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.eval_t = 128
        self.trained_max_t = 64
        self.n_items = 12
        self.seed = 20261229

        # 1. fixture
        self.fx = self.tmp / "fixture"
        r = run([str(FIXTURE), "--out-dir", str(self.fx),
                 "--items", str(self.n_items), "--seed", str(self.seed),
                 "--trained-max-t", str(self.trained_max_t)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.items_path = self.fx / "items.jsonl"
        self.vocab_path = self.fx / "vocab.json"
        self.arm_meta_path = self.fx / "arm_meta.json"
        self.tok_path = self.fx / "synth_tokenizer.py"

        # 2. pack
        self.pack = self.tmp / "pack"
        self.pack_report = self.tmp / "pack_report.json"
        r = run([str(PACK), "--synthetic", "--eval-T", str(self.eval_t),
                 "--items", str(self.items_path),
                 "--vocab", str(self.vocab_path),
                 "--arm-meta", str(self.arm_meta_path),
                 "--word-level",
                 "--out-dir", str(self.pack),
                 "--report", str(self.pack_report)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.pack_stdout = json.loads(r.stdout)
        self.pack_shas = self.pack_stdout["file_sha256"]

        # 3. synthetic emission (stands in for the CUDA runner)
        self.emission = self.tmp / "emission.bin"
        vocab = fmt.load_vocab_json(self.vocab_path)
        roles = fmt.build_option_roles(vocab, fmt.K_MAX)
        tok = fnl.load_tokenizer_module(self.tok_path, vocab)
        items = C.load_jsonl(self.items_path)
        info = F.write_synthetic_emission(
            self.pack, items, self.emission, seed=self.seed,
            gold_bonus=6.0, tok=tok, roles=roles)
        self.positions = info["positions"]

    def agg_argv(self, out_dir, report, pack=None, shas=None, emission=None,
                 eval_t=None, extra=()):
        pack = pack or self.pack
        shas = shas or self.pack_shas
        return [str(AGG), "--worktree", str(WORKTREE),
                "--emission", str(emission or self.emission),
                "--pack", str(pack),
                "--items", str(self.items_path),
                "--eval-T", str(eval_t or self.eval_t),
                "--out-dir", str(out_dir), "--report", str(report),
                "--vocab", str(self.vocab_path),
                "--arm-meta", str(self.arm_meta_path),
                "--tokenizer", str(self.tok_path),
                "--lp-provenance", "synthetic",
                "--line3-pack-meta-sha256", shas["meta.json"],
                "--line3-pack-tokens-sha256", shas["odreal_tokens.bin"],
                "--line3-pack-len-sha256", shas["odreal_len.bin"],
                "--line3-pack-vocab-sha256", shas["vocab.json"],
                *extra]

    def test_full_chain_and_metrics(self):
        # 4. aggregate
        agg_out = self.tmp / "agg"
        agg_report = self.tmp / "agg_report.json"
        r = run(self.agg_argv(agg_out, agg_report,
                              extra=["--expect-rows", str(self.n_items),
                                     "--expect-positions", str(self.positions),
                                     "--expect-emission-bytes",
                                     str(17 + 12 * self.positions)]))
        self.assertEqual(r.returncode, 0, r.stderr)
        agg_stdout = json.loads(r.stdout)
        self.assertEqual(agg_stdout["status"], "AGGREGATE_OK")
        self.assertEqual(agg_stdout["evidence_class"], "non_official_synthetic")
        self.assertEqual(agg_stdout["rows"], self.n_items)
        self.assertEqual(agg_stdout["positions"], self.positions)
        preds = agg_out / "predictions_official_mean_description.jsonl"
        self.assertTrue(preds.exists())
        n_pred_lines = len(preds.read_text().strip().split("\n"))
        self.assertEqual(n_pred_lines, self.n_items)

        # 5. score with the UNMODIFIED official scorer
        score_report = self.tmp / "score_report.json"
        r = run([str(SCORER), "--predictions", str(preds),
                 "--data", str(self.items_path),
                 "--report", str(score_report),
                 "--evidence-class", "synthetic",
                 "--label", agg_stdout["extrapolation_label"]])
        self.assertEqual(r.returncode, 0, r.stderr)
        score_stdout = json.loads(r.stdout)
        self.assertEqual(score_stdout["verdict"], "PASS__SCORED")
        self.assertEqual(score_stdout["items"], self.n_items)
        self.assertEqual(score_stdout["predicted"], self.n_items)
        # gold_bonus=6.0 simulates a strong model: above-chance metrics
        self.assertGreater(score_stdout["intelligence"], 0.0)
        self.assertGreater(score_stdout["capability"], 0.0)
        rep = json.loads(score_report.read_text())
        self.assertTrue(rep["score_py_unmodified_verified"])
        self.assertEqual(rep["score_py_sha256"], C.SCORE_PY_SHA256)
        self.assertFalse(rep["official_eval_authorized"])
        self.assertEqual(rep["evidence_class"], "synthetic")
        m = rep["metrics"]
        for key in ("capability", "intelligence", "calibration",
                    "competence_per_type", "calibration_per_type",
                    "accuracy_per_type", "items", "predicted"):
            self.assertIn(key, m)
        self.assertEqual(set(m["accuracy_per_type"].keys()),
                         {"choice", "noul", "score"})

    def test_permissions_and_purity(self):
        agg_out = self.tmp / "agg_p"
        agg_report = self.tmp / "agg_p_report.json"
        r = run(self.agg_argv(agg_out, agg_report))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(file_mode(self.pack), 0o700)
        self.assertEqual(file_mode(agg_out), 0o700)
        for d in (self.pack, agg_out, self.fx):
            for f in os.listdir(d):
                if f == "__pycache__":
                    continue     # python runtime artifact, not an output
                self.assertEqual(file_mode(d / f), 0o600, f"{d}/{f}")
        for p in (self.pack_report, agg_report, self.emission):
            self.assertEqual(file_mode(p), 0o600, str(p))
        # pack purity: exactly four files
        self.assertEqual(sorted(os.listdir(self.pack)),
                         ["meta.json", "odreal_len.bin",
                          "odreal_tokens.bin", "vocab.json"])

    def test_pad_probe_pattern_two_T_values(self):
        """Matched pad-invariance probe pattern (Line-2 ruling condition 1
        adapted): probe packs at two eval T values, row maps outside the
        pack dirs, valid prefixes bit-identical across T, aggregation at
        each T succeeds with derived (not invented) totals."""
        items = C.load_jsonl(self.items_path)
        vocab = fmt.load_vocab_json(self.vocab_path)
        roles = fmt.build_option_roles(vocab, fmt.K_MAX)
        tok = fnl.load_tokenizer_module(self.tok_path, vocab)
        lens = [fnl.format_a1_row(it, tok, 4096)[1] for it in items]
        t_low = max(lens)          # exact fit at the low T
        t_high = t_low + 64
        results = {}
        for tag, T in (("low", t_low), ("high", t_high)):
            pack = self.tmp / f"probe_pack_{tag}"
            report = self.tmp / f"probe_report_{tag}.json"
            row_map = self.tmp / f"row_map_{tag}.json"   # outside pack dir
            r = run([str(PACK), "--synthetic", "--eval-T", str(T),
                     "--items", str(self.items_path),
                     "--vocab", str(self.vocab_path),
                     "--arm-meta", str(self.arm_meta_path),
                     "--word-level", "--probe-pack",
                     "--row-map", str(row_map),
                     "--probe-trained-max-t", str(self.trained_max_t),
                     "--probe-first-pinned", "2",
                     "--out-dir", str(pack), "--report", str(report)])
            self.assertEqual(r.returncode, 0, r.stderr)
            out = json.loads(r.stdout)
            self.assertEqual(out["verdict"], "PASS__PROBE_PACK_BUILT")
            self.assertNotIn("row_map", " ".join(os.listdir(pack)))
            rm = json.loads(row_map.read_text())
            # aggregate at this T with totals derived from the row map
            emission = self.tmp / f"probe_emission_{tag}.bin"
            probe_items = [items[r_["original_row_index"]] for r_ in rm["rows"]]
            probe_items_path = self.tmp / f"probe_items_{tag}.jsonl"
            with probe_items_path.open("w") as fh:
                for it in probe_items:
                    fh.write(json.dumps(it, sort_keys=True) + "\n")
            info = F.write_synthetic_emission(
                pack, probe_items, emission, seed=self.seed, gold_bonus=6.0,
                tok=tok, roles=roles)
            self.assertEqual(info["positions"], rm["predicted_positions"])
            self.assertEqual(info["emission_bytes"],
                             rm["expected_emission_bytes_derived"])
            agg_out = self.tmp / f"probe_agg_{tag}"
            agg_report = self.tmp / f"probe_agg_report_{tag}.json"
            shas = out["file_sha256"]
            r = run([str(AGG), "--worktree", str(WORKTREE),
                     "--emission", str(emission), "--pack", str(pack),
                     "--items", str(probe_items_path),
                     "--eval-T", str(T),
                     "--out-dir", str(agg_out), "--report", str(agg_report),
                     "--vocab", str(self.vocab_path),
                     "--arm-meta", str(self.arm_meta_path),
                     "--tokenizer", str(self.tok_path),
                     "--lp-provenance", "synthetic",
                     "--line3-pack-meta-sha256", shas["meta.json"],
                     "--line3-pack-tokens-sha256", shas["odreal_tokens.bin"],
                     "--line3-pack-len-sha256", shas["odreal_len.bin"],
                     "--line3-pack-vocab-sha256", shas["vocab.json"],
                     "--expect-rows", str(rm["row_count"]),
                     "--expect-positions", str(rm["predicted_positions"]),
                     "--expect-emission-bytes",
                     str(rm["expected_emission_bytes_derived"])])
            self.assertEqual(r.returncode, 0, r.stderr)
            results[tag] = (pack, rm, T)
        # valid prefixes bit-identical across the two T values
        (pack_low, rm_low, T_low), (pack_high, rm_high, T_high) = \
            results["low"], results["high"]
        self.assertEqual([r["original_row_index"] for r in rm_low["rows"]],
                         [r["original_row_index"] for r in rm_high["rows"]])
        n = rm_low["row_count"]
        tok_low = (pack_low / "odreal_tokens.bin").read_bytes()
        tok_high = (pack_high / "odreal_tokens.bin").read_bytes()
        len_low = struct.unpack(f"<{n}i", (pack_low / "odreal_len.bin").read_bytes())
        len_high = struct.unpack(f"<{n}i", (pack_high / "odreal_len.bin").read_bytes())
        self.assertEqual(list(len_low), list(len_high))
        for i, l in enumerate(len_low):
            row_low = struct.unpack_from(f"<{T_low}H", tok_low, i * T_low * 2)
            row_high = struct.unpack_from(f"<{T_high}H", tok_high, i * T_high * 2)
            self.assertEqual(row_low[:l], row_high[:l],
                             f"probe row {i} valid prefix differs across T")

    def test_negative_over_T(self):
        items = C.load_jsonl(self.items_path)
        vocab = fmt.load_vocab_json(self.vocab_path)
        tok = fnl.load_tokenizer_module(self.tok_path, vocab)
        min_len = min(fnl.format_a1_row(it, tok, 4096)[1] for it in items)
        r = run([str(PACK), "--synthetic", "--eval-T", str(min_len - 1),
                 "--items", str(self.items_path),
                 "--vocab", str(self.vocab_path),
                 "--arm-meta", str(self.arm_meta_path),
                 "--word-level",
                 "--out-dir", str(self.tmp / "pack_bad"),
                 "--report", str(self.tmp / "pack_bad_report.json")])
        self.assertEqual(r.returncode, 2)
        self.assertIn("over_T_strict", r.stderr)
        self.assertFalse((self.tmp / "pack_bad_report.json").exists())

    def test_negative_wrong_pack_sha(self):
        shas = dict(self.pack_shas)
        shas["odreal_tokens.bin"] = "0" * 64
        r = run(self.agg_argv(self.tmp / "agg_bad", self.tmp / "agg_bad_report.json",
                              shas=shas))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("SHA mismatch", r.stderr + r.stdout)

    def test_negative_tampered_emission(self):
        bad = self.tmp / "emission_bad.bin"
        data = bytearray(self.emission.read_bytes())
        struct.pack_into("<f", data, 17 + 8, float("inf"))  # non-finite lp
        bad.write_bytes(bytes(data))
        r = run(self.agg_argv(self.tmp / "agg_bad2",
                              self.tmp / "agg_bad2_report.json", emission=bad))
        self.assertNotEqual(r.returncode, 0)

    def test_score_driver_pin_gate(self):
        """The score driver verifies score.py's SHA fail-closed before
        invoking; a mismatched pin must abort (tested via require_sha on a
        temp copy — the real scorer is never modified)."""
        fake = self.tmp / "score_tampered.py"
        fake.write_text("# tampered\n")
        with self.assertRaises(C.Line3EvalError):
            C.require_sha(fake, C.SCORE_PY_SHA256, "score.py")
        # and the real pin still verifies
        C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py")

    def test_score_driver_oexcl(self):
        agg_out = self.tmp / "agg_o"
        agg_report = self.tmp / "agg_o_report.json"
        r = run(self.agg_argv(agg_out, agg_report))
        self.assertEqual(r.returncode, 0, r.stderr)
        preds = agg_out / "predictions_official_mean_description.jsonl"
        report = self.tmp / "score_o_report.json"
        argv = [str(SCORER), "--predictions", str(preds),
                "--data", str(self.items_path), "--report", str(report),
                "--evidence-class", "synthetic"]
        self.assertEqual(run(argv).returncode, 0)
        r2 = run(argv)
        self.assertNotEqual(r2.returncode, 0)
        self.assertIn("O_EXCL", r2.stderr + r2.stdout)

    def test_no_real_od_anywhere(self):
        """Hard invariant: no real OD content in any artifact. Item ids are
        syn3-*; the OD source file is never read by this chain."""
        for path in (self.items_path, self.pack_report):
            blob = path.read_text()
            self.assertNotIn("jb16-", blob)
        agg_out = self.tmp / "agg_n"
        agg_report = self.tmp / "agg_n_report.json"
        r = run(self.agg_argv(agg_out, agg_report))
        self.assertEqual(r.returncode, 0, r.stderr)
        rep = json.loads(agg_report.read_text())
        self.assertNotIn("jb16-", json.dumps(rep))
        self.assertFalse(rep["official_eval_authorized"])


if __name__ == "__main__":
    unittest.main()
