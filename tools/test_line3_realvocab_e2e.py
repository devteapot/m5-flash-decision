#!/usr/bin/env python3
"""test_line3_realvocab_e2e.py — item-4 synthetic end-to-end with the FINAL
Line-3 V16645 vocab/role and production checkpoint encode/decode (lead brief
EVAL-RUNNER-BRIEF.md sha ed3710e1… item 4). CPU-only; NO submit/GPU/Modal;
synthetic outputs only (never real OD scoring).

Chain (all in a hermetic tempdir):
  1. synthetic OD-format items (syn3-*, zero real OD content)
  2. pack built in synthetic mode with the REAL pinned V16645 vocab + arm
     meta + tokenizer module (pins verified; guards pass under the real
     char-BPE tokenizer with byte fallback, 0 UNK)
  3. PRODUCTION checkpoint encode (C++ probe --write-checkpoint, production
     option_roles_detail::encode_checkpoint at the LM V16645 context) →
     independent Python header decode (read_checkpoint_header mirror):
     identity == checkpoint_identity(role, vocab), num_params 31,540,736,
     payload/file bytes, mode 0600 — cross-language checkpoint pin
  4. deterministic synthetic emission over the real-vocab pack
  5. aggregation with PINS ENFORCED (no vocab/arm-meta/tokenizer overrides:
     the aggregator loads + verifies the pinned Line-3 arm itself) →
     predictions JSONL x3, evidence_class non_official_synthetic
  6. unmodified score.py (478d14ae…, rehashed before/after) on the synthetic
     predictions + synthetic items data → metrics (path smoke only)
  7. files the exact remote eval argv + pad-invariance probe plan
     (T_low=1024, T_high=census T=1752, shared-valid-position bit identity),
     both marked DO NOT SUBMIT

Run: python3 tools/test_line3_realvocab_e2e.py -v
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

fmt, fnl, adapter_mod, ADAPTER_DIR = C.load_formatter(WORKTREE, verify_pins=True)

PACK = TOOLS_DIR / "line3_eval_pack.py"
AGG = TOOLS_DIR / "line3_lm_gold_aggregate.py"
SCORER = TOOLS_DIR / "line3_score_driver.py"
PROBE_SRC = TOOLS_DIR / "lm_line3_v16645_cpu_test.cpp"


def run(cmd, **kw):
    return subprocess.run([sys.executable, *cmd] if cmd[0].endswith(".py") else cmd,
                          capture_output=True, text=True, cwd=str(WORKTREE), **kw)


def file_mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


class RealVocabE2ETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="l3realvocab-"))
        C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py (pre)")
        # real pinned arm inputs
        cls.vocab_path = C.LINE3_ARM_DIR / "vocab.json"
        cls.arm_meta_path = C.LINE3_ARM_DIR / "meta.json"
        cls.tok_path = C.LINE3_TOKENIZER_PATH
        cls.vocab = fmt.load_vocab_json(cls.vocab_path)
        cls.roles = fmt.build_option_roles(cls.vocab, fmt.K_MAX)
        assert cls.roles["role_image_sha256"] == C.LINE3_ROLE_IMAGE_SHA256
        cls.tok = fnl.load_tokenizer_module(cls.tok_path, cls.vocab)
        # synthetic items
        cls.items = F.generate_items(4, 4, 4, seed=20261229)
        cls.items_path = cls.tmp / "items.jsonl"
        with cls.items_path.open("w", encoding="utf-8") as fh:
            for it in cls.items:
                fh.write(json.dumps(it, sort_keys=True) + "\n")
        os.chmod(cls.items_path, 0o600)
        # eval T: strict longest row under the REAL tokenizer + margin
        lens = []
        for it in cls.items:
            ids, vl = fnl.format_a1_row(it, cls.tok, 65535)
            lens.append(vl)
        cls.max_len = max(lens)
        cls.eval_t = cls.max_len + 64

    @classmethod
    def tearDownClass(cls):
        C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py (post)")
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _build_pack(self, name="pack"):
        pack = self.tmp / name
        report = self.tmp / f"{name}_report.json"
        r = run([str(PACK), "--synthetic", "--eval-T", str(self.eval_t),
                 "--items", str(self.items_path),
                 "--vocab", str(self.vocab_path),
                 "--arm-meta", str(self.arm_meta_path),
                 "--tokenizer", str(self.tok_path),
                 "--out-dir", str(pack), "--report", str(report)])
        self.assertEqual(r.returncode, 0, r.stderr)
        return pack, json.loads(r.stdout)

    def test_01_pack_under_real_v16645_tokenizer(self):
        pack, out = self._build_pack()
        self.assertEqual(out["verdict"], "PASS__PACK_BUILT")
        self.assertEqual(out["rows"], len(self.items))
        # byte-verbatim REAL vocab in the pack
        self.assertEqual(out["file_sha256"]["vocab.json"], C.LINE3_VOCAB_SHA256)
        rep = json.loads((self.tmp / "pack_report.json").read_text())
        self.assertEqual(rep["identity"]["vocab_sha256"], C.LINE3_VOCAB_SHA256)
        self.assertEqual(rep["identity"]["role_image_sha256"], C.LINE3_ROLE_IMAGE_SHA256)
        self.assertEqual(rep["unk_valid_region_tokens"], 0)
        self.assertEqual(rep["unk_description_gold_tokens"], 0)
        self.assertEqual(rep["vocab_size"] if "vocab_size" in rep else
                         rep["identity"]["vocab_size"], 16645)
        self.assertEqual(file_mode(pack), 0o700)
        self.__class__.pack = pack
        self.__class__.pack_shas = out["file_sha256"]
        self.__class__.positions = out["predicted_positions"]

    def test_02_production_checkpoint_cross_language_pin(self):
        # build the C++ probe and production-encode a synthetic LM-context
        # checkpoint at V16645
        probe = self.tmp / "lm_line3_probe"
        r = subprocess.run(["g++", "-std=c++17", "-O1", "-Wall", "-Wextra",
                            "-Werror", f"-I{WORKTREE}", "-DLINE3_PROBE_WITH_R6",
                            str(PROBE_SRC), "-o", str(probe)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[:1500])
        ckpt = self.tmp / "synthetic_line3_ckpt.bin"
        r = run([str(probe), "--write-checkpoint", str(ckpt)])
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertIn("CKPT_WRITTEN", r.stdout)
        self.assertIn("num_params=31540736", r.stdout)
        # independent Python decode of the production-encoded header
        header = C.read_checkpoint_header(ckpt)
        self.assertEqual(header["num_params"], 31540736)
        self.assertEqual(header["payload_bytes"], 31540736 * 4)
        self.assertEqual(header["file_bytes"], 92 + 31540736 * 4)
        want_identity = C.checkpoint_identity(C.LINE3_ROLE_IMAGE_SHA256,
                                              C.LINE3_VOCAB_SHA256)
        self.assertEqual(header["identity_sha256"], want_identity)
        self.assertEqual(file_mode(ckpt), 0o600)
        # file sha matches the C++-reported sha
        m = re_search_ckpt_sha(r.stdout)
        self.assertEqual(C.sha256_file(ckpt), m)
        self.__class__.ckpt_identity = want_identity

    def test_03_full_chain_real_vocab(self):
        pack, out = self._build_pack("pack3")
        pack_shas = out["file_sha256"]
        positions = out["predicted_positions"]
        # synthetic emission over the real-vocab pack (real tokenizer)
        emission = self.tmp / "emission.bin"
        info = F.write_synthetic_emission(
            pack, self.items, emission, seed=20261229, gold_bonus=6.0,
            tok=self.tok, roles=self.roles)
        self.assertEqual(info["positions"], positions)
        self.assertEqual(info["emission_bytes"], 17 + 12 * positions)
        # aggregate with PINS ENFORCED (no overrides): the aggregator loads
        # and verifies the pinned Line-3 arm vocab/meta/tokenizer itself
        agg_out = self.tmp / "agg"
        agg_report = self.tmp / "agg_report.json"
        r = run([str(AGG), "--worktree", str(WORKTREE),
                 "--emission", str(emission), "--pack", str(pack),
                 "--items", str(self.items_path),
                 "--eval-T", str(self.eval_t),
                 "--out-dir", str(agg_out), "--report", str(agg_report),
                 "--lp-provenance", "synthetic",
                 "--expect-rows", str(len(self.items)),
                 "--expect-positions", str(positions),
                 "--expect-emission-bytes", str(17 + 12 * positions),
                 "--line3-pack-meta-sha256", pack_shas["meta.json"],
                 "--line3-pack-tokens-sha256", pack_shas["odreal_tokens.bin"],
                 "--line3-pack-len-sha256", pack_shas["odreal_len.bin"],
                 "--line3-pack-vocab-sha256", pack_shas["vocab.json"]])
        self.assertEqual(r.returncode, 0, r.stderr[-800:] + r.stdout[-800:])
        agg_stdout = json.loads(r.stdout)
        self.assertEqual(agg_stdout["status"], "AGGREGATE_OK")
        # pins enforced: arm vocab sha is the REAL pin, not an override
        rep = json.loads(agg_report.read_text())
        self.assertEqual(rep["arm_vocab_sha256"], C.LINE3_VOCAB_SHA256)
        self.assertEqual(rep["arm_role_image_sha256"], C.LINE3_ROLE_IMAGE_SHA256)
        self.assertEqual(rep["tokenizer_sha256"], C.LINE3_TOKENIZER_SHA256)
        self.assertEqual(rep["arm_pin_mode"],
                         "SHA-pinned line3 arm pack (read-only)")
        self.assertEqual(rep["evidence_class"], "non_official_synthetic")
        self.assertFalse(rep["official_eval_authorized"])
        self.assertEqual(rep["valid_region_unk_count"], 0)
        self.assertEqual(rep["rows"], len(self.items))
        # score with the unmodified official scorer on SYNTHETIC data only
        preds = agg_out / "predictions_official_mean_description.jsonl"
        score_report = self.tmp / "score_report.json"
        r = run([str(SCORER), "--predictions", str(preds),
                 "--data", str(self.items_path),
                 "--report", str(score_report),
                 "--evidence-class", "synthetic",
                 "--label", rep["extrapolation_label"]])
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        score = json.loads(r.stdout)
        self.assertEqual(score["verdict"], "PASS__SCORED")
        self.assertEqual(score["items"], len(self.items))
        self.assertEqual(score["predicted"], len(self.items))
        self.assertGreater(score["intelligence"], 0.0)  # gold-bonus smoke
        srep = json.loads(score_report.read_text())
        self.assertTrue(srep["score_py_unmodified_verified"])
        self.assertFalse(srep["official_eval_authorized"])
        # no real OD ids anywhere in the chain artifacts
        for p in (self.items_path, agg_report, score_report):
            self.assertNotIn("jb16-", p.read_text())

    def test_04_exact_remote_argv_and_pad_probe_plan(self):
        """File the exact unsubmitted remote eval argv + the pad-invariance
        probe plan (T_low=1024 trained max T, T_high=census T=1752), both
        marked DO NOT SUBMIT."""
        census_T = 1752  # from tools/line3_od_census.py run (evidence)
        plan = {
            "schema": "pod-eval-line3-remote-argv-plan-v1",
            "status": "DO NOT SUBMIT — plan only; device runs require a "
                      "separate exact-argv lead GO after job 927bd63f "
                      "completes and the checkpoint is collected",
            "remote_eval_argv": (
                "--lm-gold-eval --split odreal --checkpoint <line3-checkpoint> "
                "--d-model 512 --n-heads 16 --n-layers 4 --d-ff 2048 "
                "--seed <TBD-lead> --compute-dtype fp32 --batch-size 1 "
                "--max-rows 0 --max-seconds <TBD-lead> "
                "--emit-out emission.bin "
                "--emit-out-local <evidence>/official-T1752-emission.bin "
                "--expect-vocab-sha 2bdb3d883edcf047974ef3081678ca983a14327c6a3a5770ff80c5703698679c "
                "--expect-role-sha 87aad0be8a3be488e8333f13ec080a2eaf4350ae6e4a7d21dd7c823c91571b57 "
                "--expect-unk 1 --expect-rows 2311"),
            "expected_markers": {
                "lm_meta": "vocab_size=16645 max_seq_len=1752 k_max=8 pad=0 "
                           "unk=1 sep=3 decide=4 lm_mode_required=1",
                "model": "d_model=512 n_heads=16 n_layers=4 d_ff=2048 "
                         "params=31540736 lm_mode=1 compute_dtype=fp32",
                "emission_bytes": 17 + 12 * 849255,
                "rows": 2311, "positions": 849255,
            },
            "pad_invariance_probe_plan": {
                "status": "DO NOT SUBMIT",
                "T_low": 1024,
                "T_high": census_T,
                "selection": "union of all over-T1024 canonical rows (84 per "
                             "census) + first 32 pinned rows + unique longest "
                             "row (original index 825) if absent; row map "
                             "outside data/; staged data/ = exactly the four "
                             "LM pack files",
                "probe_rows_expected": "84 + 32 (+1 if longest absent) — "
                                       "census-derived; Line-2 pattern was 107",
                "pass_condition": "shared valid-position gold-logprob records "
                                  "BIT-IDENTICAL between the T_low and T_high "
                                  "emissions after original-row-index "
                                  "remapping (comparator pattern: Line-2 "
                                  "probe-bit-identity.json, 93,368/93,368)",
                "extrapolation_disclosure": "LINE3_T1752_EXTRAPOLATION_"
                                            "DISCLOSED (84 rows / 16,138 "
                                            "positions beyond trained T=1024)",
            },
            "aggregation_argv_template": (
                "python3 tools/line3_lm_gold_aggregate.py --worktree <wt> "
                "--emission <emission.bin> --pack <pack-T1752> "
                "--items <real_items.jsonl> --source <opendecisions.jsonl> "
                "--eval-T 1752 --out-dir <out> --report <report.json> "
                "--expect-rows 2311 --expect-positions 849255 "
                "--expect-emission-bytes 10191077 "
                "--line3-pack-meta-sha256 <from pack report> "
                "--line3-pack-tokens-sha256 <...> "
                "--line3-pack-len-sha256 <...> "
                "--line3-pack-vocab-sha256 2bdb3d88…"),
            "scoring": ("python3 tools/line3_score_driver.py --predictions "
                        "<out>/predictions_official_mean_description.jsonl "
                        "--data <real_items.jsonl> --report <report.json> "
                        "--evidence-class canonical_inputs --label "
                        "LINE3_T1752_EXTRAPOLATION_DISCLOSED  (only after "
                        "lead GO; score.py 478d14ae… rehashed before/after)"),
        }
        out = self.tmp / "remote_argv_plan.json"
        out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
        os.chmod(out, 0o600)
        self.assertIn("DO NOT SUBMIT", out.read_text())
        self.__class__.argv_plan_path = out


def re_search_ckpt_sha(stdout: str) -> str:
    import re
    m = re.search(r"CKPT_WRITTEN path=\S+ bytes=\d+ sha256=([0-9a-f]{64})", stdout)
    assert m, stdout[-500:]
    return m.group(1)


if __name__ == "__main__":
    unittest.main()
