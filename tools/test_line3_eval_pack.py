#!/usr/bin/env python3
"""Synthetic CPU tests for tools/line3_eval_pack.py (Line-3 V16645 eval pack
builder). NO real OD access: every fixture is generated in a tempdir. The
pinned formatter (evals/od-adapter/format.py + format_nl1.py, in-repo) is
exercised with a synthetic vocab and the word-level reference tokenizer, so
the production row-building path is covered hermetically. Coverage:

  - Line-3 RECEIVED pins verify against the on-disk arm artifacts
  - disclosure label derivation (extrapolation vs no-extrapolation)
  - strict T (over-T abort writes nothing; argv-T gates; meta/token-array/
    max-len T consistency)
  - exact four-file pack contract, meta contract (verbatim option_roles,
    lm_mode_required=1, unk1/pad0, vocab/role SHA pins), byte-verbatim
    vocab, uint16-LE PAD-right tokens / int32-LE lens, 0700/0600 modes
  - UNK fail-closed gates (UNK token ID 1 vs valid-region UNK count 0)
  - positions/spans accounting vs independent encode; k_bounds
  - probe pack union selection + row map (outside pack dir) + derived
    emission bytes; pack-level pad invariance of valid prefixes across T
  - O_EXCL on report/row-map/pack outputs; real-mode argv gates

Run: python3 tools/test_line3_eval_pack.py -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import line3_eval_common as C
import line3_eval_pack as lp
import line3_synthetic_fixture as F

fmt, fnl, adapter_mod, ADAPTER_DIR = C.load_formatter(WORKTREE, verify_pins=False)


def make_env(root: Path, items, trained_max_t=64):
    """Hermetic synthetic fixture on disk (items/vocab/arm-meta/tokenizer)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    vocab = F.build_synthetic_vocab(items)
    roles = fmt.build_option_roles(vocab, fmt.K_MAX)
    arm_meta = F.build_arm_meta(vocab, roles, trained_max_t)
    items_path = root / "items.jsonl"
    with items_path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, sort_keys=True) + "\n")
    vocab_path = root / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, sort_keys=True), encoding="utf-8")
    arm_meta_path = root / "arm_meta.json"
    arm_meta_path.write_text(json.dumps(arm_meta, sort_keys=True), encoding="utf-8")
    return {
        "items_path": items_path, "vocab_path": vocab_path,
        "arm_meta_path": arm_meta_path, "vocab": vocab, "roles": roles,
        "arm_meta": arm_meta,
        "tok": fnl.WordLevelTokenizer(vocab),
    }


def synth_argv(env, out_dir, report, eval_t, extra=()):
    return ["--synthetic", "--eval-T", str(eval_t),
            "--items", str(env["items_path"]),
            "--vocab", str(env["vocab_path"]),
            "--arm-meta", str(env["arm_meta_path"]),
            "--word-level",
            "--out-dir", str(out_dir), "--report", str(report)] + list(extra)


def run_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = lp.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def file_mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def read_pack(path, split, n, eval_t):
    out = Path(path)
    tokens_bytes = (out / f"{split}_tokens.bin").read_bytes()
    len_bytes = (out / f"{split}_len.bin").read_bytes()
    tokens = struct.unpack(f"<{n * eval_t}H", tokens_bytes)
    lens = list(struct.unpack(f"<{n}i", len_bytes))
    rows = [list(tokens[i * eval_t:(i + 1) * eval_t]) for i in range(n)]
    return rows, lens, tokens_bytes, len_bytes


class Line3PinTest(unittest.TestCase):
    """The RECEIVED Line-3 identity pins must still verify on disk."""

    def test_line3_arm_artifacts_match_pins(self):
        C.require_sha(C.LINE3_ARM_DIR / "vocab.json",
                      C.LINE3_VOCAB_SHA256, "line3 vocab")
        C.require_sha(C.LINE3_ARM_DIR / "meta.json",
                      C.LINE3_ARM_META_SHA256, "line3 arm meta")
        C.require_sha(C.LINE3_TOKENIZER_PATH,
                      C.LINE3_TOKENIZER_SHA256, "tokenizer module")

    def test_line3_arm_meta_contract(self):
        meta = json.loads((C.LINE3_ARM_DIR / "meta.json").read_text())
        self.assertEqual(meta["max_seq_len"], C.LINE3_TRAINED_MAX_T)
        self.assertEqual(meta["lm_mode_required"], 1)
        self.assertEqual(meta["vocab_size"], C.LINE3_VOCAB_SIZE)
        self.assertEqual(meta["unk_token"], C.UNK_ID)
        self.assertEqual(meta["pad_token"], C.PAD_ID)
        self.assertEqual(meta["k_max"], C.K_MAX)
        self.assertEqual(meta["option_roles"]["role_image_sha256"],
                         C.LINE3_ROLE_IMAGE_SHA256)

    def test_formatter_and_score_py_pins(self):
        for name, expected in C.FORMATTER_PIN_SHAS.items():
            C.require_sha(ADAPTER_DIR / name, expected, f"formatter {name}")
        C.require_sha(C.SCORE_PY_PATH, C.SCORE_PY_SHA256, "score.py")

    def test_disclosure_label_derivation(self):
        self.assertEqual(C.disclosure_label(1683, 1024),
                         "LINE3_T1683_EXTRAPOLATION_DISCLOSED")
        self.assertEqual(C.disclosure_label(1024, 1024),
                         "LINE3_T1024_NO_EXTRAPOLATION")
        self.assertEqual(C.disclosure_label(512, 1024),
                         "LINE3_T512_NO_EXTRAPOLATION")

    def test_emission_format_pins(self):
        self.assertEqual(C.EMISSION_MAGIC, b"M5LPEMIT1")
        self.assertEqual(C.EMISSION_HEADER_BYTES, 17)
        self.assertEqual(C.EMISSION_RECORD_BYTES, 12)


class EvalTValidationTest(unittest.TestCase):
    def test_range_gates(self):
        self.assertEqual(lp.validate_eval_t(1), 1)
        self.assertEqual(lp.validate_eval_t(65535), 65535)
        for bad in (0, -1, 65536, True, 1.5, "128"):
            with self.assertRaises(lp.PackBuildError):
                lp.validate_eval_t(bad)


class PackBuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="l3pack-test-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.items = F.generate_items(4, 4, 4, seed=11)
        self.env = make_env(self.tmp / "env", self.items, trained_max_t=64)

    def build(self, eval_t=128, extra=(), name="pack"):
        out_dir = self.tmp / name
        report = self.tmp / f"{name}_report.json"
        code, out, err = run_main(synth_argv(self.env, out_dir, report, eval_t, extra))
        return code, out, err, out_dir, report

    def test_exact_four_files_and_modes(self):
        code, out, err, out_dir, report = self.build()
        self.assertEqual(code, 0, err)
        self.assertEqual(sorted(os.listdir(out_dir)),
                         ["meta.json", "odreal_len.bin",
                          "odreal_tokens.bin", "vocab.json"])
        self.assertEqual(file_mode(out_dir), 0o700)
        for f in os.listdir(out_dir):
            self.assertEqual(file_mode(out_dir / f), 0o600, f)
        self.assertEqual(file_mode(report), 0o600)

    def test_meta_contract(self):
        code, out, err, out_dir, report = self.build(eval_t=128)
        self.assertEqual(code, 0, err)
        meta = json.loads((out_dir / "meta.json").read_text())
        self.assertEqual(meta["max_seq_len"], 128)
        self.assertEqual(meta["lm_mode_required"], 1)
        self.assertEqual(meta["unk_token"], 1)
        self.assertEqual(meta["pad_token"], 0)
        self.assertEqual(meta["sep_token"], 3)
        self.assertEqual(meta["decide_token"], 4)
        self.assertEqual(meta["k_max"], fmt.K_MAX)
        self.assertEqual(meta["num_examples"], len(self.items))
        self.assertEqual(meta["split"], "odreal")
        self.assertNotIn("a1_pool_required", meta)
        # option_roles copied VERBATIM from the arm meta
        self.assertEqual(meta["option_roles"], self.env["arm_meta"]["option_roles"])
        self.assertEqual(meta["vocab_sha256"], C.sha256_file(self.env["vocab_path"]))
        self.assertEqual(meta["role_image_sha256"],
                         self.env["roles"]["role_image_sha256"])

    def test_pad_right_and_layouts(self):
        code, out, err, out_dir, report = self.build(eval_t=128)
        self.assertEqual(code, 0, err)
        n = len(self.items)
        rows, lens, tokens_bytes, len_bytes = read_pack(out_dir, "odreal", n, 128)
        self.assertEqual(len(tokens_bytes), n * 128 * 2)
        self.assertEqual(len(len_bytes), n * 4)
        for row, l in zip(rows, lens):
            self.assertGreaterEqual(l, 1)
            self.assertLessEqual(l, 128)
            self.assertTrue(all(t == 0 for t in row[l:]), "PAD-right violated")
            self.assertEqual(row[0], fmt.CLS_ID)
            self.assertEqual(row[l - 1], fmt.DECIDE_ID)

    def test_byte_verbatim_vocab(self):
        code, out, err, out_dir, report = self.build()
        self.assertEqual(code, 0, err)
        self.assertEqual((out_dir / "vocab.json").read_bytes(),
                         self.env["vocab_path"].read_bytes())

    def test_position_counts_match_independent_encode(self):
        code, out, err, out_dir, report = self.build(eval_t=128)
        self.assertEqual(code, 0, err)
        rep = json.loads(report.read_text())
        tok = self.env["tok"]
        expected_positions = 0
        for it in self.items:
            ids, valid_len = fnl.format_a1_row(it, tok, 128)
            expected_positions += valid_len - 1
        self.assertEqual(rep["predicted_positions"], expected_positions)
        self.assertEqual(rep["rows"], len(self.items))
        self.assertEqual(rep["unk_valid_region_tokens"], 0)
        self.assertEqual(rep["unk_description_gold_tokens"], 0)
        self.assertEqual(rep["unk_token_id"], 1)
        self.assertEqual(rep["over_T_rows"], 0)
        derived = 17 + 12 * expected_positions
        self.assertEqual(rep["expected_emission_bytes_derived"], derived)

    def test_over_T_aborts_strict_and_writes_nothing(self):
        # eval T smaller than some row's valid length -> strict abort
        lens = []
        for it in self.items:
            _, vl = fnl.format_a1_row(it, self.env["tok"], 4096)
            lens.append(vl)
        small_t = min(lens) - 1 if min(lens) > 1 else 1
        if small_t < 1:
            self.skipTest("rows too short for over-T test")
        code, out, err, out_dir, report = self.build(eval_t=small_t, name="pack_overt")
        self.assertEqual(code, 2)
        self.assertIn("over_T_strict", err)
        self.assertFalse(out_dir.exists() and os.listdir(out_dir))
        self.assertFalse(report.exists())

    def test_unk_in_state_aborts(self):
        # Item text containing a word absent from the vocab maps to UNK=1
        # under the word-level tokenizer; the builder must fail closed.
        bad = dict(self.items[0])
        bad["state"] = "zzzqqq oovword"          # not in synthetic vocab
        items = [bad] + self.items[1:]
        items_path = self.tmp / "env_unk_items.jsonl"
        with items_path.open("w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it, sort_keys=True) + "\n")
        env = dict(self.env)
        env["items_path"] = items_path
        code, out, err = run_main(synth_argv(
            env, self.tmp / "pack_unk", self.tmp / "pack_unk_report.json", 128))
        self.assertEqual(code, 2)
        self.assertIn("unk_valid_region", err)
        self.assertFalse((self.tmp / "pack_unk_report.json").exists())

    def test_k_bounds_abort(self):
        criteria = {chr(ord("a") + j): f"alpha {j}" for j in range(9)}  # K=9 > K_MAX
        bad = {
            "id": "syn3-choice-badk", "family": "synthetic", "tier": "easy",
            "language": "en", "state": "alpha beta",
            "question": {"type": "choice", "instructions": "choose",
                         "criteria": criteria},
            "labels": list(criteria.keys()), "expected": "a",
        }
        env = make_env(self.tmp / "env_k", [bad], trained_max_t=64)
        code, out, err = run_main(synth_argv(
            env, self.tmp / "pack_k", self.tmp / "pack_k_report.json", 256))
        self.assertEqual(code, 2)
        self.assertIn("k_bounds", err)

    def test_oexcl_report_and_pack_dir(self):
        code, out, err, out_dir, report = self.build(name="pack_oexcl")
        self.assertEqual(code, 0, err)
        # second build into the same outputs must fail O_EXCL
        code2, out2, err2, _, _ = self.build(name="pack_oexcl")
        self.assertEqual(code2, 2)
        self.assertIn("O_EXCL", err2 + out2)

    def test_real_mode_requires_items(self):
        argv = ["--eval-T", "128", "--out-dir", str(self.tmp / "p_real"),
                "--report", str(self.tmp / "p_real_report.json")]
        code, out, err = run_main(argv)
        self.assertEqual(code, 2)
        self.assertIn("real_mode_requires_items", err)

    def test_real_mode_probe_params_pinned(self):
        argv = ["--eval-T", "128", "--items", str(self.env["items_path"]),
                "--probe-pack", "--row-map", str(self.tmp / "rm.json"),
                "--probe-trained-max-t", "512",
                "--out-dir", str(self.tmp / "p_real2"),
                "--report", str(self.tmp / "p_real2_report.json")]
        code, out, err = run_main(argv)
        self.assertEqual(code, 2)
        self.assertIn("probe_selection_params_pinned_in_real_mode", err)

    def test_probe_pack_and_row_map(self):
        # trained_max_t=64 with eval T=256: rows over 64 exist?
        lens = [fnl.format_a1_row(it, self.env["tok"], 4096)[1]
                for it in self.items]
        trained = 64
        env = make_env(self.tmp / "env_probe", self.items, trained_max_t=trained)
        out_dir = self.tmp / "pack_probe"
        report = self.tmp / "pack_probe_report.json"
        row_map = self.tmp / "row_map.json"      # OUTSIDE the pack dir
        code, out, err = run_main(synth_argv(
            env, out_dir, report, 256,
            extra=["--probe-pack", "--row-map", str(row_map),
                   "--probe-trained-max-t", str(trained),
                   "--probe-first-pinned", "2"]))
        self.assertEqual(code, 0, err)
        self.assertTrue(row_map.exists())
        # row map is NOT inside the pack dir (purity)
        self.assertEqual(sorted(os.listdir(out_dir)),
                         ["meta.json", "odreal_len.bin",
                          "odreal_tokens.bin", "vocab.json"])
        rm = json.loads(row_map.read_text())
        self.assertEqual(rm["schema"], lp.SCHEMA_ROW_MAP)
        self.assertTrue(rm["aggregate_only"])
        over = [i for i, l in enumerate(lens) if l > trained]
        first = [0, 1]
        longest = lens.index(max(lens))
        expected_union = sorted(set(over) | set(first) | {longest})
        self.assertEqual([r["original_row_index"] for r in rm["rows"]],
                         expected_union)
        self.assertEqual(rm["row_count"], len(expected_union))
        predicted = sum(lens[i] - 1 for i in expected_union)
        self.assertEqual(rm["predicted_positions"], predicted)
        self.assertEqual(rm["expected_emission_bytes_derived"], 17 + 12 * predicted)
        rep = json.loads(report.read_text())
        self.assertEqual(rep["verdict"], "PASS__PROBE_PACK_BUILT")
        self.assertEqual(rep["probe"]["union_rows"], len(expected_union))
        self.assertEqual(rep["row_map_sha256"], C.sha256_file(row_map))

    def test_pack_level_pad_invariance_across_T(self):
        """Valid prefixes must be bit-identical when the same rows are packed
        at two different eval T values (pack-level pad-invariance precondition
        for the runner pad probe)."""
        env = self.env
        out1, rep1 = self.tmp / "pack_t96", self.tmp / "pack_t96_report.json"
        out2, rep2 = self.tmp / "pack_t256", self.tmp / "pack_t256_report.json"
        c1, _, e1 = run_main(synth_argv(env, out1, rep1, 96))
        c2, _, e2 = run_main(synth_argv(env, out2, rep2, 256))
        self.assertEqual((c1, c2), (0, 0), e1 + e2)
        n = len(self.items)
        rows1, lens1, _, _ = read_pack(out1, "odreal", n, 96)
        rows2, lens2, _, _ = read_pack(out2, "odreal", n, 256)
        self.assertEqual(lens1, lens2)
        for r1, r2, l in zip(rows1, rows2, lens1):
            self.assertEqual(r1[:l], r2[:l], "valid prefix differs across T")
            self.assertTrue(all(t == 0 for t in r1[l:]))
            self.assertTrue(all(t == 0 for t in r2[l:]))

    def test_report_aggregate_only_and_authority(self):
        code, out, err, out_dir, report = self.build()
        self.assertEqual(code, 0, err)
        rep = json.loads(report.read_text())
        self.assertTrue(rep["aggregate_only"])
        self.assertFalse(rep["raw_ids_prose_prompts_option_text_or_token_strings_in_report"])
        self.assertEqual(rep["line"], "line3")
        self.assertTrue(rep["synthetic"])
        auth = rep["authority"]
        self.assertFalse(auth["submit_authorized"])
        self.assertFalse(auth["job_submitted"])
        self.assertFalse(auth["gpu_used"])
        self.assertFalse(auth["modal_used"])
        self.assertEqual(auth["modal_spend"], 0.0)
        self.assertFalse(auth["promotion"])
        self.assertEqual(rep["eval_run_context"]["d_model"], 512)
        self.assertEqual(rep["eval_run_context"]["n_heads"], 16)
        self.assertEqual(rep["eval_run_context"]["num_params"], 31540736)
        # no raw item ids leak into the report
        blob = json.dumps(rep)
        for it in self.items:
            self.assertNotIn(it["id"], blob)


if __name__ == "__main__":
    unittest.main()
