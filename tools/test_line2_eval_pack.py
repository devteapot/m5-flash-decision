#!/usr/bin/env python3
"""Synthetic CPU tests for tools/line2_eval_pack.py (Line-2 eval pack builder).

NO real OD access: every fixture is generated in a tempdir. The real pinned
formatter (evals/od-adapter/format.py + format_nl1.py, in-repo at this HEAD)
is exercised with a synthetic vocab and the word-level reference tokenizer, so
the production row-building path is covered hermetically. Coverage:

  - lead pins and fixture arithmetic (UNK token ID 1 vs valid-region UNK
    count 0; token bytes 7778826 = 2311*1683*2; emission bytes 9844817 =
    17 + 12*820400; probe 107 = 75 over-T1024 + pinned rows 0-31 with row 825
    never duplicated)
  - strict T (over-T abort, exact fit, argv-T gates, meta/token-array/max-len
    T consistency)
  - exact four-file pack contract, meta contract (verbatim option_roles,
    lm_mode_required=1, unk1/pad0), byte-verbatim vocab, uint16-LE PAD-right
    tokens / int32-LE lens layouts, 0700/0600 modes
  - positions/spans/UNK accounting, guard and mapping fail-closed behavior
  - O_EXCL on report/row-map/pack outputs
  - probe union selection, row map content and redaction, pad-T invariance of
    valid prefixes across probe T values
  - aggregate-only redaction (no raw IDs/prose in reports, row maps, stdout,
    or stderr)

Run: python3 tools/test_line2_eval_pack.py -v
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
WORKTREE = TOOLS_DIR.parent
ADAPTER_DIR = WORKTREE / "evals" / "od-adapter"
sys.path.insert(0, str(TOOLS_DIR))

import line2_eval_pack as lp


def _load_formatter():
    """Import the in-repo pinned formatter, defensively against sys.modules
    collisions with same-named modules from other worktrees."""
    for name in ("format_nl1", "format"):
        mod = sys.modules.get(name)
        if mod is not None:
            mod_file = Path(getattr(mod, "__file__", "") or "").resolve()
            if mod_file != (ADAPTER_DIR / f"{name}.py").resolve():
                del sys.modules[name]
    sys.path.insert(0, str(ADAPTER_DIR))
    try:
        import format as fmt
        import format_nl1 as fnl
    finally:
        try:
            sys.path.remove(str(ADAPTER_DIR))
        except ValueError:
            pass
    return fmt, fnl


fmt, fnl = _load_formatter()

BASE_WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "state", "choose",
              "a", "b", "c", "true", "false", "zeta", "eta", "theta"]


def make_vocab(extra=()):
    vocab = {t: i for i, t in enumerate(fmt.SPECIAL_TOKENS)}
    for w in [str(d) for d in range(10)] + BASE_WORDS + list(extra):
        if w not in vocab:
            vocab[w] = len(vocab)
    return fmt.complete_option_roles_vocab(vocab, fmt.K_MAX)


def make_arm_meta(vocab, roles, max_seq_len=lp.TRAINED_MAX_T):
    return {
        "decide_token": 4,
        "k_max": fmt.K_MAX,
        "lm_mode_required": 1,
        "max_seq_len": max_seq_len,
        "option_roles": roles,
        "pad_token": 0,
        "sep_token": 3,
        "unk_token": 1,
        "vocab_size": len(vocab),
    }


def make_item(idx, state_words=3, criteria=None, qtype="choice",
              state_text=None, instructions="choose", secret=None):
    criteria = criteria if criteria is not None else {"A": "alpha", "B": "beta"}
    if state_text is None:
        state_text = " ".join(
            BASE_WORDS[i % len(BASE_WORDS)] for i in range(max(1, state_words)))
    if isinstance(criteria, dict):
        labels = list(criteria.keys())
    else:
        labels = [str(i) for i in range(len(criteria))]
    return {
        "id": secret or f"synthetic-secret-id-{idx}",
        "state": state_text,
        "question": {"type": qtype, "instructions": instructions,
                     "criteria": criteria},
        "labels": labels,
    }


class SyntheticEnv:
    """Hermetic synthetic fixtures on disk for CLI-level (main) tests."""

    def __init__(self, root: Path, items, vocab=None, arm_meta=None):
        self.root = Path(root)
        self.vocab = vocab if vocab is not None else make_vocab()
        self.roles = fmt.build_option_roles(self.vocab, fmt.K_MAX)
        self.arm_meta = arm_meta if arm_meta is not None else make_arm_meta(
            self.vocab, self.roles)
        self.items = items
        self.items_path = self.root / "items.jsonl"
        with self.items_path.open("w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it) + "\n")
        self.vocab_path = self.root / "vocab.json"
        self.vocab_path.write_text(json.dumps(self.vocab), encoding="utf-8")
        self.arm_meta_path = self.root / "arm_meta.json"
        self.arm_meta_path.write_text(json.dumps(self.arm_meta),
                                      encoding="utf-8")
        self.tok = fnl.WordLevelTokenizer(self.vocab)

    def argv(self, out_dir, report, eval_t, extra=()):
        return ["--synthetic", "--eval-T", str(eval_t),
                "--items", str(self.items_path),
                "--vocab", str(self.vocab_path),
                "--arm-meta", str(self.arm_meta_path),
                "--word-level",
                "--out-dir", str(out_dir), "--report", str(report)] + list(extra)

    def build_records(self):
        return [lp.build_full_row_record(it, i, fmt, fnl, self.tok, self.roles,
                                         1, 0)
                for i, it in enumerate(self.items)]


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


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)


class TestPinsAndConstants(TempDirTestCase):
    def test_disclosure_label_and_governing_pins(self):
        self.assertEqual(lp.DISCLOSURE_LABEL, "LINE2_T1683_EXTRAPOLATION_DISCLOSED")
        self.assertEqual(
            lp.RULING_SHA256,
            "a730b5af5dc44980bb7adb45a5371bb21c12ada3d36d04e4b9f17beffbc8e080")
        self.assertEqual(
            lp.FIXTURE_SHA256,
            "14063416fa6a9e8c8c57088a4a6dc13d55a87bb0881f7d31f31b02fedf17021c")
        self.assertEqual(lp.RULED_EVAL_T, 1683)
        self.assertEqual(lp.TRAINED_MAX_T, 1024)
        self.assertEqual(lp.PROBE_ALT_T, 4096)
        self.assertEqual(lp.PROBE_FIRST_PINNED_ROWS, 32)
        self.assertEqual(lp.EVAL_RUN_CONTEXT["seed"], 42)

    def test_unk_token_id_distinct_from_unk_count(self):
        # Fixture: UNK token ID = 1; valid-region UNK COUNT = 0. Never conflated.
        self.assertEqual(lp.EXPECTED_UNK_ID, 1)
        self.assertEqual(lp.EXPECTED_FULL_POPULATION["unk_valid_region_tokens"], 0)
        self.assertEqual(
            lp.EXPECTED_FULL_POPULATION["unk_description_gold_tokens"], 0)
        self.assertNotEqual(lp.EXPECTED_UNK_ID,
                            lp.EXPECTED_FULL_POPULATION["unk_valid_region_tokens"])

    def test_fixture_arithmetic(self):
        self.assertEqual(lp.EXPECTED_TOKEN_ARRAY_BYTES_FULL, 2311 * 1683 * 2)
        self.assertEqual(lp.EXPECTED_TOKEN_ARRAY_BYTES_FULL, 7778826)
        self.assertEqual(lp.EXPECTED_EMISSION_BYTES_FULL, 17 + 12 * 820400)
        self.assertEqual(lp.EXPECTED_EMISSION_BYTES_FULL, 9844817)
        pop = lp.EXPECTED_FULL_POPULATION
        self.assertEqual(pop["rows"], 2311)
        self.assertEqual(pop["predicted_positions"], 820400)
        self.assertEqual(pop["description_positions"], 132077)
        self.assertEqual(pop["full_line_positions"], 161875)
        self.assertEqual(pop["valid_tokens"], 822711)
        self.assertEqual(pop["max_valid_len"], 1683)
        self.assertEqual(pop["max_valid_len_original_row_index"], 825)
        self.assertEqual(pop["over_T1024_rows"], 75)
        self.assertEqual(pop["beyond_T1024_valid_token_positions"], 12386)
        self.assertEqual(pop["first_pinned_max_valid_len"], 247)
        probe = lp.EXPECTED_PROBE_SELECTION
        self.assertEqual(probe["union_rows"], 107)
        self.assertEqual(probe["over_T1024_rows"], 75)
        self.assertEqual(probe["first_pinned_rows"], 32)
        self.assertEqual(probe["longest_original_row_index"], 825)
        self.assertFalse(probe["longest_added"])  # row 825 already in the 75
        self.assertEqual(probe["union_rows"],
                         probe["over_T1024_rows"] + probe["first_pinned_rows"])

    def test_checkpoint_identity_vector(self):
        got = lp.checkpoint_identity(lp.ROLE_IMAGE_SHA256, lp.VOCAB_SHA256)
        self.assertEqual(got, lp.CHECKPOINT_IDENTITY)
        self.assertEqual(
            got,
            "09d16da0c85cdca7ab0209debe380af556017991a5550d9cddb7c2d9461212d4")

    def test_require_sha_pass_mismatch_missing(self):
        path = self.root / "f.bin"
        path.write_bytes(b"abc")
        good = hashlib.sha256(b"abc").hexdigest()
        lp.require_sha(path, good, "x")  # passes
        with self.assertRaises(lp.PackBuildError) as cm:
            lp.require_sha(path, "0" * 64, "x")
        self.assertEqual(cm.exception.category, "pin_sha_mismatch")
        with self.assertRaises(lp.PackBuildError) as cm:
            lp.require_sha(self.root / "nope.bin", good, "x")
        self.assertEqual(cm.exception.category, "missing_input")

    def test_read_checkpoint_header_synthetic(self):
        identity = "ab" * 32
        payload = b"\x00" * 16
        header = (b"M5CKPT1\x00" + struct.pack("<I", 64)
                  + identity.encode("ascii")
                  + struct.pack("<Q", 12096768)
                  + struct.pack("<Q", len(payload)))
        self.assertEqual(len(header), 92)
        path = self.root / "ckpt.bin"
        path.write_bytes(header + payload)
        got = lp.read_checkpoint_header(path)
        self.assertEqual(got["identity_sha256"], identity)
        self.assertEqual(got["num_params"], 12096768)
        self.assertEqual(got["payload_bytes"], len(payload))
        self.assertEqual(got["file_bytes"], 92 + len(payload))
        bad = self.root / "bad.bin"
        bad.write_bytes(b"NOTCKPT!" + header[8:] + payload)
        with self.assertRaises(lp.PackBuildError):
            lp.read_checkpoint_header(bad)
        badlen = self.root / "badlen.bin"
        badlen.write_bytes(b"M5CKPT1\x00" + struct.pack("<I", 32) + header[12:]
                           + payload)
        with self.assertRaises(lp.PackBuildError):
            lp.read_checkpoint_header(badlen)

    def test_load_jsonl_newline_iteration_preserves_u2028(self):
        # rig-jsonl-lint discipline: newline iteration must not split on
        # U+2028/U+2029 inside JSON strings.
        path = self.root / "rows.jsonl"
        rows = [{"id": "a", "text": "x\u2028y"}, {"id": "b", "text": "z"}]
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        got = lp.load_jsonl(path)
        self.assertEqual(len(got), 2)
        self.assertEqual(got[0]["text"], "x\u2028y")


class TestValidateEvalT(TempDirTestCase):
    def test_real_full_pack_requires_ruled_1683(self):
        self.assertEqual(
            lp.validate_eval_t(1683, probe_pack=False, synthetic=False), 1683)
        for bad in (1024, 4096, 1682, 1684, 1):
            with self.assertRaises(lp.PackBuildError):
                lp.validate_eval_t(bad, probe_pack=False, synthetic=False)

    def test_real_probe_allows_only_1683_or_4096(self):
        for good in (1683, 4096):
            self.assertEqual(
                lp.validate_eval_t(good, probe_pack=True, synthetic=False), good)
        for bad in (1024, 2048, 1682):
            with self.assertRaises(lp.PackBuildError):
                lp.validate_eval_t(bad, probe_pack=True, synthetic=False)

    def test_synthetic_range(self):
        for good in (1, 64, 1683, 4096, 65535):
            self.assertEqual(
                lp.validate_eval_t(good, probe_pack=False, synthetic=True), good)
        for bad in (0, -1, 65536):
            with self.assertRaises(lp.PackBuildError):
                lp.validate_eval_t(bad, probe_pack=False, synthetic=True)
        with self.assertRaises(lp.PackBuildError):
            lp.validate_eval_t(True, probe_pack=False, synthetic=True)

    def test_main_real_mode_T_gates_fire_before_any_io(self):
        # Non-synthetic invocations with wrong T abort before pin verification.
        code, _, err = run_main([
            "--eval-T", "4096", "--out-dir", str(self.root / "p"),
            "--report", str(self.root / "r.json")])
        self.assertEqual(code, 2)
        self.assertIn("full_pack_eval_T_not_ruled", err)
        code, _, err = run_main([
            "--eval-T", "1024", "--probe-pack",
            "--row-map", str(self.root / "m.json"),
            "--out-dir", str(self.root / "p"),
            "--report", str(self.root / "r.json")])
        self.assertEqual(code, 2)
        self.assertIn("probe_eval_T_not_ruled", err)

    def test_main_real_mode_probe_params_pinned(self):
        code, _, err = run_main([
            "--eval-T", "1683", "--probe-pack",
            "--row-map", str(self.root / "m.json"),
            "--out-dir", str(self.root / "p"),
            "--report", str(self.root / "r.json"),
            "--probe-first-pinned", "5"])
        self.assertEqual(code, 2)
        self.assertIn("probe_selection_params_pinned_in_real_mode", err)


class TestStrictT(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.vocab = make_vocab()
        self.roles = fmt.build_option_roles(self.vocab, fmt.K_MAX)
        self.tok = fnl.WordLevelTokenizer(self.vocab)
        self.item = make_item(0, state_words=3)
        self.rec = lp.build_full_row_record(
            self.item, 0, fmt, fnl, self.tok, self.roles, 1, 0)

    def test_exact_fit_and_pad_right(self):
        vl = self.rec["valid_len"]
        row = lp.emit_row_at_t(self.rec, self.item, vl, fmt, fnl, self.tok, 0)
        self.assertEqual(len(row), vl)
        self.assertEqual(row, self.rec["ids"])
        row = lp.emit_row_at_t(self.rec, self.item, vl + 7, fmt, fnl, self.tok, 0)
        self.assertEqual(len(row), vl + 7)
        self.assertEqual(row[:vl], self.rec["ids"])
        self.assertEqual(row[vl:], [0] * 7)

    def test_over_T_aborts_strict(self):
        with self.assertRaises(lp.PackBuildError) as cm:
            lp.emit_row_at_t(self.rec, self.item, self.rec["valid_len"] - 1,
                             fmt, fnl, self.tok, 0)
        self.assertEqual(cm.exception.category, "over_T_strict")
        self.assertEqual(cm.exception.row_index, 0)

    def test_main_over_T_writes_nothing(self):
        env = SyntheticEnv(self.root, [make_item(0, state_words=3)])
        out_dir = self.root / "pack"
        report = self.root / "report.json"
        # eval_t smaller than the row's manual length -> strict abort pre-write.
        code, _, err = run_main(env.argv(out_dir, report, eval_t=4))
        self.assertEqual(code, 2)
        self.assertIn("over_T_strict", err)
        self.assertFalse(out_dir.exists())
        self.assertFalse(report.exists())


class TestRowBuildGuardsSpansUnk(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.vocab = make_vocab()
        self.roles = fmt.build_option_roles(self.vocab, fmt.K_MAX)
        self.tok = fnl.WordLevelTokenizer(self.vocab)

    def build(self, item, index=0):
        return lp.build_full_row_record(item, index, fmt, fnl, self.tok,
                                        self.roles, 1, 0)

    def test_position_counts_match_independent_encode(self):
        item = make_item(0, state_words=2,
                         criteria={"A": "alpha", "B": "beta gamma"})
        rec = self.build(item)
        # Independent expectation from the tokenizer directly.
        state_ids = self.tok.encode_text(fmt.state_text(item["state"]))
        instr_ids = self.tok.encode_text("choose")
        line_a = self.tok.encode_text("A: alpha")
        line_b = self.tok.encode_text("B: beta gamma")
        desc_a = self.tok.encode_text("alpha")
        desc_b = self.tok.encode_text("beta gamma")
        expected_len = 1 + len(state_ids) + 1 + len(instr_ids) + 1 \
            + len(line_a) + 1 + len(line_b) + 1 + 1
        self.assertEqual(rec["valid_len"], expected_len)
        self.assertEqual(rec["description_positions"],
                         len(desc_a) + len(desc_b))
        self.assertEqual(rec["full_line_positions"], len(line_a) + len(line_b))
        self.assertEqual(rec["unk_valid"], 0)
        self.assertEqual(rec["description_unk"], 0)
        for span in rec["description_spans"] + rec["full_line_spans"]:
            self.assertEqual(len(lp.scoring_positions(span, rec["valid_len"])),
                             span[1] - span[0])

    def test_score_type_item_with_digit_option_ids(self):
        item = make_item(0, state_words=2, qtype="score",
                         criteria=["alpha", "beta"])
        rec = self.build(item)
        self.assertEqual(rec["qtype"], "score")
        self.assertEqual(len(rec["description_spans"]), 2)
        self.assertEqual(rec["unk_valid"], 0)

    def test_span_scorability_categories(self):
        item = {"labels": ["A", "B"]}
        ids = [10] * 20
        self.assertEqual(lp.span_scorability(item, ids, 20, [[2, 5], [7, 9]], 0),
                         (True, None))
        padded = list(ids)
        padded[4] = 0
        self.assertEqual(
            lp.span_scorability(item, padded, 20, [[2, 5], [7, 9]], 0),
            (False, "pad_gold"))
        self.assertEqual(
            lp.span_scorability(item, ids, 20, [[2, 5]], 0),
            (False, "count_ne_labels"))
        self.assertEqual(
            lp.span_scorability(item, ids, 20, [[2, 2], [7, 9]], 0),
            (False, "empty_span"))
        self.assertEqual(
            lp.span_scorability(item, ids, 20, [[0, 5], [7, 9]], 0),
            (False, "out_of_range"))
        self.assertEqual(
            lp.span_scorability(item, ids, 20, [[2, 5], [7, 25]], 0),
            (False, "out_of_range"))

    def test_scoring_positions_validation(self):
        self.assertEqual(lp.scoring_positions([2, 5], 20), [1, 2, 3])
        for bad in ([0, 5], [2, 2], [5, 2], [2, 21], [-1, 3]):
            with self.assertRaises(ValueError):
                lp.scoring_positions(bad, 20)

    def test_unk_in_state_aborts(self):
        item = make_item(0, state_text="alpha zzzoov")
        with self.assertRaises(lp.PackBuildError) as cm:
            self.build(item)
        self.assertEqual(cm.exception.category, "unk_valid_region")

    def test_unk_in_description_aborts(self):
        item = make_item(0, criteria={"A": "zzoov", "B": "beta"})
        with self.assertRaises(lp.PackBuildError) as cm:
            self.build(item)
        self.assertEqual(cm.exception.category, "unk_description_gold")

    def test_base_guard_rejects_option_like_state(self):
        item = make_item(0, state_text="option 1 : alpha")
        with self.assertRaises(lp.PackBuildError) as cm:
            self.build(item)
        self.assertEqual(cm.exception.category, "base_guard_reject")

    def test_k_bounds_abort(self):
        criteria = {chr(ord("A") + i): "alpha" for i in range(9)}  # K=9 > K_MAX=8
        item = make_item(0, criteria=criteria)
        with self.assertRaises(lp.PackBuildError) as cm:
            self.build(item)
        self.assertEqual(cm.exception.category, "k_bounds")

    def test_region_accounting_disjoint(self):
        item = make_item(0, state_words=2,
                         criteria={"A": "alpha", "B": "beta gamma"})
        encoded = lp.encode_regions(item, fmt, self.tok)
        regions = encoded["regions"]
        k = len(fmt.options(item["question"]))
        specials = k + 4  # CLS + 2 SEP + K option SEPs + DECIDE
        self.assertEqual(sum(len(v) for v in regions.values()),
                         encoded["manual_len"] - specials)
        region_unk = sum(v["unk"] for v in
                         lp.unk_by_region(regions, 1).values())
        self.assertEqual(region_unk, encoded["expected_ids"].count(1))
        self.assertEqual(encoded["manual_len"], len(encoded["expected_ids"]))

    def test_mapping_mismatch_aborts(self):
        item = make_item(0, state_words=2)
        rec = self.build(item)

        class FlipValid:
            def __init__(self, real):
                self._real = real

            def format_a1_row(self, it, tok, T):
                ids, vl = self._real.format_a1_row(it, tok, T)
                ids = list(ids)
                ids[1] = 99
                return ids, vl

            def __getattr__(self, name):
                return getattr(self._real, name)

        with self.assertRaises(lp.PackBuildError) as cm:
            lp.emit_row_at_t(rec, item, rec["valid_len"] + 4, fmt, FlipValid(fnl),
                             self.tok, 0)
        self.assertEqual(cm.exception.category, "mapping_mismatch")

        class FlipPad:
            def __init__(self, real):
                self._real = real

            def format_a1_row(self, it, tok, T):
                ids, vl = self._real.format_a1_row(it, tok, T)
                ids = list(ids)
                ids[vl] = 7  # non-PAD inside the pad region
                return ids, vl

            def __getattr__(self, name):
                return getattr(self._real, name)

        with self.assertRaises(lp.PackBuildError) as cm:
            lp.emit_row_at_t(rec, item, rec["valid_len"] + 4, fmt, FlipPad(fnl),
                             self.tok, 0)
        self.assertEqual(cm.exception.category, "mapping_pad_right_mismatch")

    def test_builder_manual_mismatch_aborts(self):
        item = make_item(0, state_words=2)

        class FlipValid:
            def __init__(self, real):
                self._real = real

            def format_a1_row(self, it, tok, T):
                ids, vl = self._real.format_a1_row(it, tok, T)
                ids = list(ids)
                ids[1] = 99
                return ids, vl

            def __getattr__(self, name):
                return getattr(self._real, name)

        with self.assertRaises(lp.PackBuildError) as cm:
            lp.build_full_row_record(item, 0, fmt, FlipValid(fnl), self.tok,
                                     self.roles, 1, 0)
        self.assertEqual(cm.exception.category, "builder_manual_mismatch")


class TestPackFilesAndMeta(TempDirTestCase):
    EVAL_T = 64

    def setUp(self):
        super().setUp()
        self.env = SyntheticEnv(self.root, [
            make_item(0, state_words=1),
            make_item(1, state_words=3),
            make_item(2, state_words=2, criteria={"A": "alpha", "B": "beta gamma"}),
        ])
        self.out_dir = self.root / "pack"
        self.report = self.root / "report.json"
        code, self.stdout, self.stderr = run_main(
            self.env.argv(self.out_dir, self.report, self.EVAL_T))
        self.assertEqual(code, 0, self.stderr)
        self.records = self.env.build_records()
        self.lens = [r["valid_len"] for r in self.records]

    def test_exact_four_files_and_modes(self):
        self.assertEqual(sorted(os.listdir(self.out_dir)),
                         ["meta.json", "odreal_len.bin", "odreal_tokens.bin",
                          "vocab.json"])
        self.assertEqual(file_mode(self.out_dir), 0o700)
        for name in os.listdir(self.out_dir):
            self.assertEqual(file_mode(self.out_dir / name), 0o600, name)
            self.assertNotIn("_k", name)
            self.assertNotIn("target", name)
            self.assertNotIn("outcome", name)

    def test_custom_split_names(self):
        out_dir = self.root / "pack2"
        report = self.root / "report2.json"
        code, _, err = run_main(self.env.argv(
            out_dir, report, self.EVAL_T, extra=["--split", "val"]))
        self.assertEqual(code, 0, err)
        self.assertEqual(sorted(os.listdir(out_dir)),
                         ["meta.json", "val_len.bin", "val_tokens.bin",
                          "vocab.json"])

    def test_vocab_byte_verbatim(self):
        self.assertEqual((self.out_dir / "vocab.json").read_bytes(),
                         self.env.vocab_path.read_bytes())

    def test_meta_contract(self):
        meta = json.loads((self.out_dir / "meta.json").read_text())
        self.assertEqual(meta["max_seq_len"], self.EVAL_T)
        self.assertEqual(meta["lm_mode_required"], 1)
        self.assertEqual(meta["unk_token"], 1)
        self.assertEqual(meta["pad_token"], 0)
        self.assertEqual(meta["sep_token"], 3)
        self.assertEqual(meta["decide_token"], 4)
        self.assertEqual(meta["k_max"], fmt.K_MAX)
        self.assertEqual(meta["vocab_size"], len(self.env.vocab))
        self.assertEqual(meta["num_examples"], 3)
        self.assertEqual(meta["split"], "odreal")
        # option_roles copied VERBATIM from the arm meta.
        self.assertEqual(meta["option_roles"], self.env.arm_meta["option_roles"])
        self.assertEqual(
            meta["vocab_sha256"],
            hashlib.sha256(self.env.vocab_path.read_bytes()).hexdigest())
        self.assertEqual(meta["role_image_sha256"],
                         self.env.roles["role_image_sha256"])
        self.assertNotIn("a1_pool_required", meta)

    def test_tokens_bin_layout_uint16_le_pad_right(self):
        rows, lens, tokens_bytes, _ = read_pack(
            self.out_dir, "odreal", 3, self.EVAL_T)
        self.assertEqual(len(tokens_bytes), 3 * self.EVAL_T * 2)
        self.assertEqual(lens, self.lens)
        for i, item in enumerate(self.env.items):
            ids, vl = fnl.format_a1_row(item, self.env.tok, self.EVAL_T)
            self.assertEqual(vl, self.lens[i])
            self.assertEqual(rows[i], list(ids))
            self.assertEqual(rows[i][vl:], [0] * (self.EVAL_T - vl))

    def test_len_bin_layout_int32_le(self):
        _, _, _, len_bytes = read_pack(self.out_dir, "odreal", 3, self.EVAL_T)
        self.assertEqual(len(len_bytes), 3 * 4)
        self.assertEqual(list(struct.unpack("<3i", len_bytes)), self.lens)

    def test_verify_pack_dir_detects_tampering(self):
        meta = json.loads((self.out_dir / "meta.json").read_text())
        vocab_bytes = self.env.vocab_path.read_bytes()
        good = lp.verify_pack_dir(self.out_dir, split="odreal",
                                  eval_t=self.EVAL_T, num_examples=3,
                                  vocab_bytes=vocab_bytes, pad_id=0, meta=meta)
        self.assertEqual(good["token_array_bytes"], 3 * self.EVAL_T * 2)
        self.assertEqual(good["max_valid_len_on_disk"], max(self.lens))

        def fresh(name):
            dst = self.root / name
            shutil.copytree(self.out_dir, dst)
            return dst

        # Tampered meta T.
        d = fresh("t1")
        bad_meta = dict(meta)
        bad_meta["max_seq_len"] = self.EVAL_T - 1
        (d / "meta.json").write_text(json.dumps(bad_meta))
        with self.assertRaises(lp.PackBuildError):
            lp.verify_pack_dir(d, split="odreal", eval_t=self.EVAL_T,
                               num_examples=3, vocab_bytes=vocab_bytes,
                               pad_id=0, meta=meta)
        # Extra fifth file.
        d = fresh("t2")
        (d / "odreal_k.bin").write_bytes(b"\x00")
        with self.assertRaises(lp.PackBuildError) as cm:
            lp.verify_pack_dir(d, split="odreal", eval_t=self.EVAL_T,
                               num_examples=3, vocab_bytes=vocab_bytes,
                               pad_id=0, meta=meta)
        self.assertEqual(cm.exception.category, "pack_file_set_mismatch")
        # Non-PAD byte in the pad region.
        d = fresh("t3")
        tokens_path = d / "odreal_tokens.bin"
        raw = bytearray(tokens_path.read_bytes())
        vl0 = self.lens[0]
        struct.pack_into("<H", raw, (vl0 + 1) * 2, 7)
        tokens_path.write_bytes(bytes(raw))
        with self.assertRaises(lp.PackBuildError) as cm:
            lp.verify_pack_dir(d, split="odreal", eval_t=self.EVAL_T,
                               num_examples=3, vocab_bytes=vocab_bytes,
                               pad_id=0, meta=meta)
        self.assertEqual(cm.exception.category, "pad_right_violation")
        # Wrong token-array width (T disagreement).
        d = fresh("t4")
        tokens_path = d / "odreal_tokens.bin"
        tokens_path.write_bytes(tokens_path.read_bytes()[:-2])
        with self.assertRaises(lp.PackBuildError) as cm:
            lp.verify_pack_dir(d, split="odreal", eval_t=self.EVAL_T,
                               num_examples=3, vocab_bytes=vocab_bytes,
                               pad_id=0, meta=meta)
        self.assertEqual(cm.exception.category, "token_array_T_mismatch")

    def test_report_fields_and_shas(self):
        report = json.loads(self.report.read_text())
        self.assertEqual(report["verdict"], "PASS__PACK_BUILT")
        self.assertEqual(report["label"], "LINE2_T1683_EXTRAPOLATION_DISCLOSED")
        self.assertEqual(report["ruling_sha256"], lp.RULING_SHA256)
        self.assertEqual(report["fixture_sha256"], lp.FIXTURE_SHA256)
        self.assertTrue(report["aggregate_only"])
        self.assertFalse(
            report["raw_ids_prose_prompts_option_text_or_token_strings_in_report"])
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["eval_T"], self.EVAL_T)
        self.assertEqual(report["rows"], 3)
        self.assertEqual(report["population_rows"], 3)
        self.assertEqual(report["predicted_positions"],
                         sum(l - 1 for l in self.lens))
        self.assertEqual(report["valid_tokens"], sum(self.lens))
        self.assertEqual(report["unk_token_id"], 1)
        self.assertEqual(report["unk_valid_region_tokens"], 0)
        self.assertEqual(report["unk_description_gold_tokens"], 0)
        self.assertEqual(report["guard_failure_rows"], 0)
        self.assertEqual(report["span_failure_rows"], 0)
        self.assertEqual(report["mapping_failure_rows"], 0)
        self.assertEqual(report["over_T_rows"], 0)
        self.assertEqual(report["token_array_bytes"], 3 * self.EVAL_T * 2)
        self.assertEqual(report["expected_emission_bytes_derived"],
                         17 + 12 * report["predicted_positions"])
        self.assertEqual(report["eval_run_context"]["seed"], 42)
        self.assertFalse(report["authority"]["submit_authorized"])
        self.assertFalse(report["authority"]["modal_used"])
        self.assertFalse(report["authority"]["promotion"])
        for name, sha in report["file_sha256"].items():
            self.assertEqual(sha, lp.sha256_file(self.out_dir / name), name)
        self.assertEqual(file_mode(self.report), 0o600)
        printed = json.loads(self.stdout)
        self.assertEqual(printed["report_sha256"],
                         hashlib.sha256(self.report.read_bytes()).hexdigest())


class TestOExcl(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.env = SyntheticEnv(self.root, [make_item(0, state_words=2)])

    def test_report_exists_aborts_and_preserves(self):
        report = self.root / "report.json"
        report.write_text("KEEP")
        out_dir = self.root / "pack"
        code, _, err = run_main(self.env.argv(out_dir, report, 64))
        self.assertEqual(code, 2)
        self.assertIn("report_exists_O_EXCL", err)
        self.assertEqual(report.read_text(), "KEEP")
        self.assertFalse(out_dir.exists())

    def test_row_map_exists_aborts_and_preserves(self):
        row_map = self.root / "map.json"
        row_map.write_text("KEEP")
        code, _, err = run_main(self.env.argv(
            self.root / "pack", self.root / "report.json", 64,
            extra=["--probe-pack", "--row-map", str(row_map),
                   "--probe-first-pinned", "1", "--probe-trained-max-t", "10"]))
        self.assertEqual(code, 2)
        self.assertIn("row_map_exists_O_EXCL", err)
        self.assertEqual(row_map.read_text(), "KEEP")

    def test_out_dir_nonempty_aborts(self):
        out_dir = self.root / "pack"
        out_dir.mkdir()
        (out_dir / "leftover").write_text("KEEP")
        code, _, err = run_main(self.env.argv(out_dir, self.root / "r.json", 64))
        self.assertEqual(code, 2)
        self.assertIn("out_dir_not_empty", err)
        self.assertEqual((out_dir / "leftover").read_text(), "KEEP")

    def test_out_dir_existing_empty_ok(self):
        out_dir = self.root / "pack"
        out_dir.mkdir()
        code, _, err = run_main(self.env.argv(out_dir, self.root / "r.json", 64))
        self.assertEqual(code, 0, err)
        self.assertEqual(file_mode(out_dir), 0o700)

    def test_second_build_same_out_dir_aborts(self):
        out_dir = self.root / "pack"
        code, _, err = run_main(self.env.argv(out_dir, self.root / "r1.json", 64))
        self.assertEqual(code, 0, err)
        code, _, err = run_main(self.env.argv(out_dir, self.root / "r2.json", 64))
        self.assertEqual(code, 2)
        self.assertIn("out_dir_not_empty", err)

    def test_write_file_600_oxcl(self):
        path = self.root / "x.bin"
        sha = lp.write_file_600_oxcl(path, b"payload")
        self.assertEqual(sha, hashlib.sha256(b"payload").hexdigest())
        self.assertEqual(file_mode(path), 0o600)
        with self.assertRaises(lp.PackBuildError) as cm:
            lp.write_file_600_oxcl(path, b"other")
        self.assertEqual(cm.exception.category, "output_exists_O_EXCL")
        self.assertEqual(path.read_bytes(), b"payload")

    def test_probe_requires_row_map_and_vice_versa(self):
        code, _, err = run_main(self.env.argv(
            self.root / "p", self.root / "r.json", 64, extra=["--probe-pack"]))
        self.assertEqual(code, 2)
        self.assertIn("row_map_required_for_probe", err)
        code, _, err = run_main(self.env.argv(
            self.root / "p", self.root / "r.json", 64,
            extra=["--row-map", str(self.root / "m.json")]))
        self.assertEqual(code, 2)
        self.assertIn("row_map_only_with_probe_pack", err)

    def test_synthetic_requires_items_vocab_arm_meta(self):
        code, _, err = run_main([
            "--synthetic", "--eval-T", "64", "--word-level",
            "--out-dir", str(self.root / "p"),
            "--report", str(self.root / "r.json")])
        self.assertEqual(code, 2)
        self.assertIn("synthetic_requires_items_vocab_arm_meta", err)


class TestProbeSelection(TempDirTestCase):
    def test_union_basic(self):
        sel = lp.select_probe_indices([5, 8, 25, 40, 12, 7],
                                      trained_max_t=10, first_pinned=2)
        self.assertEqual(sel["indices"], [0, 1, 2, 3, 4])
        self.assertEqual(sel["over_T1024"], [2, 3, 4])
        self.assertEqual(sel["first_pinned"], [0, 1])
        self.assertEqual(sel["longest_index"], 3)
        self.assertFalse(sel["longest_added"])

    def test_longest_added_only_when_absent(self):
        sel = lp.select_probe_indices([5, 8, 25, 12, 40, 7],
                                      trained_max_t=50, first_pinned=2)
        self.assertEqual(sel["over_T1024"], [])
        self.assertEqual(sel["indices"], [0, 1, 4])
        self.assertTrue(sel["longest_added"])

    def test_first_pinned_overlap_aborts(self):
        with self.assertRaises(lp.PackBuildError) as cm:
            lp.select_probe_indices([5, 25, 8, 7], trained_max_t=10,
                                    first_pinned=2)
        self.assertEqual(cm.exception.category,
                         "probe_first_pinned_over_T_overlap")

    def test_nonunique_longest_aborts(self):
        with self.assertRaises(lp.PackBuildError) as cm:
            lp.select_probe_indices([5, 40, 40, 7], trained_max_t=10,
                                    first_pinned=1)
        self.assertEqual(cm.exception.category, "probe_longest_not_unique")

    def test_first_pinned_out_of_range_aborts(self):
        for bad in (0, 7):
            with self.assertRaises(lp.PackBuildError):
                lp.select_probe_indices([5, 8, 25], trained_max_t=10,
                                        first_pinned=bad)

    def _real_shape_lens(self):
        lens = [100] * 2311
        over = [825] + list(range(1000, 1074))  # exactly 75 rows, incl. 825
        self.assertEqual(len(over), 75)
        for j, i in enumerate(over):
            lens[i] = 1025 + j
        lens[825] = 1683  # unique longest, already inside the 75
        for i in range(32):
            lens[i] = 247 - i  # first 32 pinned rows all fit T1024, max 247
        return lens

    def test_real_shape_probe_union_107_row_825_never_duplicated(self):
        lens = self._real_shape_lens()
        sel = lp.select_probe_indices(lens, trained_max_t=1024, first_pinned=32,
                                      expected=lp.EXPECTED_PROBE_SELECTION)
        self.assertEqual(len(sel["indices"]), 107)
        self.assertEqual(len(sel["over_T1024"]), 75)
        self.assertEqual(sel["longest_index"], 825)
        self.assertFalse(sel["longest_added"])
        self.assertEqual(sel["first_pinned_max_valid_len"], 247)
        self.assertEqual(sel["first_pinned_over_T1024_count"], 0)
        self.assertIn(825, sel["over_T1024"])
        self.assertEqual(sel["indices"].count(825), 1)  # never duplicated
        self.assertEqual(len(sel["indices"]), len(set(sel["indices"])))
        self.assertEqual(sel["indices"], sorted(sel["indices"]))

    def test_expectation_mismatch_aborts(self):
        lens = self._real_shape_lens()
        with self.assertRaises(lp.PackBuildError):
            lp.select_probe_indices(
                lens, trained_max_t=1024, first_pinned=32,
                expected=dict(lp.EXPECTED_PROBE_SELECTION, union_rows=106))
        lens[1000] = 100  # only 74 over-T rows now
        with self.assertRaises(lp.PackBuildError):
            lp.select_probe_indices(lens, trained_max_t=1024, first_pinned=32,
                                    expected=lp.EXPECTED_PROBE_SELECTION)

    def test_population_expectation_mismatch_aborts(self):
        records = [{"index": i, "valid_len": 10, "description_positions": 0,
                    "full_line_positions": 0, "unk_valid": 0,
                    "description_unk": 0} for i in range(3)]
        agg = lp.population_aggregates(records, trained_max_t=1024,
                                       first_pinned=32)
        self.assertEqual(agg["rows"], 3)
        with self.assertRaises(lp.PackBuildError) as cm:
            lp.verify_expectations(agg, {"rows": 4}, "full_population")
        self.assertEqual(cm.exception.category,
                         "full_population_expectation_mismatch")


class TestProbeEndToEnd(TempDirTestCase):
    EVAL_T = 64

    def setUp(self):
        super().setUp()
        self.env = SyntheticEnv(self.root, [
            make_item(0, state_words=1),
            make_item(1, state_words=2),
            make_item(2, state_words=10),
            make_item(3, state_words=20),
            make_item(4, state_words=5),
            make_item(5, state_words=3),
        ])
        self.records = self.env.build_records()
        self.lens = [r["valid_len"] for r in self.records]
        # Choose probe parameters from the ACTUAL synthetic lengths.
        self.tm = 20
        self.fp = 2
        over = [i for i, l in enumerate(self.lens) if l > self.tm]
        first = list(range(self.fp))
        self.assertTrue(all(self.lens[i] <= self.tm for i in first))
        longest = max(range(len(self.lens)), key=lambda i: self.lens[i])
        self.expected_union = sorted(set(over) | set(first) | {longest})
        self.assertGreater(len(self.expected_union), self.fp)

    def run_probe(self, name, eval_t):
        out_dir = self.root / name
        report = self.root / f"{name}.report.json"
        row_map = self.root / f"{name}.map.json"
        code, stdout, err = run_main(self.env.argv(
            out_dir, report, eval_t,
            extra=["--probe-pack", "--row-map", str(row_map),
                   "--probe-first-pinned", str(self.fp),
                   "--probe-trained-max-t", str(self.tm)]))
        self.assertEqual(code, 0, err)
        return out_dir, report, row_map, stdout

    def test_probe_pack_and_row_map(self):
        out_dir, report, row_map, _ = self.run_probe("probe", self.EVAL_T)
        n = len(self.expected_union)
        self.assertEqual(sorted(os.listdir(out_dir)),
                         ["meta.json", "odreal_len.bin", "odreal_tokens.bin",
                          "vocab.json"])
        meta = json.loads((out_dir / "meta.json").read_text())
        self.assertEqual(meta["num_examples"], n)
        self.assertEqual(meta["max_seq_len"], self.EVAL_T)
        rows, lens, tokens_bytes, _ = read_pack(out_dir, "odreal", n, self.EVAL_T)
        self.assertEqual(len(tokens_bytes), n * self.EVAL_T * 2)
        self.assertEqual(lens, [self.lens[i] for i in self.expected_union])
        # Valid prefixes match the full-length builds of the same original rows.
        for j, orig in enumerate(self.expected_union):
            self.assertEqual(rows[j][:lens[j]], self.records[orig]["ids"])
            self.assertEqual(rows[j][lens[j]:], [0] * (self.EVAL_T - lens[j]))

        rm = json.loads(row_map.read_text())
        self.assertEqual(rm["schema"], lp.SCHEMA_ROW_MAP)
        self.assertEqual(rm["label"], "LINE2_T1683_EXTRAPOLATION_DISCLOSED")
        self.assertEqual(rm["ruling_sha256"], lp.RULING_SHA256)
        self.assertEqual(rm["row_count"], n)
        self.assertEqual(rm["eval_T"], self.EVAL_T)
        self.assertEqual(rm["trained_max_T"], self.tm)
        self.assertEqual([r["original_row_index"] for r in rm["rows"]],
                         self.expected_union)
        for j, r in enumerate(rm["rows"]):
            self.assertEqual(set(r.keys()),
                             {"probe_row", "original_row_index", "valid_len",
                              "over_T1024"})
            self.assertEqual(r["probe_row"], j)
            self.assertEqual(r["valid_len"], self.lens[r["original_row_index"]])
            self.assertEqual(r["over_T1024"],
                             self.lens[r["original_row_index"]] > self.tm)
        self.assertEqual(rm["predicted_positions"],
                         sum(self.lens[i] - 1 for i in self.expected_union))
        self.assertEqual(rm["expected_emission_bytes_derived"],
                         17 + 12 * rm["predicted_positions"])
        self.assertEqual(file_mode(row_map), 0o600)

        rep = json.loads(report.read_text())
        self.assertEqual(rep["verdict"], "PASS__PROBE_PACK_BUILT")
        self.assertTrue(rep["probe_pack"])
        self.assertEqual(rep["rows"], n)
        self.assertEqual(rep["population_rows"], len(self.env.items))
        self.assertEqual(rep["row_map_sha256"],
                         hashlib.sha256(row_map.read_bytes()).hexdigest())
        self.assertEqual(rep["probe"]["union_rows"], n)
        self.assertEqual(rep["probe"]["over_T1024_rows"],
                         sum(1 for i in self.expected_union
                             if self.lens[i] > self.tm))
        self.assertEqual(rep["probe"]["duplicate_indices"], 0)
        self.assertEqual(rep["probe"]["predicted_positions"],
                         rm["predicted_positions"])

    def test_probe_valid_prefix_invariant_across_T(self):
        # Pad-T invariance at pack level: same valid prefixes at T=64 and
        # T=128, differing only in PAD-right width.
        out64, _, _, _ = self.run_probe("p64", 64)
        out128, _, _, _ = self.run_probe("p128", 128)
        n = len(self.expected_union)
        rows64, lens64, _, _ = read_pack(out64, "odreal", n, 64)
        rows128, lens128, _, _ = read_pack(out128, "odreal", n, 128)
        self.assertEqual(lens64, lens128)
        for j in range(n):
            self.assertEqual(rows64[j][:lens64[j]], rows128[j][:lens128[j]])
            self.assertEqual(rows64[j][lens64[j]:], [0] * (64 - lens64[j]))
            self.assertEqual(rows128[j][lens128[j]:], [0] * (128 - lens128[j]))

    def test_probe_row_map_and_report_redaction(self):
        _, report, row_map, stdout = self.run_probe("predact", self.EVAL_T)
        for text in (report.read_text(), row_map.read_text(), stdout):
            self.assertNotIn("synthetic-secret-id", text)
            self.assertNotIn("alpha", text)
            self.assertNotIn("choose", text)


class TestRedaction(TempDirTestCase):
    def test_report_stdout_stderr_contain_no_raw_ids_or_prose(self):
        secret_id = "ZZSECRETID999"
        secret_prose = "zzsecretprose"
        vocab = make_vocab(extra=[secret_prose])
        roles = fmt.build_option_roles(vocab, fmt.K_MAX)
        items = [make_item(0, state_words=2, secret=secret_id,
                           state_text=f"alpha {secret_prose}")]
        env = SyntheticEnv(self.root, items, vocab=vocab,
                           arm_meta=make_arm_meta(vocab, roles))
        out_dir = self.root / "pack"
        report = self.root / "report.json"
        code, stdout, stderr = run_main(env.argv(out_dir, report, 64))
        self.assertEqual(code, 0, stderr)
        for text in (report.read_text(), stdout, stderr):
            self.assertNotIn(secret_id, text)
            self.assertNotIn(secret_prose, text)
        self.assertIn("LINE2_T1683_EXTRAPOLATION_DISCLOSED", report.read_text())

    def test_error_stderr_sanitized(self):
        secret_id = "ZZSECRETID999"
        # Guard-reject item: the formatter's own error message contains the
        # raw item id; the builder must not propagate it.
        item = make_item(0, state_text="option 1 : alpha", secret=secret_id)
        env = SyntheticEnv(self.root, [item])
        code, _, stderr = run_main(env.argv(self.root / "pack",
                                            self.root / "r.json", 64))
        self.assertEqual(code, 2)
        self.assertIn("base_guard_reject", stderr)
        self.assertNotIn(secret_id, stderr)
        # Over-T abort path likewise.
        sub = self.root / "sub"
        sub.mkdir()
        env2 = SyntheticEnv(sub, [make_item(0, secret=secret_id)])
        code, _, stderr = run_main(env2.argv(sub / "pack", sub / "r.json", 4))
        self.assertEqual(code, 2)
        self.assertIn("over_T_strict", stderr)
        self.assertNotIn(secret_id, stderr)


class TestCliEndToEnd(TempDirTestCase):
    def test_arm_meta_trained_max_T_enforced(self):
        vocab = make_vocab()
        roles = fmt.build_option_roles(vocab, fmt.K_MAX)
        bad_meta = make_arm_meta(vocab, roles, max_seq_len=4096)
        env = SyntheticEnv(self.root, [make_item(0)], vocab=vocab,
                           arm_meta=bad_meta)
        code, _, err = run_main(env.argv(self.root / "p", self.root / "r.json",
                                         64))
        self.assertEqual(code, 2)
        self.assertIn("arm_meta_trained_max_T_mismatch", err)

    def test_arm_unk_pad_id_mismatch_aborts(self):
        vocab = make_vocab()
        roles = fmt.build_option_roles(vocab, fmt.K_MAX)
        bad_meta = make_arm_meta(vocab, roles)
        bad_meta["unk_token"] = 2
        env = SyntheticEnv(self.root, [make_item(0)], vocab=vocab,
                           arm_meta=bad_meta)
        code, _, err = run_main(env.argv(self.root / "p", self.root / "r.json",
                                         64))
        self.assertEqual(code, 2)
        self.assertIn("arm_unk_id_mismatch", err)

    def test_role_image_mismatch_aborts(self):
        vocab = make_vocab()
        other_vocab = make_vocab(extra=["extraword"])
        other_roles = fmt.build_option_roles(other_vocab, fmt.K_MAX)
        self.assertNotEqual(other_roles["role_image_sha256"],
                            fmt.build_option_roles(vocab, fmt.K_MAX)
                            ["role_image_sha256"])
        bad_meta = make_arm_meta(vocab, other_roles)
        env = SyntheticEnv(self.root, [make_item(0)], vocab=vocab,
                           arm_meta=bad_meta)
        code, _, err = run_main(env.argv(self.root / "p", self.root / "r.json",
                                         64))
        self.assertEqual(code, 2)
        self.assertIn("role_image_mismatch_vs_arm_meta", err)

    def test_full_build_then_probe_build_independent_dirs(self):
        env = SyntheticEnv(self.root, [
            make_item(0, state_words=1), make_item(1, state_words=8),
            make_item(2, state_words=2)])
        code, _, err = run_main(env.argv(self.root / "full",
                                         self.root / "full.json", 64))
        self.assertEqual(code, 0, err)
        code, _, err = run_main(env.argv(
            self.root / "probe", self.root / "probe.json", 64,
            extra=["--probe-pack", "--row-map", str(self.root / "map.json"),
                   "--probe-first-pinned", "1", "--probe-trained-max-t", "18"]))
        self.assertEqual(code, 0, err)
        full_meta = json.loads((self.root / "full" / "meta.json").read_text())
        probe_meta = json.loads((self.root / "probe" / "meta.json").read_text())
        self.assertEqual(full_meta["num_examples"], 3)
        self.assertLess(probe_meta["num_examples"], 3)
        # Full pack keeps every row in pinned order.
        _, full_lens, _, _ = read_pack(self.root / "full", "odreal", 3, 64)
        records = env.build_records()
        self.assertEqual(full_lens, [r["valid_len"] for r in records])


if __name__ == "__main__":
    unittest.main(verbosity=2)
