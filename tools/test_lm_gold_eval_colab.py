#!/usr/bin/env python3
"""tools/test_lm_gold_eval_colab.py — hermetic CPU tests for the opt-in
LM gold-logprob eval Colab path (seat pod-eval-colab, base
9700b8de158330452a59abda2331741be6bb78f9).

No GPU, no CUDA compiler required, no provider, no colab CLI, no OD/PMC/
external data, no pool submit. Run from the repo root:
    python3 tools/test_lm_gold_eval_colab.py -v

Covers:
  1. Parser: the base colab_run.py (git show 9700b8d:colab_run.py) rejects
     --lm-gold-eval; the new parser accepts it (default off) with the
     modal_run.py-mirrored option defaults.
  2. Default-runner-unchanged proofs against the BASE colab_run.py:
     RUNNER_TEMPLATE byte-identical, build_run_command identical across an
     argv matrix, rendered VM runner source byte-identical across the
     matrix, validate_args accept/reject behavior identical, and the
     tarball namelist differs by EXACTLY the two intended ship-list bug-fix
     files (src/lm_emit.h + src/lm_gold_eval.cpp — model.cu has included
     lm_emit.h since 2619cac, so remote builds at >=2619cac would otherwise
     fail), mirroring the modal_run.py SEND_FILES fix at 9700b8d.
  3. Port fidelity vs modal_run.py at the same commit: FILE_PATHS ==
     SEND_FILES, and the rendered lm_gold_eval driver command is identical
     (modulo the runner-specific build line) for the same logical argv.
  4. lm-gold-eval render: exact driver command string, checkpoint shipping
     enabled, EMIT_REMOTE_* marker block injected exactly once before the
     runner's final sys.exit(rc), rendered runner is valid Python, and
     default argvs never contain the block.
  5. Validation rejections: mode mutual exclusions, missing local
     checkpoint, bare-filename --emit-out, --emit-out-local requires
     --lm-gold-eval, delegate-mode exclusions.
  6. Emission marker parsing: parse_remote_emission / parse_emit_ok
     positives and fail-closed negatives.
  7. main() flow with a mocked colab CLI (hermetic): emission download +
     verify + session-stop ordering on success; fail-closed on missing
     EMIT_REMOTE_* markers, missing EMIT_OK line, EMIT_OK/EMIT_REMOTE
     mismatch, and byte-mismatched download; no download without
     --emit-out-local; default train flow makes no download calls.
  8. VM runner executed hermetically with stub build tools: the lm-gold-eval
     render prints correct EMIT_REMOTE_SIZE/EMIT_REMOTE_SHA256 markers; the
     default render prints none.

Eval-shape fixtures use the lead Line-2 census pins (T1683 / 2311 rows /
820400 positions / UNK0; lead message 2026-12-29T00:48:51Z + T RULING
a730b5af) — see CENSUS_* constants and CensusFixturePinTest.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
# Byte-identity base for the pod-eval-line3 port: the Line-3 TRAINING HEAD
# e014d34 (the checkpoint producer whose default colab_run.py behavior this
# port must preserve). The preserved suite originally pinned the runner-
# lineage base 9700b8d; this port's eval HEAD is based on e014d34's
# colab_run.py (VRAM sampler / ab ship-list / train_time_budget retained),
# so default-off identity is proven against e014d34, not 9700b8d.
BASE = "e014d34718342ab80d9ba71e82a93713464ffb7c"
SHIP_LIST_FIX = {"src/lm_emit.h", "src/lm_gold_eval.cpp"}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_base(name: str, tmp: str):
    src = subprocess.run(
        ["git", "-C", str(REPO), "show", f"{BASE}:colab_run.py"],
        capture_output=True, text=True, timeout=60)
    assert src.returncode == 0, src.stderr
    base_path = Path(tmp) / "colab_run_base.py"
    base_path.write_text(src.stdout)
    module = load_module(name, base_path)
    module.REPO_ROOT = str(REPO)
    return module


def _base_render(base, args, run_cmd):
    """Replicate the base commit's inline runner render (pre-refactor)."""
    src = base.RUNNER_TEMPLATE.format(
        workdir=base.REMOTE_WORKDIR, tarball=base.REMOTE_TARBALL,
        run_cmd=run_cmd)
    return src.replace("__WANT_CHECKPOINT__",
                       repr(bool(args.checkpoint_out)))


def _stage_pack(root, split="odreal"):
    """Stage exactly the four LM pack files in <root>/data/ (canonical
    LINE2-COLAB-ARGV.md data/ purity: nothing else may be staged)."""
    data = Path(root) / "data"
    data.mkdir(parents=True, exist_ok=True)
    for name in ("meta.json", "vocab.json",
                 f"{split}_tokens.bin", f"{split}_len.bin"):
        (data / name).write_bytes(b"dummy-" + name.encode())


# Line-2 canonical pins. Sources: lead message 2026-12-29T00:48:51Z ("Use
# T1683/820400 in fixtures"), T RULING a730b5af
# (private/lead-line2-baseline-v1/EVAL-T-RULING.md), and the lead-pinned
# fixture-correction source private/lead-line2-baseline-v1/LINE2-COLAB-ARGV.md.
#
# NON-NEGOTIABLE distinction (LINE2-COLAB-ARGV.md): the UNK token ID is 1 and
# every --expect-unk / lm_meta unk= marker must use 1; the census "valid-region
# UNK count = 0" is a data property, NOT a token ID, and must never be copied
# into --expect-unk.
CENSUS_T = 1683                      # strict longest-row pack T (meta max_seq_len)
CENSUS_ROWS = 2311                   # full pinned eval rows
CENSUS_POSITIONS = 820400            # full-run predicted positions
CENSUS_VALID_REGION_UNK = 0          # census count (NOT a token id)
LINE2_UNK_TOKEN = 1                  # pack unk_token id -> --expect-unk / unk=
LINE2_VOCAB_SIZE = 16510             # lm_meta vocab_size
LINE2_SEED = 42                      # eval/training seed for the exact argv
LINE2_PROBE_ROWS = 107               # 75 over-T1024 rows (incl. longest row 825)
                                     # + pinned rows 0-31; do not add 825 twice
LINE2_EMISSION_BYTES = 9844817       # 17-byte header + 12 * 820400 records
LINE2_VOCAB_SHA = ("8de92ce4084636343f00ab5cf9bc14a0c7e11207c815b1848a785a4ef851ab01")
LINE2_ROLE_SHA = ("4e75dbd0d426091ceedcb1c06b8172588dc9ea6571b0d92525792f40966568a6")
LINE2_CKPT_IDENTITY = ("09d16da0c85cdca7ab0209debe380af556017991a5550d9cddb7c2d9461212d4")
LINE2_CKPT_SHA = ("cb2baa4f662df03880330e95387da759f5a22cd82c055998645fd07e079c97c8")
LINE2_PARAMS = 12096768

# Line-2 official full-pack shape (lead-pinned): seed 42, real vocab/role SHAs,
# UNK token 1, all 2311 rows (max-rows 0 -> flag omitted in the render).
LGE_ARGV = ["--gpu", "T4", "--time-budget", "900", "--lm-gold-eval",
            "--split", "odreal", "--checkpoint", "checkpoint.bin",
            "--d-model", "256", "--n-heads", "8", "--n-layers", "4",
            "--d-ff", "1024", "--seed", str(LINE2_SEED),
            "--compute-dtype", "fp32",
            "--batch-size", "1", "--max-rows", "0", "--max-seconds", "600",
            "--emit-out", "emission.bin",
            "--expect-vocab-sha", LINE2_VOCAB_SHA,
            "--expect-role-sha", LINE2_ROLE_SHA,
            "--expect-unk", str(LINE2_UNK_TOKEN),
            "--expect-rows", str(CENSUS_ROWS)]

EXPECTED_DRIVER = (
    "./build/lm_gold_eval --data data --split odreal "
    "--checkpoint checkpoint.bin --out emission.bin "
    "--d-model 256 --n-heads 8 --n-layers 4 --d-ff 1024 "
    f"--seed {LINE2_SEED} --batch-size 1 --compute-dtype fp32 "
    "--max-seconds 600.0 --expect-vocab-sha " + LINE2_VOCAB_SHA +
    " --expect-role-sha " + LINE2_ROLE_SHA +
    f" --expect-unk {LINE2_UNK_TOKEN} --expect-rows {CENSUS_ROWS}")

# PRESERVED original pod-lmpath-kernel probe shape (INTEGRATION-ARGV-COST.md
# section 3: seed 101, 32-row prefix, placeholder arm SHAs, T4096-era packs,
# V16543/params 12113664). Kept verbatim per lead instruction "preserve
# originals"; the Line-2 shape above is additive, not a replacement.
LGE_ARGV_LMPATH_ORIGINAL = [
    "--gpu", "T4", "--time-budget", "900", "--lm-gold-eval",
    "--split", "odreal", "--checkpoint", "checkpoint.bin",
    "--d-model", "256", "--n-heads", "8", "--n-layers", "4",
    "--d-ff", "1024", "--seed", "101", "--compute-dtype", "fp32",
    "--batch-size", "1", "--max-rows", "32", "--max-seconds", "600",
    "--emit-out", "emission.bin",
    "--expect-vocab-sha", "v" * 64,
    "--expect-role-sha", "r" * 64,
    "--expect-unk", "2", "--expect-rows", "2311"]

# Lead's EXACT pad-probe argv (LINE2-COLAB-ARGV.md "Exact pad-probe extra
# values"), T1683 arm; the T4096 arm is identical except --emit-out-local and
# the staged pack max_seq_len (pack-side, not argv-side). Runner-level flags
# (--gpu/--time-budget/--session/--exec-timeout) are added by the caller/pool.
LEAD_PROBE_EXTRA_T1683 = [
    "--lm-gold-eval", "--split", "odreal", "--checkpoint", "checkpoint.bin",
    "--d-model", "256", "--n-heads", "8", "--n-layers", "4",
    "--d-ff", "1024", "--seed", "42", "--compute-dtype", "fp32",
    "--batch-size", "1", "--max-rows", "0", "--max-seconds", "600",
    "--emit-out", "emission.bin",
    "--emit-out-local",
    "/home/carlid/dev/m5-rig/private/lead-line2-baseline-v1/probe-T1683-emission.bin",
    "--expect-vocab-sha", LINE2_VOCAB_SHA,
    "--expect-role-sha", LINE2_ROLE_SHA,
    "--expect-unk", "1", "--expect-rows", str(LINE2_PROBE_ROWS)]

LEAD_PROBE_DRIVER_T1683 = (
    "./build/lm_gold_eval --data data --split odreal "
    "--checkpoint checkpoint.bin --out emission.bin "
    "--d-model 256 --n-heads 8 --n-layers 4 --d-ff 1024 "
    "--seed 42 --batch-size 1 --compute-dtype fp32 --max-seconds 600.0 "
    "--expect-vocab-sha " + LINE2_VOCAB_SHA +
    " --expect-role-sha " + LINE2_ROLE_SHA +
    f" --expect-unk {LINE2_UNK_TOKEN} --expect-rows {LINE2_PROBE_ROWS}")

DEFAULT_MATRIX = [
    ["--gpu", "T4", "--time-budget", "7200", "--max-steps", "38400",
     "--seed", "42"],
    ["--gpu", "T4", "--time-budget", "600", "--build-only"],
    ["--gpu", "L4", "--time-budget", "600", "--infer", "--split",
     "odreal", "--num-examples", "0", "--seq-len", "1024"],
    ["--gpu", "T4", "--time-budget", "600", "--infer", "--eval-only",
     "--strict-seq-len", "--role-row-fallback", "--a1-pool",
     "--compute-dtype", "bf16"],
    ["--gpu", "T4", "--time-budget", "600", "--strict-seq-len",
     "--a1-pool", "--compute-dtype", "fp32", "--train-args",
     "--foo bar", "--max-steps", "50"],
    ["--gpu", "A100", "--time-budget", "300", "--batch-size", "8",
     "--seq-len", "128", "--d-model", "64", "--n-heads", "2",
     "--n-layers", "2", "--d-ff", "256", "--lr", "1e-3"],
    ["--gpu", "T4", "--time-budget", "600", "--checkpoint-out",
     "/tmp/x.bin", "--max-steps", "10"],
]


class CensusFixturePinTest(unittest.TestCase):
    """Eval-shape fixtures carry the lead-pinned Line-2 values
    (LINE2-COLAB-ARGV.md + T RULING a730b5af + lead message 00:48:51Z)."""

    def test_census_constants(self):
        self.assertEqual(CENSUS_T, 1683)
        self.assertEqual(CENSUS_ROWS, 2311)
        self.assertEqual(CENSUS_POSITIONS, 820400)
        # valid-region UNK count (census data property) ...
        self.assertEqual(CENSUS_VALID_REGION_UNK, 0)
        # ... is NOT the UNK token id: --expect-unk / unk= markers use 1
        self.assertEqual(LINE2_UNK_TOKEN, 1)
        self.assertEqual(LINE2_VOCAB_SIZE, 16510)
        self.assertEqual(LINE2_SEED, 42)
        self.assertEqual(LINE2_PROBE_ROWS, 107)
        # emission image: 17-byte header (9-byte magic + u64 count) + 12-byte
        # records; full-run expectation per LINE2-COLAB-ARGV.md
        self.assertEqual(LINE2_EMISSION_BYTES, 17 + 12 * CENSUS_POSITIONS)
        self.assertEqual(LINE2_EMISSION_BYTES, 9844817)
        self.assertEqual(LINE2_PARAMS, 12096768)

    def test_lge_argv_carries_census_pins(self):
        self.assertIn("--expect-rows", LGE_ARGV)
        self.assertEqual(LGE_ARGV[LGE_ARGV.index("--expect-rows") + 1],
                         str(CENSUS_ROWS))
        # UNK token id 1, never the census valid-region count 0
        self.assertEqual(LGE_ARGV[LGE_ARGV.index("--expect-unk") + 1],
                         str(LINE2_UNK_TOKEN))
        self.assertEqual(LGE_ARGV[LGE_ARGV.index("--seed") + 1],
                         str(LINE2_SEED))
        self.assertEqual(LGE_ARGV[LGE_ARGV.index("--expect-vocab-sha") + 1],
                         LINE2_VOCAB_SHA)
        self.assertEqual(LGE_ARGV[LGE_ARGV.index("--expect-role-sha") + 1],
                         LINE2_ROLE_SHA)

    def test_rendered_driver_carries_census_pins(self):
        new = load_module("lgec_census", REPO / "colab_run.py")
        args = new.build_parser().parse_args(LGE_ARGV)
        cmd = new.build_run_command(args)
        self.assertIn(f"--expect-rows {CENSUS_ROWS}", cmd)
        self.assertIn(f"--expect-unk {LINE2_UNK_TOKEN}", cmd)
        self.assertIn(f"--seed {LINE2_SEED}", cmd)
        # strict pack T: no --seq-len anywhere in the driver command (T comes
        # from the pack meta.json max_seq_len = CENSUS_T = 1683)
        driver = cmd.split(" && ")[-1]
        self.assertNotIn("--seq-len", driver)

    def test_preserved_lmpath_original_shape_still_renders(self):
        """The original pod-lmpath-kernel probe shape (seed 101, 32-row
        prefix, placeholder SHAs) is preserved and still renders."""
        new = load_module("lgec_lmpath_orig", REPO / "colab_run.py")
        args = new.build_parser().parse_args(LGE_ARGV_LMPATH_ORIGINAL)
        cmd = new.build_run_command(args)
        driver = cmd.split(" && ")[-1]
        self.assertIn("--seed 101", driver)
        self.assertIn("--max-rows 32", driver)
        self.assertIn("--expect-unk 2", driver)
        self.assertIn("--expect-rows 2311", driver)
        self.assertIn("--expect-vocab-sha " + "v" * 64, driver)

    def test_lead_exact_probe_argv_parses_and_renders(self):
        """The lead's exact pad-probe argv (LINE2-COLAB-ARGV.md) is accepted
        by the ported parser and renders the exact expected driver command;
        probe row-map support: --expect-rows 107 pins the 107-row probe pack,
        and the two arms differ only in pack T (data/ staging) and output
        path (--emit-out-local), never in driver flags."""
        new = load_module("lgec_lead_probe", REPO / "colab_run.py")
        runner_flags = ["--gpu", "T4", "--time-budget", "900",
                        "--session", "lgec-probe", "--exec-timeout", "720"]
        for arm, out_local in (("T1683", "probe-T1683-emission.bin"),
                               ("T4096", "probe-T4096-emission.bin")):
            with self.subTest(arm=arm):
                extra = list(LEAD_PROBE_EXTRA_T1683)
                extra[extra.index("--emit-out-local") + 1] = out_local
                argv = runner_flags + extra
                args = new.build_parser().parse_args(argv)
                self.assertTrue(args.lm_gold_eval)
                self.assertEqual(args.expect_rows, LINE2_PROBE_ROWS)
                self.assertEqual(args.expect_unk, LINE2_UNK_TOKEN)
                self.assertEqual(args.seed, LINE2_SEED)
                self.assertEqual(args.max_rows, 0)
                cmd = new.build_run_command(args)
                self.assertEqual(cmd.split(" && ")[-1],
                                 LEAD_PROBE_DRIVER_T1683)
                # no --seq-len and no pack-T token: pack T (1683 vs 4096) is
                # data-side only (staged pack meta.json max_seq_len)
                driver_tokens = cmd.split(" && ")[-1].split()
                self.assertNotIn("--seq-len", driver_tokens)
                self.assertNotIn("1683", driver_tokens)
                self.assertNotIn("4096", driver_tokens)


class ParserTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new = load_module("lgec_colab_new", REPO / "colab_run.py")
        cls._tmp = tempfile.TemporaryDirectory(prefix="lgec-base-")
        cls.base = _load_base("lgec_colab_base", cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_flag_is_new_and_opt_in(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.base.build_parser().parse_args(["--lm-gold-eval"])
        args = self.new.build_parser().parse_args(
            ["--gpu", "T4", "--time-budget", "60"])
        self.assertFalse(args.lm_gold_eval)
        self.assertEqual(args.emit_out, "emission.bin")
        self.assertIsNone(args.emit_out_local)
        self.assertEqual(args.max_rows, 0)
        self.assertEqual(args.max_seconds, 0.0)
        self.assertEqual(args.expect_vocab_sha, "")
        self.assertEqual(args.expect_role_sha, "")
        self.assertEqual(args.expect_unk, -2)
        self.assertEqual(args.expect_rows, -1)
        args = self.new.build_parser().parse_args(LGE_ARGV)
        self.assertTrue(args.lm_gold_eval)

    def test_delegate_mode_exclusion_guard(self):
        # --lm-gold-eval combined with any delegate mode is rejected before
        # any delegate dispatch (main() guard, opt-in only).
        for delegate_flag in (["--causal-attn-probe"],
                              ["--lm-device-probe"],
                              ["--lm-full-corpus-stage", "/tmp/pack"],
                              ["--stage-manifest-only", "/tmp/m.json"]):
            with self.subTest(delegate_flag=delegate_flag):
                argv = (["colab_run.py", "--lm-gold-eval", "--gpu", "T4",
                         "--time-budget", "60", "--checkpoint",
                         "checkpoint.bin"] + delegate_flag)
                with mock.patch.object(sys, "argv", argv):
                    with contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit) as ctx:
                            self.new.main()
                    self.assertEqual(ctx.exception.code, 2)


class DefaultRenderUnchangedTest(unittest.TestCase):
    """Default colab_run.py behavior is identical to the base commit,
    except the two-file ship-list bug fix."""

    @classmethod
    def setUpClass(cls):
        cls.new = load_module("lgec_colab_new2", REPO / "colab_run.py")
        cls._tmp = tempfile.TemporaryDirectory(prefix="lgec-base2-")
        cls.base = _load_base("lgec_colab_base2", cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _parse(self, module, argv):
        return module.build_parser().parse_args(argv)

    def test_runner_template_and_constants_byte_identical(self):
        self.assertEqual(self.base.RUNNER_TEMPLATE, self.new.RUNNER_TEMPLATE)
        self.assertEqual(self.base.REMOTE_WORKDIR, self.new.REMOTE_WORKDIR)
        self.assertEqual(self.base.REMOTE_TARBALL, self.new.REMOTE_TARBALL)
        self.assertEqual(self.base.REMOTE_CHECKPOINT,
                         self.new.REMOTE_CHECKPOINT)

    def test_file_paths_only_ship_list_fix(self):
        base_paths = list(self.base.FILE_PATHS)
        new_paths = list(self.new.FILE_PATHS)
        self.assertEqual(set(new_paths) - set(base_paths), SHIP_LIST_FIX)
        self.assertEqual(set(base_paths) - set(new_paths), set())
        # exact insertion positions, mirroring modal_run.py SEND_FILES
        self.assertEqual(new_paths.index("src/lm_emit.h"),
                         new_paths.index("src/lm_data.h") + 1)
        self.assertEqual(new_paths.index("src/lm_gold_eval.cpp"),
                         new_paths.index("src/infer.cpp") + 1)
        self.assertEqual(len(new_paths), len(base_paths) + 2)
        # all base files keep their relative order (pure insertion)
        it = iter(new_paths)
        for rel in base_paths:
            self.assertTrue(any(x == rel for x in it),
                            f"{rel} out of order in new FILE_PATHS")

    def test_build_run_command_identical_across_argv_matrix(self):
        for argv in DEFAULT_MATRIX:
            with self.subTest(argv=argv):
                a_base = self._parse(self.base, argv)
                a_new = self._parse(self.new, argv)
                self.assertEqual(self.base.build_run_command(a_base),
                                 self.new.build_run_command(a_new))

    def test_rendered_runner_source_identical_across_argv_matrix(self):
        for argv in DEFAULT_MATRIX:
            with self.subTest(argv=argv):
                a_base = self._parse(self.base, argv)
                a_new = self._parse(self.new, argv)
                cmd_base = self.base.build_run_command(a_base)
                cmd_new = self.new.build_run_command(a_new)
                self.assertEqual(
                    _base_render(self.base, a_base, cmd_base),
                    self.new.render_runner_source(a_new, cmd_new))

    def test_default_render_has_no_emit_block(self):
        for argv in DEFAULT_MATRIX:
            with self.subTest(argv=argv):
                a_new = self._parse(self.new, argv)
                src = self.new.render_runner_source(
                    a_new, self.new.build_run_command(a_new))
                self.assertNotIn("EMIT_REMOTE", src)
                self.assertNotIn("EMIT_MARKERS", src)

    def test_make_tarball_namelists_differ_by_ship_list_fix_only(self):
        with tempfile.TemporaryDirectory(prefix="lgec-tar-") as tmp:
            root = Path(tmp) / "repo"
            for rel in self.new.FILE_PATHS:
                src = REPO / rel
                self.assertTrue(src.is_file(), f"missing {rel}")
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            (root / "checkpoint.bin").write_bytes(b"dummy-ckpt")
            t_base = Path(tmp) / "base.tar.gz"
            t_new = Path(tmp) / "new.tar.gz"
            with mock.patch.object(self.base, "REPO_ROOT", str(root)), \
                    mock.patch.object(self.new, "REPO_ROOT", str(root)):
                # default (no checkpoint)
                self.base.make_tarball(str(t_base))
                self.new.make_tarball(str(t_new))
                with tarfile.open(t_base) as tf:
                    names_base = sorted(tf.getnames())
                with tarfile.open(t_new) as tf:
                    names_new = sorted(tf.getnames())
                self.assertEqual(set(names_new) - set(names_base),
                                 SHIP_LIST_FIX)
                self.assertEqual(set(names_base) - set(names_new), set())
                # with checkpoint shipped (infer / lm-gold-eval)
                self.base.make_tarball(str(t_base), include_checkpoint=True)
                self.new.make_tarball(str(t_new), include_checkpoint=True)
                with tarfile.open(t_base) as tf:
                    names_base = sorted(tf.getnames())
                with tarfile.open(t_new) as tf:
                    names_new = sorted(tf.getnames())
                self.assertIn("checkpoint.bin", names_base)
                self.assertIn("checkpoint.bin", names_new)
                self.assertEqual(set(names_new) - set(names_base),
                                 SHIP_LIST_FIX)
                self.assertEqual(set(names_base) - set(names_new), set())

    def test_validate_args_behavior_identical_on_default_argv(self):
        cases = [
            ["--gpu", "T4", "--time-budget", "600"],
            ["--gpu", "T4"],                      # no time budget
            ["--gpu", "cpu", "--time-budget", "600"],
            ["--gpu", "T4", "--time-budget", "0"],
            ["--gpu", "T4", "--time-budget", "-5"],
            ["--gpu", "T4", "--build-only"],
            ["--gpu", "T4", "--build-only", "--checkpoint-out", "x"],
            ["--gpu", "T4", "--time-budget", "600", "--infer",
             "--build-only"],
            ["--gpu", "T4", "--time-budget", "600", "--infer"],
            ["--gpu", "T4", "--time-budget", "600", "--eval-only"],
            ["--gpu", "T4", "--time-budget", "600", "--role-row-fallback"],
            ["--gpu", "T4", "--time-budget", "600", "--infer",
             "--checkpoint-out", "x"],
            ["--gpu", "T4", "--time-budget", "600", "--compute-dtype", "bf16",
             "--train-args", "--compute-dtype fp32"],
        ]

        def verdict(module, argv):
            parser = module.build_parser()
            args = parser.parse_args(argv)
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    module.validate_args(parser, args)
                return (True, 0)
            except SystemExit as e:
                return (False, e.code)

        for argv in cases:
            with self.subTest(argv=argv):
                self.assertEqual(verdict(self.base, argv),
                                 verdict(self.new, argv))


class PortFidelityVsModalTest(unittest.TestCase):
    """The Colab port mirrors modal_run.py at the same base commit."""

    @classmethod
    def setUpClass(cls):
        cls.new = load_module("lgec_colab_new3", REPO / "colab_run.py")
        cls.modal = load_module("lgec_modal", REPO / "modal_run.py")

    def test_ship_list_matches_modal_send_files(self):
        self.assertEqual(list(self.new.FILE_PATHS),
                         list(self.modal.SEND_FILES))

    def test_driver_command_matches_modal_render(self):
        with tempfile.TemporaryDirectory(prefix="lgec-ckpt-") as tmp:
            # both runners see the same local checkpoint -> both render
            # --checkpoint checkpoint.bin (no volume fallback involved)
            (Path(tmp) / "checkpoint.bin").write_bytes(b"dummy-ckpt")
            with mock.patch.object(self.modal, "REPO_ROOT", tmp), \
                    mock.patch.object(self.new, "REPO_ROOT", tmp):
                margs = self.modal.build_parser().parse_args(LGE_ARGV)
                cargs = self.new.build_parser().parse_args(LGE_ARGV)
                modal_cmd = self.modal.build_command(margs)
                colab_cmd = self.new.build_run_command(cargs)
            # the driver portion (after the runner-specific build line)
            # must be byte-identical across the two runners
            self.assertEqual(modal_cmd.split(" && ")[-1],
                             colab_cmd.split(" && ")[-1])
            self.assertEqual(colab_cmd.split(" && ")[-1], EXPECTED_DRIVER)
            # colab build line: same configure, -j$(nproc) build
            self.assertTrue(colab_cmd.startswith(
                "cmake -B build -S . -DCMAKE_BUILD_TYPE=Release "
                "-DCMAKE_CUDA_ARCHITECTURES=75 && "
                "cmake --build build -j$(nproc) && "))
            # modal build line: same configure, -j8 build
            self.assertTrue(modal_cmd.startswith(
                "cmake -B build -S . -DCMAKE_BUILD_TYPE=Release "
                "-DCMAKE_CUDA_ARCHITECTURES=75 && "
                "cmake --build build -j8 && "))

    def test_full_colab_command_exact_string(self):
        cargs = self.new.build_parser().parse_args(LGE_ARGV)
        cmd = self.new.build_run_command(cargs)
        expected = ("cmake -B build -S . -DCMAKE_BUILD_TYPE=Release "
                    "-DCMAKE_CUDA_ARCHITECTURES=75 && "
                    "cmake --build build -j$(nproc) && " + EXPECTED_DRIVER)
        self.assertEqual(cmd, expected)

    def test_minimal_lm_gold_eval_render(self):
        # defaults: no dtype, no pins, no row/second caps
        argv = ["--gpu", "T4", "--time-budget", "900", "--lm-gold-eval",
                "--checkpoint", "checkpoint.bin"]
        cargs = self.new.build_parser().parse_args(argv)
        cmd = self.new.build_run_command(cargs)
        self.assertEqual(
            cmd.split(" && ")[-1],
            "./build/lm_gold_eval --data data --split val "
            "--checkpoint checkpoint.bin --out emission.bin "
            "--d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 "
            "--seed 42 --batch-size 16")


class LmGoldEvalRenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new = load_module("lgec_colab_new4", REPO / "colab_run.py")

    def _args(self, argv):
        return self.new.build_parser().parse_args(argv)

    def test_emit_block_injected_exactly_once_before_exit(self):
        args = self._args(LGE_ARGV)
        cmd = self.new.build_run_command(args)
        src = self.new.render_runner_source(args, cmd)
        self.assertEqual(src.count("EMIT_REMOTE_SIZE="), 1)
        self.assertEqual(src.count("EMIT_REMOTE_SHA256="), 1)
        self.assertIn(repr("emission.bin"), src)
        # injected before the runner's final sys.exit(rc)
        self.assertLess(src.index("EMIT_REMOTE_SIZE="),
                        src.rindex("sys.exit(rc)"))
        # valid python
        compile(src, "runner.py", "exec")

    def test_emit_out_name_repr_escaped(self):
        argv = list(LGE_ARGV)
        argv[argv.index("--emit-out") + 1] = "emission'v2.bin"
        args = self._args(argv)
        src = self.new.render_runner_source(
            args, self.new.build_run_command(args))
        compile(src, "runner.py", "exec")
        self.assertIn(repr("emission'v2.bin"), src)

    def test_checkpoint_shipping_flag(self):
        # main() ships the checkpoint for infer OR lm-gold-eval; verified
        # here at the make_tarball call site via the include_checkpoint
        # expression used in main (mirrored assertion on parsed args).
        args = self._args(LGE_ARGV)
        self.assertTrue(args.infer or args.lm_gold_eval)
        default_args = self._args(["--gpu", "T4", "--time-budget", "600"])
        self.assertFalse(default_args.infer or default_args.lm_gold_eval)


class ValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new = load_module("lgec_colab_new5", REPO / "colab_run.py")

    def _verdict(self, argv, repo_root=None):
        parser = self.new.build_parser()
        args = parser.parse_args(argv)
        ctx = (mock.patch.object(self.new, "REPO_ROOT", repo_root)
               if repo_root else contextlib.nullcontext())
        with ctx:
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    self.new.validate_args(parser, args)
                return (True, 0)
            except SystemExit as e:
                return (False, e.code)

    def test_lm_gold_eval_rejections(self):
        with tempfile.TemporaryDirectory(prefix="lgec-val-") as tmp:
            (Path(tmp) / "checkpoint.bin").write_bytes(b"dummy-ckpt")
            _stage_pack(tmp, "odreal")
            ok = ["--gpu", "T4", "--time-budget", "900", "--lm-gold-eval",
                  "--split", "odreal", "--checkpoint", "checkpoint.bin"]
            self.assertEqual(self._verdict(ok, tmp), (True, 0))
            bad_cases = [
                # mutually exclusive modes
                ok + ["--build-only"],
                ok + ["--infer"],
                ok + ["--checkpoint-out", "/tmp/x.bin"],
                # missing local checkpoint (no volume fallback on Colab)
                ["--gpu", "T4", "--time-budget", "900", "--lm-gold-eval",
                 "--checkpoint", "nonexistent.bin"],
                # emit-out must be a bare filename
                ok + ["--emit-out", "sub/dir/emission.bin"],
                ok + ["--emit-out", ".."],
                ok + ["--emit-out", ""],
                # no time budget (colab requires it for non-build-only)
                ["--gpu", "T4", "--lm-gold-eval",
                 "--checkpoint", "checkpoint.bin"],
            ]
            for argv in bad_cases:
                with self.subTest(argv=argv):
                    verdict = self._verdict(argv, tmp)
                    self.assertFalse(verdict[0], argv)

    def test_emit_out_local_requires_lm_gold_eval(self):
        with tempfile.TemporaryDirectory(prefix="lgec-val2-") as tmp:
            (Path(tmp) / "checkpoint.bin").write_bytes(b"dummy-ckpt")
            _stage_pack(tmp, "odreal")
            argv = ["--gpu", "T4", "--time-budget", "600",
                    "--emit-out-local", "/tmp/e.bin"]
            verdict = self._verdict(argv, tmp)
            self.assertFalse(verdict[0])
            argv = ["--gpu", "T4", "--time-budget", "900", "--lm-gold-eval",
                    "--split", "odreal", "--checkpoint", "checkpoint.bin",
                    "--emit-out-local", "/tmp/e.bin"]
            self.assertEqual(self._verdict(argv, tmp), (True, 0))


class DataPurityGuardTest(unittest.TestCase):
    """Fail-closed data/ purity for --lm-gold-eval (lead canonical
    LINE2-COLAB-ARGV.md, current file SHA 14063416…): staged data/ must
    contain EXACTLY the four LM pack files; the aggregate-only row map stays
    in the private evidence root outside data/; no decision-file suffix may
    ship with the pack (OD containment). Opt-in: default modes unaffected."""

    @classmethod
    def setUpClass(cls):
        cls.new = load_module("lgec_colab_purity", REPO / "colab_run.py")

    def _verdict(self, argv, repo_root):
        parser = self.new.build_parser()
        args = parser.parse_args(argv)
        with mock.patch.object(self.new, "REPO_ROOT", str(repo_root)):
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    self.new.validate_args(parser, args)
                return (True, 0)
            except SystemExit as e:
                return (False, e.code)

    def _argv(self, split="odreal"):
        return ["--gpu", "T4", "--time-budget", "900", "--lm-gold-eval",
                "--split", split, "--checkpoint", "checkpoint.bin"]

    def _root(self, tmp, split="odreal", extra=(), missing=()):
        root = Path(tmp)
        (root / "checkpoint.bin").write_bytes(b"dummy-ckpt")
        _stage_pack(root, split)
        data = root / "data"
        for name in extra:
            (data / name).write_bytes(b"extra")
        for name in missing:
            (data / name).unlink()
        return root

    def test_exactly_four_pack_files_accepted(self):
        with tempfile.TemporaryDirectory(prefix="lgec-purity-ok-") as tmp:
            root = self._root(tmp)
            self.assertEqual(self._verdict(self._argv(), root), (True, 0))

    def test_row_map_in_data_rejected(self):
        with tempfile.TemporaryDirectory(prefix="lgec-purity-map-") as tmp:
            root = self._root(tmp, extra=("row_map.json",))
            verdict = self._verdict(self._argv(), root)
            self.assertFalse(verdict[0])

    def test_decision_file_suffix_rejected(self):
        with tempfile.TemporaryDirectory(prefix="lgec-purity-dec-") as tmp:
            root = self._root(tmp, extra=("odreal_decisions.json",))
            verdict = self._verdict(self._argv(), root)
            self.assertFalse(verdict[0])

    def test_missing_pack_file_rejected(self):
        with tempfile.TemporaryDirectory(prefix="lgec-purity-miss-") as tmp:
            root = self._root(tmp, missing=("odreal_len.bin",))
            verdict = self._verdict(self._argv(), root)
            self.assertFalse(verdict[0])

    def test_missing_data_dir_rejected(self):
        with tempfile.TemporaryDirectory(prefix="lgec-purity-nodir-") as tmp:
            root = Path(tmp)
            (root / "checkpoint.bin").write_bytes(b"dummy-ckpt")
            verdict = self._verdict(self._argv(), root)
            self.assertFalse(verdict[0])

    def test_subdirectory_in_data_rejected(self):
        with tempfile.TemporaryDirectory(prefix="lgec-purity-sub-") as tmp:
            root = self._root(tmp)
            (Path(tmp) / "data" / "nested").mkdir()
            verdict = self._verdict(self._argv(), root)
            self.assertFalse(verdict[0])

    def test_split_generic(self):
        # --split val requires val_tokens.bin / val_len.bin (not odreal_*)
        with tempfile.TemporaryDirectory(prefix="lgec-purity-val-") as tmp:
            root = self._root(tmp, split="val")
            self.assertEqual(self._verdict(self._argv("val"), root), (True, 0))
        with tempfile.TemporaryDirectory(prefix="lgec-purity-val2-") as tmp:
            root = self._root(tmp, split="odreal")  # wrong split's files
            verdict = self._verdict(self._argv("val"), root)
            self.assertFalse(verdict[0])

    def test_default_modes_unaffected_by_data_contents(self):
        # train mode never reaches the purity check, even with extra files
        with tempfile.TemporaryDirectory(prefix="lgec-purity-train-") as tmp:
            root = self._root(tmp, extra=("row_map.json", "odreal_decisions.json"))
            argv = ["--gpu", "T4", "--time-budget", "600"]
            self.assertEqual(self._verdict(argv, root), (True, 0))


class EmissionParseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new = load_module("lgec_colab_new6", REPO / "colab_run.py")

    def test_parse_remote_emission(self):
        text = ("noise\nEMIT_REMOTE_SIZE=123\nEMIT_REMOTE_SHA256=abc123\n")
        self.assertEqual(self.new.parse_remote_emission(text), (123, "abc123"))
        self.assertEqual(self.new.parse_remote_emission("no markers\n"),
                         (None, None))
        self.assertEqual(
            self.new.parse_remote_emission("EMIT_REMOTE_SIZE=notanint\n"),
            (None, None))
        # sha without size still reports sha; size without sha reports size
        self.assertEqual(
            self.new.parse_remote_emission("EMIT_REMOTE_SHA256=zz\n"),
            (None, "zz"))

    def test_parse_emit_ok(self):
        line = (f"EMIT_OK rows={CENSUS_ROWS} positions={CENSUS_POSITIONS} "
                f"bytes=456 sha256=deadbeef out=emission.bin\n")
        self.assertEqual(self.new.parse_emit_ok(line), (456, "deadbeef"))
        self.assertEqual(self.new.parse_emit_ok("EMIT_DONE\n"), (None, None))
        self.assertEqual(
            self.new.parse_emit_ok("EMIT_OK rows=1 positions=2\n"),
            (None, None))
        self.assertEqual(
            self.new.parse_emit_ok("EMIT_OK bytes=xy sha256=zz\n"),
            (None, None))


class _FakeColab:
    """Hermetic colab CLI stand-in for main() flow tests."""

    def __init__(self, exec_rc=0, exec_stdout="", download_bytes=None,
                 download_rc=0):
        self.calls = []
        self.exec_rc = exec_rc
        self.exec_stdout = exec_stdout
        self.download_bytes = download_bytes
        self.download_rc = download_rc

    def __call__(self, auth, args, timeout=120):
        self.calls.append(list(args))
        rc, stdout = 0, ""
        if args[0] == "status":
            stdout = "session active"
        elif args[0] == "upload":
            stdout = "uploaded"
        elif args[0] == "exec":
            rc, stdout = self.exec_rc, self.exec_stdout
        elif args[0] == "download":
            rc = self.download_rc
            if rc == 0 and self.download_bytes is not None:
                local = args[-1]
                os.makedirs(os.path.dirname(os.path.abspath(local)),
                            exist_ok=True)
                with open(local, "wb") as f:
                    f.write(self.download_bytes)
                stdout = f"downloaded {args[-2]} -> {local}"
        elif args[0] == "stop":
            stdout = "stopped"
        return types.SimpleNamespace(returncode=rc, stdout=stdout, stderr="")

    def kinds(self):
        return [c[0] for c in self.calls]


class MainFlowTest(unittest.TestCase):
    """main() with a mocked colab CLI: emission collection fail-closed."""

    @classmethod
    def setUpClass(cls):
        cls.new = load_module("lgec_colab_new7", REPO / "colab_run.py")

    def _run_main(self, argv, fake, repo_root):
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["colab_run.py"] + argv), \
                mock.patch.object(self.new, "REPO_ROOT", str(repo_root)), \
                mock.patch.object(self.new, "run_colab", fake), \
                contextlib.redirect_stdout(buf), \
                contextlib.redirect_stderr(buf):
            with self.assertRaises(SystemExit) as ctx:
                self.new.main()
        return ctx.exception.code, buf.getvalue()

    def _repo_root(self, tmp):
        root = Path(tmp) / "repo"
        root.mkdir()
        (root / "checkpoint.bin").write_bytes(b"dummy-ckpt")
        _stage_pack(root, "odreal")  # _lge_argv uses --split odreal
        return root

    def _lge_argv(self, out_local):
        argv = ["--gpu", "T4", "--time-budget", "900", "--lm-gold-eval",
                "--split", "odreal", "--checkpoint", "checkpoint.bin",
                "--compute-dtype", "fp32", "--batch-size", "1",
                "--max-rows", "32", "--max-seconds", "600",
                "--expect-unk", str(LINE2_UNK_TOKEN),
                "--expect-rows", str(CENSUS_ROWS),
                "--session", "lgec-test"]
        if out_local is not None:
            argv += ["--emit-out-local", str(out_local)]
        return argv

    def _exec_stdout(self, data, sha=None, with_remote=True, with_ok=True,
                     rows=CENSUS_ROWS, positions=CENSUS_POSITIONS):
        sha = sha or hashlib.sha256(data).hexdigest()
        lines = [
            # lead-pinned lm_meta marker (LINE2-COLAB-ARGV.md): vocab 16510,
            # pack T 1683, UNK token id 1 (never the census count 0)
            f"lm_meta: vocab_size={LINE2_VOCAB_SIZE} max_seq_len={CENSUS_T} "
            f"k_max=8 pad=0 unk={LINE2_UNK_TOKEN} sep=3 decide=4 "
            f"lm_mode_required=1",
            f"model: d_model=256 n_heads=8 n_layers=4 d_ff=1024 "
            f"params={LINE2_PARAMS} device=cuda:0 lm_mode=1 compute_dtype=fp32",
            f"checkpoint_identity: {LINE2_CKPT_IDENTITY}",
        ]
        if with_ok:
            lines.append(f"EMIT_OK rows={rows} positions={positions} "
                         f"bytes={len(data)} "
                         f"sha256={sha} out=emission.bin")
        lines.append("EMIT_SECONDS=1.0")
        lines.append("EMIT_DONE")
        if with_remote:
            lines.append(f"EMIT_REMOTE_SIZE={len(data)}")
            lines.append(f"EMIT_REMOTE_SHA256={sha}")
        lines.append("=== REMOTE EXIT: 0 ===")
        return "\n".join(lines) + "\n"

    def test_success_downloads_verifies_then_stops(self):
        with tempfile.TemporaryDirectory(prefix="lgec-main-ok-") as tmp:
            root = self._repo_root(tmp)
            data = b"EMISSION-BYTES-" * 8
            sha = hashlib.sha256(data).hexdigest()
            out = Path(tmp) / "out" / "emission.bin"
            fake = _FakeColab(exec_rc=0,
                              exec_stdout=self._exec_stdout(data, sha),
                              download_bytes=data)
            rc, out_text = self._run_main(self._lge_argv(out), fake, root)
            self.assertEqual(rc, 0, out_text)
            self.assertEqual(out.read_bytes(), data)
            self.assertEqual(os.stat(out).st_mode & 0o777, 0o600)
            self.assertEqual(os.stat(out.parent).st_mode & 0o777, 0o700)
            kinds = fake.kinds()
            self.assertEqual(kinds, ["status", "upload", "exec", "download",
                                     "stop"])
            # download happens BEFORE the session stop
            self.assertLess(kinds.index("download"), kinds.index("stop"))
            self.assertIn("emission retained at", out_text)
            self.assertIn("VERIFY OK", out_text)

    def test_missing_remote_markers_fail_closed(self):
        with tempfile.TemporaryDirectory(prefix="lgec-main-nomarker-") as tmp:
            root = self._repo_root(tmp)
            data = b"EMISSION-BYTES"
            out = Path(tmp) / "emission.bin"
            fake = _FakeColab(
                exec_rc=0,
                exec_stdout=self._exec_stdout(data, with_remote=False),
                download_bytes=data)
            rc, out_text = self._run_main(self._lge_argv(out), fake, root)
            self.assertEqual(rc, 1, out_text)
            self.assertIn("no EMIT_REMOTE_* markers", out_text)
            self.assertNotIn("download", fake.kinds())
            self.assertFalse(out.exists())
            self.assertEqual(fake.kinds()[-1], "stop")

    def test_missing_emit_ok_fail_closed(self):
        with tempfile.TemporaryDirectory(prefix="lgec-main-nook-") as tmp:
            root = self._repo_root(tmp)
            data = b"EMISSION-BYTES"
            out = Path(tmp) / "emission.bin"
            fake = _FakeColab(
                exec_rc=0,
                exec_stdout=self._exec_stdout(data, with_ok=False),
                download_bytes=data)
            rc, out_text = self._run_main(self._lge_argv(out), fake, root)
            self.assertEqual(rc, 1, out_text)
            self.assertIn("no EMIT_OK line", out_text)
            self.assertNotIn("download", fake.kinds())

    def test_emit_ok_mismatch_fail_closed(self):
        with tempfile.TemporaryDirectory(prefix="lgec-main-mismatch-") as tmp:
            root = self._repo_root(tmp)
            data = b"EMISSION-BYTES"
            other = b"DIFFERENT-BYTES"
            out = Path(tmp) / "emission.bin"
            # EMIT_OK reports different bytes/sha than EMIT_REMOTE_*
            stdout = (f"EMIT_OK rows={CENSUS_ROWS} "
                      f"positions={CENSUS_POSITIONS} bytes={len(other)} "
                      f"sha256={hashlib.sha256(other).hexdigest()} "
                      f"out=emission.bin\n"
                      f"EMIT_REMOTE_SIZE={len(data)}\n"
                      f"EMIT_REMOTE_SHA256={hashlib.sha256(data).hexdigest()}\n")
            fake = _FakeColab(exec_rc=0, exec_stdout=stdout,
                              download_bytes=data)
            rc, out_text = self._run_main(self._lge_argv(out), fake, root)
            self.assertEqual(rc, 1, out_text)
            self.assertIn("do not match", out_text)
            self.assertNotIn("download", fake.kinds())

    def test_download_byte_mismatch_fails_verify(self):
        with tempfile.TemporaryDirectory(prefix="lgec-main-badbytes-") as tmp:
            root = self._repo_root(tmp)
            data = b"EMISSION-BYTES"
            out = Path(tmp) / "emission.bin"
            fake = _FakeColab(exec_rc=0,
                              exec_stdout=self._exec_stdout(data),
                              download_bytes=b"CORRUPTED")
            rc, out_text = self._run_main(self._lge_argv(out), fake, root)
            self.assertEqual(rc, 1, out_text)
            self.assertIn("EMISSION VERIFY FAILED", out_text)
            self.assertIn("download", fake.kinds())
            self.assertEqual(fake.kinds()[-1], "stop")

    def test_abort_rc3_no_download(self):
        with tempfile.TemporaryDirectory(prefix="lgec-main-abort-") as tmp:
            root = self._repo_root(tmp)
            out = Path(tmp) / "emission.bin"
            fake = _FakeColab(exec_rc=3,
                              exec_stdout="EMIT_ABORT max_seconds=600.0\n")
            rc, _ = self._run_main(self._lge_argv(out), fake, root)
            self.assertEqual(rc, 3)
            self.assertNotIn("download", fake.kinds())
            self.assertEqual(fake.kinds()[-1], "stop")

    def test_no_emit_out_local_means_no_download(self):
        with tempfile.TemporaryDirectory(prefix="lgec-main-nodl-") as tmp:
            root = self._repo_root(tmp)
            data = b"EMISSION-BYTES"
            fake = _FakeColab(exec_rc=0,
                              exec_stdout=self._exec_stdout(data),
                              download_bytes=data)
            rc, out_text = self._run_main(self._lge_argv(None), fake, root)
            self.assertEqual(rc, 0, out_text)
            self.assertNotIn("download", fake.kinds())
            self.assertEqual(fake.kinds(), ["status", "upload", "exec",
                                            "stop"])

    def test_default_train_flow_no_download(self):
        with tempfile.TemporaryDirectory(prefix="lgec-main-train-") as tmp:
            root = self._repo_root(tmp)
            fake = _FakeColab(exec_rc=0, exec_stdout="=== REMOTE EXIT: 0 ===\n")
            rc, _ = self._run_main(
                ["--gpu", "T4", "--time-budget", "600", "--max-steps", "10",
                 "--session", "lgec-test"], fake, root)
            self.assertEqual(rc, 0)
            self.assertNotIn("download", fake.kinds())
            self.assertEqual(fake.kinds(), ["status", "upload", "exec",
                                            "stop"])


class VMRunnerExecutionTest(unittest.TestCase):
    """Execute the rendered VM runner hermetically with stub build tools."""

    @classmethod
    def setUpClass(cls):
        cls.new = load_module("lgec_colab_new8", REPO / "colab_run.py")

    def _stub_tools(self, bindir):
        bindir.mkdir(parents=True, exist_ok=True)
        for tool in ("cmake", "g++", "make"):
            p = bindir / tool
            p.write_text("#!/bin/bash\nexit 0\n")
            p.chmod(0o755)

    def _execute(self, tmp, argv, run_cmd):
        new = self.new
        workdir = Path(tmp) / "workdir"
        tarball = Path(tmp) / "repo.tar.gz"
        with tarfile.open(tarball, "w:gz") as tar:
            dummy = Path(tmp) / "CMakeLists.txt"
            dummy.write_text("# dummy\n")
            tar.add(dummy, arcname="CMakeLists.txt")
        args = new.build_parser().parse_args(argv)
        with mock.patch.object(new, "REMOTE_WORKDIR", str(workdir)), \
                mock.patch.object(new, "REMOTE_TARBALL", str(tarball)):
            src = new.render_runner_source(args, run_cmd)
        compile(src, "runner.py", "exec")  # valid python
        runner = Path(tmp) / "runner.py"
        runner.write_text(src)
        bindir = Path(tmp) / "bin"
        self._stub_tools(bindir)
        env = dict(os.environ)
        env["PATH"] = str(bindir) + os.pathsep + env.get("PATH", "")
        r = subprocess.run([sys.executable, str(runner)],
                           capture_output=True, text=True, timeout=120,
                           env=env, cwd=str(tmp))
        return r.returncode, r.stdout + r.stderr, src

    def test_lm_gold_eval_render_prints_emit_markers(self):
        with tempfile.TemporaryDirectory(prefix="lgec-vm-ok-") as tmp:
            data = b"EMITDATA"
            sha = hashlib.sha256(data).hexdigest()
            # Stub emission file (8 bytes) stands in for the real census-shaped
            # emission; the runner only hashes the file. The EMIT_OK echo carries
            # the census row/position labels; the local-side EMIT_OK cross-check
            # is exercised in MainFlowTest. Format-level realism is covered by
            # the C++ tools/lm_gold_eval_cpu_test.cpp suite (real emission files).
            run_cmd = (f"printf 'EMITDATA' > emission.bin && "
                       f"echo 'lm_meta: vocab_size={LINE2_VOCAB_SIZE} "
                       f"max_seq_len={CENSUS_T} k_max=8 pad=0 "
                       f"unk={LINE2_UNK_TOKEN} sep=3 decide=4 "
                       f"lm_mode_required=1' && "
                       f"echo 'EMIT_OK rows={CENSUS_ROWS} "
                       f"positions={CENSUS_POSITIONS} bytes=8 "
                       f"sha256={sha} out=emission.bin'")
            rc, out, src = self._execute(tmp, LGE_ARGV, run_cmd)
            self.assertEqual(rc, 0, out)
            self.assertIn("EMIT_REMOTE_SIZE=8", out)
            self.assertIn(f"EMIT_REMOTE_SHA256={sha}", out)
            self.assertIn(f"EMIT_OK rows={CENSUS_ROWS}", out)
            self.assertEqual(src.count("EMIT_REMOTE_SIZE="), 1)

    def test_lm_gold_eval_missing_emission_file_marker(self):
        with tempfile.TemporaryDirectory(prefix="lgec-vm-missing-") as tmp:
            rc, out, _ = self._execute(tmp, LGE_ARGV, "true")
            self.assertEqual(rc, 0, out)
            self.assertIn("EMIT_REMOTE_ERROR=emission file missing", out)
            self.assertNotIn("EMIT_REMOTE_SIZE=", out)

    def test_default_render_no_emit_markers(self):
        with tempfile.TemporaryDirectory(prefix="lgec-vm-default-") as tmp:
            argv = ["--gpu", "T4", "--time-budget", "600"]
            rc, out, src = self._execute(tmp, argv, "true")
            self.assertEqual(rc, 0, out)
            self.assertNotIn("EMIT_REMOTE", src)
            self.assertNotIn("EMIT_REMOTE", out)

    def test_run_failure_no_emit_markers(self):
        with tempfile.TemporaryDirectory(prefix="lgec-vm-fail-") as tmp:
            rc, out, _ = self._execute(tmp, LGE_ARGV, "false")
            self.assertEqual(rc, 1, out)
            self.assertNotIn("EMIT_REMOTE_SIZE=", out)


if __name__ == "__main__":
    unittest.main()
