#!/usr/bin/env python3
"""Focused hermetic tests for the modal_run.py --a1-iterative infer forwarding
(seat pod-readout-derive, assignment private/lead-readout-colab-r3-v1/
RUNNER-FIX-ASSIGNMENT.md SHA 150ec156...).

Gates:
  - Default (flag absent) and explicit --a1-iterative 0 infer commands are
    byte-identical to the parent runner (edecf47, modal_run.py SHA
    3e1866d23abf5c002d22b25bc0a70d64090918fdaa30f37036774c315cfd1ffc).
  - R=3 (with --a1-pool) appears exactly once in the infer command.
  - Invalid values (1, 2, 4, -1, malformed) fail before app creation.
  - R=3 without --a1-pool fails closed.
  - Training mode rejects --a1-iterative; training command construction is
    unchanged.
  - Existing checkpoint identity requirements (--expect-checkpoint-sha256,
    --eval-only) remain intact.
  - colab_run.py is untouched (SHA-pinned).

Hermetic by construction: the runner module is loaded from a temp copy; no
provider, network, GPU, pool, or OD path is called. infer_checkpoint is
stubbed so no real checkpoint file is needed.

Run from the repo root:
    python3 tools/test_runner_a1_iterative.py -v
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

PARENT_MODAL_SHA = "3e1866d23abf5c002d22b25bc0a70d64090918fdaa30f37036774c315cfd1ffc"
PARENT_COLAB_SHA = "360c65468d59e8399237dd77676cc2df6f61f53b81f8944d1d1904c8a844e64f"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_parent_modal(tmp: Path):
    """Extract the parent (edecf47) modal_run.py via git archive for the
    byte-identity comparison."""
    arc = subprocess.run(
        ["git", "-C", str(REPO), "show",
         "edecf470de28bf82bbd6a19cb1d3480acd651f3d:modal_run.py"],
        capture_output=True, timeout=60)
    if arc.returncode != 0:
        raise RuntimeError(arc.stderr.decode())
    parent = tmp / "modal_run_parent.py"
    parent.write_bytes(arc.stdout)
    assert sha256_file(parent) == PARENT_MODAL_SHA, "parent modal_run.py SHA mismatch"
    return load_module("modal_parent", parent)


class RunnerA1IterativeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        shutil.copy(REPO / "modal_run.py", self.tmp / "modal_run.py")
        self.modal = load_module("modal_under_test", self.tmp / "modal_run.py")
        # Stub infer_checkpoint: no real checkpoint file needed.
        self._orig_infer_checkpoint = self.modal.infer_checkpoint
        self.modal.infer_checkpoint = lambda args: ("checkpoint.bin", None)
        self.parent = load_parent_modal(self.tmp)
        self.parent.infer_checkpoint = lambda args: ("checkpoint.bin", None)

    def tearDown(self):
        self.modal.infer_checkpoint = self._orig_infer_checkpoint
        self._tmp.cleanup()

    def expect_rejected(self, fn, *args):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                fn(*args)

    def infer_argv(self, *extra):
        return (["--gpu", "L4", "--time-budget", "600", "--infer",
                 "--split", "test", "--num-examples", "0", "--seq-len", "64"]
                + list(extra))

    def render(self, mod, argv):
        parser = mod.build_parser()
        args = parser.parse_args(argv)
        mod.validate_args(parser, args)
        return mod.build_command(args)

    # --- byte-identity vs parent -------------------------------------------
    def test_default_infer_command_byte_identical_to_parent(self):
        cmd_new = self.render(self.modal, self.infer_argv())
        cmd_parent = self.render(self.parent, self.infer_argv())
        self.assertEqual(cmd_new, cmd_parent,
                         "default infer command must be byte-identical to parent")
        self.assertNotIn("--a1-iterative", cmd_new)

    def test_explicit_zero_byte_identical_to_parent(self):
        cmd_new = self.render(self.modal, self.infer_argv("--a1-iterative", "0"))
        cmd_parent = self.render(self.parent, self.infer_argv())
        self.assertEqual(cmd_new, cmd_parent,
                         "explicit --a1-iterative 0 must be byte-identical to parent")
        self.assertNotIn("--a1-iterative", cmd_new)

    def test_default_with_a1_pool_byte_identical_to_parent(self):
        cmd_new = self.render(self.modal, self.infer_argv("--a1-pool"))
        cmd_parent = self.render(self.parent, self.infer_argv("--a1-pool"))
        self.assertEqual(cmd_new, cmd_parent)
        self.assertNotIn("--a1-iterative", cmd_new)

    def test_explicit_zero_with_a1_pool_byte_identical_to_parent(self):
        cmd_new = self.render(self.modal, self.infer_argv(
            "--a1-pool", "--a1-iterative", "0"))
        cmd_parent = self.render(self.parent, self.infer_argv("--a1-pool"))
        self.assertEqual(cmd_new, cmd_parent)
        self.assertNotIn("--a1-iterative", cmd_new)

    def test_default_with_temperature_and_probs_byte_identical(self):
        extra = ("--a1-pool", "--temperature", "0.7", "--probs-full")
        cmd_new = self.render(self.modal, self.infer_argv(*extra))
        cmd_parent = self.render(self.parent, self.infer_argv(*extra))
        self.assertEqual(cmd_new, cmd_parent)

    def test_training_command_byte_identical_to_parent(self):
        argv = ["--gpu", "L4", "--time-budget", "600", "--max-steps", "50",
                "--seed", "42"]
        cmd_new = self.render(self.modal, argv)
        cmd_parent = self.render(self.parent, argv)
        self.assertEqual(cmd_new, cmd_parent,
                         "training command construction must be unchanged")
        self.assertIn("./build/train", cmd_new)
        self.assertNotIn("--a1-iterative", cmd_new)

    def test_training_command_with_a1_pool_byte_identical(self):
        argv = ["--gpu", "L4", "--time-budget", "600", "--max-steps", "50",
                "--a1-pool"]
        cmd_new = self.render(self.modal, argv)
        cmd_parent = self.render(self.parent, argv)
        self.assertEqual(cmd_new, cmd_parent)

    # --- R=3 forwarding ------------------------------------------------------
    def test_r3_forwarded_exactly_once(self):
        cmd = self.render(self.modal, self.infer_argv(
            "--a1-pool", "--a1-iterative", "3"))
        self.assertIn("./build/infer", cmd)
        tokens = shlex.split(cmd.split("./build/infer ", 1)[1])
        self.assertEqual(tokens.count("--a1-iterative"), 1,
                         f"R=3 must appear exactly once: {tokens}")
        idx = tokens.index("--a1-iterative")
        self.assertEqual(tokens[idx + 1], "3")
        # Ordering: after --a1-pool, before --temperature/--probs-full.
        self.assertIn("--a1-pool", tokens)
        self.assertLess(tokens.index("--a1-pool"), idx)

    def test_r3_with_temperature_and_probs_full(self):
        cmd = self.render(self.modal, self.infer_argv(
            "--a1-pool", "--a1-iterative", "3",
            "--temperature", "0.7", "--probs-full"))
        tokens = shlex.split(cmd.split("./build/infer ", 1)[1])
        self.assertEqual(tokens.count("--a1-iterative"), 1)
        self.assertEqual(tokens.count("--temperature"), 1)
        self.assertEqual(tokens.count("--probs-full"), 1)
        self.assertEqual(tokens.count("--a1-pool"), 1)

    def test_r3_with_eval_only_and_checkpoint_sha(self):
        cmd = self.render(self.modal, self.infer_argv(
            "--a1-pool", "--a1-iterative", "3", "--eval-only",
            "--expect-checkpoint-sha256", "a" * 64))
        tokens = shlex.split(cmd.split("./build/infer ", 1)[1])
        self.assertEqual(tokens.count("--a1-iterative"), 1)
        self.assertIn("--eval-only", tokens)

    # --- fail-closed validation ----------------------------------------------
    def test_invalid_integer_values_rejected(self):
        for bad in ("1", "2", "4", "5", "-1", "-3", "30", "100"):
            with self.subTest(value=bad):
                parser = self.modal.build_parser()
                args = parser.parse_args(self.infer_argv(
                    "--a1-pool", "--a1-iterative", bad))
                self.expect_rejected(self.modal.validate_args, parser, args)

    def test_malformed_values_rejected_at_parse(self):
        # Non-integer tokens fail at argparse type=int conversion.
        # (Whitespace-padded integers like ' 3' are valid Python int() input
        # and parse to 3, which then passes through value validation.)
        for bad in ("abc", "3.5", "3.0", "", "0x3", "3;rm", "three", "3e0"):
            with self.subTest(value=bad):
                parser = self.modal.build_parser()
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        parser.parse_args(self.infer_argv(
                            "--a1-pool", "--a1-iterative", bad))

    def test_r3_without_a1_pool_rejected(self):
        parser = self.modal.build_parser()
        args = parser.parse_args(self.infer_argv("--a1-iterative", "3"))
        self.expect_rejected(self.modal.validate_args, parser, args)

    def test_training_mode_rejects_a1_iterative(self):
        for value in ("0", "3"):
            with self.subTest(value=value):
                parser = self.modal.build_parser()
                args = parser.parse_args(
                    ["--gpu", "L4", "--time-budget", "600", "--max-steps", "50",
                     "--a1-pool", "--a1-iterative", value])
                self.expect_rejected(self.modal.validate_args, parser, args)

    def test_build_only_rejects_a1_iterative(self):
        parser = self.modal.build_parser()
        args = parser.parse_args(["--gpu", "L4", "--build-only",
                                  "--time-budget", "600",
                                  "--a1-pool", "--a1-iterative", "3"])
        self.expect_rejected(self.modal.validate_args, parser, args)

    # --- checkpoint identity requirements intact ------------------------------
    def test_eval_only_still_requires_checkpoint_sha(self):
        parser = self.modal.build_parser()
        args = parser.parse_args(self.infer_argv(
            "--a1-pool", "--a1-iterative", "3", "--eval-only"))
        self.expect_rejected(self.modal.validate_args, parser, args)

    def test_expect_checkpoint_sha256_still_requires_infer(self):
        parser = self.modal.build_parser()
        args = parser.parse_args(["--gpu", "L4", "--time-budget", "600",
                                  "--max-steps", "50",
                                  "--expect-checkpoint-sha256", "a" * 64])
        self.expect_rejected(self.modal.validate_args, parser, args)

    def test_expect_checkpoint_sha256_format_still_enforced(self):
        parser = self.modal.build_parser()
        args = parser.parse_args(self.infer_argv(
            "--a1-pool", "--a1-iterative", "3", "--eval-only",
            "--expect-checkpoint-sha256", "NOTHEX"))
        self.expect_rejected(self.modal.validate_args, parser, args)

    def test_probs_full_eval_only_rejection_unchanged(self):
        parser = self.modal.build_parser()
        args = parser.parse_args(self.infer_argv(
            "--a1-pool", "--a1-iterative", "3", "--eval-only",
            "--expect-checkpoint-sha256", "a" * 64, "--probs-full"))
        self.expect_rejected(self.modal.validate_args, parser, args)

    def test_temperature_validation_unchanged(self):
        for bad in ("0", "-1", "inf", "nan", "abc"):
            with self.subTest(value=bad):
                parser = self.modal.build_parser()
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        args = parser.parse_args(self.infer_argv(
                            "--a1-pool", "--a1-iterative", "3",
                            "--temperature", bad))
                        self.modal.validate_args(parser, args)

    # --- colab_run.py untouched ------------------------------------------------
    def test_colab_run_untouched(self):
        self.assertEqual(sha256_file(REPO / "colab_run.py"), PARENT_COLAB_SHA,
                         "colab_run.py must not be modified by this assignment")

    # --- rendered app source compiles -------------------------------------------
    def test_rendered_app_source_compiles_with_r3(self):
        parser = self.modal.build_parser()
        args = parser.parse_args(self.infer_argv(
            "--a1-pool", "--a1-iterative", "3"))
        self.modal.validate_args(parser, args)
        cmd = self.modal.build_command(args)
        src = self.modal.render_app_source(args, cmd, "testtag", False)
        compile(src, "generated_modal_app.py", "exec")
        self.assertIn("--a1-iterative 3", src)

    def test_rendered_app_source_compiles_default(self):
        parser = self.modal.build_parser()
        args = parser.parse_args(self.infer_argv())
        self.modal.validate_args(parser, args)
        cmd = self.modal.build_command(args)
        src = self.modal.render_app_source(args, cmd, "testtag", False)
        compile(src, "generated_modal_app.py", "exec")
        self.assertNotIn("--a1-iterative", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
