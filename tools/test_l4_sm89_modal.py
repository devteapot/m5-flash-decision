#!/usr/bin/env python3
"""CPU tests for the isolated Modal L4 sm_89 probe variant."""
from __future__ import annotations

import argparse
import ast
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parent.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


modal_probe = load_module("l4_modal_under_test", REPO / "tools" / "l4_sm89_modal_run.py")


class ModalProbeTest(unittest.TestCase):
    def args(self, root: Path, budget: int = 1800):
        return argparse.Namespace(data_dir=root / "data", checkpoint=root / "ckpt.bin",
                                  budget=budget)

    def test_render_pins_provider_shape_budget_and_no_volume(self):
        with tempfile.TemporaryDirectory() as temp:
            args = self.args(Path(temp))
            build, infer = modal_probe.common.build_commands("val", 16, 42, True, True)
            source = modal_probe.render_app_source(
                args, "20261223-010203-abcdef12", build, infer,
                "a" * 40, "b" * 64, "c" * 64)
            compile(source, "<modal-test>", "exec")
            for fragment in ("PROVIDER = 'modal'", "GPU = 'L4'", "BUDGET = 1800",
                             "timeout=BUDGET", "modal_only_no_cross_provider_comparison",
                             "nvidia_smi_peak_mb", "infer_wall_seconds",
                             "allocation_hold: post_model_init_sigstop", "SIGSTOP",
                             "SIGCONT", "infer_timed_seconds_excluding_hold",
                             "stdbuf -oL -eL ./build/infer",
                             "-DCMAKE_CUDA_ARCHITECTURES=89", "--target infer",
                             "--eval-only", "--a1-pool"):
                self.assertIn(fragment, source)
            self.assertNotIn("modal.Volume", source)
            self.assertNotIn("./build/train", source)
            self.assertNotRegex(source, r"__[A-Z][A-Z_]+__")

    def test_image_identity_is_exact_digest_platform_and_apt_set(self):
        self.assertEqual(
            modal_probe.IMAGE_DIGEST,
            "sha256:14c54fad24b376ab78a70e1ef6595a2b7c8cdbf187e4f9b76de99a926fb62460")
        self.assertEqual(modal_probe.IMAGE_PLATFORM, "linux/amd64")
        self.assertEqual(modal_probe.IMAGE_APT_PACKAGES,
                         ("build-essential", "cmake", "binutils"))
        with tempfile.TemporaryDirectory() as temp:
            args = self.args(Path(temp), budget=600)
            build, infer = modal_probe.common.build_commands("val", 16, 123, True, True)
            source = modal_probe.render_app_source(
                args, "20261223-010203-abcdef12", build, infer,
                "a" * 40, "b" * 64, "c" * 64)
        self.assertIn(
            "modal.Image.from_registry('docker.io/nvidia/cuda@sha256:"
            "14c54fad24b376ab78a70e1ef6595a2b7c8cdbf187e4f9b76de99a926fb62460', "
            "add_python=\"3.11\", platform='linux/amd64')", source)
        self.assertIn(".apt_install(*('build-essential', 'cmake', 'binutils'))", source)
        self.assertNotIn("nvidia/cuda:12.4.0-devel-ubuntu22.04", source)

    def test_dry_run_never_calls_modal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            checkpoint = root / "ckpt.bin"
            checkpoint.write_bytes(b"x")
            head = "a" * 40
            argv = ["--data-dir", str(data), "--checkpoint", str(checkpoint),
                    "--expect-head", head, "--eval-only", "--budget", "30"]
            with mock.patch.object(modal_probe.common, "git_fingerprint",
                                   return_value=(head, False)), \
                 mock.patch.object(modal_probe.common, "validate_data_policy",
                                   return_value="synthetic-allocation-stress"), \
                 mock.patch.object(modal_probe.common, "sha256_file",
                                   side_effect=["b" * 64, "c" * 64]), \
                 mock.patch.object(modal_probe.common, "run_cpu_preflight"), \
                 mock.patch.object(modal_probe, "run_modal_app") as run_app:
                code = modal_probe.main(argv)
            self.assertEqual(code, 0)
            run_app.assert_not_called()

    def test_budget_above_cap_is_rejected_before_submission(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            checkpoint = root / "ckpt.bin"
            checkpoint.write_bytes(b"x")
            argv = ["--data-dir", str(data), "--checkpoint", str(checkpoint),
                    "--expect-head", "a" * 40, "--eval-only", "--budget", "1801"]
            with self.assertRaises(SystemExit):
                modal_probe.main(argv)

    def test_head_mismatch_is_rejected_before_submission(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            checkpoint = root / "ckpt.bin"
            checkpoint.write_bytes(b"x")
            argv = ["--data-dir", str(data), "--checkpoint", str(checkpoint),
                    "--expect-head", "a" * 40, "--eval-only"]
            with mock.patch.object(modal_probe.common, "git_fingerprint",
                                   return_value=("b" * 40, False)):
                with self.assertRaises(SystemExit):
                    modal_probe.main(argv)

    def test_execute_requires_a1_pool_before_git_or_modal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            checkpoint = root / "ckpt.bin"
            checkpoint.write_bytes(b"x")
            argv = ["--data-dir", str(data), "--checkpoint", str(checkpoint),
                    "--expect-head", "a" * 40, "--eval-only", "--execute"]
            with mock.patch.object(modal_probe.common, "git_fingerprint") as fingerprint:
                with self.assertRaises(SystemExit):
                    modal_probe.main(argv)
            fingerprint.assert_not_called()

    def test_dirty_tree_is_rejected_even_for_dry_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "data"
            data.mkdir()
            checkpoint = root / "ckpt.bin"
            checkpoint.write_bytes(b"x")
            argv = ["--data-dir", str(data), "--checkpoint", str(checkpoint),
                    "--expect-head", "a" * 40, "--eval-only"]
            with mock.patch.object(modal_probe.common, "git_fingerprint",
                                   return_value=("a" * 40, True)):
                with self.assertRaises(SystemExit):
                    modal_probe.main(argv)

    def test_local_and_remote_budget_guards_are_present(self):
        source = modal_probe.APP_TEMPLATE
        self.assertIn("timeout=BUDGET", source)
        self.assertIn("deadline = started + BUDGET", source)
        self.assertIn("proc.wait(timeout=budget)", Path(modal_probe.__file__).read_text())
        self.assertIn("MAX_BUDGET = 1800", Path(modal_probe.__file__).read_text())

    def test_vram_hold_is_required_and_process_group_scoped(self):
        source = modal_probe.APP_TEMPLATE
        for fragment in ("start_new_session=True", "shlex.split(INFER_CMD)",
                         "\"timeout\", \"-k\", \"30\"", "stop_process_tree",
                         "resume_process_tree", "os.kill(pid, signal.SIGSTOP)",
                         "os.kill(pid, signal.SIGCONT)", "sample_once(hold=True)",
                         "hold_samples[0] != HOLD_SAMPLES", "hold_errors[0] != 0",
                         "hold_peak[0] - baseline < MIN_POST_INIT_MIB", "MIN_POST_INIT_MIB",
                         "MAX_BASELINE_MIB", "markers[0] != 15", "marker_errors[0] != 0",
                         "VRAM evidence is invalid", "HOLD_SAMPLES = 3"):
            self.assertIn(fragment, source)

    def test_critical_remote_helpers_match_common_template(self):
        with tempfile.TemporaryDirectory() as temp:
            args = self.args(Path(temp))
            build, infer = modal_probe.common.build_commands("val", 16, 42, True, True)
            modal_source = modal_probe.render_app_source(
                args, "20261223-010203-abcdef12", build, infer,
                "a" * 40, "b" * 64, "c" * 64)
            common_source = modal_probe.common.RUNNER_TEMPLATE.format(
                workdir="/tmp/w", tarball="/tmp/t", build_cmd=build, infer_cmd=infer,
                smi_interval=0.25, remote_timeout=30)

        def functions(source):
            tree = ast.parse(source)
            return {node.name: ast.dump(node, include_attributes=False)
                    for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}

        common_functions = functions(common_source)
        modal_functions = functions(modal_source)
        for name in ("sample_once", "record_sample", "record_error", "process_table",
                     "descendant_pids", "stop_process_tree", "resume_process_tree",
                     "check_fields", "check_identity"):
            self.assertIn(name, common_functions, name)
            self.assertIn(name, modal_functions, name)
            self.assertEqual(common_functions[name], modal_functions[name], name)


if __name__ == "__main__":
    unittest.main()
