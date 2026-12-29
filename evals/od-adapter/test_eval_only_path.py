#!/usr/bin/env python3
"""Synthetic tests for the reusable strict eval-only OD path."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import parse_infer  # noqa: E402
import collect_eval_only as collect  # noqa: E402


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fmt = load_module("od_eval_only_format", HERE / "format.py")
REPO = HERE.parents[1]


def synthetic_item() -> dict:
    return {
        "id": "synthetic-eval-only",
        "state": "synthetic state",
        "question": {
            "type": "choice",
            "instructions": "Choose the synthetic option.",
            "criteria": {"a": "first synthetic criterion", "b": "second synthetic criterion"},
        },
        "labels": ["a", "b"],
        "expected": "a",
        "tier": "synthetic",
    }


class EvalOnlyFormatTest(unittest.TestCase):
    def test_build_split_omits_labels_and_preserves_default_bytes(self):
        item = synthetic_item()
        vocab = fmt.build_vocab([item], include_option_roles=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unlabeled = root / "unlabeled"
            labeled = root / "labeled"
            meta_u = fmt.build_split([item], vocab, 64, "val", unlabeled,
                                     validate_k_bounds=True, validate_verbatim=True,
                                     emit_format_report=True, eval_only=True)
            meta_l = fmt.build_split([item], vocab, 64, "val", labeled,
                                     validate_k_bounds=True, validate_verbatim=True,
                                     emit_format_report=True)
            self.assertEqual({p.name for p in unlabeled.iterdir()},
                             {"val_tokens.bin", "val_len.bin", "val_k.bin"})
            self.assertEqual({p.name for p in labeled.iterdir()},
                             {"val_tokens.bin", "val_len.bin", "val_k.bin",
                              "val_target.bin", "val_outcome.bin"})
            for name in ("val_tokens.bin", "val_len.bin", "val_k.bin"):
                self.assertEqual((unlabeled / name).read_bytes(), (labeled / name).read_bytes())
            self.assertTrue(meta_u["format_report"]["eval_only"])
            self.assertNotIn("eval_only", meta_l["format_report"])

    def test_cli_eval_only_and_default_off_byte_identity(self):
        item = synthetic_item()
        vocab = fmt.build_vocab([item], include_option_roles=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = root / "items.jsonl"
            items.write_text(json.dumps(item) + "\n")
            vocab_path = root / "vocab.json"
            vocab_path.write_bytes(fmt._vocab_json_bytes(vocab))
            outputs = {}
            for name, extra in (("unlabeled", ["--eval-only"]), ("labeled", [])):
                out = root / name
                result = subprocess.run([
                    sys.executable, str(HERE / "format.py"), "--items", str(items),
                    "--out", str(out), "--vocab", str(vocab_path),
                    "--max-seq-len", "64", "--split", "val",
                    "--emit-option-roles", *extra,
                ], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                outputs[name] = out
            self.assertEqual({p.name for p in outputs["unlabeled"].iterdir()},
                             {"meta.json", "vocab.json", "val_tokens.bin",
                              "val_len.bin", "val_k.bin"})
            self.assertIn("val_target.bin", {p.name for p in outputs["labeled"].iterdir()})
            self.assertIn("val_outcome.bin", {p.name for p in outputs["labeled"].iterdir()})
            for name in ("meta.json", "vocab.json", "val_tokens.bin", "val_len.bin", "val_k.bin"):
                self.assertEqual((outputs["unlabeled"] / name).read_bytes(),
                                 (outputs["labeled"] / name).read_bytes(), name)
            meta = json.loads((outputs["unlabeled"] / "meta.json").read_text())
            loaded_vocab = fmt.load_vocab_json(outputs["unlabeled"] / "vocab.json")
            self.assertTrue(fmt.validate_metadata(meta, loaded_vocab))


class EvalOnlyParseTest(unittest.TestCase):
    def test_parser_accepts_labeled_and_predictions_only_forms(self):
        labeled = "example 0: K=2 len=45 pred=0 target=1 outcome=1 probs= 0:0.6500 1:0.3500"
        unlabeled = "example 0: K=2 len=45 pred=0 probs= 0:0.6500 1:0.3500"
        expected = {0: [0.65, 0.35]}
        self.assertEqual(parse_infer.parse_infer_output(labeled), expected)
        self.assertEqual(parse_infer.parse_infer_output(unlabeled), expected)

    def test_strict_eval_examples_discriminates(self):
        items = [synthetic_item()]
        good = "example 0: K=2 len=45 pred=0 probs= 0:0.6500 1:0.3500\n"
        self.assertEqual(collect.strict_eval_examples(good, items, 64), {0: [0.65, 0.35]})
        rounded_tie = "example 0: K=2 len=45 pred=1 probs= 0:0.5000 1:0.5000\n"
        self.assertEqual(collect.strict_eval_examples(rounded_tie, items, 64), {0: [0.5, 0.5]})
        bad = [
            good.replace(" probs=", " target=1 outcome=1 probs="),
            good + good,
            good.replace("0:0.6500 1:0.3500", "0:0.9000 1:0.3500"),
            good.replace("pred=0", "pred=1"),
            "",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                collect.strict_eval_examples(text, items, 64)

    def test_a1_pool_runtime_gate(self):
        line0 = ("model: d_model=512 n_heads=16 n_layers=4 d_ff=2048 "
                 "k_max=8 params=23018496 device=cpu-stub a1_pool=0")
        line1 = line0.replace("a1_pool=0", "a1_pool=1")
        collect.validate_a1_pool_runtime({"a1_pool_required": 0}, line0, 0)
        collect.validate_a1_pool_runtime({}, line0, 0)  # legacy absent field
        collect.validate_a1_pool_runtime({"a1_pool_required": 1}, line1, 1)
        bad = [
            ({"a1_pool_required": 1}, line0, 0),
            ({"a1_pool_required": 0}, line1, 0),
            ({"a1_pool_required": 0}, "", 0),
            ({"a1_pool_required": 0}, line0 + "\n" + line0, 0),
            ({"a1_pool_required": 0}, line0, 1),
            ({"a1_pool_required": 0}, line0.replace("model: ", "model:  "), 0),
        ]
        for meta, text, expected in bad:
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                collect.validate_a1_pool_runtime(meta, text, expected)

    def test_logged_infer_a1_pool_gate(self):
        legacy = "./build/infer --data data --eval-only --strict-seq-len"
        pooled = legacy + " --a1-pool"
        collect.validate_logged_infer_commands(legacy, 0)
        collect.validate_logged_infer_commands(pooled, 1)
        collect.validate_logged_infer_commands(legacy + "\n" + legacy, 0)
        bad = [
            (pooled, 0),
            (legacy, 1),
            (legacy + "\n" + pooled, 0),
            (legacy.replace("--eval-only ", ""), 0),
            ("", 0),
        ]
        for text, expected in bad:
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                collect.validate_logged_infer_commands(text, expected)


class RunnerEvalOnlyTest(unittest.TestCase):
    def test_modal_and_colab_forward_flag_only_for_infer(self):
        for name, builder_name in (("modal_run.py", "build_command"),
                                   ("colab_run.py", "build_run_command")):
            with self.subTest(runner=name), tempfile.NamedTemporaryFile() as checkpoint:
                module = load_module(f"od_eval_only_{name}", REPO / name)
                parser = module.build_parser()
                argv = ["--infer", "--eval-only", "--checkpoint", checkpoint.name,
                        "--split", "odreal", "--num-examples", "0",
                        "--seq-len", "1024", "--strict-seq-len", "--time-budget", "600"]
                args = parser.parse_args(argv)
                module.validate_args(parser, args)
                command = getattr(module, builder_name)(args)
                self.assertIn("./build/infer", command)
                self.assertIn("--eval-only", command)
                self.assertNotIn("./build/train", command)

                default_args = parser.parse_args([a for a in argv if a != "--eval-only"])
                module.validate_args(parser, default_args)
                default_command = getattr(module, builder_name)(default_args)
                self.assertNotIn("--eval-only", default_command)

                bad_args = parser.parse_args(["--eval-only", "--time-budget", "600",
                                              "--checkpoint", checkpoint.name])
                with self.assertRaises(SystemExit):
                    module.validate_args(parser, bad_args)


if __name__ == "__main__":
    unittest.main()
