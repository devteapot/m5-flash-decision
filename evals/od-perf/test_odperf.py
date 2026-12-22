#!/usr/bin/env python3
"""od-perf seat tests — synthetic only, no GPU, no real OD data.

Covers:
  1. simulate_pool_ok (exact port of src/model.cu option_pool_kernel thread-0
     scan): positive controls where the pre-SEP state prose completes the
     "option <number> :" header grammar must predict pool_ok=1, and every
     near-miss variant (missing number, missing colon, nonsequential headers,
     header count != K, span without numeric tokens) must predict pool_ok=0.
  2. colab_run.py --infer launch path: exact remote command, checkpoint
     shipping in the tarball, and fail-closed argument validation.

Run from the repo root:
    python3 evals/od-perf/test_odperf.py
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fmt = load_module('od_format_odperf_test', ROOT / 'evals/od-adapter/format.py')
diag = load_module('odperf_diagnose_test', ROOT / 'evals/od-perf/odperf_diagnose.py')
colab_run = load_module('colab_run_odperf_test', ROOT / 'colab_run.py')
modal_run = load_module('modal_run_odperf_test', ROOT / 'modal_run.py')


def synthetic_item(state_text, criteria, qtype='choice', expected=None):
    """Minimal OD-schema item; criteria dict order defines option order."""
    if qtype == 'choice':
        question = {'type': 'choice', 'criteria': criteria,
                    'instructions': 'Pick one.'}
        labels = list(criteria.keys())
        expected = expected if expected is not None else labels[0]
    else:
        raise ValueError('test helper supports choice only')
    return {'id': 'synthetic-1', 'state': state_text, 'question': question,
            'labels': labels, 'expected': expected, 'tier': 'easy'}


class PoolSimTest(unittest.TestCase):
    """Positive/negative controls for the option_pool_kernel port."""

    def setUp(self):
        # Vocab must contain the role tokens; build from items that use them.
        self.items = [
            synthetic_item('option 1 : 5 option 2 : 7', {'a': 'x', 'b': 'y'}),
            synthetic_item('option: prose only', {'a': 'x', 'b': 'y'}),
            synthetic_item('option 1 prose', {'a': 'x', 'b': 'y'}),
            synthetic_item('option 2 : 5', {'a': 'x', 'b': 'y'}),
            synthetic_item('option 1 : abc', {'a': 'x'}),
            synthetic_item('plain state prose', {'a': 'x', 'b': 'y'}),
        ]
        self.vocab = fmt.build_vocab(self.items, include_option_roles=True)
        self.vocab = fmt.complete_option_roles_vocab(self.vocab)
        self.roles = fmt.build_option_roles(self.vocab)

    def simulate(self, item):
        ids, valid_len, _ = fmt.format_a1_tokens_stats(
            item, self.vocab, 256, truncate_state=False)
        k = len(fmt.options(item['question']))
        return diag.simulate_pool_ok(ids, valid_len, k, self.roles, len(self.vocab))

    def test_full_grammar_pools(self):
        # "option 1 : 5 option 2 : 7" with K=2: sequential headers, numeric
        # spans, count == K -> the pooled readout would activate.
        sim = self.simulate(self.items[0])
        self.assertEqual(sim['pool_ok'], 1)
        self.assertEqual(sim['headers_found'], 2)

    def test_option_colon_without_number_falls_back(self):
        sim = self.simulate(self.items[1])
        self.assertEqual(sim['pool_ok'], 0)
        self.assertEqual(sim['headers_found'], 0)

    def test_option_number_without_colon_falls_back(self):
        sim = self.simulate(self.items[2])
        self.assertEqual(sim['pool_ok'], 0)
        self.assertEqual(sim['headers_found'], 0)

    def test_nonsequential_header_falls_back(self):
        # First header is "option 2" but n+1 == 1 -> ok=0.
        sim = self.simulate(self.items[3])
        self.assertEqual(sim['pool_ok'], 0)

    def test_span_without_numeric_tokens_falls_back(self):
        # Header grammar complete, K=1 matches, but the value span has no
        # numeric token -> ok=0.
        sim = self.simulate(self.items[4])
        self.assertEqual(sim['pool_ok'], 0)
        self.assertEqual(sim['headers_found'], 1)

    def test_plain_prose_falls_back(self):
        sim = self.simulate(self.items[5])
        self.assertEqual(sim['pool_ok'], 0)
        self.assertEqual(sim['headers_found'], 0)

    def test_header_count_ne_k_falls_back(self):
        # One complete header but K=2 -> n != ks[b] -> ok=0.
        item = synthetic_item('option 1 : 5', {'a': 'x', 'b': 'y'})
        vocab = fmt.complete_option_roles_vocab(fmt.build_vocab(
            [item], include_option_roles=True))
        roles = fmt.build_option_roles(vocab)
        ids, valid_len, _ = fmt.format_a1_tokens_stats(item, vocab, 256,
                                                       truncate_state=False)
        sim = diag.simulate_pool_ok(ids, valid_len, 2, roles, len(vocab))
        self.assertEqual(sim['pool_ok'], 0)
        self.assertEqual(sim['headers_found'], 1)
        self.assertEqual(sim['first_fail'], 'header_count_ne_k')


class ColabInferLaunchTest(unittest.TestCase):
    """colab_run.py --infer command/tarball/validation (mocked, no GPU)."""

    def make_args(self, **overrides):
        parser = colab_run.build_parser()
        argv = ['--gpu', 'T4', '--time-budget', '600', '--infer',
                '--split', 'odrec', '--num-examples', '0', '--seq-len', '2213']
        args = parser.parse_args(argv)
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_infer_command_exact(self):
        args = self.make_args()
        cmd = colab_run.build_run_command(args)
        self.assertIn('./build/infer --data data --checkpoint checkpoint.bin '
                      '--split odrec --num-examples 0 --seq-len 2213 '
                      '--d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 '
                      '--seed 42', cmd)
        self.assertNotIn('./build/train', cmd)
        self.assertTrue(cmd.startswith('cmake -B build -S .'))

    def test_train_command_unchanged(self):
        parser = colab_run.build_parser()
        args = parser.parse_args(['--gpu', 'T4', '--time-budget', '600',
                                  '--max-steps', '50', '--batch-size', '1',
                                  '--seq-len', '1024', '--strict-seq-len'])
        cmd = colab_run.build_run_command(args)
        self.assertIn('./build/train --data data', cmd)
        self.assertIn('--strict-seq-len', cmd)
        self.assertNotIn('./build/infer', cmd)

    def test_tarball_ships_checkpoint_only_for_infer(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = ROOT / 'checkpoint.bin'
            created = False
            if not ckpt.exists():
                ckpt.write_bytes(b'synthetic-checkpoint')
                created = True
            try:
                for include, expected in ((True, True), (False, False)):
                    dest = os.path.join(tmp, f'repo-{include}.tar.gz')
                    colab_run.make_tarball(dest, include_checkpoint=include)
                    with tarfile.open(dest) as tar:
                        names = tar.getnames()
                    self.assertEqual('checkpoint.bin' in names, expected)
                    self.assertIn('src/infer.cpp', names)
            finally:
                if created:
                    ckpt.unlink()

    def test_validate_rejects_infer_build_only(self):
        parser = colab_run.build_parser()
        args = self.make_args(build_only=True)
        with self.assertRaises(SystemExit):
            colab_run.validate_args(parser, args)

    def test_validate_rejects_infer_checkpoint_out(self):
        parser = colab_run.build_parser()
        args = self.make_args(checkpoint_out='/tmp/x.bin')
        with self.assertRaises(SystemExit):
            colab_run.validate_args(parser, args)

    def test_validate_rejects_missing_checkpoint(self):
        parser = colab_run.build_parser()
        args = self.make_args(checkpoint='definitely-missing.bin')
        with self.assertRaises(SystemExit):
            colab_run.validate_args(parser, args)

    def test_validate_accepts_infer_with_checkpoint(self):
        ckpt = ROOT / 'checkpoint.bin'
        created = False
        if not ckpt.exists():
            ckpt.write_bytes(b'synthetic-checkpoint')
            created = True
        try:
            parser = colab_run.build_parser()
            args = self.make_args()
            colab_run.validate_args(parser, args)  # must not raise
        finally:
            if created:
                ckpt.unlink()

    def test_infer_strict_flag_present(self):
        args = self.make_args(strict_seq_len=True)
        cmd = colab_run.build_run_command(args)
        self.assertIn('--strict-seq-len', cmd)
        self.assertIn('./build/infer', cmd)
        self.assertNotIn('./build/train', cmd)

    def test_infer_strict_flag_absent_by_default(self):
        args = self.make_args()
        cmd = colab_run.build_run_command(args)
        self.assertNotIn('--strict-seq-len', cmd)

    def test_infer_canonical_architecture(self):
        args = self.make_args(strict_seq_len=True)
        cmd = colab_run.build_run_command(args)
        for flag in ('--d-model 128', '--n-heads 4', '--n-layers 4',
                     '--d-ff 512', '--seed 42'):
            self.assertIn(flag, cmd)


class ModalInferLaunchTest(unittest.TestCase):
    """modal_run.py infer command: strict flag present/absent (preflight #1)."""

    def setUp(self):
        # infer_checkpoint() picks the shipped name only when the local file
        # exists; create a synthetic one when absent so tests are hermetic.
        self.ckpt = ROOT / 'checkpoint.bin'
        self.created = False
        if not self.ckpt.exists():
            self.ckpt.write_bytes(b'synthetic-checkpoint')
            self.created = True

    def tearDown(self):
        if self.created:
            self.ckpt.unlink()

    def make_args(self, **overrides):
        parser = modal_run.build_parser()
        argv = ['--gpu', 'T4', '--time-budget', '600', '--infer',
                '--split', 'odrec', '--num-examples', '0', '--seq-len', '2304']
        args = parser.parse_args(argv)
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_infer_command_exact_no_strict(self):
        args = self.make_args()
        cmd = modal_run.build_command(args)
        self.assertIn('./build/infer --data data --checkpoint checkpoint.bin '
                      '--split odrec --num-examples 0 --seq-len 2304 '
                      '--d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 '
                      '--seed 42', cmd)
        self.assertNotIn('--strict-seq-len', cmd)
        self.assertNotIn('./build/train', cmd)

    def test_infer_strict_flag_present(self):
        args = self.make_args(strict_seq_len=True)
        cmd = modal_run.build_command(args)
        self.assertIn('--strict-seq-len', cmd)
        self.assertIn('./build/infer', cmd)
        self.assertNotIn('./build/train', cmd)
        # strict flag sits between --seq-len and the architecture flags
        self.assertIn('--seq-len 2304 --strict-seq-len --d-model 128', cmd)

    def test_infer_canonical_architecture(self):
        args = self.make_args(strict_seq_len=True)
        cmd = modal_run.build_command(args)
        for flag in ('--d-model 128', '--n-heads 4', '--n-layers 4',
                     '--d-ff 512', '--seed 42'):
            self.assertIn(flag, cmd)

    def test_train_strict_unchanged(self):
        parser = modal_run.build_parser()
        args = parser.parse_args(['--gpu', 'T4', '--time-budget', '600',
                                  '--max-steps', '50', '--strict-seq-len'])
        cmd = modal_run.build_command(args)
        self.assertIn('./build/train', cmd)
        self.assertIn('--strict-seq-len', cmd)
        self.assertNotIn('./build/infer', cmd)


if __name__ == '__main__':
    unittest.main(verbosity=2)
