#!/usr/bin/env python3
"""A1-pool x role-row-fallback interaction tests (integrated O1 + od-perf line).

Covers the cross-product of the two runtime opt-in flags introduced on
independent lines and integrated on rig/od-cover:

  --a1-pool            (faadc82d, O-arm readout): device-side option_pool_kernel
                       grammar switch (post-SEP span pooling). Valid in BOTH
                       train.cpp and infer.cpp. Default 0 = bit-identical.
  --role-row-fallback  (dc81440c, od-perf ruling): infer-only host span-guard
                       bypass + per-row pool_ok=0 enforcement, allowlisted to
                       odrec_rg_a/odrec_rg_b. Train hard-rejects. Default off
                       = bit-identical.

Interaction matrix (all CPU/hermetic, no GPU, no CUDA, no OD data):

  a1_pool  rrf      infer result on allowlisted split
  ------  -------  ----------------------------------------------
  0       0        bit-identical incumbent (default-off identity)
  1       0        A1 pooling active; no role-row enforcement
  0       1        host bypass + pool_ok=0 enforcement; canonical grammar
  1       1        host bypass + A1 pooling + MODE-AWARE enforcement
                   (od-role-a1 v2): complete-A1-grammar pool_ok=1 allowed
                   (pooled readout, position-independent); a pool_ok=0
                   fallback row is allowed ONLY with an unambiguous final
                   [DECIDE] (found=1 at valid_len-1) — early or missing
                   [DECIDE] hard-exits fail-closed; per-row copy/check of
                   pool_ok/found/decide_pos for EVERY row/batch
  *       1        non-allowlisted split: hard exit 1 regardless of a1_pool
  1       *        train: a1_pool accepted; rrf hard-rejected (exit 1)

The collector's first-batch eval_pool_ok marker expectation follows the arm
mode (check_eval_pool_ok_marker): a1_pool=0 requires eval_pool_ok=0/1,
a1_pool=1 requires eval_pool_ok=1/1 (CPU-proven per-package pool states;
a mismatched marker fails closed — never mix a1_pool modes).

Run from the repo root:
    python3 evals/od-perf/test_a1pool_rolefallback_interaction.py -v
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


colab_run = load_module('ia_colab', REPO / 'colab_run.py')
modal_run = load_module('ia_modal', REPO / 'modal_run.py')
collect = load_module('ia_collect', REPO / 'evals/od-perf' / 'odperf_collect.py')

A1 = '--a1-pool'
RRF = '--role-row-fallback'
ALLOW_SPLIT = 'odrec_rg_a'
OTHER_SPLIT = 'odrec'


def _build_infer_stub(root: Path) -> Path:
    """Compile infer.cpp + train.cpp with a stub create_model (no CUDA)."""
    stub = root / 'stub_model.cpp'
    stub.write_text(
        '#include "../src/model.h"\n'
        'Model* create_model() { return nullptr; }\n'
    )
    exe = root / 'infer_stub'
    src = REPO / 'src' / 'infer.cpp'
    cmd = [
        'clang++', '-std=c++17', '-fsyntax-only',
        '-I', str(REPO / 'src'),
        str(src),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f'infer.cpp syntax check failed:\n{r.stderr}')
    return exe


class CliEnforcementTest(unittest.TestCase):
    """infer.cpp / train.cpp CLI parsing for both flags together."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix='ia_cli_'))
        cls._compile_stubs()

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def _compile_stubs(cls):
        """Compile infer.cpp and train.cpp with stub create_model."""
        stub_src = cls.tmp / 'stub_model.cpp'
        stub_src.write_text(
            '#include "model.h"\n'
            'Model* create_model() { return nullptr; }\n'
        )
        for name, src_name in [('infer', 'infer.cpp'), ('train', 'train.cpp')]:
            exe = cls.tmp / name
            cmd = [
                'clang++', '-std=c++17', '-O0', '-o', str(exe),
                '-I', str(REPO / 'src'),
                str(REPO / 'src' / src_name),
                str(stub_src),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(
                    f'{name} stub compile failed:\n{r.stderr}')
            setattr(cls, f'{name}_exe', exe)

    def _run(self, exe: Path, args: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run([str(exe)] + args,
                              capture_output=True, text=True, timeout=30)

    # --- infer.cpp: both flags parse without error ---

    def test_infer_both_flags_parse(self):
        r = self._run(self.infer_exe, [
            '--data', '/nonexistent', '--split', ALLOW_SPLIT,
            '--num-examples', '1', A1, RRF,
        ])
        # Should NOT be "unknown arg" — both flags are recognized.
        # It will fail later (no data), but not on arg parsing.
        self.assertNotIn('unknown arg', r.stderr + r.stdout)

    def test_infer_a1_only_parses(self):
        r = self._run(self.infer_exe, [
            '--data', '/nonexistent', '--split', OTHER_SPLIT,
            '--num-examples', '1', A1,
        ])
        self.assertNotIn('unknown arg', r.stderr + r.stdout)

    def test_infer_rrf_only_parses(self):
        r = self._run(self.infer_exe, [
            '--data', '/nonexistent', '--split', ALLOW_SPLIT,
            '--num-examples', '1', RRF,
        ])
        self.assertNotIn('unknown arg', r.stderr + r.stdout)

    def test_infer_neither_flag_parses(self):
        r = self._run(self.infer_exe, [
            '--data', '/nonexistent', '--split', OTHER_SPLIT,
            '--num-examples', '1',
        ])
        self.assertNotIn('unknown arg', r.stderr + r.stdout)

    # --- infer.cpp: rrf + non-allowlisted split hard-exits (regardless of a1) ---

    def test_infer_rrf_nonallowlisted_exits1(self):
        r = self._run(self.infer_exe, [
            '--data', '/nonexistent', '--split', OTHER_SPLIT,
            '--num-examples', '1', RRF,
        ])
        self.assertEqual(r.returncode, 1)

    def test_infer_rrf_nonallowlisted_with_a1_exits1(self):
        r = self._run(self.infer_exe, [
            '--data', '/nonexistent', '--split', OTHER_SPLIT,
            '--num-examples', '1', A1, RRF,
        ])
        self.assertEqual(r.returncode, 1)

    # --- train.cpp: a1 accepted, rrf hard-rejected ---

    def test_train_a1_accepted(self):
        r = self._run(self.train_exe, [
            '--data', '/nonexistent', '--time-budget', '1', A1,
        ])
        self.assertNotIn('unknown arg', r.stderr + r.stdout)
        self.assertNotIn('infer-only', r.stderr + r.stdout)

    def test_train_rrf_hard_rejected(self):
        r = self._run(self.train_exe, [
            '--data', '/nonexistent', '--time-budget', '1', RRF,
        ])
        self.assertEqual(r.returncode, 1)
        self.assertIn('infer-only', r.stderr + r.stdout)

    def test_train_both_flags_rrf_rejected(self):
        r = self._run(self.train_exe, [
            '--data', '/nonexistent', '--time-budget', '1', A1, RRF,
        ])
        self.assertEqual(r.returncode, 1)
        self.assertIn('infer-only', r.stderr + r.stdout)


class RunnerForwardingTest(unittest.TestCase):
    """modal_run.py / colab_run.py forward both flags correctly."""

    def _modal_args(self, **kw):
        defaults = dict(
            gpu='T4', time_budget=600, build_only=False, infer=True,
            fetch_checkpoint=None, split=ALLOW_SPLIT, num_examples=1,
            seq_len=1024, checkpoint='checkpoint.bin', strict_seq_len=True,
            role_row_fallback=False, a1_pool=False, d_model=128, n_heads=4,
            n_layers=4, d_ff=512, seed=42, lr=3e-4, batch_size=1,
            max_steps=0, train_args='', eval_every=50, keep=False,
            volume='m5-volume', no_volume_save=False,
            remote_path='latest/checkpoint.bin',
        )
        defaults.update(kw)
        import argparse
        return argparse.Namespace(**defaults)

    def _colab_args(self, **kw):
        defaults = dict(
            gpu='T4', time_budget=600, build_only=False, infer=True,
            split=ALLOW_SPLIT, num_examples=1, seq_len=1024,
            checkpoint='checkpoint.bin', strict_seq_len=True,
            role_row_fallback=False, a1_pool=False, d_model=128, n_heads=4,
            n_layers=4, d_ff=512, seed=42, lr=3e-4, batch_size=1,
            max_steps=0, train_args='', session='m5-train',
            keep_session=False, checkpoint_out=None, auth='adc',
            exec_timeout=3600.0,
        )
        defaults.update(kw)
        import argparse
        return argparse.Namespace(**defaults)

    # --- modal infer forwarding ---

    def test_modal_infer_both_flags_forwarded(self):
        args = self._modal_args(a1_pool=True, role_row_fallback=True)
        cmd = modal_run.build_command(args)
        self.assertIn(A1, cmd)
        self.assertIn(RRF, cmd)
        self.assertIn('./build/infer', cmd)

    def test_modal_infer_a1_only(self):
        args = self._modal_args(a1_pool=True, role_row_fallback=False)
        cmd = modal_run.build_command(args)
        self.assertIn(A1, cmd)
        self.assertNotIn(RRF, cmd)

    def test_modal_infer_rrf_only(self):
        args = self._modal_args(a1_pool=False, role_row_fallback=True)
        cmd = modal_run.build_command(args)
        self.assertNotIn(A1, cmd)
        self.assertIn(RRF, cmd)

    def test_modal_infer_neither(self):
        args = self._modal_args(a1_pool=False, role_row_fallback=False)
        cmd = modal_run.build_command(args)
        self.assertNotIn(A1, cmd)
        self.assertNotIn(RRF, cmd)

    # --- colab infer forwarding (the integration fix: a1-pool was train-only) ---

    def test_colab_infer_both_flags_forwarded(self):
        args = self._colab_args(a1_pool=True, role_row_fallback=True)
        cmd = colab_run.build_run_command(args)
        self.assertIn(A1, cmd)
        self.assertIn(RRF, cmd)
        self.assertIn('./build/infer', cmd)

    def test_colab_infer_a1_only_forwarded(self):
        """Integration fix: colab infer now forwards --a1-pool (was train-only)."""
        args = self._colab_args(a1_pool=True, role_row_fallback=False)
        cmd = colab_run.build_run_command(args)
        self.assertIn(A1, cmd)
        self.assertIn('./build/infer', cmd)
        self.assertNotIn(RRF, cmd)

    def test_colab_infer_rrf_only(self):
        args = self._colab_args(a1_pool=False, role_row_fallback=True)
        cmd = colab_run.build_run_command(args)
        self.assertNotIn(A1, cmd)
        self.assertIn(RRF, cmd)

    def test_colab_infer_neither(self):
        args = self._colab_args(a1_pool=False, role_row_fallback=False)
        cmd = colab_run.build_run_command(args)
        self.assertNotIn(A1, cmd)
        self.assertNotIn(RRF, cmd)

    # --- train command forwarding ---

    def test_modal_train_a1_forwarded_rrf_absent(self):
        args = self._modal_args(infer=False, a1_pool=True,
                                role_row_fallback=False)
        cmd = modal_run.build_command(args)
        self.assertIn('./build/train', cmd)
        self.assertIn(A1, cmd)
        self.assertNotIn(RRF, cmd)

    def test_colab_train_a1_forwarded_rrf_absent(self):
        args = self._colab_args(infer=False, a1_pool=True,
                                role_row_fallback=False)
        cmd = colab_run.build_run_command(args)
        self.assertIn('./build/train', cmd)
        self.assertIn(A1, cmd)
        self.assertNotIn(RRF, cmd)


class CollectorInteractionTest(unittest.TestCase):
    """odperf_collect.py enforces both markers simultaneously."""

    INFER_CMD_TEMPLATE = (
        './build/infer --data data --checkpoint checkpoint.bin '
        '--split {split} --num-examples 0 --seq-len 1024 '
        '--strict-seq-len {flags}--d-model 128'
    )
    LOG_TEMPLATE = (
        'role_row_fallback: {rrf_state} split={split}\n'
        'model: d_model=128 n_heads=4 n_layers=4 d_ff=512 k_max=8 '
        'params=123 device=cpu a1_pool={a1}\n'
    )

    def _cmd(self, split, flags):
        return [self.INFER_CMD_TEMPLATE.format(split=split, flags=flags)]

    def _log(self, split, rrf_state, a1):
        return self.LOG_TEMPLATE.format(split=split, rrf_state=rrf_state, a1=a1)

    def test_both_off_baseline(self):
        """Default-off: both flags absent, both markers show off-state."""
        extra = '--infer --split odrec'
        cmds = self._cmd('odrec', '')
        log = self._log('odrec', 'off', 0)
        collect.check_role_row_fallback_flag('baseline', extra, cmds, log, 'odrec')
        collect.check_a1_pool_flag(extra, cmds, log, 0)

    def test_both_on_rga(self):
        """Both opt-in on allowlisted split: both markers show on-state."""
        extra = f'--infer --split {ALLOW_SPLIT} {RRF} {A1}'
        cmds = self._cmd(ALLOW_SPLIT, f'{RRF} {A1} ')
        log = self._log(ALLOW_SPLIT, 'on', 1)
        collect.check_role_row_fallback_flag('rga', extra, cmds, log, ALLOW_SPLIT)
        collect.check_a1_pool_flag(extra, cmds, log, 1)

    def test_a1_on_rrf_off(self):
        """a1-pool opt-in without role-row-fallback."""
        extra = f'--infer --split {ALLOW_SPLIT} {A1}'
        cmds = self._cmd(ALLOW_SPLIT, f'{A1} ')
        log = self._log(ALLOW_SPLIT, 'off', 1)
        collect.check_role_row_fallback_flag('baseline', extra, cmds, log,
                                             ALLOW_SPLIT)
        collect.check_a1_pool_flag(extra, cmds, log, 1)

    def test_rrf_on_a1_off(self):
        """role-row-fallback opt-in without a1-pool."""
        extra = f'--infer --split {ALLOW_SPLIT} {RRF}'
        cmds = self._cmd(ALLOW_SPLIT, f'{RRF} ')
        log = self._log(ALLOW_SPLIT, 'on', 0)
        collect.check_role_row_fallback_flag('rga', extra, cmds, log, ALLOW_SPLIT)
        collect.check_a1_pool_flag(extra, cmds, log, 0)

    def test_a1_marker_mismatch_fails(self):
        """a1_pool=1 in log but expected 0 → fail closed."""
        extra = '--infer --split odrec'
        cmds = self._cmd('odrec', '')
        log = self._log('odrec', 'off', 1)
        with self.assertRaises(ValueError):
            collect.check_a1_pool_flag(extra, cmds, log, 0)

    def test_rrf_marker_mismatch_fails(self):
        """role_row_fallback=on in log but phase expects off → fail closed."""
        extra = '--infer --split odrec'
        cmds = self._cmd('odrec', '')
        log = self._log('odrec', 'on', 0)
        with self.assertRaises(ValueError):
            collect.check_role_row_fallback_flag('baseline', extra, cmds, log,
                                                 'odrec')

    def test_train_infer_a1_consistency_enforced(self):
        """Train log a1_pool=1 + infer expected 0 → fail closed."""
        extra = '--infer --split odrec'
        cmds = self._cmd('odrec', '')
        infer_log = self._log('odrec', 'off', 0)
        train_log = ('model: d_model=128 n_heads=4 n_layers=4 d_ff=512 k_max=8 '
                     'params=123 (0.12M) device=cpu brier_aux=0.0000 a1_pool=1\n')
        with self.assertRaises(ValueError):
            collect.check_a1_pool_flag(extra, cmds, infer_log, 0,
                                       train_log_text=train_log)


class ModeAwareEnforcementTest(unittest.TestCase):
    """od-role-a1: the (a1_pool=1, rrf=1) cell is mode-aware, fail-closed."""

    def test_model_cu_enforcement_is_mode_aware(self):
        """Canonical cell keeps pool_ok=0-only; a1 cell has the final-D guard."""
        model_cu = (REPO / 'src' / 'model.cu').read_text()
        self.assertIn('const bool enforce_pool_ok_zero = role_row_opt_in && !a1_mode;',
                      model_cu)
        self.assertIn('unambiguous final [DECIDE] at valid_len-1', model_cu)
        self.assertIn('if (!eval_pool_reported_ || role_row_opt_in || a1_mode)',
                      model_cu)
        self.assertIn('eval_batch_pool_ok=%d/%d', model_cu)

    def test_allowlist_exact_four_splits(self):
        model_h = (REPO / 'src' / 'model.h').read_text()
        for split in ('odrec_rg_a', 'odrec_rg_b', 'odarm2_rg_a', 'odarm2_rg_b'):
            self.assertIn(f'split == "{split}"', model_h)
        self.assertNotIn('odrec_rg_c', model_h)
        self.assertNotIn('odarm2_rg_c', model_h)
        self.assertNotIn('split == "odarm2"', model_h)

    def test_training_use_stays_rejected(self):
        model_cu = (REPO / 'src' / 'model.cu').read_text()
        train_cpp = (REPO / 'src' / 'train.cpp').read_text()
        self.assertIn('is infer-only; train hard-rejects it', model_cu)
        self.assertIn('infer-only', train_cpp)

    def test_collector_pool_ok_marker_follows_arm_mode(self):
        """a1_pool=0 requires eval_pool_ok=0/1; a1_pool=1 requires 1/1."""
        log0 = 'model diagnostic: eval_pool_ok=0/1\n'
        log1 = 'model diagnostic: eval_pool_ok=1/1\n'
        collect.check_eval_pool_ok_marker('rga', 0, log0)
        collect.check_eval_pool_ok_marker('rga', 1, log1)
        collect.check_eval_pool_ok_marker('overt', 1, log1)
        collect.check_eval_pool_ok_marker('baseline', 1, '')
        with self.assertRaises(ValueError):
            collect.check_eval_pool_ok_marker('rga', 0, log1)
        with self.assertRaises(ValueError):
            collect.check_eval_pool_ok_marker('rgb', 1, log0)
        with self.assertRaises(ValueError):
            collect.check_eval_pool_ok_marker('overt', 1, 'no marker\n')


class DefaultOffBitIdentityTest(unittest.TestCase):
    """Verify default-off (both flags 0) produces identical config state."""

    def test_model_config_defaults(self):
        """ModelConfig defaults: a1_pool=0, role_row_fallback=0."""
        # Read model.h and verify the default member initializers.
        model_h = (REPO / 'src' / 'model.h').read_text()
        self.assertIn('int a1_pool = 0;', model_h)
        self.assertIn('int role_row_fallback = 0;', model_h)

    def test_infer_usage_lists_both_flags(self):
        """infer.cpp usage string mentions both flags."""
        infer_cpp = (REPO / 'src' / 'infer.cpp').read_text()
        self.assertIn('[--role-row-fallback] [--a1-pool]', infer_cpp)

    def test_train_parse_has_both(self):
        """train.cpp parse_args handles both flags (rrf=reject, a1=accept)."""
        train_cpp = (REPO / 'src' / 'train.cpp').read_text()
        self.assertIn('kRoleRowFallbackFlag', train_cpp)
        self.assertIn('"--a1-pool"', train_cpp)
        self.assertIn('infer-only', train_cpp)

    def test_infer_parse_has_both(self):
        """infer.cpp parse_args handles both flags."""
        infer_cpp = (REPO / 'src' / 'infer.cpp').read_text()
        self.assertIn('kRoleRowFallbackFlag', infer_cpp)
        self.assertIn('"--a1-pool"', infer_cpp)

    def test_infer_cfg_sets_both(self):
        """infer.cpp main() sets both cfg fields."""
        infer_cpp = (REPO / 'src' / 'infer.cpp').read_text()
        self.assertIn('cfg.role_row_fallback = args.role_row_fallback ? 1 : 0;',
                      infer_cpp)
        self.assertIn('cfg.role_row_split = args.split;', infer_cpp)
        self.assertIn('cfg.a1_pool = args.a1_pool ? 1 : 0;', infer_cpp)

    def test_model_cu_validates_a1_pool(self):
        """model.cu init validates a1_pool ∈ {0,1}."""
        model_cu = (REPO / 'src' / 'model.cu').read_text()
        self.assertIn('a1_pool must be 0 or 1', model_cu)

    def test_model_cu_role_row_allowlist(self):
        """model.cu validate_inputs checks role-row split allowlist."""
        model_cu = (REPO / 'src' / 'model.cu').read_text()
        self.assertIn('role_row_fallback_split_allowed', model_cu)
        self.assertIn('span_guard_row_allowed', model_cu)

    def test_option_pool_kernel_takes_a1_mode(self):
        """option_pool_kernel signature includes a1_mode parameter."""
        model_cu = (REPO / 'src' / 'model.cu').read_text()
        self.assertIn('int a1_mode, int decide_id', model_cu)

    def test_colab_infer_forwards_a1(self):
        """Integration fix verified: colab infer command includes a1-pool."""
        colab_py = (REPO / 'colab_run.py').read_text()
        # Find the build_run_command infer return block and verify --a1-pool
        # forwarding is present there.
        start = colab_py.index('def build_run_command')
        end = colab_py.index('def ', start + 1)
        build_fn = colab_py[start:end]
        infer_start = build_fn.index('if args.infer:')
        infer_block = build_fn[infer_start:]
        self.assertIn('--a1-pool', infer_block)


if __name__ == '__main__':
    unittest.main(verbosity=2)
