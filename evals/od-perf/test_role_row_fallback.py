#!/usr/bin/env python3
"""Hermetic CPU tests for the infer-only role-row runtime fallback.

Implements the testable half of the od-review-2 (2026-12-22) design ruling
for the role-row recovery arm (conditions 1-7). Synthetic fixtures only; no
GPU, no CUDA compiler, no real OD data, no provider, no peer worktree. The
pre-GPU gate on the ACTUAL recovery rows lives in
evals/od-perf/odperf_role_row_cpu_gate.py (run manually against the private
dir; emits aggregate-only reports).

Covers:
  1. C++ CPU harness (tools/role_row_fallback_cpu_test.cpp) built with
     ASan/UBSan and run on synthetic fixtures: production host span-guard
     decision (shared code with src/model.cu), narrow-bypass proof (lens/ks/
     token/role-image checks still fire under the opt-in), split allowlist,
     exact device detect+fallback port (pool_ok=0 on malformed rows, live
     pooled positive control), MODE-AWARE per-row pool_ok enforcement
     predicate (od-role-a1: canonical a1_mode=0 pool_ok=0-only; a1_mode=1
     allows the complete-A1-grammar pooled readout and keeps the fail-closed
     [DECIDE] fallback), the A1 grammar port with every fail class, and
     flag-OFF vs flag-ON bit-identity on control rows (canonical and A1).
  2. Cross-implementation check: harness pool_ok/headers_found (canonical)
     and a1_pool_ok/spans (A1) vs the independent Python ports
     diag.simulate_pool_ok / diag.simulate_a1_pool_ok on the same fixtures.
  3. CLI enforcement end-to-end: infer.cpp/train.cpp compiled with a stub
     create_model — flag + non-allowlisted split exits 1; flag + multi-row
     allowlisted split exits 1; flag + pinned one-row split reaches model
     creation with the opt-in state logged; default-off unchanged; train
     hard-rejects the flag with exit 1.
  4. Clang host-syntax pass over src/model.cu (temporary CUDA runtime stub).
  5. Runner forwarding (modal_run.py / colab_run.py): flag forwarded on
     infer only, absent by default, rejected for training, never leaked into
     train commands.
  6. Collector opt-in state checks (odperf_collect.check_role_row_fallback_flag).

Run from the repo root:
    python3 evals/od-perf/test_role_row_fallback.py -v
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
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


phase1 = load_module('rr_phase1', REPO / 'tasks' / 'phase1' / 'gen.py')
diag = load_module('rr_diag', REPO / 'evals/od-perf' / 'odperf_diagnose.py')
colab_run = load_module('rr_colab', REPO / 'colab_run.py')
modal_run = load_module('rr_modal', REPO / 'modal_run.py')
collect = load_module('rr_collect', REPO / 'evals/od-perf' / 'odperf_collect.py')
gem4_test = load_module('rr_gem4_test', REPO / 'tools' / 'test_gem4_readout.py')

T = 64          # synthetic max_seq_len
K_MAX = 8       # synthetic k_max
FLAG = '--role-row-fallback'

# Test-only stub: proves how far the real infer/train main() gets before
# model creation without needing CUDA. Exits 0 with a marker when reached.
CREATE_MODEL_STUB = r'''
#include "src/model.h"
#include <cstdio>
#include <cstdlib>
Model* create_model() {
    std::printf("STUB_CREATE_MODEL_REACHED\n");
    std::fflush(stdout);
    std::exit(0);
}
'''


def build_fixtures(root: Path, rga_rows: int = 1) -> dict:
    """Synthetic vocab/meta/split binaries. Returns the id map used."""
    root.mkdir(parents=True, exist_ok=True)
    vocab = phase1.build_vocab()
    roles = phase1.build_option_roles(vocab, K_MAX)
    meta = {
        'vocab_size': len(vocab),
        'max_seq_len': T,
        'k_max': K_MAX,
        'num_train': 0,
        'num_val': 0,
        'pad_token': vocab['[PAD]'],
        'unk_token': vocab['[UNK]'],
        'cls_token': vocab['[CLS]'],
        'sep_token': vocab['[SEP]'],
        'decide_token': vocab['[DECIDE]'],
        'option_roles': roles,
    }
    (root / 'vocab.json').write_text(json.dumps(vocab))
    (root / 'meta.json').write_text(
        json.dumps(meta, indent=2, sort_keys=True) + '\n')

    kw = roles['option_keyword_ids'][0]
    colon = roles['colon_ids'][0]
    num1 = roles['option_number_ids']['1']
    excluded = ({vocab['[PAD]'], vocab['[UNK]'], vocab['[CLS]'],
                 vocab['[SEP]'], vocab['[DECIDE]'], kw, colon, num1}
                | set(roles['numeric_value_ids'])
                | set(roles['option_number_ids'].values())
                | set(roles['colon_ids']) | set(roles['option_keyword_ids']))
    prose = next(i for i in range(len(vocab)) if i not in excluded)
    ids = {'cls': vocab['[CLS]'], 'sep': vocab['[SEP]'],
           'decide': vocab['[DECIDE]'], 'pad': vocab['[PAD]'],
           'kw': kw, 'colon': colon, 'num1': num1, 'prose': prose}

    def row(tokens, k):
        assert len(tokens) <= T
        return (tokens + [ids['pad']] * (T - len(tokens)), len(tokens), k)

    # Malformed row A: "option <num1>" with no colon -> host guard rejects
    # (malformed header candidate); device header grammar incomplete ->
    # headers_found=0, n != K -> pool_ok=0.
    row_a = row([ids['cls'], prose, kw, num1, prose, prose, ids['sep'],
                 prose, prose, ids['decide']], 2)
    # Malformed row B: "option :" (colon before any number) -> host guard
    # rejects; device header_number=0 -> pool_ok=0.
    row_b = row([ids['cls'], prose, kw, colon, prose, prose, ids['sep'],
                 prose, ids['decide']], 3)
    # Control rows: plain prose pre-SEP, no header candidates at all.
    controls = [row([ids['cls'], prose, prose, prose, ids['sep'],
                     prose, prose, ids['decide']], k) for k in (1, 2, 3)]

    def write_split(split, rows):
        n = len(rows)
        toks = []
        for tokens, _ln, _k in rows:
            toks.extend(tokens)
        (root / f'{split}_tokens.bin').write_bytes(
            struct.pack(f'<{len(toks)}H', *toks))
        (root / f'{split}_len.bin').write_bytes(
            struct.pack(f'<{n}i', *[r[1] for r in rows]))
        (root / f'{split}_k.bin').write_bytes(
            struct.pack(f'<{n}i', *[r[2] for r in rows]))
        targets = []
        for _t, _ln, k in rows:
            targets.extend([1.0 / k] * k + [0.0] * (K_MAX - k))
        (root / f'{split}_target.bin').write_bytes(
            struct.pack(f'<{len(targets)}f', *targets))
        (root / f'{split}_outcome.bin').write_bytes(
            struct.pack(f'<{n}i', *([0] * n)))

    write_split('odrec_rg_a', [row_a] * rga_rows)
    write_split('odrec_rg_b', [row_b])
    write_split('odrec', controls)
    return ids


def read_split_rows(root: Path, split: str):
    """Read back a synthetic split as (tokens[T], len, K) per row."""
    meta = json.loads((root / 'meta.json').read_text())
    n = (root / f'{split}_len.bin').stat().st_size // 4
    toks = struct.unpack(f'<{n * T}H',
                         (root / f'{split}_tokens.bin').read_bytes())
    lens = struct.unpack(f'<{n}i', (root / f'{split}_len.bin').read_bytes())
    ks = struct.unpack(f'<{n}i', (root / f'{split}_k.bin').read_bytes())
    rows = []
    for i in range(n):
        rows.append((list(toks[i * T:(i + 1) * T]), lens[i], ks[i]))
    return rows, meta


def compile_cpp(sources, out: Path, extra=(), sanitizers='prefer'):
    """Build a C++ binary; returns (sanitizers_active, compiler).

    sanitizers='prefer': use ASan/UBSan when a working toolchain exists,
    else fall back to a plain build. 'require': raise when no sanitized
    build succeeds (the pre-GPU gate). 'never': plain build.
    g++ on some hosts has a broken libasan symlink, so several compilers
    are tried ($CXX, clang++, g++).
    """
    candidates = []
    if os.environ.get('CXX'):
        candidates.append(os.environ['CXX'])
    candidates += ['clang++', 'g++']
    tried = []
    for cxx in dict.fromkeys(candidates):
        if not shutil.which(cxx):
            continue
        base = [cxx, '-std=c++17', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
                '-I', str(REPO)] + list(extra) + [str(s) for s in sources]
        if sanitizers != 'never':
            san = (base[:1] + ['-fsanitize=address,undefined',
                               '-fno-omit-frame-pointer',
                               '-fno-sanitize-recover=all'] + base[1:]
                   + ['-o', str(out)])
            compiled = subprocess.run(san, capture_output=True, text=True,
                                      timeout=300)
            if compiled.returncode == 0:
                return True, cxx
            tried.append(f'{cxx} sanitized: {compiled.stderr.strip()[:160]}')
            if sanitizers == 'require':
                continue
        plain = base + ['-o', str(out)]
        compiled = subprocess.run(plain, capture_output=True, text=True,
                                  timeout=300)
        if compiled.returncode == 0:
            if sanitizers == 'require':
                tried.append(f'{cxx} plain build succeeded but sanitizers '
                             'were required')
                continue
            return False, cxx
        tried.append(f'{cxx} plain: {compiled.stderr.strip()[:160]}')
    raise RuntimeError('no working C++ toolchain: ' + ' | '.join(tried))


def run_binary(argv, **kwargs):
    env = dict(os.environ)
    env['ASAN_OPTIONS'] = 'detect_leaks=1:halt_on_error=1'
    env['UBSAN_OPTIONS'] = 'halt_on_error=1:print_stacktrace=1'
    return subprocess.run(argv, capture_output=True, text=True, timeout=300,
                          env=env, **kwargs)


class CpuHarnessTest(unittest.TestCase):
    """ASan/UBSan C++ harness on synthetic fixtures + Python cross-check."""

    def test_synthetic_suite_and_python_cross_check(self):
        with tempfile.TemporaryDirectory(prefix='rr-fixtures-') as tmp:
            root = Path(tmp)
            fix = root / 'fixtures'
            build_fixtures(fix)
            exe = root / 'role_row_fallback_cpu_test'
            sanitizers, cxx = compile_cpp(
                [REPO / 'tools' / 'role_row_fallback_cpu_test.cpp'], exe)
            print(f'CPU harness compiler={cxx} sanitizers={sanitizers}',
                  flush=True)
            self.assertTrue(
                sanitizers,
                'ASan/UBSan toolchain unavailable; the no-UB gate requires it')
            run = run_binary([str(exe), 'synthetic', str(fix)])
            print(run.stdout, end='', flush=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn('ROLE_ROW_CPU_TEST_OK', run.stdout)
            if sanitizers:
                self.assertNotIn('Sanitizer', run.stderr)

            # Cross-implementation check: the harness port must agree with
            # the independent Python port diag.simulate_pool_ok on the same
            # synthetic rows (pool_ok and headers_found).
            meta = json.loads((fix / 'meta.json').read_text())
            roles = meta['option_roles']
            observed = {m[0]: (m[1], m[2]) for m in re.findall(
                r'row (\S+): .*pool_ok=(\d+) headers_found=(\d+)',
                run.stdout)}
            self.assertEqual(set(observed), {'odrec_rg_a', 'odrec_rg_b'})
            for split in ('odrec_rg_a', 'odrec_rg_b', 'odrec'):
                rows, _ = read_split_rows(fix, split)
                for tokens, valid_len, k in rows:
                    sim = diag.simulate_pool_ok(tokens, valid_len, k, roles,
                                                meta['vocab_size'])
                    self.assertEqual(sim['pool_ok'], 0,
                                     f'{split} python sim pool_ok')
                    if split in observed:
                        self.assertEqual(int(observed[split][0]),
                                         sim['pool_ok'],
                                         f'{split} harness/sim pool_ok agree')
                        self.assertEqual(int(observed[split][1]),
                                         sim['headers_found'],
                                         f'{split} harness/sim headers agree')

            # A1 mode (od-role-a1): the harness A1 port must agree with the
            # independent Python A1 port diag.simulate_a1_pool_ok on the same
            # rows, and the mode-aware enforcement aggregates must hold.
            observed_a1 = {m[0]: m[1:] for m in re.findall(
                r'row_a1 (\S+): a1_pool_ok=(\d+) a1_spans=(\d+) '
                r'a1_enforcement=(\w+) canon_enforcement=(\w+)', run.stdout)}
            self.assertEqual(set(observed_a1), {'odrec_rg_a', 'odrec_rg_b'})
            for split in ('odrec_rg_a', 'odrec_rg_b'):
                rows, _ = read_split_rows(fix, split)
                tokens, valid_len, k = rows[0]
                sim_a1 = diag.simulate_a1_pool_ok(tokens, valid_len, k, roles,
                                                  K_MAX)
                self.assertEqual(int(observed_a1[split][0]), sim_a1['pool_ok'],
                                 f'{split} harness/sim A1 pool_ok agree')
                self.assertEqual(int(observed_a1[split][1]),
                                 sim_a1['spans_found'],
                                 f'{split} harness/sim A1 spans agree')
                # a1_mode=1 enforcement allows every pool state; canonical
                # enforcement stays pool_ok=0-only (pass on these rows).
                self.assertEqual(observed_a1[split][2], 'allow')
                self.assertEqual(observed_a1[split][3], 'pass')
            m = re.search(
                r'a1_grammar_suite: complete_pool_ok=(\d+) fail_class_rows=(\d+) '
                r'fallback_final_D_allowed=(\d+) fallback_hard_exit=(\d+) '
                r'host_rejected_k=(\d+) '
                r'canonical_enforcement_on_pooled=(\w+)', run.stdout)
            self.assertIsNotNone(m, 'a1_grammar_suite aggregate line missing')
            self.assertEqual(int(m.group(1)), 1, 'complete A1 grammar pools')
            self.assertEqual(int(m.group(2)), 8, 'every A1 fail class covered')
            self.assertEqual(int(m.group(3)), 5,
                             'unambiguous final-D fallback rows allowed')
            self.assertEqual(int(m.group(4)), 2,
                             'early/missing-D fallback rows hard-exit fail-closed')
            self.assertEqual(int(m.group(5)), 1, 'out-of-range K rejected at host')
            self.assertEqual(m.group(6), 'fires',
                             'canonical enforcement still fires on pooled')
            mb = re.search(
                r'multibatch: batches_run=(\d+) canonical_later_batch_negative=(\w+) '
                r'a1_later_batch_negative=(\w+) '
                r'default_off_later_batch=(\w+) fail_closed_stop=(\d+)', run.stdout)
            self.assertIsNotNone(mb, 'multibatch aggregate line missing')
            self.assertEqual(int(mb.group(1)), 2,
                             'later-batch negative fires at batch 2 and stops')
            self.assertEqual(mb.group(2), 'fires',
                             'canonical later-batch negative fires')
            self.assertEqual(mb.group(3), 'fires',
                             'A1 later-batch negative fires')
            self.assertEqual(mb.group(4), 'unchecked_by_design',
                             'default-off later batch unchecked (narrowed claim)')
            self.assertEqual(int(mb.group(5)), 1, 'fail-closed stop')


class A1ModeAwareTest(unittest.TestCase):
    """od-role-a1 mode-aware role-fallback semantics (a1_pool=1 x rrf).

    Covers the new enforcement cell: under the allowlisted opt-in, canonical
    a1_pool=0 keeps the pool_ok=0-only hard exit; a1_pool=1 allows the
    complete-A1-grammar pooled readout (pool_ok=1) and keeps the fail-closed
    [DECIDE] fallback (pool_ok=0). Every A1 fail class stays fail-closed.
    """

    def _a1_cases(self, ids, k_max):
        """Programmatic A1-contract rows: complete grammar + every fail class."""
        P, S, D = ids['prose'], ids['sep'], ids['decide']
        stop = min(k_max, 16)  # kOptionPoolMaxK
        too_many = [P, S, P, S] + [P, S] * (stop + 1) + [D]
        return [
            ('complete', [P, S, P, S, P, P, S, P, S, D], 2, 1, None),
            ('missing_sep2', [P, S, P, P, D], 1, 0,
             'missing_sep2_or_final_decide'),
            ('missing_final_decide', [P, S, P, S, P, S, P], 1, 0,
             'missing_sep2_or_final_decide'),
            ('empty_span', [P, S, P, S, S, P, S, D], 2, 0, 'empty_span'),
            ('too_many_spans', too_many, k_max, 0, 'too_many_spans'),
            ('trailing_tokens', [P, S, P, S, P, S, P, P, D], 1, 0,
             'trailing_tokens_before_decide'),
            ('k_mismatch', [P, S, P, S, P, S, D], 2, 0, 'k_mismatch'),
            ('no_spans', [P, S, P, S, D], 0, 0, 'no_spans'),
            # Reviewer counterexample (od-review-4 ISSUE 1): early PLUS final
            # [DECIDE]; A1 pool_ok=0 via k_mismatch, and the fallback would
            # read the early [DECIDE] — the model guard hard-exits this shape.
            ('early_plus_final_D', [P, S, D, S, P, S, D], 2, 0, 'k_mismatch'),
        ]

    def test_a1_sim_complete_and_every_fail_class(self):
        with tempfile.TemporaryDirectory(prefix='rr-a1sim-') as tmp:
            fix = Path(tmp) / 'fixtures'
            ids = build_fixtures(fix)
            meta = json.loads((fix / 'meta.json').read_text())
            roles = meta['option_roles']
            for name, tokens, k, expect_ok, expect_fail in self._a1_cases(ids, K_MAX):
                sim = diag.simulate_a1_pool_ok(tokens, len(tokens), k, roles,
                                               K_MAX)
                self.assertEqual(sim['pool_ok'], expect_ok, name)
                self.assertEqual(sim['first_fail'], expect_fail, name)

    def test_mode_aware_enforcement_source(self):
        """model.cu enforcement is mode-aware with the final-D guard (v2)."""
        model_cu = (REPO / 'src' / 'model.cu').read_text()
        self.assertIn('const bool role_row_opt_in = config.role_row_fallback != 0;',
                      model_cu)
        self.assertIn('const bool enforce_pool_ok_zero = role_row_opt_in && !a1_mode;',
                      model_cu)
        # A1 fallback guard: unambiguous final [DECIDE] at valid_len-1 or exit.
        self.assertIn('unambiguous final [DECIDE] at valid_len-1', model_cu)
        self.assertIn('h_decide_pos[b] != lens[b] - 1', model_cu)
        # Per-row copy under any opt-in or a1_mode (every batch, not first-only).
        self.assertIn('if (!eval_pool_reported_ || role_row_opt_in || a1_mode)',
                      model_cu)
        # All-row per-batch pool_ok evidence under a1_pool=1.
        self.assertIn('eval_batch_pool_ok=%d/%d', model_cu)
        # The opt-in remains allowlist-scoped and infer-only.
        self.assertIn('role_row_fallback_split_allowed', model_cu)
        self.assertIn('is infer-only; train hard-rejects it', model_cu)

    def test_allowlist_exact_four_splits(self):
        model_h = (REPO / 'src' / 'model.h').read_text()
        for split in ('odrec_rg_a', 'odrec_rg_b', 'odarm2_rg_a', 'odarm2_rg_b'):
            self.assertIn(f'split == "{split}"', model_h)
        self.assertNotIn('odrec_rg_c', model_h)
        self.assertNotIn('odarm2_rg_c', model_h)
        self.assertNotIn('split == "odarm2"', model_h)

    def test_default_off_bit_identical_source(self):
        """Default-off config defaults unchanged (bit-identity by construction)."""
        model_h = (REPO / 'src' / 'model.h').read_text()
        self.assertIn('int a1_pool = 0;', model_h)
        self.assertIn('int role_row_fallback = 0;', model_h)

    def test_collector_pool_ok_marker_mode_aware(self):
        """The eval_pool_ok marker expectation follows the arm mode."""
        log0 = 'model diagnostic: eval_pool_ok=0/1\n'
        log1 = 'model diagnostic: eval_pool_ok=1/1\n'
        collect.check_eval_pool_ok_marker('rga', 0, log0)
        collect.check_eval_pool_ok_marker('rgb', 0, log0)
        collect.check_eval_pool_ok_marker('overt', 0, log0)
        collect.check_eval_pool_ok_marker('rga', 1, log1)
        collect.check_eval_pool_ok_marker('rgb', 1, log1)
        collect.check_eval_pool_ok_marker('overt', 1, log1)
        collect.check_eval_pool_ok_marker('baseline', 0, '')
        collect.check_eval_pool_ok_marker('baseline', 1, '')
        with self.assertRaises(ValueError):
            collect.check_eval_pool_ok_marker('rga', 0, log1)
        with self.assertRaises(ValueError):
            collect.check_eval_pool_ok_marker('rga', 1, log0)
        with self.assertRaises(ValueError):
            collect.check_eval_pool_ok_marker('overt', 1, 'no marker\n')

    def test_collector_batch_pool_ok_markers_all_row(self):
        """All-row per-batch pool_ok evidence at a1_pool=1 (lead gap closure)."""
        line = 'model diagnostic: eval_batch_pool_ok=1/1\n'
        # a1_pool=1: exactly n fully-pooled lines required.
        collect.check_eval_batch_pool_ok_markers('overt', 1, 3, line * 3)
        collect.check_eval_batch_pool_ok_markers('rga', 1, 1, line)
        # No-op for canonical / baseline.
        collect.check_eval_batch_pool_ok_markers('overt', 0, 3, '')
        collect.check_eval_batch_pool_ok_markers('baseline', 1, 3, '')
        # Fail closed: missing lines, wrong count, partially-pooled line.
        with self.assertRaises(ValueError):
            collect.check_eval_batch_pool_ok_markers('overt', 1, 3, line * 2)
        with self.assertRaises(ValueError):
            collect.check_eval_batch_pool_ok_markers('overt', 1, 2, line * 3)
        with self.assertRaises(ValueError):
            collect.check_eval_batch_pool_ok_markers(
                'overt', 1, 2, line + 'model diagnostic: eval_batch_pool_ok=0/1\n')
        with self.assertRaises(ValueError):
            collect.check_eval_batch_pool_ok_markers('rga', 1, 1, 'no lines\n')


PARENT_SHA = 'a62bcd5dc3772a1e8ac56f46cc122336a72aac39'


def build_parent_harness(parent_dir: Path, out: Path) -> str:
    """Build the PARENT (a62bcd5) CPU harness from a git archive export.

    Uses -I pointing ONLY at the parent export so the parent headers are
    compiled, never the working tree's. Sanitizers preferred, plain fallback.
    Returns the compiler used.
    """
    src = parent_dir / 'tools' / 'role_row_fallback_cpu_test.cpp'
    for cxx in ['clang++', 'g++']:
        if not shutil.which(cxx):
            continue
        base = [cxx, '-std=c++17', '-O1', '-g', '-Wall', '-Wextra', '-Werror',
                '-I', str(parent_dir), str(src)]
        for san in (['-fsanitize=address,undefined', '-fno-omit-frame-pointer',
                     '-fno-sanitize-recover=all'], []):
            r = subprocess.run(base[:1] + san + base[1:] + ['-o', str(out)],
                               capture_output=True, text=True, timeout=300)
            if r.returncode == 0:
                return cxx
    raise RuntimeError('parent harness build failed on all compilers')


class ParentAbTest(unittest.TestCase):
    """Real parent-vs-commit default-off A/B (od-review-4 ff6f156 ISSUE 3).

    Builds the parent (a62bcd5) harness from a git archive and the current
    harness from the working tree, runs BOTH on identical synthetic fixtures,
    and proves default-off output identity on every shared aggregate line.
    This replaces the tautological same-port-twice memcmp as default-off
    evidence (that check only proves port flag-independence).
    """

    def test_parent_vs_commit_harness_output_identity(self):
        with tempfile.TemporaryDirectory(prefix='rr-ab-') as tmp:
            root = Path(tmp)
            parent = root / 'parent'
            parent.mkdir()
            archive = subprocess.run(
                ['git', '-C', str(REPO), 'archive', PARENT_SHA, 'src',
                 'tools/role_row_fallback_cpu_test.cpp'],
                capture_output=True, check=True).stdout
            subprocess.run(['tar', '-x', '-C', str(parent)], input=archive,
                           check=True)
            fix = root / 'fixtures'
            build_fixtures(fix)
            parent_exe = root / 'parent_harness'
            new_exe = root / 'new_harness'
            cxx = build_parent_harness(parent, parent_exe)
            _, new_cxx = compile_cpp(
                [REPO / 'tools' / 'role_row_fallback_cpu_test.cpp'], new_exe)
            print(f'parent A/B compilers: parent={cxx} new={new_cxx}', flush=True)
            r_parent = run_binary([str(parent_exe), 'synthetic', str(fix)])
            r_new = run_binary([str(new_exe), 'synthetic', str(fix)])
            self.assertEqual(r_parent.returncode, 0,
                             r_parent.stdout + r_parent.stderr)
            self.assertEqual(r_new.returncode, 0, r_new.stdout + r_new.stderr)
            parent_lines = r_parent.stdout.strip().splitlines()
            new_lines = r_new.stdout.strip().splitlines()
            # Every parent aggregate line except the checks-count line must
            # appear BYTE-IDENTICALLY in the new output (default-off A/B).
            for line in parent_lines:
                if line.startswith('ROLE_ROW_CPU_TEST_OK'):
                    continue
                self.assertIn(line, new_lines,
                              f'parent line missing or changed: {line!r}')
            # OK marker: same prefix; the new build runs a superset of checks.
            p_ok = next(l for l in parent_lines
                        if l.startswith('ROLE_ROW_CPU_TEST_OK'))
            n_ok = next(l for l in new_lines
                        if l.startswith('ROLE_ROW_CPU_TEST_OK'))
            self.assertGreaterEqual(int(n_ok.rsplit('=', 1)[1]),
                                    int(p_ok.rsplit('=', 1)[1]))
            # New-only aggregate lines (A1 mode) must be absent from the
            # parent output — they are additions, not behavior changes.
            for line in new_lines:
                if line.startswith('row_a1 ') or \
                        line.startswith('a1_grammar_suite:'):
                    self.assertNotIn(line, parent_lines)


V1_SHA = 'ff6f156ccb326b68f495bd64c632e244a2e49718'

# Driver compiled against the PRE-FIX (ff6f156) harness: calls the v1 mirror
# (signature: pool_ok_enforcement_fires(const int32_t*, int B, int a1_mode)).
V1_DRIVER = r'''
#define main rr_v1_harness_main
#include "tools/role_row_fallback_cpu_test.cpp"
#undef main
#include <cstdio>
int main() {
    // Early-plus-final-D fallback row (P S D S P S D, K=2): A1 pool_ok=0.
    int32_t pool_ok = 0;
    const bool early_d = pool_ok_enforcement_fires(&pool_ok, 1, 1);
    // Missing-D fallback row: identical pool state under a1_mode=1.
    const bool missing_d = pool_ok_enforcement_fires(&pool_ok, 1, 1);
    std::printf("early_d_fires=%d missing_d_fires=%d\n",
                early_d ? 1 : 0, missing_d ? 1 : 0);
    return 0;
}
'''

# Driver compiled against the CURRENT harness: calls the v3 mirror
# (pool_ok, found, decide_pos, valid_len, opt_in, a1_mode).
V3_DRIVER = r'''
#define main rr_v3_harness_main
#include "tools/role_row_fallback_cpu_test.cpp"
#undef main
#include <cstdio>
int main() {
    // Early-D (first D at pos 2, valid_len 7) -> must fire.
    const bool early_d = pool_ok_enforcement_fires(0, 1, 2, 7, true, 1);
    // Missing-D (found=0, last-position fallback) -> must fire.
    const bool missing_d = pool_ok_enforcement_fires(0, 0, 6, 7, true, 1);
    // Unambiguous final-D fallback row -> must NOT fire (allowed).
    const bool final_d = pool_ok_enforcement_fires(0, 1, 6, 7, true, 1);
    // Pooled row -> must NOT fire (position-independent readout).
    const bool pooled = pool_ok_enforcement_fires(1, 1, 2, 7, true, 1);
    std::printf("early_d_fires=%d missing_d_fires=%d final_d_fires=%d pooled_fires=%d\n",
                early_d ? 1 : 0, missing_d ? 1 : 0, final_d ? 1 : 0,
                pooled ? 1 : 0);
    return 0;
}
'''


def build_driver(driver_src: str, include_dir: Path, out: Path) -> None:
    """Compile a mirror driver against one version's harness source."""
    drv = out.parent / (out.name + '.cpp')
    drv.write_text(driver_src)
    for cxx in ['clang++', 'g++']:
        if not shutil.which(cxx):
            continue
        cmd = [cxx, '-std=c++17', '-O1', '-Wall', '-Wextra', '-Werror',
               '-I', str(include_dir), str(drv), '-o', str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if r.returncode == 0:
            return
    raise RuntimeError(f'driver build failed against {include_dir}')


class PreFixNegativeReproTest(unittest.TestCase):
    """Pre-fix negative repros (lead fix brief SHA f66db3d1…): the early-D and
    missing-D negative cases must NOT be caught on ff6f156 (the gap reproduces
    on the pre-fix code) and MUST be caught on the fix; the later-batch copy
    condition must likewise be absent on ff6f156 and present on the fix."""

    def test_prefix_negative_repros_fail_on_v1_pass_on_fix(self):
        with tempfile.TemporaryDirectory(prefix='rr-prefix-') as tmp:
            root = Path(tmp)
            v1 = root / 'v1'
            v1.mkdir()
            archive = subprocess.run(
                ['git', '-C', str(REPO), 'archive', V1_SHA, 'src',
                 'tools/role_row_fallback_cpu_test.cpp'],
                capture_output=True, check=True).stdout
            subprocess.run(['tar', '-x', '-C', str(v1)], input=archive,
                           check=True)
            # Pre-fix driver: the v1 mirror never fires at a1_mode=1, so the
            # early-D and missing-D violations are NOT caught (gap reproduces).
            v1_exe = root / 'v1_driver'
            build_driver(V1_DRIVER, v1, v1_exe)
            r1 = subprocess.run([str(v1_exe)], capture_output=True, text=True,
                                 timeout=60)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            m1 = dict(re.findall(r'(\w+)=(\d+)', r1.stdout))
            self.assertEqual(m1.get('early_d_fires'), '0',
                             'pre-fix ff6f156 must NOT catch the early-D row '
                             '(gap reproduces)')
            self.assertEqual(m1.get('missing_d_fires'), '0',
                             'pre-fix ff6f156 must NOT catch the missing-D row '
                             '(gap reproduces)')
            # Fix driver: the current mirror catches both and allows only the
            # unambiguous final-D fallback row and pooled rows.
            v3_exe = root / 'v3_driver'
            build_driver(V3_DRIVER, REPO, v3_exe)
            r3 = subprocess.run([str(v3_exe)], capture_output=True, text=True,
                                 timeout=60)
            self.assertEqual(r3.returncode, 0, r3.stderr)
            m3 = dict(re.findall(r'(\w+)=(\d+)', r3.stdout))
            self.assertEqual(m3.get('early_d_fires'), '1',
                             'fix must catch the early-D row')
            self.assertEqual(m3.get('missing_d_fires'), '1',
                             'fix must catch the missing-D row')
            self.assertEqual(m3.get('final_d_fires'), '0',
                             'fix must allow the unambiguous final-D row')
            self.assertEqual(m3.get('pooled_fires'), '0',
                             'fix must allow pooled rows')
            # Later-batch copy condition: absent on ff6f156 (later A1 batches
            # unchecked), present on the fix (every batch copied/checked).
            v1_model = subprocess.run(
                ['git', '-C', str(REPO), 'show',
                 f'{V1_SHA}:src/model.cu'],
                capture_output=True, text=True, check=True).stdout
            self.assertIn('!eval_pool_reported_ || enforce_pool_ok_zero',
                          v1_model)
            self.assertNotIn('role_row_opt_in || a1_mode', v1_model)
            cur_model = (REPO / 'src' / 'model.cu').read_text()
            self.assertIn('if (!eval_pool_reported_ || role_row_opt_in || a1_mode)',
                          cur_model)


class CliEnforcementTest(unittest.TestCase):
    """infer.cpp/train.cpp CLI enforcement via a stub create_model."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='rr-cli-')
        root = Path(cls.tmp.name)
        cls.fix = root / 'fixtures'
        build_fixtures(cls.fix)
        cls.fix_multi = root / 'fixtures_multi'
        build_fixtures(cls.fix_multi, rga_rows=2)
        stub = root / 'create_model_stub.cpp'
        stub.write_text(CREATE_MODEL_STUB)
        cls.infer = root / 'infer_stub'
        cls.train = root / 'train_stub'
        compile_cpp([REPO / 'src' / 'infer.cpp', stub], cls.infer,
                    sanitizers='never')
        compile_cpp([REPO / 'src' / 'train.cpp', stub], cls.train,
                    sanitizers='never')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_infer(self, *argv):
        return run_binary([str(self.infer)] + list(argv))

    def test_flag_rejected_on_non_allowlisted_split(self):
        r = self.run_infer('--data', str(self.fix), '--split', 'odrec',
                           '--num-examples', '0', FLAG)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn('odrec_rg_* and odarm2_rg_*', r.stderr)
        self.assertNotIn('STUB_CREATE_MODEL_REACHED', r.stdout)

    def test_flag_rejected_on_multirow_allowlisted_split(self):
        r = self.run_infer('--data', str(self.fix_multi),
                           '--split', 'odrec_rg_a', '--num-examples', '0',
                           FLAG)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn('one-row', r.stderr)
        self.assertNotIn('STUB_CREATE_MODEL_REACHED', r.stdout)

    def test_flag_accepted_on_pinned_one_row_split(self):
        r = self.run_infer('--data', str(self.fix), '--split', 'odrec_rg_a',
                           '--num-examples', '0', FLAG)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('STUB_CREATE_MODEL_REACHED', r.stdout)
        self.assertIn('role_row_fallback: on split=odrec_rg_a', r.stdout)

    def test_default_off_unchanged_and_logged(self):
        for split in ('odrec_rg_a', 'odrec'):
            r = self.run_infer('--data', str(self.fix), '--split', split,
                               '--num-examples', '0')
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn('STUB_CREATE_MODEL_REACHED', r.stdout)
            self.assertIn(f'role_row_fallback: off split={split}', r.stdout)

    def test_train_hard_rejects_flag(self):
        r = run_binary([str(self.train), '--time-budget', '60', FLAG])
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn('infer-only', r.stderr)
        self.assertNotIn('STUB_CREATE_MODEL_REACHED', r.stdout)

    def test_train_without_flag_parses_normally(self):
        # Control: without the flag, arg parsing succeeds and main fails
        # later at meta load (different message, same exit code 1).
        r = run_binary([str(self.train), '--time-budget', '60',
                        '--data', '/nonexistent-rr-dir'])
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn('meta load error', r.stderr)
        self.assertNotIn('infer-only', r.stderr)


class CudaHostSyntaxTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('clang++'), 'clang++ not available')
    def test_model_cu_host_syntax_with_temporary_stub(self):
        with tempfile.TemporaryDirectory(prefix='rr-clang-stub-') as tmp:
            root = Path(tmp)
            (root / 'cuda_runtime.h').write_text(
                gem4_test.CLANG_CUDA_RUNTIME_STUB)
            prefix = root / 'prefix.h'
            prefix.write_text(gem4_test.CLANG_CUDA_PREFIX)
            command = [
                shutil.which('clang++'), '-x', 'cuda', '--cuda-host-only',
                '-nocudainc', '-nocudalib', '-std=c++17', '-D__CUDACC__=1',
                '-I', str(root), '-I', str(REPO),
                '-include', str(prefix), '-fsyntax-only',
                str(REPO / 'src' / 'model.cu'),
            ]
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=300)
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            self.assertEqual(result.stderr, '')


class RunnerForwardingTest(unittest.TestCase):
    """modal_run.py / colab_run.py: infer-only forwarding, fail-closed."""

    def modal_args(self, **overrides):
        parser = modal_run.build_parser()
        args = parser.parse_args(
            ['--gpu', 'T4', '--time-budget', '600', '--infer',
             '--split', 'odrec_rg_a', '--num-examples', '0',
             '--seq-len', '1024'])
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def colab_args(self, **overrides):
        parser = colab_run.build_parser()
        args = parser.parse_args(
            ['--gpu', 'T4', '--time-budget', '600', '--infer',
             '--split', 'odrec_rg_a', '--num-examples', '0',
             '--seq-len', '1024'])
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_modal_infer_forwards_flag(self):
        cmd = modal_run.build_command(self.modal_args(role_row_fallback=True))
        self.assertIn(FLAG, cmd)
        self.assertIn('./build/infer', cmd)
        self.assertNotIn('./build/train', cmd)

    def test_modal_infer_flag_absent_by_default(self):
        cmd = modal_run.build_command(self.modal_args())
        self.assertNotIn(FLAG, cmd)

    def test_modal_train_rejected_with_flag(self):
        parser = modal_run.build_parser()
        args = parser.parse_args(['--gpu', 'T4', '--time-budget', '600',
                                  '--max-steps', '50', FLAG])
        with self.assertRaises(SystemExit):
            modal_run.validate_args(parser, args)

    def test_modal_train_command_never_contains_flag(self):
        # Defense in depth: even if validation were bypassed, the flag is
        # only rendered in the infer branch.
        cmd = modal_run.build_command(
            self.modal_args(infer=False, role_row_fallback=True,
                            max_steps=50))
        self.assertIn('./build/train', cmd)
        self.assertNotIn(FLAG, cmd)

    def test_colab_infer_forwards_flag(self):
        cmd = colab_run.build_run_command(
            self.colab_args(role_row_fallback=True))
        self.assertIn(FLAG, cmd)
        self.assertIn('./build/infer', cmd)
        self.assertNotIn('./build/train', cmd)

    def test_colab_infer_flag_absent_by_default(self):
        cmd = colab_run.build_run_command(self.colab_args())
        self.assertNotIn(FLAG, cmd)

    def test_colab_train_rejected_with_flag(self):
        parser = colab_run.build_parser()
        args = parser.parse_args(['--gpu', 'T4', '--time-budget', '600',
                                  '--max-steps', '50', FLAG])
        with self.assertRaises(SystemExit):
            colab_run.validate_args(parser, args)

    def test_colab_train_command_never_contains_flag(self):
        cmd = colab_run.build_run_command(
            self.colab_args(infer=False, role_row_fallback=True,
                            max_steps=50))
        self.assertIn('./build/train', cmd)
        self.assertNotIn(FLAG, cmd)


class CollectorFlagTest(unittest.TestCase):
    """odperf_collect.check_role_row_fallback_flag fail-closed behavior."""

    INFER_CMD = ('./build/infer --data data --checkpoint checkpoint.bin '
                 '--split {split} --num-examples 0 --seq-len 1024 '
                 '--strict-seq-len {flag}--d-model 128')

    def cmd(self, split, flag):
        return [self.INFER_CMD.format(split=split, flag=flag)]

    def test_rga_accepts_flag_on_everywhere(self):
        collect.check_role_row_fallback_flag(
            'rga', f'--infer --split odrec_rg_a {FLAG}',
            self.cmd('odrec_rg_a', FLAG + ' '),
            'role_row_fallback: on split=odrec_rg_a\n', 'odrec_rg_a')

    def test_rga_rejects_missing_flag_in_extra(self):
        with self.assertRaises(ValueError):
            collect.check_role_row_fallback_flag(
                'rga', '--infer --split odrec_rg_a',
                self.cmd('odrec_rg_a', FLAG + ' '),
                'role_row_fallback: on split=odrec_rg_a\n', 'odrec_rg_a')

    def test_rga_rejects_missing_flag_in_command(self):
        with self.assertRaises(ValueError):
            collect.check_role_row_fallback_flag(
                'rga', f'--infer --split odrec_rg_a {FLAG}',
                self.cmd('odrec_rg_a', ''),
                'role_row_fallback: on split=odrec_rg_a\n', 'odrec_rg_a')

    def test_rga_rejects_missing_state_line(self):
        with self.assertRaises(ValueError):
            collect.check_role_row_fallback_flag(
                'rga', f'--infer --split odrec_rg_a {FLAG}',
                self.cmd('odrec_rg_a', FLAG + ' '), 'no state line\n',
                'odrec_rg_a')

    def test_rga_rejects_wrong_state_line(self):
        with self.assertRaises(ValueError):
            collect.check_role_row_fallback_flag(
                'rga', f'--infer --split odrec_rg_a {FLAG}',
                self.cmd('odrec_rg_a', FLAG + ' '),
                'role_row_fallback: off split=odrec_rg_a\n', 'odrec_rg_a')

    def test_baseline_rejects_flag_present(self):
        with self.assertRaises(ValueError):
            collect.check_role_row_fallback_flag(
                'baseline', f'--infer --split odrec {FLAG}',
                self.cmd('odrec', FLAG + ' '),
                'role_row_fallback: off split=odrec\n', 'odrec')

    def test_overt_rejects_flag_in_command(self):
        with self.assertRaises(ValueError):
            collect.check_role_row_fallback_flag(
                'overt', '--infer --split odrec',
                self.cmd('odrec', FLAG + ' '),
                'role_row_fallback: off split=odrec\n', 'odrec')

    def test_baseline_accepts_flag_absent_with_off_state(self):
        collect.check_role_row_fallback_flag(
            'baseline', '--infer --split odrec', self.cmd('odrec', ''),
            'role_row_fallback: off split=odrec\n', 'odrec')

    def test_overt_rejects_missing_off_state_line(self):
        with self.assertRaises(ValueError):
            collect.check_role_row_fallback_flag(
                'overt', '--infer --split odrec', self.cmd('odrec', ''),
                'no state line\n', 'odrec')


class CollectorA1PoolFlagTest(unittest.TestCase):
    """odperf_collect.check_a1_pool_flag fail-closed train+infer enforcement."""

    INFER_CMD = ('./build/infer --data data --checkpoint checkpoint.bin '
                 '--split {split} --num-examples 0 --seq-len 1024 '
                 '--strict-seq-len {flag}--d-model 128')
    INFER_LOG_OFF = ('model: d_model=128 n_heads=4 n_layers=4 d_ff=512 k_max=8 '
                     'params=123 device=cpu a1_pool=0\n')
    INFER_LOG_ON = ('model: d_model=128 n_heads=4 n_layers=4 d_ff=512 k_max=8 '
                    'params=123 device=cpu a1_pool=1\n')
    TRAIN_LOG_OFF = ('model: d_model=128 n_heads=4 n_layers=4 d_ff=512 k_max=8 '
                     'params=123 (0.12M) device=cpu brier_aux=0.0000 a1_pool=0\n')
    TRAIN_LOG_ON = ('model: d_model=128 n_heads=4 n_layers=4 d_ff=512 k_max=8 '
                    'params=123 (0.12M) device=cpu brier_aux=0.0000 a1_pool=1\n')

    def cmd(self, split, flag):
        return [self.INFER_CMD.format(split=split, flag=flag)]

    # --- default-off (expected_a1_pool=0) ---

    def test_off_accepts_absent_everywhere(self):
        collect.check_a1_pool_flag(
            '--infer --split odrec', self.cmd('odrec', ''),
            self.INFER_LOG_OFF, 0)

    def test_off_rejects_flag_in_extra(self):
        with self.assertRaises(ValueError):
            collect.check_a1_pool_flag(
                '--infer --split odrec --a1-pool', self.cmd('odrec', ''),
                self.INFER_LOG_OFF, 0)

    def test_off_rejects_flag_in_command(self):
        with self.assertRaises(ValueError):
            collect.check_a1_pool_flag(
                '--infer --split odrec', self.cmd('odrec', '--a1-pool '),
                self.INFER_LOG_OFF, 0)

    def test_off_rejects_wrong_log_state(self):
        with self.assertRaises(ValueError):
            collect.check_a1_pool_flag(
                '--infer --split odrec', self.cmd('odrec', ''),
                self.INFER_LOG_ON, 0)

    def test_off_rejects_missing_log_state(self):
        with self.assertRaises(ValueError):
            collect.check_a1_pool_flag(
                '--infer --split odrec', self.cmd('odrec', ''),
                'no a1_pool marker\n', 0)

    # --- opt-in (expected_a1_pool=1) ---

    def test_on_accepts_present_everywhere(self):
        collect.check_a1_pool_flag(
            '--infer --split odrec --a1-pool', self.cmd('odrec', '--a1-pool '),
            self.INFER_LOG_ON, 1)

    def test_on_rejects_missing_flag_in_extra(self):
        with self.assertRaises(ValueError):
            collect.check_a1_pool_flag(
                '--infer --split odrec', self.cmd('odrec', '--a1-pool '),
                self.INFER_LOG_ON, 1)

    def test_on_rejects_missing_flag_in_command(self):
        with self.assertRaises(ValueError):
            collect.check_a1_pool_flag(
                '--infer --split odrec --a1-pool', self.cmd('odrec', ''),
                self.INFER_LOG_ON, 1)

    def test_on_rejects_wrong_log_state(self):
        with self.assertRaises(ValueError):
            collect.check_a1_pool_flag(
                '--infer --split odrec --a1-pool', self.cmd('odrec', '--a1-pool '),
                self.INFER_LOG_OFF, 1)

    # --- train+infer consistency ---

    def test_train_infer_match_off(self):
        collect.check_a1_pool_flag(
            '--infer --split odrec', self.cmd('odrec', ''),
            self.INFER_LOG_OFF, 0, train_log_text=self.TRAIN_LOG_OFF)

    def test_train_infer_match_on(self):
        collect.check_a1_pool_flag(
            '--infer --split odrec --a1-pool', self.cmd('odrec', '--a1-pool '),
            self.INFER_LOG_ON, 1, train_log_text=self.TRAIN_LOG_ON)

    def test_train_infer_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            collect.check_a1_pool_flag(
                '--infer --split odrec', self.cmd('odrec', ''),
                self.INFER_LOG_OFF, 0, train_log_text=self.TRAIN_LOG_ON)

    def test_train_marker_missing_rejected(self):
        with self.assertRaises(ValueError):
            collect.check_a1_pool_flag(
                '--infer --split odrec', self.cmd('odrec', ''),
                self.INFER_LOG_OFF, 0, train_log_text='no marker\n')


if __name__ == '__main__':
    unittest.main(verbosity=2)
