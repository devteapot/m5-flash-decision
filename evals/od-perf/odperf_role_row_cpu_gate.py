#!/usr/bin/env python3
"""od-perf seat: pre-GPU CPU no-UB gate for the role-row runtime fallback.

Implements od-review-2 (2026-12-22) design ruling condition 6 plus the
od-role-a1 mode-aware extension (v2; addresses od-review-4 ff6f156 ISSUES
1-3): before ANY GPU submit for the role-row recovery arm, port the exact
device detect+fallback path (ASan/UBSan harness pattern,
tools/role_row_fallback_cpu_test.cpp) on BOTH pinned one-row splits' ACTUAL
token sequences from the recovery private dir, proving no UB and —
mode-aware — that
  - canonical a1_mode=0 still observes pool_ok=0 on the actual rows with the
    pool_ok=0-only hard enforcement unchanged, and
  - a1_mode=1 copies/checks pool_ok, found, and the [DECIDE] position for
    EVERY row/batch: the complete A1 post-SEP grammar (pool_ok=1) on the
    actual rows is ALLOWED (pooled readout, position-independent), while
    every A1 fail class keeps pool_ok=0 and a fallback row is allowed ONLY
    with an unambiguous final [DECIDE] (found=1 at valid_len-1) — early or
    missing [DECIDE] hard-exits fail-closed (programmatic suite incl. the
    reviewer's early-plus-final-D counterexample).
Also proves port flag-independence on the same control rows (overt split;
parent-vs-commit default-off A/B lives in the Python ParentAbTest), and
cross-checks the C++ ports against the independent Python ports
(odperf_diagnose.simulate_pool_ok / simulate_a1_pool_ok).

Fail-closed: any hash mismatch, sanitizer-unavailable build, harness
failure, C++/Python disagreement, or a missing compliant A1 pooled path ->
status BLOCKED, exit 1. No GPU, no provider, no pool interaction. The report
is aggregate-only: no row IDs, no token values, no prose, no token positions.

Usage:
  python3 evals/od-perf/odperf_role_row_cpu_gate.py \
      --worktree /home/carlid/dev/m5-rig/wt/od-perf-rrf \
      --private /home/carlid/dev/m5-od-realnl-eval-private/od-perf \
      --report /home/carlid/dev/m5-rig/logs/odperf-role-row-cpu-gate.json \
      --expected-head <sha> \
      --build-aggregate /home/carlid/dev/m5-rig/logs/odperf-recovery-build-aggregate.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[2]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


diag = load_module('rr_gate_diag', REPO / 'evals/od-perf' / 'odperf_diagnose.py')

PHASE_DIR = {'rga': 'rga', 'rgb': 'rgb', 'overt': 'overt'}
PHASE_ITEMS = {'rga': 'rga_items.jsonl', 'rgb': 'rgb_items.jsonl',
               'overt': 'overt_items.jsonl'}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_split_rows(dirpath: Path, split: str):
    """Read (tokens, valid_len, K) per row from a staged split (local only)."""
    lens_raw = (dirpath / f'{split}_len.bin').read_bytes()
    n = len(lens_raw) // 4
    lens = struct.unpack(f'<{n}i', lens_raw)
    toks_raw = (dirpath / f'{split}_tokens.bin').read_bytes()
    total = len(toks_raw) // 2
    toks = struct.unpack(f'<{total}H', toks_raw)
    ks = struct.unpack(f'<{n}i', (dirpath / f'{split}_k.bin').read_bytes())
    T = total // n
    rows = []
    for i in range(n):
        rows.append((list(toks[i * T:(i + 1) * T]), lens[i], ks[i]))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--worktree', required=True)
    parser.add_argument('--private', required=True)
    parser.add_argument('--report', required=True)
    parser.add_argument('--expected-head', required=True)
    parser.add_argument('--build-aggregate', required=True)
    args = parser.parse_args()
    os.umask(0o077)

    wt = Path(args.worktree)
    private = Path(args.private)
    build = json.loads(Path(args.build_aggregate).read_text())
    report = {
        'status': 'BLOCKED',
        'aggregate_only': True,
        'raw_rows_ids_tokens_or_positions_in_report': False,
        'seat': 'od-perf',
        'gate': 'pre-gpu-cpu-no-ub-role-row-fallback',
        'ruling': 'od-review-2 2026-12-22 conditions 3/4/5/6 + od-role-a1 '
                  'mode-aware a1_pool=1 extension',
    }

    def blocked(reason: str) -> int:
        report['status'] = 'BLOCKED'
        report['blocker'] = reason
        Path(args.report).write_text(
            json.dumps(report, indent=2, sort_keys=True) + '\n')
        print(json.dumps({'status': 'BLOCKED', 'blocker': reason},
                         sort_keys=True))
        return 1

    # --- 1. exact-SHA pin of the code under test ---
    head = subprocess.run(['git', '-C', str(wt), 'rev-parse', 'HEAD'],
                          capture_output=True, text=True, check=True).stdout.strip()
    report['worktree'] = str(wt)
    report['head'] = head
    if head != args.expected_head:
        return blocked(f'worktree HEAD {head} != expected {args.expected_head}')
    dirty = subprocess.run(['git', '-C', str(wt), 'status', '--porcelain'],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        return blocked('worktree is not clean at the pinned HEAD')

    # --- 2. staged input SHA pins vs the recovery build aggregate ---
    staging = private / 'staging'
    files_checked = 0
    for phase, sub in PHASE_DIR.items():
        pin = build[phase]
        d = staging / sub
        expected = {d / 'meta.json': pin['meta_sha256'],
                    d / 'vocab.json': pin['vocab_sha256']}
        for name, digest in pin['binary_sha256'].items():
            expected[d / name] = digest
        items = private / PHASE_ITEMS[phase]
        expected[items] = pin['items_sha256']
        for path, digest in expected.items():
            files_checked += 1
            if not path.is_file() or sha(path) != digest:
                return blocked(f'staged input hash mismatch: {path.name}')
    report['staged_input_sha256_verified'] = {
        'files_checked': files_checked, 'all_match': True}

    # Control count from the private recovery plan (aggregate count only).
    plan = json.loads((private / 'recovery-plan.json').read_text())
    control_count = sum(1 for role in plan['overt']['index_role']
                        if role.startswith('control_'))
    if control_count < 1:
        return blocked('no control rows in the recovery plan')

    # --- 3. build the ASan/UBSan harness (required; fail closed) ---
    # Several compilers are tried ($CXX, clang++, g++): g++ on some hosts has
    # a broken libasan symlink. No working sanitized build -> BLOCKED.
    with tempfile.TemporaryDirectory(prefix='rr-gate-') as tmp:
        exe = Path(tmp) / 'role_row_fallback_cpu_test'
        candidates = []
        if os.environ.get('CXX'):
            candidates.append(os.environ['CXX'])
        candidates += ['clang++', 'g++']
        import shutil as _shutil
        build_errors = []
        compiler = None
        for cxx in dict.fromkeys(candidates):
            if not _shutil.which(cxx):
                continue
            command = [cxx, '-std=c++17', '-O1', '-g',
                       '-Wall', '-Wextra', '-Werror',
                       '-fsanitize=address,undefined', '-fno-omit-frame-pointer',
                       '-fno-sanitize-recover=all', '-I', str(REPO),
                       str(REPO / 'tools' / 'role_row_fallback_cpu_test.cpp'),
                       '-o', str(exe)]
            compiled = subprocess.run(command, capture_output=True, text=True,
                                      timeout=300)
            if compiled.returncode == 0:
                compiler = cxx
                break
            build_errors.append(f'{cxx}: {compiled.stderr.strip()[:200]}')
        if compiler is None:
            return blocked('ASan/UBSan harness build failed on all compilers: '
                           + ' | '.join(build_errors))
        report['harness_compiler'] = compiler
        report['sanitizers'] = ['address', 'undefined']
        env = dict(os.environ)
        env['ASAN_OPTIONS'] = 'detect_leaks=1:halt_on_error=1'
        env['UBSAN_OPTIONS'] = 'halt_on_error=1:print_stacktrace=1'
        splits = {phase: build[phase]['split'] for phase in PHASE_DIR}
        run = subprocess.run(
            [str(exe), 'gate',
             str(staging / 'rga'), splits['rga'],
             str(staging / 'rgb'), splits['rgb'],
             str(staging / 'overt'), splits['overt'],
             str(control_count)],
            capture_output=True, text=True, timeout=300, env=env)
        report['harness_stdout'] = run.stdout.strip().splitlines()
        if run.returncode != 0 or 'ROLE_ROW_CPU_GATE_OK' not in run.stdout:
            return blocked('harness gate run failed: '
                           + (run.stdout + run.stderr).strip()[:400])
        if 'Sanitizer' in run.stderr:
            return blocked('sanitizer report in harness stderr')
        m = re.search(r'ROLE_ROW_CPU_GATE_OK checks=(\d+)', run.stdout)
        report['harness_checks'] = int(m.group(1))

        # --- 4. parse harness aggregate output ---
        row_lines = {m[0]: m[1:] for m in re.findall(
            r'row (\S+): host_guard_off=(\w+) host_guard_on=(\w+) '
            r'pool_ok=(\d+) headers_found=(\d+) decide_found=(\d+) '
            r'enforcement=(\w+)', run.stdout)}
        if set(row_lines) != {splits['rga'], splits['rgb']}:
            return blocked('harness row lines missing for the pinned splits')
        row_a1_lines = {m[0]: m[1:] for m in re.findall(
            r'row_a1 (\S+): a1_pool_ok=(\d+) a1_spans=(\d+) '
            r'a1_enforcement=(\w+) canon_enforcement=(\w+)', run.stdout)}
        if set(row_a1_lines) != {splits['rga'], splits['rgb']}:
            return blocked('harness A1 row lines missing for the pinned splits')
        pooled = re.search(r'pooled_positive_control: pool_ok=(\d+) '
                           r'headers_found=(\d+) enforcement=(\w+)',
                           run.stdout)
        a1_suite = re.search(
            r'a1_grammar_suite: complete_pool_ok=(\d+) fail_class_rows=(\d+) '
            r'fallback_final_D_allowed=(\d+) fallback_hard_exit=(\d+) '
            r'host_rejected_k=(\d+) '
            r'canonical_enforcement_on_pooled=(\w+)', run.stdout)
        controls_line = re.search(
            r'controls=(\d+) off_on_identity=(\S+) pool_ok_all_zero=(\d+)',
            run.stdout)
        multibatch_line = re.search(
            r'multibatch: batches_run=(\d+) canonical_later_batch_negative=(\w+) '
            r'a1_later_batch_negative=(\w+) '
            r'default_off_later_batch=(\w+) fail_closed_stop=(\d+)', run.stdout)
        if not pooled or not controls_line or not a1_suite or not multibatch_line:
            return blocked('harness aggregate lines missing')
        # Later-batch negative repro (od-review-4 ISSUE 2 / lead gap): a
        # violation in a LATER batch (not the first report) must fire in both
        # the canonical and the A1 opt-in scenarios and stop the run
        # fail-closed; default-off later batches are unchecked by design
        # (documented narrowed claim; the collector's all-row marker check
        # fails closed at a1_pool=1).
        if (int(multibatch_line.group(1)) != 2
                or multibatch_line.group(2) != 'fires'
                or multibatch_line.group(3) != 'fires'
                or multibatch_line.group(4) != 'unchecked_by_design'
                or int(multibatch_line.group(5)) != 1):
            return blocked('multibatch later-batch negative aggregate mismatch')
        # Mode-aware A1 suite gate (od-role-a1 v2; od-review-4 ff6f156
        # ISSUES 1-2): the complete grammar pools; every fail class stays
        # pool_ok=0; fallback rows are allowed ONLY with an unambiguous
        # final [DECIDE] (>=5 allowed cases) while early/missing [DECIDE]
        # rows hard-exit fail-closed (>=2 hard-exit cases, incl. the
        # reviewer's early-plus-final-D counterexample) and out-of-range K is
        # rejected at validate_inputs (>=1); canonical a1_mode=0 still fires
        # on a pooled row.
        if (int(a1_suite.group(1)) != 1
                or int(a1_suite.group(2)) < 8
                or int(a1_suite.group(3)) < 5
                or int(a1_suite.group(4)) < 2
                or int(a1_suite.group(5)) < 1
                or a1_suite.group(6) != 'fires'):
            return blocked('A1 grammar suite aggregate mismatch')

        # --- 5. independent Python port cross-check on the same binaries ---
        sim_report = {}
        for phase in ('rga', 'rgb'):
            d = staging / PHASE_DIR[phase]
            meta = json.loads((d / 'meta.json').read_text())
            rows = read_split_rows(d, splits[phase])
            if len(rows) != 1:
                return blocked(f'{phase}: expected a one-row split')
            tokens, valid_len, k = rows[0]
            sim = diag.simulate_pool_ok(tokens, valid_len, k,
                                        meta['option_roles'],
                                        meta['vocab_size'])
            observed = row_lines[splits[phase]]
            agree = (int(observed[2]) == sim['pool_ok']
                     and int(observed[3]) == sim['headers_found'])
            if not agree:
                return blocked(f'{phase}: C++ port and Python sim disagree')
            if sim['pool_ok'] != 0:
                return blocked(f'{phase}: pool_ok != 0 on the actual row')
            # A1 mode (od-role-a1): the complete post-SEP A1 grammar must
            # pool the actual row (pool_ok=1) — the compliant pooled path —
            # and the mode-aware enforcement must allow it while the
            # canonical enforcement stays pool_ok=0-only.
            sim_a1 = diag.simulate_a1_pool_ok(tokens, valid_len, k,
                                              meta['option_roles'],
                                              meta['k_max'])
            observed_a1 = row_a1_lines[splits[phase]]
            a1_agree = (int(observed_a1[0]) == sim_a1['pool_ok']
                        and int(observed_a1[1]) == sim_a1['spans_found'])
            if not a1_agree:
                return blocked(f'{phase}: C++ A1 port and Python A1 sim disagree')
            if sim_a1['pool_ok'] != 1:
                return blocked(f'{phase}: no compliant A1 pooled path at '
                               f'a1_mode=1 (A1 grammar pool_ok=0, '
                               f'class={sim_a1["first_fail"]})')
            if observed_a1[2] != 'allow':
                return blocked(f'{phase}: a1_mode=1 enforcement did not allow '
                               'the complete-grammar pooled row')
            if observed_a1[3] != 'pass':
                return blocked(f'{phase}: canonical enforcement changed on '
                               'the actual row')
            sim_report[phase] = {
                'pool_ok': sim['pool_ok'],
                'headers_found': sim['headers_found'],
                'host_guard_off': observed[0],
                'host_guard_on': observed[1],
                'decide_found': int(observed[4]),
                'enforcement': observed[5],
                'cpp_python_sim_agree': agree,
                'a1_pool_ok': sim_a1['pool_ok'],
                'a1_spans_found': sim_a1['spans_found'],
                'a1_enforcement': observed_a1[2],
                'canon_enforcement': observed_a1[3],
                'a1_cpp_python_sim_agree': a1_agree,
            }
        # Controls: Python sim must also show pool_ok=0 on every control row.
        d = staging / 'overt'
        meta = json.loads((d / 'meta.json').read_text())
        rows = read_split_rows(d, splits['overt'])
        control_pool_ok = []
        for tokens, valid_len, k in rows[:control_count]:
            sim = diag.simulate_pool_ok(tokens, valid_len, k,
                                        meta['option_roles'],
                                        meta['vocab_size'])
            control_pool_ok.append(sim['pool_ok'])
        if any(v != 0 for v in control_pool_ok):
            return blocked('a control row sims pool_ok != 0')
        if controls_line.group(2) != 'bit-identical' \
                or controls_line.group(3) != '1':
            return blocked('off-vs-on control identity not bit-identical')

        report['status'] = 'PASS'
        report['role_rows'] = sim_report
        report['mode_aware_enforcement'] = {
            'canonical_a1_mode_0': 'pool_ok=0-only hard exit unchanged '
                                   '(actual rows pool_ok=0, enforcement pass)',
            'a1_mode_1': 'per-row copy/check of pool_ok, found, and decide '
                         'position for EVERY row/batch; complete-A1-grammar '
                         'pooled readout allowed (actual rows pool_ok=1, '
                         'enforcement allow, position-independent); a '
                         'pool_ok=0 fallback row is allowed ONLY with an '
                         'unambiguous final [DECIDE] (found=1 at '
                         'valid_len-1) — early or missing [DECIDE] '
                         'hard-exits fail-closed (od-review-4 ff6f156 '
                         'ISSUES 1-2)',
            'a1_grammar_suite': {
                'complete_pool_ok': int(a1_suite.group(1)),
                'fail_class_rows': int(a1_suite.group(2)),
                'fallback_final_D_allowed': int(a1_suite.group(3)),
                'fallback_hard_exit': int(a1_suite.group(4)),
                'host_rejected_k': int(a1_suite.group(5)),
                'canonical_enforcement_on_pooled': a1_suite.group(6),
            },
            'multibatch_later_batch_negative': {
                'batches_run': int(multibatch_line.group(1)),
                'canonical_later_batch_negative': multibatch_line.group(2),
                'a1_later_batch_negative': multibatch_line.group(3),
                'default_off_later_batch': multibatch_line.group(4),
                'fail_closed_stop': bool(int(multibatch_line.group(5))),
            },
        }
        report['controls'] = {
            'count': control_count,
            'off_on_identity': 'bit-identical',
            'identity_scope': 'port flag-independence only (ports take no '
                              'flag parameter); parent-vs-commit default-off '
                              'A/B is proven by ParentAbTest in '
                              'evals/od-perf/test_role_row_fallback.py '
                              '(od-review-4 ff6f156 ISSUE 3)',
            'pool_ok_all_zero': True,
            'python_sim_pool_ok_all_zero': True,
        }
        report['pooled_positive_control'] = {
            'pool_ok': int(pooled.group(1)),
            'headers_found': int(pooled.group(2)),
            'enforcement': pooled.group(3),
        }
        report['no_ub_observed'] = True
        report['gpu_submitted'] = False

    Path(args.report).write_text(
        json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': report['status'],
                      'harness_checks': report.get('harness_checks'),
                      'role_rows_pool_ok': {
                          k: v['pool_ok']
                          for k, v in report['role_rows'].items()},
                      'role_rows_a1_pool_ok': {
                          k: v['a1_pool_ok']
                          for k, v in report['role_rows'].items()},
                      'controls_off_on_identity':
                          report['controls']['off_on_identity']},
                     sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
