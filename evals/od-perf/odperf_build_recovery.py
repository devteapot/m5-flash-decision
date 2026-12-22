#!/usr/bin/env python3
"""od-perf seat: build strict full-2352 coverage-recovery datasets (eval-only).

Implements the od-wave-preflight.md od-perf items 2-5:

  - over-T arm: split "odrec" at T_PROBE=2304 (measured max original length
    2213 + headroom; T2048 covers only 35/39, T4096 blocked) with the 3
    padding-invariance control rows (one per qtype, feasible baseline rows)
    followed by the 39 over-T rows in pinned source order. Built under the
    FULL guard chain (validate_k_bounds=True: K bounds, role guard, verbatim
    option spans, no truncation).
  - role-guard arm: each of the 2 role-guard rows gets its OWN one-row split
    ("odrec_rg_a", "odrec_rg_b") at T=1024 (their natural length) and its own
    run, so the first-batch "model diagnostic: eval_pool_ok=0/1" line confirms
    pool_ok=0 per row on GPU. These splits are built with
    validate_k_bounds=False (documented bypass of
    validate_a1_state_for_option_roles for exactly these 2 rows) plus manual
    K in [1,8], validate_verbatim=True, target/outcome checks, and the exact
    option_pool_kernel port simulation (pool_ok=0 with headers_found=0
    required). Every other guard stays active.

The role-guard bypass is acceptable only with per-row GPU pool_ok=0 and
control-probability identity across T (preflight item 3); both are verified
at collection time. No silent fallback, no truncation, no raw artifacts in
reports. Staging output stays in the private directory.

Usage:
  python3 evals/od-perf/odperf_build_recovery.py \
      --worktree /home/carlid/dev/m5-rig/wt/od-perf \
      --private /home/carlid/dev/m5-od-realnl-eval-private/od-perf \
      --report /home/carlid/dev/m5-rig/logs/odperf-recovery-build-aggregate.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

PIN = Path('/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe')
SOURCE = PIN / 'opendecisions.jsonl'
T_BASELINE = 1024
T_MEASURED_MAX = 2213   # max original_len over the 39 over-T rows (diagnose report)
T_PROBE = 2304          # preflight: sufficient headroom above the measured max
SPLIT_OVERT = 'odrec'
SPLIT_RG = {'A': 'odrec_rg_a', 'B': 'odrec_rg_b'}

PINNED = {
    'source_sha256': '78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6',
    'vocab_sha256': '7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac',
    'role_image_sha256': '05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a',
    'filtered_items_sha256': 'f2882f267eb2149c0cf40cec00bc1fb002fd2b9118953c9e5490514b678ab690',
    'checkpoint_sha256': 'fe8b025494840adff941ff0f2b7d14b33c3e54eb0b35d1dd7650feeea5e3fc18',
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--worktree', required=True)
    parser.add_argument('--private', required=True)
    parser.add_argument('--report', required=True)
    parser.add_argument('--checkpoint-sha256', default=PINNED['checkpoint_sha256'],
                        help='expected SHA-256 of WORKTREE/checkpoint.bin (default: pinned baseline)')
    args = parser.parse_args()
    os.umask(0o077)
    wt = Path(args.worktree)
    private = Path(args.private)
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    expected_checkpoint = args.checkpoint_sha256

    fmt = load_module('od_format_odperf_build', wt / 'evals/od-adapter/format.py')
    diag = load_module('odperf_diagnose_build', wt / 'evals/od-perf/odperf_diagnose.py')

    if sha(SOURCE) != PINNED['source_sha256']:
        raise ValueError('pinned source hash mismatch')
    if sha(wt / 'data/vocab.json') != PINNED['vocab_sha256']:
        raise ValueError('pinned vocab hash mismatch')
    if sha(wt / 'checkpoint.bin') != expected_checkpoint:
        raise ValueError(f'pinned checkpoint hash mismatch: expected {expected_checkpoint}')
    vocab = fmt.load_vocab_json(wt / 'data/vocab.json')
    roles = fmt.build_option_roles(vocab)
    if roles['role_image_sha256'] != PINNED['role_image_sha256']:
        raise ValueError('role image mismatch')

    rows = load_jsonl(SOURCE)
    if len(rows) != 2352:
        raise ValueError('unexpected source cardinality')

    # Baseline feasibility at T=1024 (must reproduce the pinned 2311/41 split).
    feasible, targets, outcomes, exclusions, _, details = diag.run_feasibility(
        rows, fmt, vocab, roles, T_BASELINE)
    items_bytes = b''.join(
        (json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
        for item in feasible)
    if hashlib.sha256(items_bytes).hexdigest() != PINNED['filtered_items_sha256']:
        raise ValueError('feasible subset does not reproduce the pinned items')
    if len(feasible) != 2311 or sum(exclusions.values()) != 41:
        raise ValueError('feasible/excluded cardinality mismatch')

    excluded = [d for d in details if d['reason'] != 'feasible']
    over_t = [d for d in excluded if d['reason'] == 'over_t']
    role_guard = [d for d in excluded if d['reason'] == 'role_guard']
    if len(over_t) != 39 or len(role_guard) != 2:
        raise ValueError('unexpected exclusion composition')
    measured_max = max(d['original_len'] for d in over_t)
    if measured_max != T_MEASURED_MAX or measured_max > T_PROBE:
        raise ValueError('measured max changed; re-derive T_PROBE')

    source_pos = {item['id']: i for i, item in enumerate(rows)}
    by_id = {item['id']: item for item in rows}
    rg_sorted = sorted(role_guard, key=lambda d: source_pos[d['id']])
    rg_ids = {'A': rg_sorted[0]['id'], 'B': rg_sorted[1]['id']}
    over_t_ids = [d['id'] for d in sorted(over_t, key=lambda d: source_pos[d['id']])]

    # Every recovery row: verbatim format at its run T, K bounds, verbatim
    # option spans, target/outcome, and pool simulation (pool_ok=0 required).
    for rid in over_t_ids + list(rg_ids.values()):
        item = by_id[rid]
        T = T_PROBE if rid in set(over_t_ids) else T_BASELINE
        ids, valid_len, stats = fmt.format_a1_tokens_stats(
            item, vocab, T, truncate_state=False)
        k = len(fmt.options(item['question']))
        if not 1 <= k <= fmt.K_MAX:
            raise ValueError('recovery row K out of range')
        fmt.a1_option_spans(item, ids, valid_len, vocab, roles, truncate_state=False)
        diag.target_and_outcome(item)
        sim = diag.simulate_pool_ok(ids, valid_len, k, roles, len(vocab))
        if sim['pool_ok'] != 0 or sim['headers_found'] != 0:
            raise ValueError('recovery row pool simulation not clean')

    # over-T rows must additionally pass the full role guard (they are NOT
    # part of the documented bypass).
    for rid in over_t_ids:
        fmt.validate_a1_state_for_option_roles(by_id[rid])

    # Control rows: first feasible row of each qtype in pinned order.
    controls = []
    seen_types = set()
    for idx, item in enumerate(feasible):
        qtype = item['question']['type']
        if qtype not in seen_types:
            seen_types.add(qtype)
            controls.append({'id': item['id'], 'qtype': qtype, 'baseline_index': idx})
        if len(controls) == 3:
            break
    if len(controls) != 3:
        raise ValueError('could not select one control per qtype')

    def build_dataset(split, ids, T, out_dir, items_path, bypass_role_guard=()):
        items = [by_id[rid] for rid in ids]
        tgts, outs = [], []
        bypassed = 0
        for item in items:
            k = len(fmt.options(item['question']))
            if not 1 <= k <= fmt.K_MAX:
                raise ValueError('recovery row K out of range')
            if item['id'] in bypass_role_guard:
                # Documented bypass (preflight item 2): exactly the 2
                # role-guard rows, each in its own one-row split/run so the
                # GPU first-batch eval_pool_ok diagnostic confirms pool_ok=0
                # per row. Exact pool-kernel port simulation above requires
                # pool_ok=0 with headers_found=0. All other guards active.
                bypassed += 1
            else:
                fmt.validate_a1_state_for_option_roles(item)
            t, o = diag.target_and_outcome(item)
            tgts.append(t)
            outs.append(o)
        if bypassed != len(bypass_role_guard):
            raise ValueError('role-guard bypass set does not match split rows')
        out_dir.mkdir(parents=True, exist_ok=True)
        # validate_k_bounds=False keeps the role guard out of build_split; the
        # guard is applied explicitly above for every non-bypassed row, and K
        # bounds are checked manually. Verbatim spans stay fully validated.
        split_meta = fmt.build_split(
            items, vocab, T, split, out_dir,
            targets=tgts, outcomes=outs,
            validate_k_bounds=False, p1_truncation=False,
            validate_verbatim=True, emit_format_report=True)
        format_report = split_meta.pop('format_report')
        if format_report['rows_truncated'] != 0 or format_report['infeasible_rows'] != 0:
            raise ValueError('unexpected truncation/infeasible rows in recovery split')
        if format_report['verbatim_rows_validated'] != len(items):
            raise ValueError('not every recovery row passed verbatim validation')
        meta = fmt.build_metadata(split_meta, vocab, roles=roles)
        meta['num_train'] = 0
        meta['num_val'] = len(items)
        (out_dir / 'meta.json').write_text(
            json.dumps(meta, indent=2, sort_keys=True) + '\n')
        (out_dir / 'vocab.json').write_bytes((wt / 'data/vocab.json').read_bytes())
        with items_path.open('w', encoding='utf-8') as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False,
                                        separators=(',', ':')) + '\n')
        binaries = {}
        for name in (f'{split}_tokens.bin', f'{split}_len.bin', f'{split}_k.bin',
                     f'{split}_target.bin', f'{split}_outcome.bin'):
            binaries[name] = sha(out_dir / name)
        return {
            'split': split, 'T': T, 'rows': len(items),
            'meta_sha256': sha(out_dir / 'meta.json'),
            'vocab_sha256': sha(out_dir / 'vocab.json'),
            'binary_sha256': binaries,
            'items_sha256': sha(items_path),
            'format_report': format_report,
            'role_guard_bypassed_rows': bypassed,
        }

    staging = private / 'staging'
    overt_ids = [c['id'] for c in controls] + over_t_ids
    overt = build_dataset(SPLIT_OVERT, overt_ids, T_PROBE, staging / 'overt',
                          private / 'overt_items.jsonl')
    rg = {}
    for key in ('A', 'B'):
        rg[key] = build_dataset(SPLIT_RG[key], [rg_ids[key]], T_BASELINE,
                                staging / f'rg{key.lower()}',
                                private / f'rg{key.lower()}_items.jsonl',
                                bypass_role_guard={rg_ids[key]})

    # Private plan: split index -> role, control baseline indices, RG mapping.
    plan = {
        'overt': {
            'split': SPLIT_OVERT, 'T': T_PROBE,
            'index_role': ([f"control_{c['qtype']}" for c in controls]
                           + ['over_t'] * len(over_t_ids)),
            'controls': controls,
        },
        'rga': {'split': SPLIT_RG['A'], 'T': T_BASELINE, 'row': 'role_guard_A',
                'source_pos': source_pos[rg_ids['A']]},
        'rgb': {'split': SPLIT_RG['B'], 'T': T_BASELINE, 'row': 'role_guard_B',
                'source_pos': source_pos[rg_ids['B']]},
    }
    (private / 'recovery-plan.json').write_text(
        json.dumps(plan, indent=1, sort_keys=True) + '\n')

    report = {
        'status': 'PASS',
        'aggregate_only': True,
        'raw_rows_ids_or_tokens_in_report': False,
        'seat': 'od-perf',
        'preflight_alignment': {
            'item2': 'role-guard rows isolated into own one-row splits/runs; '
                     'over-T+control rows under the full guard chain',
            'item3': 'per-row GPU eval_pool_ok=0 confirmation planned (each RG '
                     'row is example 0 of its own run); control-probability '
                     'identity across T verified at collection',
            'item5': f'T_PROBE={T_PROBE} (measured max {T_MEASURED_MAX} + '
                     'headroom; T2048 covers only 35/39; T4096 blocked)',
        },
        'role_guard_bypass': {
            'rows': 2,
            'guard_bypassed': 'validate_a1_state_for_option_roles only',
            'justification': ('exact option_pool_kernel port predicts pool_ok=0 '
                              'with headers_found=0 for both rows; per-row GPU '
                              'eval_pool_ok=0 confirmation in each own run; all '
                              'other guards pass'),
            'pool_sim_headers_found': 0,
        },
        'overt': {k: v for k, v in overt.items() if k != 'format_report'},
        'rga': {k: v for k, v in rg['A'].items() if k != 'format_report'},
        'rgb': {k: v for k, v in rg['B'].items() if k != 'format_report'},
        'overt_format_report': overt['format_report'],
        'rga_format_report': rg['A']['format_report'],
        'rgb_format_report': rg['B']['format_report'],
        'measured_max_original_len': measured_max,
        't_probe': T_PROBE,
        'checkpoint_sha256': expected_checkpoint,
        'pinned': {**PINNED, 'checkpoint_sha256': expected_checkpoint},
    }
    Path(args.report).write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': 'PASS',
                      'overt_rows': overt['rows'], 't_probe': T_PROBE,
                      'rga_rows': rg['A']['rows'], 'rgb_rows': rg['B']['rows'],
                      'overt_meta_sha256': overt['meta_sha256'],
                      'rga_meta_sha256': rg['A']['meta_sha256'],
                      'rgb_meta_sha256': rg['B']['meta_sha256']}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
