#!/usr/bin/env python3
"""od-perf seat: build strict full-2352 coverage-recovery datasets (eval-only).

Builds two staged datasets from the pinned OD source, both verbatim (no
truncation) and eval-only:

  - rec2213 (T=2213 = max original length over the 39 over-T rows):
    split "odrec" with 44 rows in fixed order:
      [0] role-guard row A (earlier pinned position)   <- GPU pool_ok observed
      [1] role-guard row B
      [2..4] one control row per qtype (feasible baseline rows, len <= 1024)
      [5..43] the 39 over-T rows in pinned source order
  - rec1024 (T=1024): split "odrec1024" with the 2 role-guard rows,
    [0] = row B (GPU pool_ok observed here), [1] = row A.

The 2 role-guard rows bypass ONLY validate_a1_state_for_option_roles, with the
recorded justification: the exact option_pool_kernel port predicts pool_ok=0
(headers_found=0, so the pooled readout cannot activate and the ordinary
[DECIDE] fallback applies); every other guard (K bounds, no-truncation format,
verbatim option spans, target/outcome) passes. GPU first-batch diagnostics
observe pool_ok directly for both rows (one per run).

Control rows prove empirically that PAD-right extension to a larger T does not
change readout probabilities (bidirectional attention is masked via lens[],
the SSM scan is causal): their rec2213 probs must equal their baseline T=1024
probs, and the role-guard rows' rec1024 probs must equal their rec2213 probs.

Staging output stays in the private directory; the aggregate report contains
no row IDs, raw text, or token strings.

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
T_REC = 2213  # max original_len over the 39 over-T rows (measured, diagnose report)
SPLIT_REC = 'odrec'
SPLIT_REC1024 = 'odrec1024'

PINNED = {
    'source_sha256': '78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6',
    'vocab_sha256': '7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac',
    'role_image_sha256': '05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a',
    'filtered_items_sha256': 'f2882f267eb2149c0cf40cec00bc1fb002fd2b9118953c9e5490514b678ab690',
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
    args = parser.parse_args()
    os.umask(0o077)
    wt = Path(args.worktree)
    private = Path(args.private)
    private.mkdir(mode=0o700, parents=True, exist_ok=True)

    fmt = load_module('od_format_odperf_build', wt / 'evals/od-adapter/format.py')
    diag = load_module('odperf_diagnose_build', wt / 'evals/od-perf/odperf_diagnose.py')

    if sha(SOURCE) != PINNED['source_sha256']:
        raise ValueError('pinned source hash mismatch')
    if sha(wt / 'data/vocab.json') != PINNED['vocab_sha256']:
        raise ValueError('pinned vocab hash mismatch')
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

    # Role-guard rows sorted by pinned source position: A = earlier.
    source_pos = {item['id']: i for i, item in enumerate(rows)}
    rg_sorted = sorted(role_guard, key=lambda d: source_pos[d['id']])
    rg_a_id, rg_b_id = rg_sorted[0]['id'], rg_sorted[1]['id']

    # Every recovery row must pass all guards except the bypassed role guard,
    # and must simulate pool_ok=0 with zero headers found.
    by_id = {item['id']: item for item in rows}
    recovery_ids = [d['id'] for d in over_t] + [rg_a_id, rg_b_id]
    for rid in recovery_ids:
        item = by_id[rid]
        T = T_REC if rid in {d['id'] for d in over_t} else T_BASELINE
        ids, valid_len, stats = fmt.format_a1_tokens_stats(
            item, vocab, T, truncate_state=False)
        k = len(fmt.options(item['question']))
        if not 1 <= k <= fmt.K_MAX:
            raise ValueError(f'recovery row K out of range: {rid}')
        fmt.a1_option_spans(item, ids, valid_len, vocab, roles, truncate_state=False)
        diag.target_and_outcome(item)
        sim = diag.simulate_pool_ok(ids, valid_len, k, roles, len(vocab))
        if sim['pool_ok'] != 0 or sim['headers_found'] != 0:
            raise ValueError(f'recovery row pool simulation not clean: {rid}')

    # Control rows: first feasible row of each qtype in pinned order.
    controls = []
    seen_types = set()
    for idx, item in enumerate(feasible):
        qtype = item['question']['type']
        if qtype not in seen_types:
            seen_types.add(qtype)
            controls.append({'id': item['id'], 'qtype': qtype,
                             'baseline_index': idx})
        if len(controls) == 3:
            break
    if len(controls) != 3:
        raise ValueError('could not select one control per qtype')

    over_t_ids = [d['id'] for d in sorted(over_t, key=lambda d: source_pos[d['id']])]

    rec2213_ids = [rg_a_id, rg_b_id] + [c['id'] for c in controls] + over_t_ids
    rec1024_ids = [rg_b_id, rg_a_id]

    def build_split_dataset(split, ids, T, out_dir, items_path, bypass_role_guard=()):
        items = [by_id[rid] for rid in ids]
        tgts, outs = [], []
        bypassed = 0
        for item in items:
            # K bounds checked manually: build_split is called with
            # validate_k_bounds=False so the role guard does not run inside it.
            k = len(fmt.options(item['question']))
            if not 1 <= k <= fmt.K_MAX:
                raise ValueError('recovery row K out of range')
            if item['id'] in bypass_role_guard:
                # Documented bypass (2 role-guard rows only): the exact
                # option_pool_kernel port predicts pool_ok=0 with
                # headers_found=0 (verified above), so the pooled readout
                # cannot activate; GPU first-batch diagnostics observe
                # eval_pool_ok directly. Every other guard stays active.
                bypassed += 1
            else:
                fmt.validate_a1_state_for_option_roles(item)
            t, o = diag.target_and_outcome(item)
            tgts.append(t)
            outs.append(o)
        if bypassed != len(bypass_role_guard):
            raise ValueError('role-guard bypass set does not match split rows')
        out_dir.mkdir(parents=True, exist_ok=True)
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
        }

    staging = private / 'staging'
    rec2213 = build_split_dataset(
        SPLIT_REC, rec2213_ids, T_REC, staging / 'rec2213',
        private / 'rec2213_items.jsonl',
        bypass_role_guard={rg_a_id, rg_b_id})
    rec1024 = build_split_dataset(
        SPLIT_REC1024, rec1024_ids, T_BASELINE, staging / 'rec1024',
        private / 'rec1024_items.jsonl',
        bypass_role_guard={rg_a_id, rg_b_id})

    # Private plan: split index -> role, plus control baseline indices.
    plan = {
        'rec2213': {
            'split': SPLIT_REC, 'T': T_REC,
            'index_role': (
                ['role_guard_A', 'role_guard_B']
                + [f"control_{c['qtype']}" for c in controls]
                + ['over_t'] * len(over_t_ids)),
            'controls': controls,
            'role_guard_A_source_pos': source_pos[rg_a_id],
            'role_guard_B_source_pos': source_pos[rg_b_id],
        },
        'rec1024': {
            'split': SPLIT_REC1024, 'T': T_BASELINE,
            'index_role': ['role_guard_B', 'role_guard_A'],
        },
    }
    (private / 'recovery-plan.json').write_text(
        json.dumps(plan, indent=1, sort_keys=True) + '\n')

    report = {
        'status': 'PASS',
        'aggregate_only': True,
        'raw_rows_ids_or_tokens_in_report': False,
        'seat': 'od-perf',
        'role_guard_bypass': {
            'rows': 2,
            'guard_bypassed': 'validate_a1_state_for_option_roles only',
            'justification': ('exact option_pool_kernel port predicts pool_ok=0 '
                              'with headers_found=0 for both rows; all other '
                              'guards pass; GPU first-batch eval_pool_ok '
                              'diagnostic observes each row in its own run'),
            'all_other_guards_pass': True,
            'pool_sim_headers_found': 0,
        },
        'rec2213': {k: v for k, v in rec2213.items() if k != 'format_report'},
        'rec1024': {k: v for k, v in rec1024.items() if k != 'format_report'},
        'rec2213_format_report': rec2213['format_report'],
        'rec1024_format_report': rec1024['format_report'],
        'controls_per_qtype': len(controls),
        'over_t_rows': len(over_t_ids),
        'pinned': PINNED,
    }
    Path(args.report).write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': 'PASS',
                      'rec2213_rows': rec2213['rows'], 'rec2213_T': T_REC,
                      'rec1024_rows': rec1024['rows'],
                      'rec2213_meta_sha256': rec2213['meta_sha256'],
                      'rec1024_meta_sha256': rec1024['meta_sha256']}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
