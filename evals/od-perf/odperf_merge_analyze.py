#!/usr/bin/env python3
"""od-perf seat: merge recovery predictions and run the final diagnosis.

Merged prediction set (all eval-only, unmodified pinned score.py):
  - 2311 baseline rows from the baseline phase (T=1024, byte-identical inputs)
  - 39 over-T rows from the overt phase (T_PROBE=2304, verbatim, full guard,
    --strict-seq-len; 3 control rows excluded — they duplicate baseline rows
    and served only as control-probability-identity-across-T checks)
  - 2 role-guard rows from the rga/rgb phases (T=1024, own one-row runs with
    per-row GPU eval_pool_ok=0 confirmation)
  = 2352 predictions in pinned source order.

Outputs (aggregate only; no row IDs, raw text, or token strings):
  - full-2352 aggregate (score.py vs the pinned 2352-row source)
  - common-2311 aggregate (score.py vs the exact ordered subset; must equal
    the baseline subset diagnostic — coverage and quality effects separated)
  - per-type/tier competence and accuracy (score.py's own functions)
  - position/argmax bias histograms per qtype
  - OOV occurrence analysis per qtype (aggregate rates only)
  - recovered-41 vs baseline-2311 accuracy comparison per qtype

Usage:
  python3 evals/od-perf/odperf_merge_analyze.py \
      --worktree ... --private ... --report /home/carlid/dev/m5-rig/logs/odperf-final-aggregate.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

PIN = Path('/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe')
SOURCE = PIN / 'opendecisions.jsonl'
SCORE = PIN / 'score.py'
SUBSET_ITEMS = Path('/home/carlid/dev/m5-od-realnl-eval-private/real_items.jsonl')
SOURCE_SHA256 = '78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6'
SCORER_SHA256 = '478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377'
TIER_WEIGHTS = {'easy': 0.1, 'standard': 0.2, 'judge': 0.3, 'hard': 0.4}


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


def run_json(command: list[str]) -> dict:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--worktree', required=True)
    parser.add_argument('--private', required=True)
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    os.umask(0o077)
    wt = Path(args.worktree)
    private = Path(args.private)

    if sha(SOURCE) != SOURCE_SHA256 or sha(SCORE) != SCORER_SHA256:
        raise ValueError('pinned source/scorer hash mismatch')
    fmt = load_module('od_format_odperf_merge', wt / 'evals/od-adapter/format.py')
    diag = load_module('odperf_diagnose_merge', wt / 'evals/od-perf/odperf_diagnose.py')
    score_mod = load_module('od_score_pinned', SCORE)
    vocab = fmt.load_vocab_json(wt / 'data/vocab.json')

    rows = load_jsonl(SOURCE)
    if len(rows) != 2352 or sha(SUBSET_ITEMS) != \
            'f2882f267eb2149c0cf40cec00bc1fb002fd2b9118953c9e5490514b678ab690':
        raise ValueError('pinned cardinality/items mismatch')
    subset_ids = {item['id'] for item in load_jsonl(SUBSET_ITEMS)}

    plan = json.loads((private / 'recovery-plan.json').read_text())
    overt_items = load_jsonl(private / 'overt_items.jsonl')
    rga_items = load_jsonl(private / 'rga_items.jsonl')
    rgb_items = load_jsonl(private / 'rgb_items.jsonl')
    overt_roles = plan['overt']['index_role']

    base_pred = {p['id']: p['probs'] for p in load_jsonl(
        private / 'phase-baseline/predictions.jsonl')}
    base_probs = {p['id']: p['position_probs'] for p in load_jsonl(
        private / 'phase-baseline/position_probs.jsonl')}
    overt_pred_rows = load_jsonl(private / 'phase-overt/predictions.jsonl')
    overt_probs_rows = load_jsonl(private / 'phase-overt/position_probs.jsonl')
    rga_pred_rows = load_jsonl(private / 'phase-rga/predictions.jsonl')
    rga_probs_rows = load_jsonl(private / 'phase-rga/position_probs.jsonl')
    rgb_pred_rows = load_jsonl(private / 'phase-rgb/predictions.jsonl')
    rgb_probs_rows = load_jsonl(private / 'phase-rgb/position_probs.jsonl')

    if (len(overt_pred_rows) != len(overt_items)
            or len(rga_pred_rows) != 1 or len(rgb_pred_rows) != 1):
        raise ValueError('phase cardinality mismatch')

    # Merge: baseline 2311 + over-T 39 (overt) + role-guard 2 (rga/rgb).
    merged = dict(base_pred)
    position_probs = dict(base_probs)
    recovered_ids = []
    for row, probs_row, role in zip(overt_pred_rows, overt_probs_rows, overt_roles):
        if role == 'over_t':
            merged[row['id']] = row['probs']
            position_probs[row['id']] = probs_row['position_probs']
            recovered_ids.append(row['id'])
        elif role.startswith('control'):
            pass  # padding-invariance controls; already in baseline
        else:
            raise ValueError(f'unexpected overt role {role}')
    for pred_rows, probs_rows, items in ((rga_pred_rows, rga_probs_rows, rga_items),
                                         (rgb_pred_rows, rgb_probs_rows, rgb_items)):
        row, probs_row = pred_rows[0], probs_rows[0]
        if row['id'] != items[0]['id']:
            raise ValueError('role-guard item mapping mismatch')
        merged[row['id']] = row['probs']
        position_probs[row['id']] = probs_row['position_probs']
        recovered_ids.append(row['id'])

    if len(merged) != 2352 or set(merged) != {r['id'] for r in rows}:
        raise ValueError('merged predictions do not cover exactly the 2352 source rows')
    if len(recovered_ids) != 41:
        raise ValueError('recovered row count != 41')

    # Merged predictions in pinned source order (private artifact).
    merged_path = private / 'predictions-full-2352.jsonl'
    with merged_path.open('w', encoding='utf-8') as handle:
        for item in rows:
            handle.write(json.dumps({'id': item['id'], 'probs': merged[item['id']]}) + '\n')

    # --- unmodified pinned score.py aggregates ---
    full_score = run_json([sys.executable, str(SCORE), str(merged_path),
                           '--data', str(SOURCE), '--json'])
    base_pred_path = private / 'phase-baseline/predictions.jsonl'
    common_score = run_json([sys.executable, str(SCORE), str(base_pred_path),
                             '--data', str(SUBSET_ITEMS), '--json'])
    merged_subset_path = private / 'predictions-merged-common-2311.jsonl'
    merged_subset_ids = set()
    with merged_subset_path.open('w', encoding='utf-8') as handle:
        for item in rows:
            if item['id'] in subset_ids:
                merged_subset_ids.add(item['id'])
                handle.write(json.dumps({'id': item['id'],
                                         'probs': merged[item['id']]}) + '\n')
    if merged_subset_ids != subset_ids:
        raise ValueError('common-2311 coverage incomplete')
    merged_on_subset = run_json([sys.executable, str(SCORE), str(merged_subset_path),
                                 '--data', str(SUBSET_ITEMS), '--json'])
    if full_score.get('items') != 2352 or full_score.get('predicted') != 2352:
        raise ValueError('full-2352 coverage incomplete')
    if common_score != merged_on_subset:
        raise ValueError('common-2311 aggregate changed by coverage recovery')

    # --- per-type/tier diagnosis with score.py's own functions ---
    def outcomes_for(id_subset):
        outs = []
        for item in rows:
            if item['id'] not in id_subset:
                continue
            outs.append(score_mod.item_outcome(item, merged[item['id']]))
        return outs

    all_ids = {r['id'] for r in rows}
    outs_full = outcomes_for(all_ids)
    outs_common = outcomes_for(subset_ids)
    outs_recovered = outcomes_for(set(recovered_ids))

    def type_tier_table(outs):
        table = {}
        for qtype in ('choice', 'noul', 'score'):
            for tier in TIER_WEIGHTS:
                group = [o for o in outs if o['type'] == qtype and o['tier'] == tier]
                if not group:
                    continue
                comp = score_mod.competence(group)
                acc = sum(1 for o in group if o['correct']) / len(group)
                table[f'{qtype}:{tier}'] = {
                    'n': len(group),
                    'competence': comp,
                    'accuracy': acc,
                    'predicted': sum(1 for o in group if o['valid']),
                }
        return table

    # --- position/argmax bias (aggregate histograms) ---
    def position_bias(id_subset):
        bias = {}
        for qtype in ('choice', 'noul', 'score'):
            argmax_hist = collections.Counter()
            gold_hist = collections.Counter()
            acc_by_gold_pos = collections.defaultdict(lambda: [0, 0])
            n = 0
            for item in rows:
                if item['id'] not in id_subset or item['question']['type'] != qtype:
                    continue
                probs = position_probs[item['id']]
                k = len(probs)
                argmax = 0
                for i in range(1, k):
                    if probs[i] > probs[argmax]:
                        argmax = i
                gold = diag.expected_position(item)
                argmax_hist[argmax] += 1
                gold_hist[gold] += 1
                correct = argmax == gold
                acc_by_gold_pos[gold][0] += int(correct)
                acc_by_gold_pos[gold][1] += 1
                n += 1
            bias[qtype] = {
                'n': n,
                'argmax_position_histogram': dict(sorted(argmax_hist.items())),
                'gold_position_histogram': dict(sorted(gold_hist.items())),
                'accuracy_by_gold_position': {
                    str(p): (c[0] / c[1] if c[1] else None)
                    for p, c in sorted(acc_by_gold_pos.items())},
                'argmax_equals_gold_rate': (
                    sum(1 for item in rows
                        if item['id'] in id_subset
                        and item['question']['type'] == qtype
                        and _argmax(position_probs[item['id']])
                        == diag.expected_position(item)) / n if n else None),
            }
        return bias

    def _argmax(probs):
        best = 0
        for i in range(1, len(probs)):
            if probs[i] > probs[best]:
                best = i
        return best

    # --- OOV analysis (aggregate rates only) ---
    def oov_stats(id_subset):
        stats = {}
        for qtype in ('choice', 'noul', 'score'):
            rates = []
            correct_rates = []
            incorrect_rates = []
            for item in rows:
                if item['id'] not in id_subset or item['question']['type'] != qtype:
                    continue
                total = 0
                oov = 0
                for text in fmt._item_texts(item):
                    for token in fmt.tokenize(text):
                        total += 1
                        if token not in vocab:
                            oov += 1
                rate = oov / total if total else 0.0
                rates.append(rate)
                out = score_mod.item_outcome(item, merged[item['id']])
                (correct_rates if out['correct'] else incorrect_rates).append(rate)
            stats[qtype] = {
                'n': len(rates),
                'mean_oov_occurrence_rate': sum(rates) / len(rates) if rates else None,
                'mean_oov_rate_correct': (sum(correct_rates) / len(correct_rates)
                                          if correct_rates else None),
                'mean_oov_rate_incorrect': (sum(incorrect_rates) / len(incorrect_rates)
                                            if incorrect_rates else None),
                'n_correct': len(correct_rates),
                'n_incorrect': len(incorrect_rates),
            }
        return stats

    def accuracy_by_qtype(outs):
        result = {}
        for qtype in ('choice', 'noul', 'score'):
            group = [o for o in outs if o['type'] == qtype]
            if group:
                result[qtype] = {
                    'n': len(group),
                    'accuracy': sum(1 for o in group if o['correct']) / len(group),
                }
        return result

    report = {
        'status': 'PASS',
        'aggregate_only': True,
        'raw_rows_ids_or_tokens_in_report': False,
        'seat': 'od-perf',
        'merged_predictions_sha256': sha(merged_path),
        'coverage': {'items': 2352, 'predicted': full_score['predicted'],
                     'recovered_rows': len(recovered_ids)},
        'full_2352_aggregate': full_score,
        'common_2311_aggregate': common_score,
        'per_type_tier': {
            'full_2352': type_tier_table(outs_full),
            'common_2311': type_tier_table(outs_common),
            'recovered_41': type_tier_table(outs_recovered),
        },
        'accuracy_by_qtype': {
            'full_2352': accuracy_by_qtype(outs_full),
            'common_2311': accuracy_by_qtype(outs_common),
            'recovered_41': accuracy_by_qtype(outs_recovered),
        },
        'position_bias_full_2352': position_bias(all_ids),
        'position_bias_common_2311': position_bias(subset_ids),
        'oov_full_2352': oov_stats(all_ids),
        'oov_recovered_41': oov_stats(set(recovered_ids)),
        'oov_common_2311': oov_stats(subset_ids),
    }
    Path(args.report).write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({
        'status': 'PASS',
        'full_2352': {k: full_score[k] for k in
                      ('capability', 'intelligence', 'calibration', 'items', 'predicted')},
        'common_2311': {k: common_score[k] for k in
                        ('capability', 'intelligence', 'calibration', 'items', 'predicted')},
        'recovered_41_accuracy': accuracy_by_qtype(outs_recovered),
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
