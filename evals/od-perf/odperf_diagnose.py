#!/usr/bin/env python3
"""od-perf seat: baseline prep reproduction + exclusion diagnosis (eval-only).

Reproduces the pinned real-NL OD eval preparation stage byte-for-byte
(feasible subset + split binaries), then diagnoses the 41 excluded rows
(39 over-T + 2 role-guard) with aggregate-only reporting:

  - over-T rows: original-length statistics and full guard re-check at the
    recovery sequence length T_rec (no truncation, verbatim options).
  - role-guard rows: exact port of the CUDA option_pool_kernel header scan
    (src/model.cu) to predict whether the pooled readout would misfire
    (pool_ok=1) or the ordinary [DECIDE] fallback applies (pool_ok=0).
  - OOV: token occurrence/unique coverage vs the pinned training vocab,
    per question type and subset, aggregate counts only (no token strings,
    no row IDs in the report).

Raw row-level details stay in the private directory (mode 0700). This
script never trains and never modifies the pinned score.py or source data.

Usage:
  python3 evals/od-perf/odperf_diagnose.py \
      --worktree /home/carlid/dev/m5-rig/wt/od-perf \
      --private /home/carlid/dev/m5-od-realnl-eval-private/od-perf \
      --report /home/carlid/dev/m5-rig/logs/odperf-diagnose-aggregate.json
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

PIN = Path('/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe')
SOURCE = PIN / 'opendecisions.jsonl'
SCORE = PIN / 'score.py'
TRAIN_META = Path('/home/carlid/dev/m5-rig/wt/lead-realnl-run/data/meta.json')
REFERENCE_ITEMS = Path('/home/carlid/dev/m5-od-realnl-eval-private/real_items.jsonl')

PINNED = {
    'source_sha256': '78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6',
    'score_sha256': '478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377',
    'vocab_sha256': '7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac',
    'checkpoint_sha256': 'fe8b025494840adff941ff0f2b7d14b33c3e54eb0b35d1dd7650feeea5e3fc18',
    'meta_sha256': '5d7972c81c9926fbf3783a3dd1a2eeb7e6f7ae143942fc0734bc1e604b4c23d7',
    'role_image_sha256': '05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a',
    'filtered_items_sha256': 'f2882f267eb2149c0cf40cec00bc1fb002fd2b9118953c9e5490514b678ab690',
    'binary_sha256': {
        'odreal_k.bin': '627ad60a410f673e7a5a4f5394f7111a9883c5981d2dc4b395c7c836f9cad052',
        'odreal_len.bin': 'ba5dabab70a71c7d551fbec21381a58d94b794f3c301a281a0540b235ba9cfd8',
        'odreal_outcome.bin': 'be7162f0c013e8a6362079f111a555a45372b3ee4c8ef9f26f2aa5bb7470b87a',
        'odreal_target.bin': '149676e6c8f379139da8715f65f8efb7960ce48a0053fe982a4ca9d28dc6b7a6',
        'odreal_tokens.bin': '924402e2b08489beeed65db161776c0e162ac20cf104116051d4e8a89076e91e',
    },
}
T_BASELINE = 1024
SPLIT = 'odreal'
K_MAX = 8
K_OPTION_POOL_MAX_K = 16  # src/model.cu: k_max > 16 exceeds pool capacity


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError('JSONL row is not an object')
                rows.append(value)
    return rows


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- verbatim copies of prepare_eval.py target conventions -------------------

def expected_position(item: dict) -> int:
    qtype = item['question']['type']
    labels = item['labels']
    expected = item.get('expected')
    if qtype == 'noul':
        if expected not in ('yes', 'no') or labels != ['no', 'yes']:
            raise ValueError('invalid noul expected/labels')
        return 0 if expected == 'yes' else 1
    if qtype == 'choice':
        return labels.index(expected)
    if qtype == 'score':
        position = int(expected)
        if str(position) != str(expected) or not 0 <= position < len(labels):
            raise ValueError('invalid score expected')
        return position
    raise ValueError('unknown question type')


def target_and_outcome(item: dict) -> tuple[list[float], int]:
    outcome = expected_position(item)
    qtype = item['question']['type']
    labels = item['labels']
    position_labels = ['yes', 'no'] if qtype == 'noul' else labels
    target_probs = item.get('target_probs')
    if isinstance(target_probs, dict):
        target = [float(target_probs.get(label, 0.0)) for label in position_labels]
    else:
        target = [0.0] * len(labels)
        target[outcome] = 1.0
    if (any(not math.isfinite(x) or x < 0.0 for x in target)
            or abs(sum(target) - 1.0) > 1e-3):
        raise ValueError('invalid target distribution')
    return target, outcome


# --- exact port of src/model.cu option_pool_kernel thread-0 scan -------------

def simulate_pool_ok(ids: list[int], valid_len: int, k: int, roles: dict,
                     vocab_size: int) -> dict:
    """Port of option_pool_kernel (model.cu) pool_ok determination.

    Returns aggregate diagnostics only: pool_ok flag, header count, and the
    first failing condition class. No token values or positions are emitted.
    """
    sep_id = roles['sep_id']
    option_keyword = set(roles['option_keyword_ids'])
    colon_ids = set(roles['colon_ids'])
    number_value = {int(vid): int(val) for vid, val in roles['option_number_values'].items()}
    numeric = set(roles['numeric_value_ids'])

    sep = -1
    for t in range(1, valid_len):
        if ids[t] == sep_id:
            sep = t
            break
    ok = 1 if sep >= 0 else 0
    fail = None if ok else 'no_sep'
    n = 0
    if sep >= 0:
        prev = -1
        starts: dict[int, int] = {}
        ends: dict[int, int] = {}
        t = 1
        while t + 2 < sep:
            number = 0
            if ids[t] in option_keyword:
                value = number_value.get(ids[t + 1], 0)
                if value > 0 and ids[t + 2] in colon_ids:
                    number = value
            if number > 0:
                if number != n + 1:
                    ok = 0
                    fail = fail or 'nonsequential_header'
                elif n >= K_MAX or n >= K_OPTION_POOL_MAX_K:
                    ok = 0
                    fail = fail or 'too_many_headers'
                else:
                    starts[n] = t + 3
                    if prev >= 0:
                        ends[prev] = t
                    prev = n
                    n += 1
            t += 1
        if prev >= 0:
            ends[prev] = sep
        for j in range(n):
            c = 0
            for t in range(starts[j], ends[j]):
                token = ids[t]
                if token < 0 or token >= vocab_size:
                    ok = 0
                    fail = fail or 'token_out_of_bounds'
                    continue
                if token in numeric:
                    c += 1
            if c == 0:
                ok = 0
                fail = fail or 'empty_numeric_span'
        if n != k:
            ok = 0
            fail = fail or 'header_count_ne_k'
    return {'pool_ok': ok, 'headers_found': n, 'first_fail': fail}


def simulate_a1_pool_ok(ids: list[int], valid_len: int, k: int, roles: dict,
                        k_max: int) -> dict:
    """Port of option_pool_kernel's a1_mode branch (model.cu) pool_ok
    determination (O-arm A1 post-SEP option-line pooling, od-role-a1).

    Exact port of the device A1 grammar: second SEP present, final token
    [DECIDE], SEP-delimited non-empty spans after the second SEP, span
    count == K, no tokens between the last SEP and [DECIDE], count within
    k_max/kOptionPoolMaxK. Returns aggregate diagnostics only: pool_ok
    flag, span count, and the first failing condition class. No token
    values or positions are emitted.
    """
    sep_id = roles['sep_id']
    decide_id = roles['decide_id']

    def find_sep(start: int) -> int:
        for t in range(start, valid_len):
            if ids[t] == sep_id:
                return t
        return -1

    n = 0
    ok = 1
    fail = None
    sep1 = find_sep(1)
    sep2 = find_sep(sep1 + 1) if sep1 >= 0 else -1
    if sep2 < 0 or valid_len < 1 or ids[valid_len - 1] != decide_id:
        ok = 0
        fail = 'missing_sep2_or_final_decide'
    else:
        start = sep2 + 1
        for t in range(sep2 + 1, valid_len):
            if ids[t] != sep_id:
                continue
            if n >= k_max or n >= K_OPTION_POOL_MAX_K:
                ok = 0
                fail = fail or 'too_many_spans'
                break
            if t <= start:
                ok = 0
                fail = fail or 'empty_span'
                break
            n += 1
            start = t + 1
        if ok and start < valid_len - 1:
            ok = 0
            fail = fail or 'trailing_tokens_before_decide'
        if ok and n != k:
            ok = 0
            fail = fail or 'k_mismatch'
        if ok and n < 1:
            ok = 0
            fail = fail or 'no_spans'
    return {'pool_ok': ok, 'spans_found': n, 'first_fail': fail}


# --- feasibility pipeline (mirrors prepare_eval.py exactly) ------------------

def classify_guard_exception(exc: Exception) -> str:
    message = str(exc)
    if 'pre-SEP' in message:
        return 'role_guard'
    if 'span' in message or 'verbatim' in message or 'option' in message:
        return 'verbatim_guard'
    return 'target_or_format_guard'


def run_feasibility(rows: list[dict], fmt, vocab: dict, roles: dict, T: int):
    """Same guard chain and order as prepare_eval.py at sequence length T."""
    feasible, targets, outcomes = [], [], []
    exclusions = collections.Counter()
    exclusion_by_type = collections.Counter()
    details = []
    for item in rows:
        qtype = item['question']['type']
        k = len(fmt.options(item['question']))
        if not 1 <= k <= fmt.K_MAX:
            exclusions['k_out_of_range'] += 1
            exclusion_by_type[(qtype, 'k_out_of_range')] += 1
            details.append({'id': item['id'], 'qtype': qtype, 'reason': 'k_out_of_range'})
            continue
        try:
            ids, valid_len, stats = fmt.format_a1_tokens_stats(
                item, vocab, T, truncate_state=False)
        except ValueError as exc:
            reason = 'over_t' if 'seq len' in str(exc) else 'format_error'
            exclusions[reason] += 1
            exclusion_by_type[(qtype, reason)] += 1
            details.append({'id': item['id'], 'qtype': qtype, 'reason': reason,
                            'original_len': _original_len(item, fmt, vocab)})
            continue
        try:
            fmt.validate_a1_state_for_option_roles(item)
            fmt.a1_option_spans(item, ids, valid_len, vocab, roles,
                                truncate_state=False)
            target, outcome = target_and_outcome(item)
        except (ValueError, KeyError, TypeError) as exc:
            reason = classify_guard_exception(exc)
            exclusions[reason] += 1
            exclusion_by_type[(qtype, reason)] += 1
            details.append({'id': item['id'], 'qtype': qtype, 'reason': reason,
                            'original_len': stats['original_len']})
            continue
        feasible.append(item)
        targets.append(target)
        outcomes.append(outcome)
        details.append({'id': item['id'], 'qtype': qtype, 'reason': 'feasible',
                        'original_len': stats['original_len'],
                        'valid_len': valid_len, 'k': k,
                        'pool': simulate_pool_ok(ids, valid_len, k, roles, len(vocab))})
    return feasible, targets, outcomes, exclusions, exclusion_by_type, details


def _original_len(item: dict, fmt, vocab: dict) -> int:
    state_ids = fmt._text_token_ids(fmt.state_text(item['state']), vocab)
    instruction_ids = fmt._text_token_ids(str(item['question']['instructions']), vocab)
    option_ids = [fmt._text_token_ids(opt['description'], vocab)
                  for opt in fmt.options(item['question'])]
    return (1 + len(state_ids) + 1 + len(instruction_ids) + 1
            + sum(len(ids) + 1 for ids in option_ids) + 1)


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
    fmt = load_module('od_format_odperf', wt / 'evals/od-adapter/format.py')

    checks = {}
    # 1. pinned input identity
    checks['source_sha256'] = sha(SOURCE) == PINNED['source_sha256']
    checks['score_sha256'] = sha(SCORE) == PINNED['score_sha256']
    checks['vocab_sha256'] = sha(wt / 'data/vocab.json') == PINNED['vocab_sha256']
    checks['checkpoint_sha256'] = sha(wt / 'checkpoint.bin') == PINNED['checkpoint_sha256']
    checks['meta_sha256'] = sha(wt / 'data/meta.json') == PINNED['meta_sha256']
    for name, expected in PINNED['binary_sha256'].items():
        checks[f'binary:{name}'] = sha(wt / 'data' / name) == expected
    if not all(checks.values()):
        raise ValueError(f'pinned input mismatch: {[k for k, v in checks.items() if not v]}')

    vocab = fmt.load_vocab_json(wt / 'data/vocab.json')
    roles = fmt.build_option_roles(vocab)
    if roles['role_image_sha256'] != PINNED['role_image_sha256']:
        raise ValueError('role image mismatch')
    train_meta = json.loads(TRAIN_META.read_text())
    checks['roles_equal_training'] = roles == train_meta['option_roles']

    rows = load_jsonl(SOURCE)
    if len(rows) != 2352:
        raise ValueError('unexpected source cardinality')

    # 2. baseline prep reproduction at T=1024
    feasible, targets, outcomes, exclusions, exclusion_by_type, details = \
        run_feasibility(rows, fmt, vocab, roles, T_BASELINE)
    items_bytes = b''.join(
        (json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
        for item in feasible)
    checks['feasible_count_2311'] = len(feasible) == 2311
    checks['excluded_count_41'] = sum(exclusions.values()) == 41
    checks['items_byte_identical'] = (
        hashlib.sha256(items_bytes).hexdigest() == PINNED['filtered_items_sha256'])
    checks['reference_items_sha'] = sha(REFERENCE_ITEMS) == PINNED['filtered_items_sha256']

    scratch = private / 'prep-repro'
    scratch.mkdir(exist_ok=True)
    split_meta = fmt.build_split(
        feasible, vocab, T_BASELINE, SPLIT, scratch,
        targets=targets, outcomes=outcomes,
        validate_k_bounds=True, p1_truncation=False,
        validate_verbatim=True, emit_format_report=True)
    split_meta.pop('format_report')
    meta = fmt.build_metadata(split_meta, vocab, roles=roles)
    meta['num_train'] = 0
    meta['num_val'] = len(feasible)
    (scratch / 'meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    for name, expected in PINNED['binary_sha256'].items():
        checks[f'repro_binary:{name}'] = sha(scratch / name) == expected
    checks['repro_meta'] = sha(scratch / 'meta.json') == PINNED['meta_sha256']

    # pool_ok simulation over all feasible rows (fallback validation)
    feasible_pool = collections.Counter(
        d['pool']['pool_ok'] for d in details if d['reason'] == 'feasible')
    checks['feasible_all_fallback'] = feasible_pool.get(1, 0) == 0

    # 3. exclusion diagnosis
    excluded = [d for d in details if d['reason'] != 'feasible']
    over_t = [d for d in excluded if d['reason'] == 'over_t']
    role_guard = [d for d in excluded if d['reason'] == 'role_guard']
    max_over_t_len = max(d['original_len'] for d in over_t) if over_t else 0
    t_rec = max(T_BASELINE, max_over_t_len)

    over_t_len_by_type = {}
    for qtype in ('choice', 'noul', 'score'):
        lens = [d['original_len'] for d in over_t if d['qtype'] == qtype]
        if lens:
            over_t_len_by_type[qtype] = {
                'count': len(lens), 'min': min(lens), 'max': max(lens),
                'mean': sum(lens) / len(lens)}

    # full guard re-check of over-T rows at T_rec (verbatim, no truncation)
    rec_rows = [item for item in rows if item['id'] in {d['id'] for d in over_t}]
    rec_feasible, _, _, rec_exclusions, rec_by_type, rec_details = \
        run_feasibility(rec_rows, fmt, vocab, roles, t_rec)
    rec_pool = collections.Counter(
        d['pool']['pool_ok'] for d in rec_details if d['reason'] == 'feasible')

    # role-guard rows: pool simulation at their natural length (<= T_baseline)
    rg_rows = [item for item in rows if item['id'] in {d['id'] for d in role_guard}]
    rg_sim = []
    for item in rg_rows:
        ids, valid_len, stats = fmt.format_a1_tokens_stats(
            item, vocab, T_BASELINE, truncate_state=False)
        k = len(fmt.options(item['question']))
        sim = simulate_pool_ok(ids, valid_len, k, roles, len(vocab))
        # would they pass every OTHER guard (verbatim spans, target)?
        try:
            fmt.a1_option_spans(item, ids, valid_len, vocab, roles, truncate_state=False)
            target_and_outcome(item)
            other_guards = 'pass'
        except (ValueError, KeyError, TypeError) as exc:
            other_guards = classify_guard_exception(exc)
        rg_sim.append({'id': item['id'], 'qtype': item['question']['type'],
                       'original_len': stats['original_len'], 'k': k,
                       'pool': sim, 'other_guards': other_guards})

    # 4. OOV coverage vs pinned training vocab (aggregate only)
    def coverage(subset):
        counts = fmt._counts_from_items(subset)
        return fmt.vocab_coverage_report(counts, vocab)

    by_qtype_all = {}
    for qtype in ('choice', 'noul', 'score'):
        by_qtype_all[qtype] = coverage([r for r in rows if r['question']['type'] == qtype])
    feasible_ids = {item['id'] for item in feasible}
    oov = {
        'all_2352': coverage(rows),
        'feasible_2311': coverage([r for r in rows if r['id'] in feasible_ids]),
        'excluded_41': coverage([r for r in rows if r['id'] not in feasible_ids]),
        'by_qtype_all_2352': by_qtype_all,
    }

    report = {
        'status': 'PASS' if all(checks.values()) else 'ISSUES',
        'aggregate_only': True,
        'raw_rows_ids_or_tokens_in_report': False,
        'seat': 'od-perf',
        'checks': checks,
        'baseline_prep_reproduction': {
            'feasible_rows': len(feasible),
            'excluded_rows': sum(exclusions.values()),
            'exclusions': dict(sorted(exclusions.items())),
            'exclusions_by_type': {f'{k[0]}:{k[1]}': v for k, v in sorted(exclusion_by_type.items())},
            'feasible_pool_ok_histogram': {str(k): v for k, v in sorted(feasible_pool.items())},
        },
        'exclusion_diagnosis': {
            'over_t_count': len(over_t),
            'over_t_original_len_by_type': over_t_len_by_type,
            'max_over_t_original_len': max_over_t_len,
            't_rec_required': t_rec,
            'over_t_recheck_at_t_rec': {
                'feasible': len(rec_feasible),
                'exclusions': dict(sorted(rec_exclusions.items())),
                'exclusions_by_type': {f'{k[0]}:{k[1]}': v for k, v in sorted(rec_by_type.items())},
                'pool_ok_histogram': {str(k): v for k, v in sorted(rec_pool.items())},
            },
            'role_guard_count': len(role_guard),
            'role_guard_pool_simulation': {
                'pool_ok_1_count': sum(1 for s in rg_sim if s['pool']['pool_ok'] == 1),
                'pool_ok_0_count': sum(1 for s in rg_sim if s['pool']['pool_ok'] == 0),
                'other_guards_pass_count': sum(1 for s in rg_sim if s['other_guards'] == 'pass'),
                'first_fail_histogram': dict(collections.Counter(
                    s['pool']['first_fail'] for s in rg_sim)),
            },
        },
        'oov_coverage': oov,
        'pinned': PINNED,
    }
    # row-level details (IDs) stay private
    (private / 'excluded-row-details.json').write_text(json.dumps(
        {'excluded': excluded, 'role_guard_sim': rg_sim,
         'over_t_recheck': rec_details}, indent=1, sort_keys=True) + '\n')
    Path(args.report).write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': report['status'],
                      'checks_failed': [k for k, v in checks.items() if not v],
                      't_rec_required': t_rec,
                      'over_t_recoverable': len(rec_feasible),
                      'role_guard_pool_ok_1': report['exclusion_diagnosis'][
                          'role_guard_pool_simulation']['pool_ok_1_count']}, sort_keys=True))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
