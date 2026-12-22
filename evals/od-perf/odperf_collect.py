#!/usr/bin/env python3
"""od-perf seat: strict per-phase collector for OD eval inference jobs.

Mirrors the lead collect_eval.py verification chain, scoped to the od-perf
clean packages/private storage, with phase-specific cross-checks:

  baseline  - full 2311-row T=1024 reproduction; scores with the unmodified
              pinned score.py against the full 2352-row source and the exact
              ordered 2311-row subset; compares against the pinned be0243ef
              aggregates and prediction-stream SHA.
  overt     - 42-row T_PROBE recovery run (3 controls + 39 over-T) under the
              full guard chain and --strict-seq-len; requires the first-batch
              "model diagnostic: eval_pool_ok=<mode>/1" marker (mode-aware,
              see check_eval_pool_ok_marker) and cross-checks the
              3 control rows' probabilities against the baseline phase
              (control-probability identity across T, preflight item 3).
  rga/rgb   - one-row T=1024 role-guard runs (documented guard bypass); each
              row is example 0 of its own run so the eval_pool_ok marker
              confirms that row's per-row pool state on GPU (preflight items
              2-3). These phases MUST carry the infer-only
              --role-row-fallback opt-in (job extra + remote infer command +
              logged opt-in state); baseline/overt MUST show it absent
              (od-review-2 ruling).

All recovery phases must show --strict-seq-len in the remote infer command.
All derived artifacts stay in the private directory; the aggregate report
contains no row IDs, raw text, or token strings. score.py is never modified.

Usage:
  python3 evals/od-perf/odperf_collect.py --phase <baseline|overt|rga|rgb> \
      --job <id> --worktree <clean package> --private <priv> \
      --prep-report <phase build/prep aggregate JSON> --items <phase items> \
      --aggregate-out <path> --expected-head <sha> --expected-checkpoint <sha> \
      --expected-split <name> --expected-seq-len <T> [--baseline-probs ...] [--plan ...]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

POOL = Path('/home/carlid/dev/m5-flash-decision/pool')
PIN = Path('/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe')
SOURCE = PIN / 'opendecisions.jsonl'
SCORE = PIN / 'score.py'
SOURCE_SHA256 = '78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6'
SCORER_SHA256 = '478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377'
ROLE_IMAGE_SHA256 = '05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a'
EXAMPLE = re.compile(
    r'example (\d+): K=(\d+) len=(\d+) pred=(\d+) target=(\d+) outcome=(\d+) probs=(.*)')
EXAMPLE_LEN = re.compile(r'example (\d+): K=(\d+) len=(\d+)')

BE0243EF = {
    'job': 'be0243ef',
    'checkpoint_sha256': 'fe8b025494840adff941ff0f2b7d14b33c3e54eb0b35d1dd7650feeea5e3fc18',
    'prediction_stream_sha256': 'b851d7f684d34b6471f222a7fc40e518c79fb0517f7c31e5e30f8c9d61d09a81',
    'full_file_primary': {
        'capability': 42.80414149447881, 'intelligence': 1.1761900982765243,
        'calibration': 84.4320928906811, 'items': 2352, 'predicted': 2311},
    'feasible_subset_diagnostic': {
        'capability': 42.96821631981125, 'intelligence': 1.504339748941388,
        'calibration': 84.4320928906811, 'items': 2311, 'predicted': 2311},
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


def run_json(command: list[str]) -> dict:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def strict_examples(log_text: str, items: list[dict]) -> dict[int, list[float]]:
    parsed: dict[int, list[float]] = {}
    example_lines = 0
    for line in log_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith('example '):
            continue
        example_lines += 1
        match = EXAMPLE.fullmatch(stripped)
        if not match:
            raise ValueError('malformed example line')
        idx, k = int(match.group(1)), int(match.group(2))
        if idx in parsed or idx < 0 or idx >= len(items):
            raise ValueError('duplicate or out-of-range example index')
        if k != len(items[idx]['labels']):
            raise ValueError('example K differs from item labels')
        tokens = match.group(7).split()
        if len(tokens) != k:
            raise ValueError('wrong position-probability count')
        probs: list[float | None] = [None] * k
        for token in tokens:
            pos_text, sep, prob_text = token.partition(':')
            if not sep:
                raise ValueError('malformed position probability')
            pos, prob = int(pos_text), float(prob_text)
            if pos < 0 or pos >= k or probs[pos] is not None:
                raise ValueError('duplicate or out-of-range position')
            if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
                raise ValueError('invalid probability')
            probs[pos] = prob
        if any(prob is None for prob in probs):
            raise ValueError('missing position')
        values = [float(prob) for prob in probs]
        if abs(sum(values) - 1.0) > 0.02:
            raise ValueError('position probabilities do not sum to one')
        parsed[idx] = values
    if example_lines != len(items) or set(parsed) != set(range(len(items))):
        raise ValueError('incomplete or repeated inference attempts')
    return parsed


def check_role_row_fallback_flag(phase: str, extra: str,
                                 infer_commands: list[str], log_text: str,
                                 expected_split: str) -> None:
    """Fail-closed opt-in state checks (od-review-2 ruling conditions 2/7).

    rga/rgb (the pinned one-row role-row splits) MUST show the infer-only
    --role-row-fallback opt-in in the job extra AND in every remote infer
    command, plus the always-logged "role_row_fallback: on split=<name>"
    state line. baseline/overt MUST show the flag absent everywhere plus the
    "role_row_fallback: off split=<name>" line (default-off evidence; the
    flag combined with any other split hard-exits in the infer binary, so a
    flag-ON baseline/overt log is impossible without an explicit bypass).
    """
    flag = '--role-row-fallback'
    if phase in ('rga', 'rgb'):
        if flag not in extra:
            raise ValueError('role-row phase job extra missing --role-row-fallback')
        if not infer_commands or not all(flag in line for line in infer_commands):
            raise ValueError('role-row infer command missing --role-row-fallback')
        expected_state = f'role_row_fallback: on split={expected_split}'
    else:
        if flag in extra:
            raise ValueError('non-role-row phase job extra must not carry '
                             '--role-row-fallback')
        if any(flag in line for line in infer_commands):
            raise ValueError('non-role-row infer command must not carry '
                             '--role-row-fallback')
        expected_state = f'role_row_fallback: off split={expected_split}'
    if expected_state not in log_text:
        raise ValueError(f'opt-in state log line missing: {expected_state!r}')


def check_a1_pool_flag(extra: str, infer_commands: list[str], log_text: str,
                       expected_a1_pool: int,
                       train_log_text: str | None = None) -> None:
    """Fail-closed a1-pool train+infer marker enforcement (O-arm runtime flag).

    The --a1-pool flag is not checkpoint-bound; train and eval must match and
    the state is recorded in arm manifests (faadc82d contract). Both binaries
    print "a1_pool=N" in their model init line.

    expected_a1_pool=0 (default-off, all current phases): --a1-pool must be
    absent from the job extra and every remote infer command, and the infer
    log must show a1_pool=0. expected_a1_pool=1: --a1-pool must be present in
    the extra and every infer command, and the infer log must show a1_pool=1.

    When train_log_text is provided (train+infer consistency gate), the
    train-side a1_pool=N marker must match the infer-side expected state:
    a mismatched or missing train marker fails closed.
    """
    flag = '--a1-pool'
    expected_marker = f'a1_pool={expected_a1_pool}'
    wrong_marker = f'a1_pool={1 - expected_a1_pool}'
    if expected_a1_pool == 1:
        if flag not in extra:
            raise ValueError('a1-pool job extra missing --a1-pool')
        if not infer_commands or not all(flag in line for line in infer_commands):
            raise ValueError('a1-pool infer command missing --a1-pool')
    else:
        if flag in extra:
            raise ValueError('default-off job extra must not carry --a1-pool')
        if any(flag in line for line in infer_commands):
            raise ValueError('default-off infer command must not carry --a1-pool')
    if wrong_marker in log_text:
        raise ValueError(f'infer log shows wrong a1_pool state: {wrong_marker!r}')
    if expected_marker not in log_text:
        raise ValueError(f'infer a1_pool state marker missing: {expected_marker!r}')
    if train_log_text is not None:
        if wrong_marker in train_log_text:
            raise ValueError(
                f'train log shows wrong a1_pool state: {wrong_marker!r} '
                f'(train/eval must match)')
        if expected_marker not in train_log_text:
            raise ValueError(
                f'train a1_pool state marker missing: {expected_marker!r} '
                '(train/eval must match)')


def check_eval_pool_ok_marker(phase: str, expected_a1_pool: int,
                             log_text: str) -> None:
    """Fail-closed first-batch eval_pool_ok marker enforcement (mode-aware).

    infer runs batch-1, so the first eval batch's "model diagnostic:
    eval_pool_ok=<pooled>/1" line IS example 0's per-row pool state (the
    marker is printed once, on the first eval batch only). The recovery
    packages are CPU-proven (od-bfd-cover a1mode1 proof, exact grammar
    ports on the actual staged tokens): at a1_pool=0 every row of all
    three packages is a canonical pool_ok=0 fallback row
    (canonical_pool_ok_1_rows_cross_ref=0), and at a1_pool=1 every row
    passes the complete A1 post-SEP grammar (pool_ok=1). The expected
    first-row marker therefore equals the arm mode; any other state fails
    closed — a [DECIDE]-fallback readout inside an a1_pool=1 arm, or a
    pooled readout inside a canonical arm, would mix readout modes
    (lead ruling: never mix a1_pool modes).
    """
    if phase == 'baseline':
        return
    expected = f'model diagnostic: eval_pool_ok={expected_a1_pool}/1'
    wrong = f'model diagnostic: eval_pool_ok={1 - expected_a1_pool}/1'
    if wrong in log_text:
        raise ValueError(f'eval_pool_ok marker shows the wrong arm mode: '
                         f'{wrong!r} (expected a1_pool={expected_a1_pool})')
    if expected not in log_text:
        raise ValueError(f'eval_pool_ok marker missing: {expected!r}')


def check_eval_batch_pool_ok_markers(phase: str, expected_a1_pool: int,
                                     n_examples: int, log_text: str) -> None:
    """All-row per-batch pool_ok evidence at a1_pool=1 (od-role-a1 v3; closes
    the od-review-4 ISSUE 2 / lead gap residual for multi-row phases).

    Under a1_pool=1 the model prints "model diagnostic:
    eval_batch_pool_ok=<pooled>/<B>" for EVERY eval batch (batch-1 infer:
    exactly one line per example), in addition to the incumbent first-batch
    "eval_pool_ok" marker. At expected_a1_pool=1 the arm contract is the
    pooled readout for EVERY row (CPU-proven per package), so the collector
    requires exactly n_examples lines, each fully pooled; any missing,
    extra, or partially-pooled line fails closed — a fallback readout inside
    an a1_pool=1 arm would mix readout modes (lead ruling). At
    expected_a1_pool=0 (canonical) no per-batch lines exist and the
    incumbent first-batch marker check applies unchanged.
    """
    if phase == 'baseline' or expected_a1_pool == 0:
        return
    lines = re.findall(r'model diagnostic: eval_batch_pool_ok=(\d+)/(\d+)',
                       log_text)
    if len(lines) != n_examples:
        raise ValueError(f'eval_batch_pool_ok line count {len(lines)} != '
                         f'examples {n_examples} (all-row evidence missing)')
    for pooled, total in lines:
        if int(pooled) != int(total) or int(total) < 1:
            raise ValueError(f'eval_batch_pool_ok line not fully pooled: '
                             f'{pooled}/{total} (readout mode mix)')


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', required=True,
                        choices=['baseline', 'overt', 'rga', 'rgb'])
    parser.add_argument('--job', required=True)
    parser.add_argument('--worktree', required=True)
    parser.add_argument('--private', required=True)
    parser.add_argument('--prep-report', required=True,
                        help='phase build/prep aggregate JSON with expected SHAs')
    parser.add_argument('--items', required=True,
                        help='phase items JSONL (split order) for index->id mapping')
    parser.add_argument('--aggregate-out', required=True)
    parser.add_argument('--expected-head', required=True)
    parser.add_argument('--expected-checkpoint', required=True)
    parser.add_argument('--expected-split', required=True)
    parser.add_argument('--expected-seq-len', type=int, required=True)
    parser.add_argument('--baseline-probs', default=None,
                        help='baseline phase position_probs.jsonl (overt controls)')
    parser.add_argument('--plan', default=None, help='recovery-plan.json (private)')
    parser.add_argument('--expected-a1-pool', type=int, choices=[0, 1], default=0,
                        help='expected a1_pool state (0=default-off, 1=opt-in); '
                             'train and infer must match (faadc82d contract)')
    parser.add_argument('--train-log', default=None,
                        help='optional training-run log for train/infer a1_pool '
                             'consistency cross-check')
    args = parser.parse_args()
    os.umask(0o077)

    wt = Path(args.worktree)
    private = Path(args.private)
    phase_dir = private / f'phase-{args.phase}'
    phase_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    prep = json.loads(Path(args.prep_report).read_text())
    items = load_jsonl(Path(args.items))

    # --- done JSON identity ---
    done_path = POOL / 'done' / f'{args.job}.json'
    done = json.loads(done_path.read_text())
    if done.get('id') != args.job or done.get('local_exit') != 0:
        raise ValueError('job did not complete successfully')
    if done.get('worktree') != str(wt):
        raise ValueError('job worktree mismatch')
    if not str(done.get('commit', '')).startswith(args.expected_head[:7]):
        raise ValueError('job commit mismatch')
    if done.get('metrics', {}).get('exit_code') != 0:
        raise ValueError('remote exit code nonzero')
    extra = done.get('extra', '')
    if '--infer' not in extra or f'--split {args.expected_split}' not in extra \
            or '--num-examples 0' not in extra \
            or f'--seq-len {args.expected_seq_len}' not in extra:
        raise ValueError('job was not the expected full-split inference')
    if args.phase != 'baseline' and '--strict-seq-len' not in extra:
        raise ValueError('recovery job missing --strict-seq-len')

    # --- input SHAs (clean package state at collect time) ---
    expected_files = {wt / 'checkpoint.bin': args.expected_checkpoint}
    if args.phase == 'baseline':
        expected_files[wt / 'data/vocab.json'] = prep['vocab_sha256']
        expected_files[wt / 'data/meta.json'] = prep['meta_sha256']
        for name, digest in prep['binary_sha256'].items():
            expected_files[wt / 'data' / name] = digest
        expected_files[Path(args.items)] = prep['filtered_items_sha256']
        vocab_sha = prep['vocab_sha256']
    else:
        phase_key = args.phase
        expected_files[wt / 'data/vocab.json'] = prep[phase_key]['vocab_sha256']
        expected_files[wt / 'data/meta.json'] = prep[phase_key]['meta_sha256']
        for name, digest in prep[phase_key]['binary_sha256'].items():
            expected_files[wt / 'data' / name] = digest
        expected_files[Path(args.items)] = prep[phase_key]['items_sha256']
        vocab_sha = prep[phase_key]['vocab_sha256']
    for path, expected in expected_files.items():
        if sha(path) != expected:
            raise ValueError(f'input hash mismatch: {path.name}')
    if sha(SOURCE) != SOURCE_SHA256:
        raise ValueError('pinned source hash mismatch')
    if sha(SCORE) != SCORER_SHA256:
        raise ValueError('pinned scorer hash mismatch')

    # Baseline items must be an exact ordered subset of the pinned source.
    if args.phase == 'baseline':
        full = load_jsonl(SOURCE)
        full_by_id = {item['id']: item for item in full}
        positions = {item['id']: idx for idx, item in enumerate(full)}
        if any(item['id'] not in full_by_id or item != full_by_id[item['id']]
               for item in items):
            raise ValueError('subset is not an exact pinned-data subset')
        if [positions[item['id']] for item in items] != sorted(
                positions[item['id']] for item in items):
            raise ValueError('subset order differs from pinned source')

    # --- log markers ---
    log = Path(done['log'])
    log_text = log.read_text()
    command_lines = [line for line in log_text.splitlines()
                     if '[modal] command:' in line or line.startswith('running: ')]
    infer_commands = [line for line in command_lines
                      if './build/infer ' in line and './build/train ' not in line]
    if not infer_commands:
        raise ValueError('remote command is not inference-only')
    if args.phase != 'baseline' and not all('--strict-seq-len' in line
                                            for line in infer_commands):
        raise ValueError('recovery infer command missing --strict-seq-len')
    check_role_row_fallback_flag(args.phase, extra, infer_commands, log_text,
                                 args.expected_split)
    train_log_text = (Path(args.train_log).read_text()
                      if args.train_log else None)
    check_a1_pool_flag(extra, infer_commands, log_text,
                       args.expected_a1_pool, train_log_text)
    n = len(items)
    required_log_lines = [
        f'vocab_sha256: {vocab_sha}',
        f'role_image_sha256: {ROLE_IMAGE_SHA256}',
        'loaded checkpoint: checkpoint.bin',
        f'running eval_probs on {n} examples',
        f'infer_examples:  {n}',
    ]
    if args.phase != 'baseline':
        required_log_lines.append('model diagnostic: eval_pool_ok=')
    for line in required_log_lines:
        if line not in log_text:
            raise ValueError(f'log marker missing: {line!r}')
    check_eval_pool_ok_marker(args.phase, args.expected_a1_pool, log_text)
    check_eval_batch_pool_ok_markers(args.phase, args.expected_a1_pool, n,
                                     log_text)
    if 'REMOTE_EXIT_CODE=0' not in log_text and 'REMOTE EXIT: 0' not in log_text:
        raise ValueError('remote success marker absent')

    # --- strict no-truncation evidence: logged len == recomputed valid_len ---
    spec = importlib.util.spec_from_file_location(
        'od_format_odperf_collect', wt / 'evals/od-adapter/format.py')
    fmt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fmt)
    vocab = fmt.load_vocab_json(wt / 'data/vocab.json')
    logged_lens = {}
    for line in log_text.splitlines():
        m = EXAMPLE_LEN.match(line.strip())
        if m:
            logged_lens[int(m.group(1))] = int(m.group(3))
    if sorted(logged_lens) != list(range(n)):
        raise ValueError('example len lines incomplete')
    for idx, item in enumerate(items):
        _, valid_len, _ = fmt.format_a1_tokens_stats(
            item, vocab, args.expected_seq_len, truncate_state=False)
        if logged_lens[idx] != valid_len:
            raise ValueError(f'example {idx} logged len != verbatim valid_len')

    # --- strict parse + parser cross-check ---
    strict = strict_examples(log_text, items)
    position_path = phase_dir / 'position_probs.jsonl'
    prediction_path = phase_dir / 'predictions.jsonl'
    subprocess.run([
        sys.executable, str(wt / 'evals/od-adapter/parse_infer.py'),
        '--infer-output', str(log), '--items', args.items,
        '--out', str(position_path),
    ], check=True, capture_output=True, text=True)
    position_rows = load_jsonl(position_path)
    item_ids = [item['id'] for item in items]
    if [row.get('id') for row in position_rows] != item_ids:
        raise ValueError('parser output IDs/order mismatch')
    for idx, row in enumerate(position_rows):
        if row.get('position_probs') != strict[idx]:
            raise ValueError('parser output differs from strict parse')

    subprocess.run([
        sys.executable, str(wt / 'evals/od-adapter/adapter.py'),
        '--items', args.items, '--probs', str(position_path),
        '--out', str(prediction_path),
    ], check=True, capture_output=True, text=True)
    prediction_rows = load_jsonl(prediction_path)
    if [row.get('id') for row in prediction_rows] != item_ids:
        raise ValueError('adapter output IDs/order mismatch')

    report = {
        'status': 'PASS',
        'aggregate_only': True,
        'raw_rows_ids_or_predictions_in_report': False,
        'seat': 'od-perf',
        'phase': args.phase,
        'job': args.job,
        'commit': done.get('commit'),
        'worker': done.get('worker'),
        'provider': done.get('provider'),
        'elapsed_sec': done.get('elapsed_sec'),
        'done_sha256': sha(done_path),
        'log_sha256': sha(log),
        'checkpoint_sha256': args.expected_checkpoint,
        'strict_examples': len(strict),
        'role_row_fallback_opt_in':
            'on' if args.phase in ('rga', 'rgb') else 'off',
        'a1_pool_opt_in': 'on' if args.expected_a1_pool == 1 else 'off',
        'a1_pool_train_infer_consistent':
            args.train_log is not None,
        'prediction_stream_sha256': sha(prediction_path),
        'position_probs_sha256': sha(position_path),
        'derived_artifacts_local_only': str(phase_dir),
    }

    # --- phase-specific cross-checks ---
    if args.phase == 'overt':
        if not args.baseline_probs or not args.plan:
            raise ValueError('overt requires --baseline-probs and --plan')
        plan = json.loads(Path(args.plan).read_text())
        baseline_rows = {row['id']: row['position_probs']
                         for row in load_jsonl(Path(args.baseline_probs))}
        controls = plan['overt']['controls']
        control_checks = {}
        for c in controls:
            split_idx = plan['overt']['index_role'].index(f"control_{c['qtype']}")
            rid = item_ids[split_idx]
            if rid != c['id']:
                raise ValueError('control index mapping mismatch')
            same = position_rows[split_idx]['position_probs'] == baseline_rows[rid]
            control_checks[c['qtype']] = same
            if not same:
                raise ValueError(f'control row {c["qtype"]} probs differ across T')
        report['control_probability_identity_across_T'] = control_checks
        report['eval_pool_ok_observed_index0'] = 'control_row (full-guard split)'
    elif args.phase in ('rga', 'rgb'):
        # The single row is example 0; the eval_pool_ok=0/1 marker (required
        # above) is this row's per-row GPU confirmation (preflight items 2-3).
        report['eval_pool_ok_observed_index0'] = (
            'role_guard_A' if args.phase == 'rga' else 'role_guard_B')
        report['role_guard_bypass_confirmed_on_gpu'] = True
    elif args.phase == 'baseline':
        full_score = run_json([sys.executable, str(SCORE), str(prediction_path),
                               '--data', str(SOURCE), '--json'])
        subset_score = run_json([sys.executable, str(SCORE), str(prediction_path),
                                 '--data', args.items, '--json'])
        if full_score.get('items') != 2352 or full_score.get('predicted') != n:
            raise ValueError('full-file score cardinality mismatch')
        if subset_score.get('items') != n or subset_score.get('predicted') != n:
            raise ValueError('subset score cardinality mismatch')
        report['full_file_primary'] = full_score
        report['feasible_subset_diagnostic'] = subset_score
        comparisons = {
            'full_capability': full_score['capability'] == BE0243EF['full_file_primary']['capability'],
            'full_intelligence': full_score['intelligence'] == BE0243EF['full_file_primary']['intelligence'],
            'full_calibration': full_score['calibration'] == BE0243EF['full_file_primary']['calibration'],
            'subset_capability': subset_score['capability'] == BE0243EF['feasible_subset_diagnostic']['capability'],
            'subset_intelligence': subset_score['intelligence'] == BE0243EF['feasible_subset_diagnostic']['intelligence'],
            'subset_calibration': subset_score['calibration'] == BE0243EF['feasible_subset_diagnostic']['calibration'],
            'prediction_stream_sha256': report['prediction_stream_sha256'] == BE0243EF['prediction_stream_sha256'],
        }
        report['be0243ef_comparison'] = comparisons
        report['be0243ef_reproduced_exactly'] = all(comparisons.values())
        if not all(comparisons.values()):
            report['status'] = 'ISSUES'

    Path(args.aggregate_out).write_text(
        json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': report['status'], 'phase': args.phase,
                      'job': args.job,
                      'be0243ef_reproduced_exactly':
                          report.get('be0243ef_reproduced_exactly')}, sort_keys=True))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
