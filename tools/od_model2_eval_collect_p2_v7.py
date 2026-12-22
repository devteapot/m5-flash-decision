#!/usr/bin/env python3
"""od-model-2 seat: collect + score an OD eval infer job for the P2 a88b2ea2 arm checkpoint.

Verification chain mirrors the approved od-perf baseline-phase collector:
  done-JSON identity -> input SHAs -> pinned source/scorer SHAs -> log markers
  -> strict example parse -> parse_infer.py + adapter.py cross-check
  -> pinned unmodified score.py on FULL 2352 source and COMMON 2311 items.

Aggregate-only output: no row IDs, raw text, token strings, or predictions
in the report. Derived artifacts stay in the private dir (mode 0700).
score.py is never modified.

Usage:
  python3 od_model2_eval_collect.py --job <id> --arm <ARM> \
      --worktree <pkg wt> --private <priv dir> --aggregate-out <path>
"""
from __future__ import annotations

import argparse
import hashlib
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
ITEMS = Path('/home/carlid/dev/m5-od-realnl-eval-private/real_items.jsonl')
ITEMS_SHA256 = 'f2882f267eb2149c0cf40cec00bc1fb002fd2b9118953c9e5490514b678ab690'
EXPECTED_HEAD = '5945f3bc15276c34b18389802b0f0ee0958a6c0c'
REQUIRE_A1_POOL = True
REQUIRED_TRAINING_JOB = 'a88b2ea2'
REQUIRED_TRAINING_WORKTREE = '/home/carlid/dev/m5-rig/wt/od-p2-r1-lr3e4'

PINNED_INPUT_SHAS = {
    'data/vocab.json': '7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac',
    'data/meta.json': '5d7972c81c9926fbf3783a3dd1a2eeb7e6f7ae143942fc0734bc1e604b4c23d7',
    'data/odreal_k.bin': '627ad60a410f673e7a5a4f5394f7111a9883c5981d2dc4b395c7c836f9cad052',
    'data/odreal_len.bin': 'ba5dabab70a71c7d551fbec21381a58d94b794f3c301a281a0540b235ba9cfd8',
    'data/odreal_outcome.bin': 'be7162f0c013e8a6362079f111a555a45372b3ee4c8ef9f26f2aa5bb7470b87a',
    'data/odreal_target.bin': '149676e6c8f379139da8715f65f8efb7960ce48a0053fe982a4ca9d28dc6b7a6',
    'data/odreal_tokens.bin': '924402e2b08489beeed65db161776c0e162ac20cf104116051d4e8a89076e91e',
}

BE0243EF = {
    'full_file_primary': {'capability': 42.80414149447881, 'intelligence': 1.1761900982765243,
                          'calibration': 84.4320928906811, 'items': 2352, 'predicted': 2311},
    'feasible_subset_diagnostic': {'capability': 42.96821631981125, 'intelligence': 1.504339748941388,
                                   'calibration': 84.4320928906811, 'items': 2311, 'predicted': 2311},
}

EXAMPLE = re.compile(
    r'example (\d+): K=(\d+) len=(\d+) pred=(\d+) target=(\d+) outcome=(\d+) probs=(.*)')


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


def check_done_identity(done: dict, actual_head: str, expected_head: str = EXPECTED_HEAD) -> dict:
    """Require full pinned identity; seven-character prefixes are not identity."""
    if actual_head != expected_head:
        raise ValueError('actual worktree HEAD mismatch')
    if done.get('pinned_commit') != expected_head:
        raise ValueError('done pinned_commit is absent or not the full expected HEAD')
    if done.get('commit') not in {expected_head, expected_head[:7]}:
        raise ValueError('done commit does not match the full pinned HEAD')
    return {'expected_head': expected_head, 'actual_worktree_head': actual_head,
            'done_pinned_commit': done.get('pinned_commit'), 'done_commit': done.get('commit')}


def check_flag_identity(extra: str, infer_commands: list[str], log_text: str,
                        require_a1_pool: bool) -> dict:
    """Enforce train/eval readout flag identity in done extra and every command."""
    present = '--a1-pool' in extra
    if present != require_a1_pool:
        raise ValueError('done extra a1-pool state mismatch')
    for command in infer_commands:
        if ('--a1-pool' in command) != require_a1_pool:
            raise ValueError('remote infer command a1-pool state mismatch')
    model_marker = re.search(r'\ba1_pool=1\b', log_text) is not None
    pool_marker = 'eval_pool_ok=1/' in log_text
    if require_a1_pool and (not model_marker or not pool_marker):
        raise ValueError('O1 eval requires a1_pool=1 and eval_pool_ok=1/ log evidence')
    return {'required': require_a1_pool, 'done_extra_flag_present': present,
            'all_remote_commands_match': True, 'eval_model_a1_pool_1_marker': model_marker,
            'eval_pool_ok_1_marker': pool_marker}


def coverage_fields(n: int) -> dict:
    """Partial-only label; complete coverage requires a separate reviewed collector."""
    if n != 2311:
        raise ValueError('common-2311 collector cannot issue a complete-coverage claim')
    return {'status': 'PARTIAL', 'eval_scope': 'common2311 only',
            'full_2352_claim': False, 'items': 2352, 'predicted': 2311, 'missing': 41,
            'missing_breakdown': {'over_t1024': 39, 'role_guard': 2},
            'complete_full_2352': False,
            'label': 'PARTIAL: predicted 2311/2352; 41 missing (39 over-T1024 + 2 role-guard); not a complete full-2352 eval'}


def check_worktree_state(actual_head: str, status_text: str,
                         expected_head: str = EXPECTED_HEAD) -> dict:
    if actual_head != expected_head:
        raise ValueError('actual worktree HEAD mismatch')
    if status_text.strip():
        raise ValueError('worktree has tracked or untracked non-ignored drift')
    return {'actual_worktree_head': actual_head, 'worktree_clean': True,
            'git_status_porcelain_empty': True}


def check_checkpoint_files(eval_path: Path, preserved_path: Path, expected_sha: str) -> dict:
    if re.fullmatch(r'[0-9a-f]{64}', expected_sha) is None:
        raise ValueError('expected checkpoint SHA is not 64 lowercase hex characters')
    eval_sha = sha(eval_path)
    preserved_sha = sha(preserved_path)
    if eval_sha != expected_sha or preserved_sha != expected_sha:
        raise ValueError('eval/preserved/expected checkpoint SHA mismatch')
    return {'expected_sha256': expected_sha, 'eval_checkpoint_sha256': eval_sha,
            'preserved_checkpoint_sha256': preserved_sha,
            'preserved_checkpoint_path': str(preserved_path), 'byte_identity': True}


def _marker_values(pattern: str, log_text: str, label: str, required: bool) -> list:
    values = re.findall(pattern, log_text, re.M)
    if required and len(values) != 1:
        raise ValueError(f'{label}: expected exactly one marker line, found {len(values)}')
    if not required and len(values) > 1:
        raise ValueError(f'{label}: duplicate marker lines are forbidden')
    return values


def validate_remote_exit_markers(log_text: str, expected_exit: int, label: str) -> list[int]:
    """Fail closed on missing, malformed, duplicate, signed, or nonzero exits."""
    if isinstance(expected_exit, bool) or not isinstance(expected_exit, int) or expected_exit != 0:
        raise ValueError(f'{label}: nonzero or invalid done exit metric forbidden')
    patterns = (
        ('REMOTE_EXIT_CODE', re.compile(r'REMOTE_EXIT_CODE=([+-]?\d+)', re.I)),
        ('[modal] remote exit code:', re.compile(r'\[modal\] remote exit code: ([+-]?\d+)', re.I)),
        ('REMOTE EXIT:', re.compile(r'REMOTE EXIT: ([+-]?\d+)', re.I)),
        ('[colab] REMOTE EXIT:', re.compile(r'\[colab\] REMOTE EXIT: ([+-]?\d+)', re.I)),
    )
    found = {prefix: [] for prefix, _ in patterns}
    for raw_line in log_text.splitlines():
        line = raw_line
        normalized = re.sub(r'\s+', ' ', line.strip().lower())
        normalized = re.sub(r'\s+:', ':', normalized)
        for prefix, pattern in patterns:
            prefix_lower = prefix.lower()
            if not normalized.startswith(prefix_lower):
                continue
            match = pattern.fullmatch(line)
            if not match:
                raise ValueError(f'{label}: malformed remote exit marker line')
            found[prefix].append(int(match.group(1)))
    if any(len(values) > 1 for values in found.values()):
        raise ValueError(f'{label}: duplicate remote exit marker format')
    values = [value for group in found.values() for value in group]
    if not values:
        raise ValueError(f'{label}: remote exit marker missing')
    if any(value != 0 for value in values):
        raise ValueError(f'{label}: nonzero or conflicting remote exit forbidden')
    return values


def validate_critical_markers(log_text: str, n: int, vocab_sha: str,
                              require_a1_pool: bool) -> dict:
    """Authoritative duplicate/conflict-safe eval log validation."""
    vocab = _marker_values(r'^vocab_sha256: ([0-9a-f]{64})$', log_text, 'vocab', True)[0]
    role = _marker_values(r'^role_image_sha256: ([0-9a-f]{64})$', log_text, 'role image', True)[0]
    if vocab != vocab_sha or role != ROLE_IMAGE_SHA256:
        raise ValueError('vocab or role-image marker value mismatch')
    _marker_values(r'^loaded checkpoint: checkpoint\.bin$', log_text, 'loaded checkpoint', True)
    running = _marker_values(r'^running eval_probs on (\d+) examples \(batch-1, fixed order\)\.\.\.$',
                             log_text, 'running count', True)[0]
    inferred = _marker_values(r'^infer_examples:\s+(\d+)$', log_text, 'infer count', True)[0]
    if int(running) != n or int(inferred) != n:
        raise ValueError('eval count marker mismatch')
    remote = validate_remote_exit_markers(log_text, 0, 'eval remote exit')
    model = _marker_values(r'^model: .*\ba1_pool=([01])\b.*$', log_text,
                           'a1_pool model state', require_a1_pool)
    pool = _marker_values(r'^model diagnostic: eval_pool_ok=(\d+)/(\d+)$', log_text,
                          'eval pool state', require_a1_pool)
    if require_a1_pool:
        if model != ['1'] or pool != [('1', '1')]:
            raise ValueError('O1 eval requires one consistent a1_pool=1 and eval_pool_ok=1/1 state')
    else:
        if any(value != '0' for value in model) or any(int(num) != 0 for num, _ in pool):
            raise ValueError('non-O1 eval rejects active a1-pool/pool evidence')
    return {'vocab_sha256': vocab, 'role_image_sha256': role, 'running_examples': int(running),
            'infer_examples': int(inferred), 'remote_exit_values': remote,
            'a1_pool_values': model, 'eval_pool_values': pool,
            'duplicate_conflict_check': 'PASS'}


def validate_training_critical_markers(log_text: str, expected_exit: int = 0) -> dict:
    model = _marker_values(r'^model: .*\ba1_pool=([01])\b.*$', log_text,
                           'training a1_pool state', True)
    pool = _marker_values(r'^model diagnostic: train_pool_ok=(\d+)/(\d+)$', log_text,
                          'training pool state', True)
    if model != ['1'] or pool != [('1', '1')]:
        raise ValueError('pinned batch1 O1 training requires one a1_pool=1 and train_pool_ok=1/1 state')
    remote = validate_remote_exit_markers(log_text, expected_exit, 'training remote exit')
    return {'a1_pool_values': model, 'train_pool_values': pool,
            'remote_exit_values': remote, 'expected_remote_exit': expected_exit,
            'done_metric_consistency': 'PASS', 'duplicate_conflict_check': 'PASS'}


def check_training_selection(job: str, worktree: str) -> dict:
    if job != REQUIRED_TRAINING_JOB or worktree != REQUIRED_TRAINING_WORKTREE:
        raise ValueError('training job/worktree does not match the collector-pinned selection')
    return {'job': REQUIRED_TRAINING_JOB, 'worktree': REQUIRED_TRAINING_WORKTREE,
            'selection_pinned_in_collector': True}


def check_training_checkpoint_markers(log_text: str, evidence: dict) -> dict:
    volume = re.findall(r'^CHECKPOINT_VOLUME_SHA256=([0-9a-f]{64})$', log_text, re.M)
    verify = re.findall(r'^VERIFY OK: .*sha256=([0-9a-f]{64})\)$', log_text, re.M)
    if len(volume) != 1 or len(verify) != 1:
        raise ValueError('training log must contain exactly one volume and one VERIFY OK SHA line')
    volume_sha = volume[0]; verify_sha = verify[0]
    expected = evidence['expected_sha256']
    if volume_sha != verify_sha or volume_sha != expected:
        raise ValueError('eval/preserved checkpoint does not match training volume/VERIFY OK SHA')
    updated = dict(evidence)
    updated.update({'training_volume_sha256': volume_sha, 'training_verify_ok_sha256': verify_sha,
                    'training_checkpoint_chain_identity': True})
    return updated


def check_training_a1_identity(done: dict, actual_head: str, status_text: str,
                               expected_worktree: str, expected_job: str, log_text: str,
                               log_path: Path, done_path: Path,
                               expected_head: str = EXPECTED_HEAD) -> dict:
    if done.get('id') != expected_job or done.get('local_exit') != 0:
        raise ValueError('training job did not complete successfully')
    if done.get('metrics', {}).get('exit_code') != 0:
        raise ValueError('training remote exit code nonzero')
    if done.get('worktree') != expected_worktree:
        raise ValueError('training worktree mismatch')
    worktree_evidence = check_worktree_state(actual_head, status_text, expected_head)
    identity = check_done_identity(done, actual_head, expected_head)
    identity.update(worktree_evidence)
    if '--a1-pool' not in done.get('extra', ''):
        raise ValueError('training extra lacks --a1-pool')
    marker_evidence = validate_training_critical_markers(log_text, done.get('metrics', {}).get('exit_code'))
    return {'job': expected_job, 'worktree': expected_worktree, 'head_identity': identity,
            'log_sha256': sha(log_path), 'done_sha256': sha(done_path),
            'done_extra_a1_pool': True, 'critical_marker_evidence': marker_evidence,
            'train_model_a1_pool_1_marker': True, 'train_pool_ok_1_marker': True}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--worktree', required=True)
    parser.add_argument('--private', required=True)
    parser.add_argument('--aggregate-out', required=True)
    parser.add_argument('--expected-checkpoint', required=True)
    parser.add_argument('--preserved-checkpoint', required=True)
    parser.add_argument('--training-job', required=True)
    parser.add_argument('--training-worktree', required=True)
    args = parser.parse_args()
    os.umask(0o077)

    wt = Path(args.worktree)
    private = Path(args.private)
    phase_dir = private / f'od-model-2-{args.arm}-{args.job}'
    phase_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    items = load_jsonl(ITEMS)
    n = len(items)
    if n != 2311:
        raise ValueError('this collector template requires the pinned common-2311 items')

    # --- done JSON identity ---
    done_path = POOL / 'done' / f'{args.job}.json'
    done = json.loads(done_path.read_text())
    if done.get('id') != args.job or done.get('local_exit') != 0:
        raise ValueError('job did not complete successfully')
    if done.get('worktree') != str(wt):
        raise ValueError('job worktree mismatch')
    actual_head = subprocess.check_output(
        ['git', '-C', str(wt), 'rev-parse', 'HEAD'], text=True).strip()
    status_text = subprocess.check_output(
        ['git', '-C', str(wt), 'status', '--porcelain'], text=True)
    worktree_evidence = check_worktree_state(actual_head, status_text)
    head_evidence = check_done_identity(done, actual_head)
    head_evidence.update(worktree_evidence)
    if done.get('metrics', {}).get('exit_code') != 0:
        raise ValueError('remote exit code nonzero')
    extra = done.get('extra', '')
    if '--infer' not in extra or '--split odreal' not in extra \
            or '--num-examples 0' not in extra or '--seq-len 1024' not in extra:
        raise ValueError('job was not the expected full-split T1024 inference')

    # --- input SHAs ---
    expected_files = {wt / 'checkpoint.bin': args.expected_checkpoint}
    for rel, digest in PINNED_INPUT_SHAS.items():
        expected_files[wt / rel] = digest
    expected_files[ITEMS] = ITEMS_SHA256
    for path, expected in expected_files.items():
        if sha(path) != expected:
            raise ValueError(f'input hash mismatch: {path}')
    checkpoint_evidence = check_checkpoint_files(
        wt / 'checkpoint.bin', Path(args.preserved_checkpoint), args.expected_checkpoint)
    if sha(SOURCE) != SOURCE_SHA256:
        raise ValueError('pinned source hash mismatch')
    if sha(SCORE) != SCORER_SHA256:
        raise ValueError('pinned scorer hash mismatch')

    # --- items are an exact ordered subset of the pinned source ---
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
    vocab_sha = PINNED_INPUT_SHAS['data/vocab.json']
    critical_marker_evidence = validate_critical_markers(log_text, n, vocab_sha, REQUIRE_A1_POOL)
    infer_commands = [line for line in log_text.splitlines()
                      if './build/infer ' in line and './build/train ' not in line]
    if not infer_commands:
        raise ValueError('remote command is not inference-only')
    flag_evidence = check_flag_identity(extra, infer_commands, log_text, REQUIRE_A1_POOL)
    selection_evidence = check_training_selection(args.training_job, args.training_worktree)
    training_done_path = POOL / 'done' / f'{args.training_job}.json'
    training_done = json.loads(training_done_path.read_text())
    training_wt = Path(args.training_worktree)
    training_actual_head = subprocess.check_output(
        ['git', '-C', str(training_wt), 'rev-parse', 'HEAD'], text=True).strip()
    training_status_text = subprocess.check_output(
        ['git', '-C', str(training_wt), 'status', '--porcelain'], text=True)
    training_log_path = Path(training_done['log'])
    training_log_text = training_log_path.read_text()
    training_evidence = check_training_a1_identity(
        training_done, training_actual_head, training_status_text, str(training_wt),
        args.training_job, training_log_text, training_log_path, training_done_path)
    training_evidence['selection'] = selection_evidence
    checkpoint_evidence = check_training_checkpoint_markers(training_log_text, checkpoint_evidence)

    # --- strict parse + parser cross-check ---
    strict = strict_examples(log_text, items)
    position_path = phase_dir / 'position_probs.jsonl'
    prediction_path = phase_dir / 'predictions.jsonl'
    subprocess.run([
        sys.executable, str(wt / 'evals/od-adapter/parse_infer.py'),
        '--infer-output', str(log), '--items', str(ITEMS),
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
        '--items', str(ITEMS), '--probs', str(position_path),
        '--out', str(prediction_path),
    ], check=True, capture_output=True, text=True)
    prediction_rows = load_jsonl(prediction_path)
    if [row.get('id') for row in prediction_rows] != item_ids:
        raise ValueError('adapter output IDs/order mismatch')

    # --- pinned unmodified score.py: FULL 2352 + COMMON 2311 ---
    full_score = run_json([sys.executable, str(SCORE), str(prediction_path),
                           '--data', str(SOURCE), '--json'])
    subset_score = run_json([sys.executable, str(SCORE), str(prediction_path),
                             '--data', str(ITEMS), '--json'])
    if full_score.get('items') != 2352 or full_score.get('predicted') != n:
        raise ValueError('full-file score cardinality mismatch')
    if subset_score.get('items') != n or subset_score.get('predicted') != n:
        raise ValueError('subset score cardinality mismatch')
    coverage = coverage_fields(n)

    report = {
        'status': 'PASS',
        'aggregate_only': True,
        'raw_rows_ids_or_predictions_in_report': False,
        'eval_scope': 'common2311 only',
        'full_2352_claim': False,
        'full_file_primary_label': coverage['label'],
        'coverage_limit': coverage,
        'head_identity': head_evidence,
        'a1_pool_expected': int(REQUIRE_A1_POOL),
        'a1_pool_flag_evidence': flag_evidence,
        'a1_pool_training_evidence': training_evidence,
        'critical_marker_evidence': critical_marker_evidence,
        'seat': 'od-model-2',
        'arm': args.arm,
        'job': args.job,
        'pinned_commit': EXPECTED_HEAD,
        'done_commit_short': done.get('commit'),
        'worker': done.get('worker'),
        'provider': done.get('provider'),
        'elapsed_sec': done.get('elapsed_sec'),
        'done_sha256': sha(done_path),
        'log_sha256': sha(log),
        'checkpoint_sha256': args.expected_checkpoint,
        'checkpoint_identity': checkpoint_evidence,
        'strict_examples': len(strict),
        'prediction_stream_sha256': sha(prediction_path),
        'position_probs_sha256': sha(position_path),
        'derived_artifacts_local_only': str(phase_dir),
        'full_file_primary': full_score,
        'common_subset_2311': subset_score,
        'vs_baseline_be0243ef': {
            'full_capability_delta': full_score['capability'] - BE0243EF['full_file_primary']['capability'],
            'full_intelligence_delta': full_score['intelligence'] - BE0243EF['full_file_primary']['intelligence'],
            'full_calibration_delta': full_score['calibration'] - BE0243EF['full_file_primary']['calibration'],
            'subset_capability_delta': subset_score['capability'] - BE0243EF['feasible_subset_diagnostic']['capability'],
            'subset_intelligence_delta': subset_score['intelligence'] - BE0243EF['feasible_subset_diagnostic']['intelligence'],
            'subset_calibration_delta': subset_score['calibration'] - BE0243EF['feasible_subset_diagnostic']['calibration'],
        },
        'promotion_note': 'promotion decision = lead; common-2311 is primary; full_file_primary is explicitly PARTIAL and deltas vs the original partial be0243ef view are descriptive only, not promotion evidence',
    }

    Path(args.aggregate_out).write_text(
        json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({
        'status': report['status'], 'arm': args.arm, 'job': args.job,
        'eval_scope': 'common2311 only', 'full_file_label': coverage['label'],
        'full_capability': full_score['capability'],
        'full_intelligence': full_score['intelligence'],
        'full_calibration': full_score['calibration'],
        'subset_capability': subset_score['capability'],
        'subset_intelligence': subset_score['intelligence'],
    }, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
