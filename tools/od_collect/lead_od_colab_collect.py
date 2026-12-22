#!/usr/bin/env python3
"""Fail-closed aggregate-only done collector for the paired Colab jobs
3cd95806 (arm C0) and 01c693bd (arm C1).

Verifies the authoritative pool done JSON + log: local_exit=0, anchored
`=== REMOTE EXIT: 0 ===`, metrics exit=0 and num_steps=38400, exact pinned
provider/worktree/commit/extra (no keep-session), the r1_checkpoint_chain
marker pattern (CHECKPOINT_REMOTE_SIZE/SHA256, local/remote markers, VERIFY OK,
checkpoint retained), log order remote markers -> VERIFY OK -> retained ->
stopping session, and the checkpoint-out file (size 12071516, SHA matching the
remote report chain). On PASS it chmods the checkpoint 0600 (parent
checkpoints/ 0700) and writes an aggregate-only result JSON (mode 0600) with
done/log SHAs. Any mismatch, missing evidence, or unparseable input -> FAIL,
exit 1. Idempotent, aggregate-only, no eval submission, no raw content.

Session-stop evidence scope (LOG-ONLY, documented per review): colab_run.py
prints `stopping session '<name>'...` (colab_run.py:410) immediately BEFORE
issuing `run_colab(auth, ["stop", "-s", session])` (colab_run.py:411); the stop
command's return code is not checked and its output is not logged (real pool
logs end at the marker line). This collector therefore verifies only that the
marker exists exactly once, names `pool-<job>`, and sits after the retained
marker in log order. It does NOT independently confirm server-side session
termination; no live Colab API query is performed (aggregate-only, no real
access). Server-side confirmation is out of scope for this collector.

Test hooks (used only by the synthetic test suite, recorded in the result):
  --root/--pool   redirect the rig root and pool directories
  --pins-json     override builtin pins from a JSON file (pins_source recorded)
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys
from pathlib import Path

# ---- builtin production pins (exact) ----
HEAD = '5945f3bc15276c34b18389802b0f0ee0958a6c0c'
PROVIDER = 'colab'
GPU = 'T4'
TIME_BUDGET = 4200.0
NUM_STEPS = 38400
CKPT_SIZE = 12071516
EXTRA_TEMPLATE = ('--batch-size 1 --seq-len 1024 --strict-seq-len --max-steps 38400 '
                  '--seed 42 --lr 0.0001 --a1-pool --checkpoint-out {ckpt}')
ARMS = {
    '3cd95806': {
        'arm': 'C0',
        'worktree_rel': 'wt/od-colab-c0-race',
        'ckpt_rel': 'checkpoints/3cd95806.bin',
        'data_manifest_sha256': '583d0637cec97e1577a8815ca3fbd187b7f54052eb9f2e947509f0c6d5862be4',
        'pair_job_id': '01c693bd',
    },
    '01c693bd': {
        'arm': 'C1',
        'worktree_rel': 'wt/od-colab-c1-r1',
        'ckpt_rel': 'checkpoints/01c693bd.bin',
        'data_manifest_sha256': 'a71101ff4aaaaac46fefd709799f25bda6a2fde43525baef3237c6d068ad53c3',
        'pair_job_id': '3cd95806',
    },
}
RESULT_TEMPLATE = 'logs/lead-od-colab-{arm}-collection-result.json'

# Overridable via --pins-json (test hook). The job ids and the result artifact
# paths are NOT overridable: they always stay pinned to the values above.
PIN_KEYS = {
    'head': 'HEAD', 'provider': 'PROVIDER', 'gpu': 'GPU',
    'time_budget': 'TIME_BUDGET', 'num_steps': 'NUM_STEPS',
    'checkpoint_size': 'CKPT_SIZE', 'extra_template': 'EXTRA_TEMPLATE',
    'arms': 'ARMS',
}


class Fail(Exception):
    """Aggregate-only failure: carries a short stable code, never raw content."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def require(cond, code):
    if not cond:
        raise Fail(code)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, code):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        raise Fail(code)


def save(path, value):
    """Atomic write, mode 0600."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    os.umask(0o077)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def mode_of(path):
    return oct(os.stat(path).st_mode & 0o777)


def line_index(lines, pattern, code):
    """0-based index of the single line fully matching pattern; Fail otherwise."""
    hits = [i for i, ln in enumerate(lines) if re.fullmatch(pattern, ln)]
    require(len(hits) == 1, code)
    return hits[0]


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--job', required=True)
    parser.add_argument('--root', default='/home/carlid/dev/m5-rig')
    parser.add_argument('--pool', default='/home/carlid/dev/m5-flash-decision/pool')
    parser.add_argument('--pins-json', default=None,
                        help='optional JSON overriding builtin pins (recorded)')
    args = parser.parse_args(argv)

    root = Path(args.root)
    pool = Path(args.pool)
    done_path = pool / 'done' / f'{args.job}.json'
    log_path = pool / 'logs' / f'{args.job}.log'

    checks = {}
    failure = None
    collected = {'done_sha256': None, 'log_sha256': None, 'checkpoint': None,
                 'chain_sha256': None, 'order': None}
    pins_source = 'builtin'
    arm = None
    result_path = None

    try:
        pins = {key: globals()[var] for key, var in PIN_KEYS.items()}
        if args.pins_json:
            override = load(args.pins_json, 'pins_json_unparseable')
            require(isinstance(override, dict), 'pins_json_not_object')
            unknown = set(override) - set(PIN_KEYS)
            require(not unknown, 'pins_json_unknown_keys')
            pins.update(override)
            pins_source = {'path': str(Path(args.pins_json).resolve()),
                           'sha256': sha(args.pins_json)}

        require(args.job in pins['arms'], 'job_not_pinned')
        job = args.job
        arm = pins['arms'][job]
        # Result artifact path is always derived from the builtin template.
        result_path = root / RESULT_TEMPLATE.format(arm=arm['arm'])
        worktree = root / arm['worktree_rel']
        ckpt_out = root / arm['ckpt_rel']
        extra = pins['extra_template'].format(ckpt=str(ckpt_out))
        size_s = str(pins['checkpoint_size'])

        # ---- 1. authoritative done JSON ----
        require(done_path.is_file(), 'done_missing')
        collected['done_sha256'] = sha(done_path)
        done = load(done_path, 'done_unparseable')
        require(done.get('id') == job, 'done_id_mismatch')
        require(done.get('local_exit') == 0, 'local_exit_nonzero')
        metrics = done.get('metrics') or {}
        require(metrics.get('exit_code') == 0, 'metrics_exit_nonzero')
        require(metrics.get('num_steps') == pins['num_steps'], 'num_steps_mismatch')
        require(done.get('provider') == pins['provider'], 'provider_mismatch')
        require(done.get('gpu') == pins['gpu'], 'gpu_mismatch')
        require(done.get('time_budget') == pins['time_budget'], 'time_budget_mismatch')
        require(done.get('worktree') == str(worktree), 'worktree_mismatch')
        require(done.get('pinned_commit') == pins['head'], 'pinned_commit_mismatch')
        short = done.get('commit')
        require(isinstance(short, str) and pins['head'].startswith(short),
                'commit_prefix_mismatch')
        require(done.get('extra') == extra, 'extra_mismatch')
        require(done.get('data_manifest_sha256') == arm['data_manifest_sha256'],
                'data_manifest_mismatch')
        if 'pair_job_id' in done:
            require(done['pair_job_id'] == arm['pair_job_id'], 'pair_job_mismatch')
        # no keep-session: field must be absent/false, flags absent from extra
        require(done.get('keep_session') in (None, False), 'keep_session_true')
        tokens = extra.split()
        require('--keep' not in tokens and '--keep-session' not in tokens,
                'keep_flag_in_extra')
        checks['done_identity'] = True

        # ---- 2. authoritative log (anchored path) ----
        require(done.get('log') == str(log_path), 'log_path_not_anchored')
        require(log_path.is_file(), 'log_missing')
        collected['log_sha256'] = sha(log_path)
        try:
            log = log_path.read_text()
        except OSError:
            raise Fail('log_unreadable')
        lines = log.splitlines()
        checks['log_anchored'] = True

        # ---- 3. anchored remote exit ----
        exits = re.findall(r'^=== REMOTE EXIT: (\d+) ===$', log, re.M)
        require(exits == ['0'], 'remote_exit_marker_mismatch')
        checks['remote_exit_zero'] = True

        # ---- 4. r1_checkpoint_chain marker pattern ----
        require(not re.search(r'^CHECKPOINT_REMOTE_ERROR', log, re.M),
                'remote_error_marker_present')
        require('CHECKPOINT VERIFY FAILED' not in log, 'verify_failed_line_present')
        remote_size = re.findall(r'^CHECKPOINT_REMOTE_SIZE=(\d+)$', log, re.M)
        require(remote_size == [size_s], 'remote_size_marker_mismatch')
        remote_sha = re.findall(r'^CHECKPOINT_REMOTE_SHA256=([0-9a-f]{64})$', log, re.M)
        require(len(remote_sha) == 1, 'remote_sha_marker_count')
        expected_sha = remote_sha[0]
        collected['chain_sha256'] = expected_sha
        local = re.findall(r'^local\s+size=(\d+) sha256=([0-9a-f]{64})$', log, re.M)
        require(local == [(size_s, expected_sha)], 'local_marker_mismatch')
        remote = re.findall(r'^remote size=(\d+) sha256=([0-9a-f]{64})$', log, re.M)
        require(remote == [(size_s, expected_sha)], 'remote_marker_mismatch')
        verify = re.findall(r'^VERIFY OK: checkpoint bytes match the remote report$',
                            log, re.M)
        require(len(verify) == 1, 'verify_ok_marker_count')
        retained = re.findall(r'^checkpoint retained at (\S+) \(size=(\d+) '
                              r'sha256=([0-9a-f]{64})\)$', log, re.M)
        require(len(retained) == 1, 'retained_marker_count')
        require(retained[0][0] == str(ckpt_out), 'retained_path_mismatch')
        require(retained[0][1:] == (size_s, expected_sha), 'retained_value_mismatch')
        checks['checkpoint_chain_markers'] = True

        # ---- 5. log order: remote markers -> VERIFY OK -> retained -> stopping ----
        idx_exit = line_index(lines, r'=== REMOTE EXIT: 0 ===', 'remote_exit_count')
        idx_rsize = line_index(lines, r'CHECKPOINT_REMOTE_SIZE=\d+', 'remote_size_count')
        idx_rsha = line_index(lines, r'CHECKPOINT_REMOTE_SHA256=[0-9a-f]{64}',
                              'remote_sha_count')
        idx_local = line_index(lines, r'local\s+size=\d+ sha256=[0-9a-f]{64}',
                               'local_marker_count')
        idx_remote = line_index(lines, r'remote size=\d+ sha256=[0-9a-f]{64}',
                                'remote_marker_count')
        idx_verify = line_index(lines,
                                r'VERIFY OK: checkpoint bytes match the remote report',
                                'verify_ok_count')
        idx_retained = line_index(
            lines, r'checkpoint retained at \S+ \(size=\d+ sha256=[0-9a-f]{64}\)',
            'retained_count')
        stop = re.findall(r"^stopping session '([^']+)'\.\.\.$", log, re.M)
        require(len(stop) == 1, 'stopping_session_marker_count')
        require(stop[0] == f'pool-{job}', 'stopping_session_name_mismatch')
        idx_stop = line_index(lines, r"stopping session '[^']+'\.\.\.",
                              'stopping_session_count')
        remote_max = max(idx_exit, idx_rsize, idx_rsha)
        require(remote_max < idx_local, 'order_local_before_remote_markers')
        require(idx_local < idx_verify, 'order_verify_before_local')
        require(idx_remote < idx_verify, 'order_verify_before_remote')
        require(idx_verify < idx_retained, 'order_retained_before_verify')
        require(idx_retained < idx_stop, 'order_stop_before_retained')
        collected['order'] = {
            'remote_markers_max_line': remote_max, 'local_marker_line': idx_local,
            'remote_marker_line': idx_remote, 'verify_ok_line': idx_verify,
            'retained_line': idx_retained, 'stopping_session_line': idx_stop,
        }
        checks['log_order'] = True

        # ---- 6. checkpoint-out file identity + modes ----
        require(ckpt_out.is_file(), 'checkpoint_out_missing')
        require(ckpt_out.stat().st_size == pins['checkpoint_size'],
                'checkpoint_out_size_mismatch')
        require(sha(ckpt_out) == expected_sha, 'checkpoint_out_sha_mismatch')
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(ckpt_out, 0o600)
        os.chmod(ckpt_out.parent, 0o700)
        require(mode_of(ckpt_out) == '0o600', 'checkpoint_out_mode_mismatch')
        require(mode_of(ckpt_out.parent) == '0o700', 'checkpoints_parent_mode_mismatch')
        require(ckpt_out.stat().st_size == pins['checkpoint_size'],
                'checkpoint_out_size_changed')
        require(sha(ckpt_out) == expected_sha, 'checkpoint_out_sha_changed')
        checks['checkpoint_out_identity'] = True
        collected['checkpoint'] = {
            'path': str(ckpt_out), 'size': pins['checkpoint_size'],
            'sha256': expected_sha, 'file_mode': mode_of(ckpt_out),
            'parent_mode': mode_of(ckpt_out.parent),
        }
        verdict = 'PASS'
    except Fail as e:
        failure = e.code
        verdict = 'FAIL'

    if result_path is None:
        # Job was not a pinned arm; fall back to a per-job result name so the
        # failure is still recorded aggregate-only.
        result_path = root / 'logs' / f'lead-od-colab-{args.job}-collection-result.json'
    result = {
        'aggregate_only': True,
        'observed_utc': datetime.datetime.now(datetime.timezone.utc)
            .replace(microsecond=0).isoformat(),
        'collector': 'lead_od_colab_collect.py',
        'job': args.job,
        'arm': arm['arm'] if arm else None,
        'pair_job_id': arm['pair_job_id'] if arm else None,
        'verdict': verdict,
        'failure_code': failure,
        'pins_source': pins_source,
        'checks': checks,
        'done_path': str(done_path),
        'done_sha256': collected['done_sha256'],
        'log_path': str(log_path),
        'log_sha256': collected['log_sha256'],
        'checkpoint_chain_sha256': collected['chain_sha256'],
        'checkpoint': collected['checkpoint'],
        'log_order': collected['order'],
        'session_stop_evidence': {
            'scope': 'log-only',
            'detail': ("stopping-session marker verified exactly once, named "
                       "pool-<job>, ordered after the retained marker; "
                       "colab_run.py:410-411 prints the marker before issuing "
                       "the stop command and does not check its return code, "
                       "so server-side session termination is NOT independently "
                       "confirmed by this collector"),
            'server_side_confirmed': False,
        },
        'raw_content_included': False,
        'eval_submission_performed': False,
    }
    save(result_path, result)
    print(json.dumps({'verdict': verdict, 'failure_code': failure, 'job': args.job,
                      'arm': arm['arm'] if arm else None,
                      'result_path': str(result_path),
                      'result_sha256': sha(result_path)}, sort_keys=True))
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
