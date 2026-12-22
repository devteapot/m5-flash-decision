#!/usr/bin/env python3
"""Fail-closed aggregate-only done collector for Modal P2 job a88b2ea2
(fourth 2x2 cell: R1 data + lr 3e-4; interaction test, NOT a generality or
promotion claim).

Variant of lead_od_p1_collect.py (commit 47c5603) for the 2x2 {race,R1} x
{lr 1e-4, lr 3e-4} design: vs P1 eae90332 ONLY lr changes (1e-4 -> 3e-4);
vs 28b36864 ONLY data changes (race -> R1). Checkpoint gate = P1 pattern:
the NEW checkpoint SHA-256 is parsed from the anchored CHECKPOINT_VOLUME_SHA256
marker and cross-checked across every chain element (volume/local/remote/
VERIFY OK markers, post-run source bytes, preserved copy) - not pinned.

TWO reference checkpoints are kept SEPARATE and verified READ-ONLY against
their own identity pins (from the live record's reference_checkpoint_sha256):
  - bfd3fc6a  checkpoints/bfd3fc6a.bin   sha256 3bcea5cf… (race data, lr 1e-4)
  - 28b36864  checkpoints/28b36864.bin   sha256 7b4781f6… (race data, lr 3e-4)
Neither is required to match the new P2 checkpoint, neither is ever written,
and the destination must differ from both. The new SHA is recorded with
observed (non-gating) equality booleans vs each reference.

Same config pins as P1: code 5945f3bc15276c34b18389802b0f0ee0958a6c0c
(pinned_commit present in the live record), modal/T4, time-budget 4200.0,
extra '--batch-size 1 --seq-len 1024 --strict-seq-len --max-steps 38400
--seed 42 --lr 0.0003 --a1-pool --keep', R1 data manifest a71101ff…,
num_steps 38400, checkpoint size 12071516, image im-XWgXebJnHY7jUy0o8x5fqD
via READ-ONLY modal app/function info, exact two-segment real app-URL form.

On full PASS it preserves the new checkpoint to checkpoints/a88b2ea2.bin
(mode 0600, parent 0700), chmods the source 0600, and writes an aggregate-only
result JSON (mode 0600). Any mismatch, missing evidence, or unparseable input
-> FAIL_OR_INCONCLUSIVE, exit 1, and NO checkpoint copy is performed.
Idempotent; aggregate-only (codes, SHAs, sizes, paths, counts, booleans only);
references verified unchanged read-only before and after collection.

Modal app URL pin: the app ID is extracted only from URLs of the exact real
two-segment form `https://modal.com/apps/<workspace>/<env>/ap-<id>` (as in the
reference bfd3fc6a production log: .../apps/carlid-dev/main/ap-...). URLs with
one segment, three or more segments, or a non-`ap-` identifier yield zero or
multiple matches and fail closed with `app_id_count_not_one`. The captured id
must be followed immediately by whitespace or end-of-log; trailing `/extra`
path or `?query` suffixes yield zero matches and fail closed with
`app_id_count_not_one`.

Test hooks (used only by the synthetic test suite, recorded in the result):
  --root/--pool   redirect the rig root and pool directories
  --pins-json     override builtin pins from a JSON file (pins_source recorded)
  --modal-bin     replace the `modal` executable (read-only subcommands only)
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# ---- builtin production pins (exact) ----
JOB = 'a88b2ea2'
HEAD = '5945f3bc15276c34b18389802b0f0ee0958a6c0c'
PROVIDER = 'modal'
GPU = 'T4'
TIME_BUDGET = 4200.0
EXTRA = ('--batch-size 1 --seq-len 1024 --strict-seq-len --max-steps 38400 '
         '--seed 42 --lr 0.0003 --a1-pool --keep')
IMAGE_ID = 'im-XWgXebJnHY7jUy0o8x5fqD'
NUM_STEPS = 38400
CKPT_SIZE = 12071516
# R1 data manifest: same data as P1; the P2 single factor vs 28b36864 is data,
# vs P1 is lr (1e-4 -> 3e-4) ONLY.
DATA_MANIFEST = 'a71101ff4aaaaac46fefd709799f25bda6a2fde43525baef3237c6d068ad53c3'
WORKTREE_REL = 'wt/od-p2-r1-lr3e4'
DEST_REL = 'checkpoints/a88b2ea2.bin'
RESULT_REL = 'logs/lead-od-p2-collection-result.json'
# Reference checkpoints kept SEPARATE and verified read-only (identity pins
# from the live record's reference_checkpoint_sha256; file hashes re-verified
# at build time). The new P2 checkpoint is NOT required to match either.
REFERENCES = {
    'bfd3fc6a': {
        'rel': 'checkpoints/bfd3fc6a.bin',
        'sha256': '3bcea5cf23a5ebd23ab4d527be64649c39e90a4366aa2f37d6461dff0f36c329',
    },
    '28b36864': {
        'rel': 'checkpoints/28b36864.bin',
        'sha256': '7b4781f673c33a8b3e29a96af733330e35c0e7b1b1e4cab1fd13eb6e76f1d8fc',
    },
}

# Overridable via --pins-json (test hook). The job id and the result artifact
# path are NOT overridable: they always stay pinned to the values above.
# NOTE: there is deliberately NO checkpoint_sha256 pin - the new checkpoint
# SHA is parsed from the log chain and cross-checked, not pinned.
PIN_KEYS = {
    'head': 'HEAD', 'provider': 'PROVIDER', 'gpu': 'GPU',
    'time_budget': 'TIME_BUDGET', 'extra': 'EXTRA', 'expected_image_id': 'IMAGE_ID',
    'num_steps': 'NUM_STEPS', 'checkpoint_size': 'CKPT_SIZE',
    'data_manifest_sha256': 'DATA_MANIFEST', 'references': 'REFERENCES',
    'worktree_rel': 'WORKTREE_REL', 'dest_rel': 'DEST_REL',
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


def run_readonly_modal(modal_bin, *argv):
    """Run a read-only modal query; fail closed on any error."""
    try:
        proc = subprocess.run([modal_bin, *argv], capture_output=True, text=True,
                              timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Fail(f'modal_query_error:{type(e).__name__}')
    require(proc.returncode == 0, 'modal_query_nonzero_exit')
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise Fail('modal_query_bad_json')


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', default='/home/carlid/dev/m5-rig')
    parser.add_argument('--pool', default='/home/carlid/dev/m5-flash-decision/pool')
    parser.add_argument('--pins-json', default=None,
                        help='optional JSON overriding builtin pins (recorded)')
    parser.add_argument('--modal-bin', default='modal',
                        help='modal executable; only read-only info subcommands are used')
    args = parser.parse_args(argv)

    root = Path(args.root)
    pool = Path(args.pool)
    # Result artifact path is always the builtin pin, never overridable.
    result_path = root / RESULT_REL
    done_path = pool / 'done' / f'{JOB}.json'
    log_path = pool / 'logs' / f'{JOB}.log'

    checks = {}
    failure = None
    collected = {'done_sha256': None, 'log_sha256': None, 'app_id': None,
                 'image_ids': [], 'checkpoint': None, 'references': {},
                 'new_ckpt_sha256': None}
    pins_source = 'builtin'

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

        job = JOB
        worktree = root / pins['worktree_rel']
        source_ckpt = worktree / 'checkpoint.bin'
        dest_ckpt = root / pins['dest_rel']
        refs_raw = pins['references']
        require(isinstance(refs_raw, dict) and refs_raw, 'references_pin_invalid')
        for name, spec in refs_raw.items():
            require(isinstance(name, str) and isinstance(spec, dict)
                    and isinstance(spec.get('rel'), str) and spec['rel']
                    and isinstance(spec.get('sha256'), str)
                    and re.fullmatch(r'[0-9a-f]{64}', spec['sha256']) is not None,
                    'references_pin_invalid')
        refs = {name: {'path': root / spec['rel'], 'sha256': spec['sha256']}
                for name, spec in refs_raw.items()}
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
        require(done.get('extra') == pins['extra'], 'extra_mismatch')
        require(done.get('data_manifest_sha256') == pins['data_manifest_sha256'],
                'data_manifest_mismatch')
        checks['done_identity'] = True

        # ---- 2. authoritative log (anchored path) ----
        require(done.get('log') == str(log_path), 'log_path_not_anchored')
        require(log_path.is_file(), 'log_missing')
        collected['log_sha256'] = sha(log_path)
        try:
            log = log_path.read_text()
        except OSError:
            raise Fail('log_unreadable')
        checks['log_anchored'] = True

        # ---- 3. checkpoint chain markers (anchored, exactly one each) ----
        # P2 gate (P1 pattern): the NEW checkpoint SHA is PARSED from the volume
        # marker and cross-checked across every chain element; section 6 verifies
        # the two reference checkpoints separately, read-only.
        require(not re.search(r'^CHECKPOINT_VOLUME_ERROR', log, re.M),
                'volume_error_marker_present')
        require(not re.search(r'MISMATCH', log), 'mismatch_line_present')
        vol_size = re.findall(r'^CHECKPOINT_VOLUME_SIZE=(\d+)$', log, re.M)
        require(vol_size == [size_s], 'volume_size_marker_mismatch')
        vol_sha = re.findall(r'^CHECKPOINT_VOLUME_SHA256=([0-9a-f]{64})$', log, re.M)
        require(len(vol_sha) == 1, 'volume_sha_marker_count')
        ckpt_sha = vol_sha[0]  # parsed new-checkpoint identity
        collected['new_ckpt_sha256'] = ckpt_sha
        local = re.findall(r'^local\s+size=(\d+) sha256=([0-9a-f]{64})$', log, re.M)
        require(local == [(size_s, ckpt_sha)], 'local_marker_mismatch')
        remote_lines = [ln for ln in log.splitlines() if ln.startswith('remote size=')]
        require(remote_lines, 'remote_marker_missing')
        for ln in remote_lines:
            m = re.fullmatch(r'remote size=(\d+)(?: sha256=([0-9a-f]{64}))?'
                             r'(?: \(([^)]*)\))?', ln)
            require(m is not None, 'remote_marker_malformed')
            require(m.group(1) == size_s, 'remote_marker_size_mismatch')
            if m.group(2) is not None:
                require(m.group(2) == ckpt_sha, 'remote_marker_sha_mismatch')
        training_report = re.findall(r'^remote size=(\d+) \(reported by training run\)$',
                                     log, re.M)
        require(training_report == [size_s], 'training_report_marker_mismatch')
        verify = re.findall(r'^VERIFY OK: (\S+) \((\d+) bytes, sha256=([0-9a-f]{64})\)$',
                            log, re.M)
        require(len(verify) == 1, 'verify_ok_marker_count')
        require(verify[0][0] == str(source_ckpt), 'verify_ok_path_mismatch')
        require(verify[0][1:] == (size_s, ckpt_sha), 'verify_ok_value_mismatch')
        checks['checkpoint_chain_markers'] = True

        # ---- 4. Modal app identity from log + read-only modal info ----
        # Exact real-URL form only: .../apps/<workspace>/<env>/ap-<id> (two
        # path segments before the app id, as in the reference production log).
        # Whitespace/end required immediately after the captured id (od-review-4
        # fix): trailing /extra or ?query suffixes yield zero matches and fail
        # closed with app_id_count_not_one. Start-or-whitespace required
        # immediately BEFORE https:// (lead prefix-edge fix, evidence
        # SHA5912ec3c): (?<!\S) rejects prefixed/embedded forms like
        # xhttps://, https://evil.example/?next=https:// and (https:// while
        # still accepting the exact production URL after a space, at line
        # start, or at string start.
        app_ids = set(re.findall(r'(?<!\S)https://modal\.com/apps/[^/\s]+/[^/\s]+/(ap-[A-Za-z0-9]+)(?=\s|$)', log))
        require(len(app_ids) == 1, 'app_id_count_not_one')
        app_id = app_ids.pop()
        collected['app_id'] = app_id
        app_info = run_readonly_modal(args.modal_bin, 'app', 'info', app_id, '--json')
        require(app_info.get('app_id') == app_id, 'modal_app_id_mismatch')
        functions = app_info.get('functions') or {}
        require(functions, 'modal_app_no_functions')
        image_ids = set()
        for name in sorted(functions):
            fu_id = functions[name].get('id')
            require(isinstance(fu_id, str) and fu_id, 'modal_function_id_missing')
            fu_info = run_readonly_modal(args.modal_bin, 'function', 'info', fu_id, '--json')
            require(fu_info.get('object_id') == fu_id, 'modal_function_id_mismatch')
            image_id = (fu_info.get('image_info') or {}).get('image_id')
            require(isinstance(image_id, str) and image_id, 'modal_image_id_missing')
            image_ids.add(image_id)
        require(image_ids == {pins['expected_image_id']}, 'image_id_mismatch')
        collected['image_ids'] = sorted(image_ids)
        checks['modal_image_identity'] = True

        # ---- 5. source checkpoint bytes ----
        require(source_ckpt.is_file(), 'source_checkpoint_missing')
        require(source_ckpt.stat().st_size == pins['checkpoint_size'],
                'source_checkpoint_size_mismatch')
        require(sha(source_ckpt) == ckpt_sha, 'source_checkpoint_sha_mismatch')
        checks['source_checkpoint_identity'] = True

        # ---- 6. reference checkpoints kept SEPARATE (read-only, each vs own pin) ----
        # bfd3fc6a (race/lr1e-4) and 28b36864 (race/lr3e-4): verified against
        # their OWN identity pins; never required to match the new P2 checkpoint
        # and never written by this collector; dest must differ from both.
        ref_shas_before = {}
        for name in sorted(refs):
            spec = refs[name]
            path = spec['path']
            require(path.is_file(), f'reference_missing:{name}')
            require(path.stat().st_size == pins['checkpoint_size'],
                    f'reference_size_mismatch:{name}')
            ref_sha = sha(path)
            require(ref_sha == spec['sha256'], f'reference_sha_mismatch:{name}')
            require(dest_ckpt.resolve() != path.resolve(),
                    f'dest_equals_reference:{name}')
            ref_shas_before[name] = ref_sha
            collected['references'][name] = {'path': str(path), 'sha256': ref_sha}
        checks['references_verified_separate'] = True

        # ---- 7. preserve new P2 checkpoint (only after every check passed) ----
        dest_ckpt.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(dest_ckpt.parent, 0o700)
        if dest_ckpt.exists():
            require(dest_ckpt.stat().st_size == pins['checkpoint_size'],
                    'dest_checkpoint_size_mismatch')
            require(sha(dest_ckpt) == ckpt_sha, 'dest_checkpoint_sha_mismatch')
            checks['dest_preexisting_identical'] = True
        else:
            shutil.copyfile(source_ckpt, dest_ckpt)
            checks['dest_copied'] = True
        os.chmod(dest_ckpt, 0o600)
        os.chmod(source_ckpt, 0o600)
        require(dest_ckpt.stat().st_size == pins['checkpoint_size'],
                'dest_size_mismatch_after')
        require(sha(dest_ckpt) == ckpt_sha, 'dest_sha_mismatch_after')
        require(mode_of(dest_ckpt) == '0o600', 'dest_mode_mismatch')
        require(mode_of(source_ckpt) == '0o600', 'source_mode_mismatch')
        require(sha(source_ckpt) == ckpt_sha, 'source_identity_not_preserved')
        for name in sorted(refs):
            require(sha(refs[name]['path']) == ref_shas_before[name],
                    f'reference_changed:{name}')
        checks['preserved_identity'] = True
        checks['references_unchanged_after'] = True
        collected['checkpoint'] = {
            'source_path': str(source_ckpt), 'dest_path': str(dest_ckpt),
            'size': pins['checkpoint_size'], 'sha256': ckpt_sha,
            'sha256_source': 'parsed_from_log_chain_and_cross_checked',
            'source_mode': mode_of(source_ckpt), 'dest_mode': mode_of(dest_ckpt),
            'parent_mode': mode_of(dest_ckpt.parent),
        }
        verdict = 'PASS'
    except Fail as e:
        failure = e.code
        verdict = 'FAIL_OR_INCONCLUSIVE'

    result = {
        'aggregate_only': True,
        'observed_utc': datetime.datetime.now(datetime.timezone.utc)
            .replace(microsecond=0).isoformat(),
        'collector': 'lead_od_p2_collect.py',
        'job': JOB,
        'arm': 'P2',
        'contrast': ('2x2 interaction cell (R1 data + lr 3e-4): vs P1 eae90332 '
                     'lr-only, vs 28b36864 data-only; references bfd3fc6a and '
                     '28b36864 kept separate read-only; no generality or '
                     'promotion claim'),
        'verdict': verdict,
        'failure_code': failure,
        'pins_source': pins_source,
        'checks': checks,
        'done_path': str(done_path),
        'done_sha256': collected['done_sha256'],
        'log_path': str(log_path),
        'log_sha256': collected['log_sha256'],
        'modal_app_id': collected['app_id'],
        'modal_image_ids': collected['image_ids'],
        'new_checkpoint_sha256': collected['new_ckpt_sha256'],
        'checkpoint': collected['checkpoint'],
        'reference_checkpoints': {
            name: {
                'path': collected['references'][name]['path'],
                'sha256': collected['references'][name]['sha256'],
                'never_written': True,
                'kept_separate': True,
                'required_to_match_new_checkpoint': False,
                'new_sha_equals_reference_sha': (
                    collected['new_ckpt_sha256'] is not None
                    and collected['new_ckpt_sha256']
                    == collected['references'][name]['sha256']),
            }
            for name in sorted(collected['references'])
        },
        'raw_content_included': False,
        'eval_submission_performed': False,
    }
    save(result_path, result)
    print(json.dumps({'verdict': verdict, 'failure_code': failure, 'job': JOB,
                      'result_path': str(result_path),
                      'result_sha256': sha(result_path)}, sort_keys=True))
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
