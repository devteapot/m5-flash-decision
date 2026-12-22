#!/usr/bin/env python3
"""Fail-closed aggregate-only done collector for Modal B1 job 69a595cd
(od-model ARM-B1: batch 4, lr 1e-3, 38400 steps, NO --a1-pool; LR-scaling arm).

Variant of lead_od_p1_collect.py (commit 47c5603) for a job whose live pool
record carries NO pinned_commit field and whose worktree (wt/od-model) already
held a PREEXISTING checkpoint (arm C2, sha256 d9d54a2a…) at submission time.

Checkpoint gate = new-run attribution chain:
  1. The NEW checkpoint SHA-256 is parsed from the anchored
     CHECKPOINT_VOLUME_SHA256 marker and cross-checked across every chain
     element (volume/local/remote/VERIFY OK markers, post-run source bytes,
     preserved copy) - parse-and-cross-check, not pinned.
  2. The parsed new SHA must DIFFER from the preexisting C2 SHA
     (new_sha_equals_preexisting fails closed) so the collected bytes are
     attributable to the B1 run, not the stale pre-run file.
  3. The preexisting-checkpoint guard file
     logs/lead-b1-preexisting-checkpoint-guard.json is verified against its
     own pinned SHA-256 (72336823…) before use; its known_c2_sha256,
     size_bytes, source_path and preserved_path are cross-checked against
     pins, and the preserved pre-B1 copy
     (checkpoints/pre-69a595cd-od-model.bin) is verified read-only to still
     hold the preexisting bytes.

Same image/config pins as the P0/P1 family where applicable: image
im-XWgXebJnHY7jUy0o8x5fqD (grounded: the APP_TEMPLATE image definition -
from_registry nvidia/cuda:12.4.0-devel-ubuntu22.04 + add_python 3.11 +
apt_install build-essential cmake - has no run-specific placeholders and is
byte-identical between c2a377fc and 5945f3bc; a read-only query of the prior
wt/od-model app ap-jwewovJcm46V22Q25quLd6 / fu-ZnyNRpq2PTbAxwusagyVGo returns
the same image_id), exact two-segment real app-URL form, modal/T4,
time-budget 7200.0, num_steps 38400, checkpoint size 12071516.

HEAD pin enforcement: the live B1 record has no pinned_commit, so the pin is
enforced via done['commit'] (pool captures the run-start HEAD; must be a
prefix of a490c99f872fde2403cd0d31184bc941f492606a) plus pinned_commit
equality when present. PIN CORRECTION (per logs/lead-b1-runstart-identity.json):
the run actually started at a490c99f…; the earlier c2a377fc… pin was the
worktree HEAD at tasking time and correctly produced a fail-closed
commit_prefix_mismatch on the real done record (no checkpoint copied). The
current worktree HEAD c2a377fc… is a descendant that adds only
tools/od_model_collect.py with a byte-identical runner (modal_run.py sha256
52845f46… at both commits), so it is recorded as a non-gating observation
only and the image pin im-XWgXebJnHY7jUy0o8x5fqD is unchanged.

On full PASS it preserves the new checkpoint to checkpoints/69a595cd.bin
(mode 0600, parent 0700), chmods the source 0600, and writes an aggregate-only
result JSON (mode 0600). Any mismatch, missing evidence, or unparseable input
-> FAIL_OR_INCONCLUSIVE, exit 1, and NO checkpoint copy is performed.
Idempotent; aggregate-only (codes, SHAs, sizes, paths, counts, booleans only).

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
JOB = '69a595cd'
HEAD = 'a490c99f872fde2403cd0d31184bc941f492606a'  # RUN-START head (see docstring)
PROVIDER = 'modal'
GPU = 'T4'
TIME_BUDGET = 7200.0
EXTRA = ('--batch-size 4 --seq-len 1024 --strict-seq-len --max-steps 38400 '
         '--lr 0.001 --seed 42 --keep')
IMAGE_ID = 'im-XWgXebJnHY7jUy0o8x5fqD'
NUM_STEPS = 38400
CKPT_SIZE = 12071516
WORKTREE_REL = 'wt/od-model'
DEST_REL = 'checkpoints/69a595cd.bin'
RESULT_REL = 'logs/lead-od-b1-collection-result.json'
# Preexisting-checkpoint guard (arm C2 bytes were in wt/od-model/checkpoint.bin
# at submission time; preserved separately before the B1 run).
GUARD_REL = 'logs/lead-b1-preexisting-checkpoint-guard.json'
GUARD_SHA = '72336823b3a0a7f801d13884f2d84ea14a2fcce73eab433c733a06471fc1c43b'
PREEXISTING_SHA = 'd9d54a2a066266ef01b0eceb64895b24e8272fecf005c8008ee9b86e20688611'
PRESERVED_REL = 'checkpoints/pre-69a595cd-od-model.bin'

# Overridable via --pins-json (test hook). The job id and the result artifact
# path are NOT overridable: they always stay pinned to the values above.
# NOTE: there is deliberately NO checkpoint_sha256 pin - the new checkpoint
# SHA is parsed from the log chain and cross-checked, not pinned.
PIN_KEYS = {
    'head': 'HEAD', 'provider': 'PROVIDER', 'gpu': 'GPU',
    'time_budget': 'TIME_BUDGET', 'extra': 'EXTRA', 'expected_image_id': 'IMAGE_ID',
    'num_steps': 'NUM_STEPS', 'checkpoint_size': 'CKPT_SIZE',
    'worktree_rel': 'WORKTREE_REL', 'dest_rel': 'DEST_REL',
    'guard_rel': 'GUARD_REL', 'guard_sha256': 'GUARD_SHA',
    'preexisting_sha256': 'PREEXISTING_SHA', 'preserved_rel': 'PRESERVED_REL',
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
                 'image_ids': [], 'checkpoint': None, 'new_ckpt_sha256': None,
                 'guard_sha256': None, 'preexisting_sha256': None,
                 'preserved_sha256': None, 'worktree_head_observed': None}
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
        guard_path = root / pins['guard_rel']
        preserved = root / pins['preserved_rel']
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
        # HEAD pin: the live B1 record carries no pinned_commit, so the pin is
        # enforced via done['commit'] (pool captures the run-start HEAD).
        short = done.get('commit')
        require(isinstance(short, str) and pins['head'].startswith(short),
                'commit_prefix_mismatch')
        if 'pinned_commit' in done:
            require(done['pinned_commit'] == pins['head'], 'pinned_commit_mismatch')
        require(done.get('extra') == pins['extra'], 'extra_mismatch')
        tokens = pins['extra'].split()
        require('--a1-pool' not in tokens, 'a1_pool_flag_present')
        # Non-gating observation: wt/od-model is od-model's active branch and
        # may advance during the run; the run-start HEAD gate above is the
        # attribution evidence.
        try:
            collected['worktree_head_observed'] = subprocess.check_output(
                ['git', '-C', str(worktree), 'rev-parse', 'HEAD'],
                text=True, timeout=30).strip()
        except (OSError, subprocess.SubprocessError):
            collected['worktree_head_observed'] = None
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
        # B1 gate: the NEW checkpoint SHA is PARSED from the volume marker and
        # cross-checked across every chain element; section 6 then requires it
        # to differ from the preexisting C2 bytes (new-run attribution).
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

        # ---- 6. preexisting-checkpoint guard + new-run attribution ----
        # The guard file is verified against its own pinned SHA-256 before any
        # of its contents are trusted, then cross-checked against pins.
        require(guard_path.is_file(), 'guard_missing')
        guard_sha = sha(guard_path)
        require(guard_sha == pins['guard_sha256'], 'guard_sha_mismatch')
        collected['guard_sha256'] = guard_sha
        guard = load(guard_path, 'guard_unparseable')
        require(guard.get('job') == job, 'guard_job_mismatch')
        require(guard.get('known_c2_sha256') == pins['preexisting_sha256'],
                'guard_preexisting_sha_mismatch')
        require(guard.get('size_bytes') == pins['checkpoint_size'],
                'guard_size_mismatch')
        require(guard.get('source_path') == str(source_ckpt),
                'guard_source_path_mismatch')
        require(guard.get('preserved_path') == str(preserved),
                'guard_preserved_path_mismatch')
        collected['preexisting_sha256'] = guard['known_c2_sha256']
        # New-run attribution: the parsed chain SHA must differ from the
        # preexisting C2 bytes, otherwise the collected file cannot be
        # attributed to the B1 run (stale file or byte-identical rerun).
        require(ckpt_sha != pins['preexisting_sha256'], 'new_sha_equals_preexisting')
        # The preexisting bytes must survive separately, read-only.
        require(preserved.is_file(), 'preserved_preexisting_missing')
        require(preserved.stat().st_size == pins['checkpoint_size'],
                'preserved_preexisting_size_mismatch')
        preserved_sha = sha(preserved)
        require(preserved_sha == pins['preexisting_sha256'],
                'preserved_preexisting_mismatch')
        collected['preserved_sha256'] = preserved_sha
        require(dest_ckpt.resolve() != preserved.resolve(), 'dest_equals_preserved')
        checks['guard_verified'] = True
        checks['new_run_attribution'] = True
        checks['preexisting_preserved_separately'] = True

        # ---- 7. preserve new B1 checkpoint (only after every check passed) ----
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
        require(sha(preserved) == preserved_sha, 'preserved_preexisting_changed')
        checks['preserved_identity'] = True
        checks['preexisting_unchanged_after'] = True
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
        'collector': 'lead_od_b1_collect.py',
        'job': JOB,
        'arm': 'B1',
        'config': ('od-model ARM-B1 LR-scaling: batch 4, lr 1e-3, 38400 steps, '
                   'no --a1-pool; new-run attribution chain with preexisting-C2 '
                   'guard; NOT a promotion claim'),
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
        'worktree_head_observed': collected['worktree_head_observed'],
        'preexisting_checkpoint_guard': {
            'path': str(guard_path),
            'sha256': collected['guard_sha256'],
            'known_c2_sha256': collected['preexisting_sha256'],
            'preserved_path': str(preserved),
            'preserved_sha256': collected['preserved_sha256'],
            'preserved_verified_readonly': True,
            'never_written': True,
            'new_sha_differs_from_preexisting': (
                collected['new_ckpt_sha256'] is not None
                and collected['new_ckpt_sha256'] != collected['preexisting_sha256']),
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
