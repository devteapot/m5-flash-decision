#!/usr/bin/env python3
"""Synthetic fail-closed test suite for the two od-collect done collectors.

Builds fully synthetic fixture trees (fake rig root + fake pool + stub modal
CLI) and runs the collectors as real subprocesses against them. Covers PASS,
idempotent re-run, wrong SHA, wrong size, wrong steps, wrong image, wrong
session order, keep-session, missing files, inconsistent markers, pre-existing
wrong destination, and modal query failure. Proves fail-closed: every defect
yields a nonzero exit, a FAIL* verdict result JSON (mode 0600), and no
checkpoint copy/overwrite. No live pool jobs, no real checkpoints, no GPU, no
network: every path is inside a per-test temp directory.

Usage: python3 /tmp/od_collect_tests/run_tests.py
Exit 0 only if every test passes.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _collector_path(name):
    """Prefer a sibling copy (committed location); fall back to /tmp."""
    sibling = HERE / name
    if sibling.is_file():
        return str(sibling)
    return f'/tmp/{name}'


MODAL_COLLECTOR = _collector_path('lead_o1_p0_collect.py')
COLAB_COLLECTOR = _collector_path('lead_od_colab_collect.py')

JOB_P0 = 'f7910343'
HEAD = '5945f3bc15276c34b18389802b0f0ee0958a6c0c'
EXTRA_P0 = ('--batch-size 1 --seq-len 1024 --strict-seq-len --max-steps 38400 '
            '--seed 42 --lr 0.0001 --a1-pool --keep')
IMAGE_ID = 'im-XWgXebJnHY7jUy0o8x5fqD'
CKPT_SIZE = 12071516
APP_ID = 'ap-SyntheticTestApp01'

JOBS_COLAB = {
    '3cd95806': {
        'arm': 'C0', 'worktree_rel': 'wt/od-colab-c0-race',
        'ckpt_rel': 'checkpoints/3cd95806.bin',
        'data_manifest_sha256': '583d0637cec97e1577a8815ca3fbd187b7f54052eb9f2e947509f0c6d5862be4',
        'pair_job_id': '01c693bd',
    },
    '01c693bd': {
        'arm': 'C1', 'worktree_rel': 'wt/od-colab-c1-r1',
        'ckpt_rel': 'checkpoints/01c693bd.bin',
        'data_manifest_sha256': 'a71101ff4aaaaac46fefd709799f25bda6a2fde43525baef3237c6d068ad53c3',
        'pair_job_id': '3cd95806',
    },
}
EXTRA_COLAB = ('--batch-size 1 --seq-len 1024 --strict-seq-len --max-steps 38400 '
               '--seed 42 --lr 0.0001 --a1-pool --checkpoint-out {ckpt}')

MODAL_STUB = '''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
if os.environ.get('MODAL_STUB_MODE', 'ok') == 'fail':
    sys.exit(1)
if args[:2] == ['app', 'info']:
    print(json.dumps({
        'app_id': args[2],
        'description': 'm5-flash-decision',
        'lifecycle': {'state': 'stopped'},
        'functions': {'run_experiment': {
            'id': os.environ.get('MODAL_STUB_FU', 'fu-SyntheticTestFn01'),
            'summary': {'gpu_config': [{'count': 1, 'gpu_type': 'T4'}]}}},
        'servers': {},
    }))
elif args[:2] == ['function', 'info']:
    print(json.dumps({
        'object_id': args[2],
        'name': 'run_experiment',
        'app_id': os.environ.get('MODAL_STUB_APP', 'ap-SyntheticTestApp01'),
        'image_info': {'image_id': os.environ.get('MODAL_STUB_IMAGE',
                                                   'im-XWgXebJnHY7jUy0o8x5fqD'),
                       'image_name': None},
        'gpus': [['T4', 1]],
    }))
else:
    sys.exit(2)
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mode_of(path):
    return oct(os.stat(path).st_mode & 0o777)


def ckpt_bytes(seed, size=CKPT_SIZE):
    """Deterministic synthetic checkpoint content of exactly `size` bytes."""
    block = hashlib.sha256(('od-collect-fixture:' + seed).encode()).digest() * 2048
    return (block * (size // len(block) + 1))[:size]


class Fixture:
    """A synthetic rig root + pool + stub modal bin inside a temp dir."""

    def __init__(self, seed='base'):
        self.tmp = Path(tempfile.mkdtemp(prefix='od-collect-test-'))
        self.root = self.tmp / 'root'
        self.pool = self.tmp / 'pool'
        self.bin = self.tmp / 'bin'
        for d in (self.root / 'logs', self.root / 'checkpoints',
                  self.root / 'wt/o1-repeat-bfd', self.root / 'wt/od-colab-c0-race',
                  self.root / 'wt/od-colab-c1-r1',
                  self.pool / 'done', self.pool / 'logs', self.bin):
            d.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root / 'checkpoints', 0o700)
        stub = self.bin / 'modal'
        stub.write_text(MODAL_STUB)
        os.chmod(stub, 0o755)
        self.ckpt = ckpt_bytes(seed)
        self.ckpt_sha = hashlib.sha256(self.ckpt).hexdigest()
        assert len(self.ckpt) == CKPT_SIZE

    def cleanup(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def pins_json(self, **over):
        p = self.tmp / 'pins.json'
        p.write_text(json.dumps(over))
        return str(p)

    # ---- modal P0 fixture ----
    def p0_log(self, size=CKPT_SIZE, sha=None, app_id=APP_ID, local_sha=None,
               verify_path=None, extra_line=None):
        sha = sha or self.ckpt_sha
        local_sha = local_sha or sha
        verify_path = verify_path or str(self.root / 'wt/o1-repeat-bfd/checkpoint.bin')
        log = (
            'GPU: T4\n'
            'command: cmake -B build -S . -DCMAKE_BUILD_TYPE=Release && ./build/train\n'
            'run_tag: 20261222-120000-abc123\n'
            'checkpoint volume: m5-checkpoints (saving to volume)\n'
            'running on Modal (first run builds the CUDA image, may take a few minutes)...\n'
            f'✓ Initialized. View run at https://modal.com/apps/carlid-dev/main/{app_id}\n'
            '✓ Created objects.\n'
            'num_steps:        38400\n'
            'REMOTE_EXIT_CODE=0\n'
            'CHECKPOINT_VOLUME_PATH=20261222-120000-abc123/checkpoint.bin\n'
            f'CHECKPOINT_VOLUME_SIZE={size}\n'
            f'CHECKPOINT_VOLUME_SHA256={sha}\n'
            'Stopping app - local entrypoint completed.\n'
            f'✓ App completed. View run at https://modal.com/apps/carlid-dev/main/{app_id}\n'
            f'local  size={size} sha256={local_sha}\n'
            f'remote size={size} sha256={sha} (sidecar meta.json, run_tag=20261222-120000-abc123)\n'
            f'remote size={size} (reported by training run)\n'
            f'VERIFY OK: {verify_path} ({size} bytes, sha256={sha})\n'
        )
        if extra_line:
            log += extra_line
        return log

    def write_p0(self, done_mut=None, log_mut=None, source=True, reference=True,
                 dest=None):
        """Write a consistent PASS fixture for job f7910343; mutators defect it.

        done_mut(done, fx) and log_mut(log, fx) are applied before writing.
        """
        wt = self.root / 'wt/o1-repeat-bfd'
        if source:
            (wt / 'checkpoint.bin').write_bytes(self.ckpt)
        if reference:
            (self.root / 'checkpoints/bfd3fc6a.bin').write_bytes(self.ckpt)
        if dest is not None:
            (self.root / 'checkpoints/f7910343.bin').write_bytes(dest)
        done = {
            'id': JOB_P0, 'provider': 'modal', 'gpu': 'T4', 'time_budget': 4200.0,
            'worktree': str(wt), 'pinned_commit': HEAD, 'commit': HEAD[:7],
            'extra': EXTRA_P0, 'local_exit': 0,
            'log': str(self.pool / 'logs' / f'{JOB_P0}.log'),
            'metrics': {'exit_code': 0, 'num_steps': 38400, 'val_nll': 1.5},
        }
        if done_mut:
            done_mut(done, self)
        (self.pool / 'done' / f'{JOB_P0}.json').write_text(json.dumps(done, indent=2))
        log = self.p0_log()
        if log_mut:
            log = log_mut(log, self)
        (self.pool / 'logs' / f'{JOB_P0}.log').write_text(log)

    # ---- colab fixture ----
    def colab_log(self, job, ckpt_path, chain_sha, size=CKPT_SIZE, exit_code=0,
                  local_sha=None, swap=None, stop=True):
        local_sha = local_sha or chain_sha
        lines = [
            'packed 26 files into tarball (53 KB)',
            f"running on Colab session 'pool-{job}'...",
            'num_steps:        38400',
            f'=== REMOTE EXIT: {exit_code} ===',
            f'CHECKPOINT_REMOTE_SIZE={size}',
            f'CHECKPOINT_REMOTE_SHA256={chain_sha}',
            f'downloading checkpoint to {ckpt_path} before stopping the session...',
            f'local  size={size} sha256={local_sha}',
            f'remote size={size} sha256={chain_sha}',
            'VERIFY OK: checkpoint bytes match the remote report',
            f'checkpoint retained at {ckpt_path} (size={size} sha256={chain_sha})',
        ]
        if stop:
            lines.append(f"stopping session 'pool-{job}'...")
        if swap == 'stop_before_retained':
            i_ret = next(i for i, ln in enumerate(lines) if ln.startswith('checkpoint retained'))
            i_stop = next(i for i, ln in enumerate(lines) if ln.startswith('stopping session'))
            lines[i_ret], lines[i_stop] = lines[i_stop], lines[i_ret]
        elif swap == 'verify_after_retained':
            i_ver = next(i for i, ln in enumerate(lines) if ln.startswith('VERIFY OK'))
            i_ret = next(i for i, ln in enumerate(lines) if ln.startswith('checkpoint retained'))
            lines[i_ver], lines[i_ret] = lines[i_ret], lines[i_ver]
        return '\n'.join(lines) + '\n'

    def write_colab(self, job, done_mut=None, log_mut=None, ckpt=True,
                    ckpt_data=None, ckpt_size=CKPT_SIZE, log_kwargs=None):
        """Write a consistent PASS fixture for a colab job; mutators defect it."""
        arm = JOBS_COLAB[job]
        wt = self.root / arm['worktree_rel']
        wt.mkdir(parents=True, exist_ok=True)
        ckpt_path = self.root / arm['ckpt_rel']
        data = ckpt_data if ckpt_data is not None else self.ckpt
        chain_sha = hashlib.sha256(data).hexdigest()
        if ckpt:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            ckpt_path.write_bytes(data if ckpt_size == len(data) else data[:ckpt_size])
        extra = EXTRA_COLAB.format(ckpt=str(ckpt_path))
        done = {
            'id': job, 'provider': 'colab', 'gpu': 'T4', 'time_budget': 4200.0,
            'worktree': str(wt), 'pinned_commit': HEAD, 'commit': HEAD[:7],
            'extra': extra, 'keep_session': False,
            'data_manifest_sha256': arm['data_manifest_sha256'],
            'pair_job_id': arm['pair_job_id'],
            'local_exit': 0,
            'log': str(self.pool / 'logs' / f'{job}.log'),
            'metrics': {'exit_code': 0, 'num_steps': 38400, 'val_nll': 1.5},
        }
        if done_mut:
            done_mut(done, self)
        (self.pool / 'done' / f'{job}.json').write_text(json.dumps(done, indent=2))
        log = self.colab_log(job, ckpt_path, chain_sha, **(log_kwargs or {}))
        if log_mut:
            log = log_mut(log, self)
        (self.pool / 'logs' / f'{job}.log').write_text(log)
        return chain_sha


def run_collector(script, *argv, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    return subprocess.run([sys.executable, script, *argv],
                          capture_output=True, text=True, env=e, timeout=300)


RESULTS = []


def check(name, cond, detail=''):
    RESULTS.append((name, bool(cond), detail))
    print(('PASS ' if cond else 'FAIL ') + name
          + (f'  [{detail}]' if detail and not cond else ''))


def expect_fail(name, proc, fixture, result_rel, code, extra_assert=None):
    result_path = fixture.root / result_rel
    res = None
    ok = proc.returncode == 1
    detail = (proc.stdout.strip() + ' ' + proc.stderr.strip())[:300]
    if result_path.is_file():
        res = json.loads(result_path.read_text())
        ok = (ok and res.get('verdict') in ('FAIL', 'FAIL_OR_INCONCLUSIVE')
              and res.get('failure_code') == code
              and mode_of(result_path) == '0o600'
              and res.get('raw_content_included') is False
              and res.get('eval_submission_performed') is False)
    else:
        ok = False
        detail += ' | result missing'
    if extra_assert is not None:
        ok = ok and extra_assert()
    check(name, ok, f'rc={proc.returncode} code={res and res.get("failure_code")} '
                    f'want={code} {detail[:160]}')
    return res


def modal_argv(fx, pins=None, env=None):
    argv = ['--root', str(fx.root), '--pool', str(fx.pool),
            '--modal-bin', str(fx.bin / 'modal')]
    if pins:
        argv += ['--pins-json', pins]
    return argv


def test_modal_pass_and_idempotent():
    fx = Fixture('modal-pass')
    try:
        fx.write_p0()
        pins = fx.pins_json(checkpoint_sha256=fx.ckpt_sha)
        argv = modal_argv(fx, pins)
        p1 = run_collector(MODAL_COLLECTOR, *argv)
        res_path = fx.root / 'logs/lead-o1-p0-repeat-collection-result.json'
        res = json.loads(res_path.read_text()) if res_path.is_file() else {}
        dest = fx.root / 'checkpoints/f7910343.bin'
        src = fx.root / 'wt/o1-repeat-bfd/checkpoint.bin'
        ref = fx.root / 'checkpoints/bfd3fc6a.bin'
        ok = (p1.returncode == 0 and res.get('verdict') == 'PASS'
              and res.get('failure_code') is None
              and dest.is_file() and sha(dest) == fx.ckpt_sha
              and mode_of(dest) == '0o600' and mode_of(src) == '0o600'
              and mode_of(dest.parent) == '0o700'
              and sha(ref) == fx.ckpt_sha
              and mode_of(res_path) == '0o600'
              and res.get('done_sha256') == sha(fx.pool / 'done' / f'{JOB_P0}.json')
              and res.get('log_sha256') == sha(fx.pool / 'logs' / f'{JOB_P0}.log')
              and res.get('modal_app_id') == APP_ID
              and res.get('modal_image_ids') == [IMAGE_ID]
              and res.get('checks', {}).get('dest_copied') is True
              and res.get('pins_source', {}).get('sha256') == sha(pins)
              and res.get('raw_content_included') is False
              and res.get('eval_submission_performed') is False)
        check('modal: PASS happy path (copy, modes, SHAs, result)', ok,
              (p1.stdout.strip() + p1.stderr.strip())[:300])

        ref_sha_before = sha(ref)
        p2 = run_collector(MODAL_COLLECTOR, *argv)
        res2 = json.loads(res_path.read_text())
        ok2 = (p2.returncode == 0 and res2.get('verdict') == 'PASS'
               and res2.get('checks', {}).get('dest_preexisting_identical') is True
               and sha(dest) == fx.ckpt_sha and sha(ref) == ref_sha_before
               and mode_of(res_path) == '0o600')
        check('modal: idempotent re-run PASS (preexisting identical dest)', ok2,
              (p2.stdout.strip() + p2.stderr.strip())[:300])
    finally:
        fx.cleanup()


REAL_APP_ID = 'ap-E6b1AmsGmjvQNBe6RJOBx0'  # exact id from the real bfd3fc6a production log


def test_modal_exact_real_url():
    """Exact real-URL synthetic case (review request): the fixture log carries
    the byte-exact production URL form https://modal.com/apps/carlid-dev/main/
    ap-E6b1AmsGmjvQNBe6RJOBx0 (two path segments, real app id) and the
    collector must extract that id and PASS end-to-end."""
    fx = Fixture('modal-realurl')
    try:
        fx.write_p0(log_mut=lambda log, fx: log.replace(APP_ID, REAL_APP_ID))
        log_text = (fx.pool / 'logs' / f'{JOB_P0}.log').read_text()
        assert f'https://modal.com/apps/carlid-dev/main/{REAL_APP_ID}' in log_text
        pins = fx.pins_json(checkpoint_sha256=fx.ckpt_sha)
        p = run_collector(MODAL_COLLECTOR, *modal_argv(fx, pins))
        res_path = fx.root / 'logs/lead-o1-p0-repeat-collection-result.json'
        res = json.loads(res_path.read_text()) if res_path.is_file() else {}
        ok = (p.returncode == 0 and res.get('verdict') == 'PASS'
              and res.get('modal_app_id') == REAL_APP_ID
              and res.get('modal_image_ids') == [IMAGE_ID])
        check('modal: exact real-URL case (carlid-dev/main/ap-...) PASS', ok,
              (p.stdout.strip() + p.stderr.strip())[:300])
    finally:
        fx.cleanup()


# Hostile-prefix app-URL attacks (lead prefix-edge evidence
# logs/lead-od-collect-fix-prefix-edge-tests.json SHA5912ec3c7af4f73757d15cdca07eb2a3fefbbdba05073b28d872c8907423caaf:
# on bbd11b1 all three returned collector PASS and copied the synthetic
# destination). Prefix-only mutations: the exact real URL (app id + clean
# whitespace suffix) is preserved; only the bytes BEFORE https:// are
# hostile. The fix requires start-or-whitespace before https:// ((?<!\S)).
PREFIX_ATTACKS = {
    'prefixed scheme xhttps': 'x',
    'embedded in evil query': 'https://evil.example/?next=',
    'parenthesis prefix': '(',
}


def _prefix_attack_log_mut(prefix):
    clean = f'https://modal.com/apps/carlid-dev/main/{APP_ID}'

    def mut(log, fx):
        assert clean in log
        return log.replace(clean, prefix + clean)
    return mut


def check_prefix_attacks(suite, fixture_factory, run_case, result_rel, dest_rel):
    """Hostile-prefix fail-closed negatives + start-boundary positive control
    for the Modal app-URL regex, shared by all four Modal collector suites
    (general/P1/B1/P2). run_case(fx, log_mut) must write the fixture with the
    mutated log, run the collector, and return the completed proc."""
    for label, prefix in PREFIX_ATTACKS.items():
        fx = fixture_factory(f'{suite}-prefix-{label.replace(" ", "-")}')
        try:
            proc = run_case(fx, _prefix_attack_log_mut(prefix))
            expect_fail(f'{suite}: app URL {label} fails closed, no copy',
                        proc, fx, result_rel, 'app_id_count_not_one',
                        lambda fx=fx: not (fx.root / dest_rel).exists())
        finally:
            fx.cleanup()

    # Positive controls (od-review-4 superseding verdict SHA964f4c80010d):
    # the byte-exact real production URL must be accepted end-to-end both at
    # string start and at mid-log line start (immediately after a newline).
    # Together with the pre-existing per-suite exact-real-URL tests (URL
    # after a space) this pins the start-or-whitespace left boundary against
    # a whitespace-only lookbehind regression.
    clean_real = f'https://modal.com/apps/carlid-dev/main/{REAL_APP_ID}'
    clean_syn = f'https://modal.com/apps/carlid-dev/main/{APP_ID}'

    def _pos_string_start(log, fx):
        assert clean_syn in log
        return clean_real + '\n' + log.replace(clean_syn, '')

    def _pos_line_start(log, fx):
        assert clean_syn in log and '✓ Created objects.\n' in log
        return (log.replace('✓ Created objects.\n',
                            '✓ Created objects.\n' + clean_real + '\n')
                .replace(clean_syn, ''))

    for where, mut in (('string start', _pos_string_start),
                       ('line start', _pos_line_start)):
        fx = fixture_factory(f'{suite}-prefix-{where.replace(" ", "-")}-positive')
        try:
            proc = run_case(fx, mut)
            res_path = fx.root / result_rel
            res = json.loads(res_path.read_text()) if res_path.is_file() else {}
            ok = (proc.returncode == 0 and res.get('verdict') == 'PASS'
                  and res.get('modal_app_id') == REAL_APP_ID
                  and (fx.root / dest_rel).is_file())
            check(f'{suite}: exact real URL at {where} still PASS', ok,
                  (proc.stdout.strip() + proc.stderr.strip())[:300])
        finally:
            fx.cleanup()


def test_modal_fail_closed():
    result_rel = 'logs/lead-o1-p0-repeat-collection-result.json'

    def run_case(label, code, write_kwargs=None, pins_override=True, env=None,
                 extra_assert=None, mutate_after=None):
        fx = Fixture('modal-' + label.replace(' ', '-'))
        try:
            fx.write_p0(**(write_kwargs or {}))
            if mutate_after:
                mutate_after(fx)
            pins = fx.pins_json(checkpoint_sha256=fx.ckpt_sha) if pins_override else None
            p = run_collector(MODAL_COLLECTOR, *modal_argv(fx, pins), env=env)
            expect_fail(f'modal: {label} fails closed', p, fx, result_rel, code,
                        extra_assert)
        finally:
            fx.cleanup()

    # wrong SHA vs the builtin production pin (no pins override at all): the
    # dedicated case below also asserts that no destination copy happened.
    fx = Fixture('modal-wrongsha-nocopy')
    try:
        fx.write_p0()
        p = run_collector(MODAL_COLLECTOR, *modal_argv(fx))
        expect_fail('modal: wrong SHA vs builtin pin -> no dest copy', p, fx,
                    result_rel, 'volume_sha_marker_mismatch',
                    lambda: not (fx.root / 'checkpoints/f7910343.bin').exists())
    finally:
        fx.cleanup()

    # wrong size: markers + file consistently at size-1 (pin size unchanged)
    def wrong_size(fx):
        small = fx.ckpt[:-1]
        fx.ckpt = small
        fx.ckpt_sha = hashlib.sha256(small).hexdigest()
        fx.write_p0()
        (fx.pool / 'logs' / f'{JOB_P0}.log').write_text(fx.p0_log(size=len(small)))
    fx = Fixture('modal-wrongsize')
    try:
        wrong_size(fx)
        pins = fx.pins_json(checkpoint_sha256=fx.ckpt_sha)
        p = run_collector(MODAL_COLLECTOR, *modal_argv(fx, pins))
        expect_fail('modal: wrong size fails closed, no copy', p, fx, result_rel,
                    'volume_size_marker_mismatch',
                    lambda: not (fx.root / 'checkpoints/f7910343.bin').exists())
    finally:
        fx.cleanup()

    run_case('wrong num_steps', 'num_steps_mismatch',
             write_kwargs={'done_mut': lambda d, fx: d['metrics'].update(num_steps=38399)})
    run_case('wrong image_id', 'image_id_mismatch',
             env={'MODAL_STUB_IMAGE': 'im-WRONGIMAGE000000000000'},
             extra_assert=lambda: True)
    run_case('modal query failure', 'modal_query_nonzero_exit',
             env={'MODAL_STUB_MODE': 'fail'})
    run_case('non-unique app id', 'app_id_count_not_one',
             write_kwargs={'log_mut': lambda log, fx: log.replace(
                 '✓ Created objects.\n',
                 '✓ Created objects.\n'
                 '✓ Initialized. View run at https://modal.com/apps/carlid-dev/main/ap-OTHERAPP999\n')})
    # fail-closed on malformed app-URL segment counts / id prefix (review fix:
    # regex must accept ONLY the exact real two-segment form
    # https://modal.com/apps/<workspace>/<env>/ap-<id>)
    run_case('app URL one segment', 'app_id_count_not_one',
             write_kwargs={'log_mut': lambda log, fx: log.replace(
                 'https://modal.com/apps/carlid-dev/main/',
                 'https://modal.com/apps/main/')})
    run_case('app URL zero segments', 'app_id_count_not_one',
             write_kwargs={'log_mut': lambda log, fx: log.replace(
                 'https://modal.com/apps/carlid-dev/main/',
                 'https://modal.com/apps/')})
    run_case('app URL three segments', 'app_id_count_not_one',
             write_kwargs={'log_mut': lambda log, fx: log.replace(
                 'https://modal.com/apps/carlid-dev/main/',
                 'https://modal.com/apps/carlid-dev/main/extra/')})
    run_case('app URL wrong id prefix', 'app_id_count_not_one',
             write_kwargs={'log_mut': lambda log, fx: log.replace(
                 '/main/ap-', '/main/xx-')})
    # fail-closed on trailing suffixes after the captured app id (od-review-4
    # ISSUES fix: whitespace/end required immediately after ap-<id>, so
    # .../ap-<id>/extra and .../ap-<id>?query yield zero matches)
    run_case('app URL trailing /extra suffix', 'app_id_count_not_one',
             write_kwargs={'log_mut': lambda log, fx: log.replace(
                 f'/main/{APP_ID}\n', f'/main/{APP_ID}/extra\n')})
    run_case('app URL query suffix', 'app_id_count_not_one',
             write_kwargs={'log_mut': lambda log, fx: log.replace(
                 f'/main/{APP_ID}\n', f'/main/{APP_ID}?foo=bar\n')})

    # hostile prefixes BEFORE https:// (lead prefix-edge evidence SHA5912ec3c:
    # xhttps://, evil-query-embedded and (-prefixed URLs all returned PASS on
    # bbd11b1 and copied the synthetic dest); plus string-start positive
    def run_prefix(fx, log_mut):
        fx.write_p0(log_mut=log_mut)
        pins = fx.pins_json(checkpoint_sha256=fx.ckpt_sha)
        return run_collector(MODAL_COLLECTOR, *modal_argv(fx, pins))
    check_prefix_attacks('modal', Fixture, run_prefix, result_rel,
                         'checkpoints/f7910343.bin')
    run_case('inconsistent local marker', 'local_marker_mismatch',
             write_kwargs={'log_mut': lambda log, fx: log.replace(
                 f'local  size={CKPT_SIZE} sha256={fx.ckpt_sha}',
                 f'local  size={CKPT_SIZE} sha256={"0" * 64}')})
    run_case('volume error marker present', 'volume_error_marker_present',
             write_kwargs={'log_mut': lambda log, fx: log + (
                 'CHECKPOINT_VOLUME_ERROR=checkpoint.bin not found in workdir\n')})
    run_case('done missing', 'done_missing',
             mutate_after=lambda fx: os.remove(fx.pool / 'done' / f'{JOB_P0}.json'))
    run_case('log missing', 'log_missing',
             mutate_after=lambda fx: os.remove(fx.pool / 'logs' / f'{JOB_P0}.log'))
    run_case('source checkpoint missing', 'source_checkpoint_missing',
             write_kwargs={'source': False})
    run_case('reference missing', 'reference_missing',
             write_kwargs={'reference': False})
    run_case('extra mismatch', 'extra_mismatch',
             write_kwargs={'done_mut': lambda d, fx: d.update(extra=d['extra'] + ' --foo')})
    run_case('provider mismatch', 'provider_mismatch',
             write_kwargs={'done_mut': lambda d, fx: d.update(provider='colab')})
    run_case('worktree mismatch', 'worktree_mismatch',
             write_kwargs={'done_mut': lambda d, fx: d.update(worktree='/tmp/other')})
    run_case('pinned_commit mismatch', 'pinned_commit_mismatch',
             write_kwargs={'done_mut': lambda d, fx: d.update(pinned_commit='0' * 40)})
    run_case('local_exit nonzero', 'local_exit_nonzero',
             write_kwargs={'done_mut': lambda d, fx: d.update(local_exit=1)})
    run_case('metrics exit nonzero', 'metrics_exit_nonzero',
             write_kwargs={'done_mut': lambda d, fx: d['metrics'].update(exit_code=1)})
    run_case('log path not anchored', 'log_path_not_anchored',
             write_kwargs={'done_mut': lambda d, fx: d.update(log='/tmp/evil.log')})

    # pre-existing destination with WRONG content must not be overwritten
    fx = Fixture('modal-destwrong')
    try:
        wrong = ckpt_bytes('wrong-dest')
        fx.write_p0(dest=wrong)
        pins = fx.pins_json(checkpoint_sha256=fx.ckpt_sha)
        p = run_collector(MODAL_COLLECTOR, *modal_argv(fx, pins))
        dest = fx.root / 'checkpoints/f7910343.bin'
        expect_fail('modal: pre-existing wrong dest fails closed, not overwritten',
                    p, fx, result_rel, 'dest_checkpoint_sha_mismatch',
                    lambda: dest.is_file()
                    and sha(dest) == hashlib.sha256(wrong).hexdigest())
    finally:
        fx.cleanup()


def test_colab_pass_and_idempotent():
    for job in ('3cd95806', '01c693bd'):
        arm = JOBS_COLAB[job]['arm']
        fx = Fixture('colab-pass-' + arm)
        try:
            chain_sha = fx.write_colab(job)
            argv = ['--job', job, '--root', str(fx.root), '--pool', str(fx.pool)]
            p1 = run_collector(COLAB_COLLECTOR, *argv)
            res_path = fx.root / f'logs/lead-od-colab-{arm}-collection-result.json'
            res = json.loads(res_path.read_text()) if res_path.is_file() else {}
            ckpt = fx.root / JOBS_COLAB[job]['ckpt_rel']
            order = res.get('log_order') or {}
            ok = (p1.returncode == 0 and res.get('verdict') == 'PASS'
                  and res.get('failure_code') is None
                  and res.get('arm') == arm and res.get('job') == job
                  and res.get('pair_job_id') == JOBS_COLAB[job]['pair_job_id']
                  and ckpt.is_file() and sha(ckpt) == chain_sha
                  and mode_of(ckpt) == '0o600' and mode_of(ckpt.parent) == '0o700'
                  and mode_of(res_path) == '0o600'
                  and res.get('done_sha256') == sha(fx.pool / 'done' / f'{job}.json')
                  and res.get('log_sha256') == sha(fx.pool / 'logs' / f'{job}.log')
                  and res.get('checkpoint_chain_sha256') == chain_sha
                  and res.get('checkpoint', {}).get('sha256') == chain_sha
                  and order.get('remote_markers_max_line') < order.get('verify_ok_line')
                  and order.get('verify_ok_line') < order.get('retained_line')
                  and order.get('retained_line') < order.get('stopping_session_line')
                  and res.get('raw_content_included') is False
                  and res.get('eval_submission_performed') is False
                  and res.get('session_stop_evidence', {}).get('scope') == 'log-only'
                  and res.get('session_stop_evidence', {}).get('server_side_confirmed') is False)
            check(f'colab {arm}: PASS happy path (modes, SHAs, order, result)', ok,
                  (p1.stdout.strip() + p1.stderr.strip())[:300])

            p2 = run_collector(COLAB_COLLECTOR, *argv)
            res2 = json.loads(res_path.read_text())
            ok2 = (p2.returncode == 0 and res2.get('verdict') == 'PASS'
                   and sha(ckpt) == chain_sha and mode_of(ckpt) == '0o600'
                   and mode_of(res_path) == '0o600')
            check(f'colab {arm}: idempotent re-run PASS', ok2,
                  (p2.stdout.strip() + p2.stderr.strip())[:300])
        finally:
            fx.cleanup()


def test_colab_fail_closed():
    job = '3cd95806'
    result_rel = 'logs/lead-od-colab-C0-collection-result.json'

    def run_case(label, code, job_id=job, result_rel_override=None, env=None,
                 extra_assert=None, **write_kwargs):
        fx = Fixture('colab-' + label.replace(' ', '-'))
        try:
            fx.write_colab(job_id, **write_kwargs)
            p = run_collector(COLAB_COLLECTOR, '--job', job_id,
                              '--root', str(fx.root), '--pool', str(fx.pool), env=env)
            expect_fail(f'colab: {label} fails closed', p, fx,
                        result_rel_override or result_rel, code, extra_assert)
        finally:
            fx.cleanup()

    # wrong SHA: checkpoint-out bytes differ from the log chain
    fx = Fixture('colab-wrongsha')
    try:
        other = ckpt_bytes('colab-other')
        fx.write_colab(job, ckpt_data=other)
        # log chain still describes the default fixture bytes
        (fx.pool / 'logs' / f'{job}.log').write_text(
            fx.colab_log(job, fx.root / JOBS_COLAB[job]['ckpt_rel'], fx.ckpt_sha))
        p = run_collector(COLAB_COLLECTOR, '--job', job,
                          '--root', str(fx.root), '--pool', str(fx.pool))
        ckpt = fx.root / JOBS_COLAB[job]['ckpt_rel']
        expect_fail('colab: wrong checkpoint SHA fails closed', p, fx, result_rel,
                    'checkpoint_out_sha_mismatch',
                    lambda: sha(ckpt) == hashlib.sha256(other).hexdigest())
    finally:
        fx.cleanup()

    # inconsistent local marker vs remote report
    run_case('inconsistent local marker', 'local_marker_mismatch',
             log_mut=lambda log, fx: log.replace(
                 f'local  size={CKPT_SIZE} sha256={fx.ckpt_sha}',
                 f'local  size={CKPT_SIZE} sha256={"0" * 64}'))

    # wrong size: checkpoint-out file one byte short
    run_case('wrong checkpoint size', 'checkpoint_out_size_mismatch',
             ckpt_size=CKPT_SIZE - 1)

    run_case('wrong num_steps', 'num_steps_mismatch',
             done_mut=lambda d, fx: d['metrics'].update(num_steps=100))
    run_case('remote exit nonzero', 'remote_exit_marker_mismatch',
             log_kwargs={'exit_code': 1})
    run_case('session order stop-before-retained', 'order_stop_before_retained',
             log_kwargs={'swap': 'stop_before_retained'})
    run_case('session order verify-after-retained', 'order_retained_before_verify',
             log_kwargs={'swap': 'verify_after_retained'})
    run_case('keep-session true', 'keep_session_true',
             done_mut=lambda d, fx: d.update(keep_session=True))
    run_case('missing stopping session', 'stopping_session_marker_count',
             log_kwargs={'stop': False})
    run_case('checkpoint-out missing', 'checkpoint_out_missing', ckpt=False)
    run_case('provider mismatch', 'provider_mismatch',
             done_mut=lambda d, fx: d.update(provider='modal'))
    run_case('worktree mismatch', 'worktree_mismatch',
             done_mut=lambda d, fx: d.update(worktree='/tmp/other'))
    run_case('extra mismatch (keep-session flag)', 'extra_mismatch',
             done_mut=lambda d, fx: d.update(extra=d['extra'] + ' --keep-session'))
    run_case('data manifest mismatch', 'data_manifest_mismatch',
             done_mut=lambda d, fx: d.update(data_manifest_sha256='0' * 64))
    run_case('local_exit nonzero', 'local_exit_nonzero',
             done_mut=lambda d, fx: d.update(local_exit=3))
    run_case('metrics exit nonzero', 'metrics_exit_nonzero',
             done_mut=lambda d, fx: d['metrics'].update(exit_code=2))
    run_case('log path not anchored', 'log_path_not_anchored',
             done_mut=lambda d, fx: d.update(log='/tmp/evil.log'))
    run_case('remote error marker present', 'remote_error_marker_present',
             log_mut=lambda log, fx: log + 'CHECKPOINT_REMOTE_ERROR=checkpoint.bin missing\n')

    # missing done / log
    fx = Fixture('colab-missing-done')
    try:
        fx.write_colab(job)
        os.remove(fx.pool / 'done' / f'{job}.json')
        p = run_collector(COLAB_COLLECTOR, '--job', job,
                          '--root', str(fx.root), '--pool', str(fx.pool))
        expect_fail('colab: done missing fails closed', p, fx, result_rel, 'done_missing')
    finally:
        fx.cleanup()

    fx = Fixture('colab-missing-log')
    try:
        fx.write_colab(job)
        os.remove(fx.pool / 'logs' / f'{job}.log')
        p = run_collector(COLAB_COLLECTOR, '--job', job,
                          '--root', str(fx.root), '--pool', str(fx.pool))
        expect_fail('colab: log missing fails closed', p, fx, result_rel, 'log_missing')
    finally:
        fx.cleanup()

    # C1 arm failure writes the C1 result path
    run_case('C1 wrong steps', 'num_steps_mismatch', job_id='01c693bd',
             done_mut=lambda d, fx: d['metrics'].update(num_steps=42),
             result_rel_override='logs/lead-od-colab-C1-collection-result.json')

    # unknown job id
    fx = Fixture('colab-unknown-job')
    try:
        p = run_collector(COLAB_COLLECTOR, '--job', 'deadbeef',
                          '--root', str(fx.root), '--pool', str(fx.pool))
        expect_fail('colab: unknown job fails closed', p, fx,
                    'logs/lead-od-colab-deadbeef-collection-result.json',
                    'job_not_pinned')
    finally:
        fx.cleanup()


def main():
    test_modal_pass_and_idempotent()
    test_modal_exact_real_url()
    test_modal_fail_closed()
    test_colab_pass_and_idempotent()
    test_colab_fail_closed()
    failed = [r for r in RESULTS if not r[1]]
    print(f'\n{len(RESULTS) - len(failed)}/{len(RESULTS)} tests passed')
    if failed:
        print('FAILED:')
        for name, _, detail in failed:
            print(' -', name, detail[:200])
        return 1
    print('ALL TESTS PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
