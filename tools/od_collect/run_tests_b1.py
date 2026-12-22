#!/usr/bin/env python3
"""Synthetic fail-closed test suite for the B1 69a595cd done-collector variant
(/tmp/lead_od_b1_collect.py, derived from lead_od_p1_collect.py @ 47c5603).

B1-specific gates under test:
  - new-run attribution: the parsed chain SHA must DIFFER from the preexisting
    C2 bytes (new_sha_equals_preexisting fails closed);
  - the preexisting-checkpoint guard file is verified against its pinned
    SHA-256 before use and cross-checked (job, known_c2_sha256, size_bytes,
    source_path, preserved_path);
  - the preserved pre-B1 copy is verified read-only to still hold the
    preexisting bytes, before and after collection;
  - config pins: wt/od-model, HEAD c2a377fc (via done['commit'] prefix; the
    live record has no pinned_commit), modal/T4, time-budget 7200.0, exact
    extra with NO --a1-pool token, num_steps 38400, size 12071516, image
    im-XWgXebJnHY7jUy0o8x5fqD, exact two-segment real app-URL form.

Reuses the shared fixture infrastructure from run_tests.py (import-safe).
All fixtures are synthetic inside per-test temp dirs; no live pool jobs, no
real checkpoints, no GPU, no network.

Usage: python3 /tmp/od_collect_tests/run_tests_b1.py
Exit 0 only if every test passes.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_tests as base  # noqa: E402  (shared fixtures/infra; main() guarded)

B1_COLLECTOR = base._collector_path('lead_od_b1_collect.py')

JOB_B1 = '69a595cd'
HEAD = 'a490c99f872fde2403cd0d31184bc941f492606a'  # run-start head (pin corrected per lead-b1-runstart-identity.json)
OLD_HEAD = 'c2a377fc8e65e76b13990dd7bfebf5932b9b0f2d'  # superseded pin (current worktree head; must be REJECTED)
EXTRA = ('--batch-size 4 --seq-len 1024 --strict-seq-len --max-steps 38400 '
         '--lr 0.001 --seed 42 --keep')
WORKTREE_REL = 'wt/od-model'
DEST_REL = 'checkpoints/69a595cd.bin'
GUARD_REL = 'logs/lead-b1-preexisting-checkpoint-guard.json'
PRESERVED_REL = 'checkpoints/pre-69a595cd-od-model.bin'
RESULT_REL = 'logs/lead-od-b1-collection-result.json'
CKPT_SIZE = base.CKPT_SIZE


class B1Fixture(base.Fixture):
    """Synthetic rig root + pool + stub modal bin for the B1 job.

    Post-run state: wt/od-model/checkpoint.bin holds the NEW run's bytes;
    the preexisting C2 bytes survive only at the preserved path; the guard
    file describes the preexisting identity.
    """

    def __init__(self, seed='b1'):
        super().__init__(seed)
        self.new_ckpt = base.ckpt_bytes(seed + '-new')
        self.new_sha = hashlib.sha256(self.new_ckpt).hexdigest()
        self.pre_ckpt = base.ckpt_bytes(seed + '-pre')
        self.pre_sha = hashlib.sha256(self.pre_ckpt).hexdigest()
        assert self.new_sha != self.pre_sha
        (self.root / WORKTREE_REL).mkdir(parents=True, exist_ok=True)

    def write_b1(self, done_mut=None, log_mut=None, guard_mut=None, source=True,
                 source_data=None, preserved=True, preserved_data=None,
                 guard=True, dest=None, log_kwargs=None):
        wt = self.root / WORKTREE_REL
        if source:
            (wt / 'checkpoint.bin').write_bytes(
                source_data if source_data is not None else self.new_ckpt)
        if preserved:
            p = self.root / PRESERVED_REL
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(preserved_data if preserved_data is not None else self.pre_ckpt)
        if dest is not None:
            d = self.root / DEST_REL
            d.parent.mkdir(parents=True, exist_ok=True)
            d.write_bytes(dest)
        guard_dict = {
            'aggregate_only': True,
            'job': JOB_B1,
            'known_c2_sha256': self.pre_sha,
            'matches_known_c2': True,
            'mode': '0o600',
            'observed_utc': '2026-12-22T00:00:00+00:00',
            'preexisting_source_mode': '0o600',
            'preserved_path': str(self.root / PRESERVED_REL),
            'purpose': 'synthetic fixture guard',
            'rule': 'synthetic fixture rule',
            'sha256': self.pre_sha,
            'size_bytes': CKPT_SIZE,
            'source_path': str(wt / 'checkpoint.bin'),
        }
        if guard_mut:
            guard_mut(guard_dict, self)
        if guard:
            g = self.root / GUARD_REL
            g.parent.mkdir(parents=True, exist_ok=True)
            g.write_text(json.dumps(guard_dict, indent=2, sort_keys=True) + '\n')
        done = {
            'id': JOB_B1, 'provider': 'modal', 'gpu': 'T4', 'time_budget': 7200.0,
            'worktree': str(wt), 'commit': HEAD[:7], 'extra': EXTRA,
            'local_exit': 0,
            'log': str(self.pool / 'logs' / f'{JOB_B1}.log'),
            'metrics': {'exit_code': 0, 'num_steps': 38400, 'val_nll': 1.5},
        }
        if done_mut:
            done_mut(done, self)
        (self.pool / 'done' / f'{JOB_B1}.json').write_text(json.dumps(done, indent=2))
        kw = dict(log_kwargs or {})
        kw.setdefault('sha', self.new_sha)
        kw.setdefault('verify_path', str(wt / 'checkpoint.bin'))
        log = self.p0_log(**kw)
        if log_mut:
            log = log_mut(log, self)
        (self.pool / 'logs' / f'{JOB_B1}.log').write_text(log)

    def pins_json_b1(self, **over):
        over.setdefault('preexisting_sha256', self.pre_sha)
        g = self.root / GUARD_REL
        if g.is_file():
            over.setdefault('guard_sha256', base.sha(g))
        return self.pins_json(**over)


def run_b1(fx, pins=None, env=None):
    return base.run_collector(B1_COLLECTOR, *base.modal_argv(fx, pins), env=env)


def test_b1_pass_and_idempotent():
    fx = B1Fixture('b1-pass')
    try:
        fx.write_b1()
        pins = fx.pins_json_b1()
        p1 = run_b1(fx, pins)
        res_path = fx.root / RESULT_REL
        res = json.loads(res_path.read_text()) if res_path.is_file() else {}
        dest = fx.root / DEST_REL
        src = fx.root / WORKTREE_REL / 'checkpoint.bin'
        preserved = fx.root / PRESERVED_REL
        guard = res.get('preexisting_checkpoint_guard') or {}
        ok = (p1.returncode == 0 and res.get('verdict') == 'PASS'
              and res.get('failure_code') is None
              and res.get('collector') == 'lead_od_b1_collect.py'
              and res.get('job') == JOB_B1 and res.get('arm') == 'B1'
              and dest.is_file() and base.sha(dest) == fx.new_sha
              and base.mode_of(dest) == '0o600' and base.mode_of(src) == '0o600'
              and base.mode_of(dest.parent) == '0o700'
              and base.mode_of(res_path) == '0o600'
              and res.get('new_checkpoint_sha256') == fx.new_sha
              and (res.get('checkpoint') or {}).get('sha256') == fx.new_sha
              and (res.get('checkpoint') or {}).get('sha256_source')
                  == 'parsed_from_log_chain_and_cross_checked'
              and guard.get('sha256') == base.sha(fx.root / GUARD_REL)
              and guard.get('known_c2_sha256') == fx.pre_sha
              and guard.get('preserved_path') == str(preserved)
              and guard.get('preserved_sha256') == fx.pre_sha
              and guard.get('preserved_verified_readonly') is True
              and guard.get('never_written') is True
              and guard.get('new_sha_differs_from_preexisting') is True
              and base.sha(preserved) == fx.pre_sha
              and res.get('done_sha256') == base.sha(fx.pool / 'done' / f'{JOB_B1}.json')
              and res.get('log_sha256') == base.sha(fx.pool / 'logs' / f'{JOB_B1}.log')
              and res.get('modal_app_id') == base.APP_ID
              and res.get('modal_image_ids') == [base.IMAGE_ID]
              and res.get('checks', {}).get('guard_verified') is True
              and res.get('checks', {}).get('new_run_attribution') is True
              and res.get('checks', {}).get('preexisting_preserved_separately') is True
              and res.get('checks', {}).get('dest_copied') is True
              and 'worktree_head_observed' in res
              and res.get('raw_content_included') is False
              and res.get('eval_submission_performed') is False)
        base.check('b1: PASS happy path (new-run chain, guard, preserved, modes)',
                   ok, (p1.stdout.strip() + p1.stderr.strip())[:300])

        preserved_sha_before = base.sha(preserved)
        p2 = run_b1(fx, pins)
        res2 = json.loads(res_path.read_text())
        ok2 = (p2.returncode == 0 and res2.get('verdict') == 'PASS'
               and res2.get('checks', {}).get('dest_preexisting_identical') is True
               and base.sha(dest) == fx.new_sha
               and base.sha(preserved) == preserved_sha_before
               and base.mode_of(res_path) == '0o600')
        base.check('b1: idempotent re-run PASS (preexisting identical dest)', ok2,
                   (p2.stdout.strip() + p2.stderr.strip())[:300])
    finally:
        fx.cleanup()


def test_b1_fail_closed():
    def run_case(label, code, pins_mut=None, env=None, extra_assert=None,
                 **write_kwargs):
        fx = B1Fixture('b1-' + label.replace(' ', '-'))
        try:
            fx.write_b1(**write_kwargs)
            over = dict(pins_mut or {})
            pins = fx.pins_json_b1(**over)
            p = run_b1(fx, pins, env=env)
            base.expect_fail(f'b1: {label} fails closed', p, fx, RESULT_REL, code,
                             extra_assert)
        finally:
            fx.cleanup()

    # --- new-run attribution (the core B1 gate) ---
    # stale source: post-run file still holds the preexisting C2 bytes while
    # the log chain describes the new run (dedicated case below)
    fx = B1Fixture('b1-stale-source')
    try:
        fx.write_b1(source_data=fx.pre_ckpt)  # source still holds C2 bytes
        p = run_b1(fx, fx.pins_json_b1())
        base.expect_fail('b1: stale source (preexisting bytes) fails closed', p, fx,
                         RESULT_REL, 'source_checkpoint_sha_mismatch',
                         lambda: not (fx.root / DEST_REL).exists())
    finally:
        fx.cleanup()

    # old chain: log markers AND source both carry the preexisting C2 sha
    fx = B1Fixture('b1-old-chain')
    try:
        fx.write_b1(source_data=fx.pre_ckpt, log_kwargs={'sha': fx.pre_sha})
        p = run_b1(fx, fx.pins_json_b1())
        base.expect_fail('b1: old chain (sha equals preexisting) fails closed', p, fx,
                         RESULT_REL, 'new_sha_equals_preexisting',
                         lambda: not (fx.root / DEST_REL).exists())
    finally:
        fx.cleanup()

    # --- guard integrity ---
    run_case('guard sha mismatch', 'guard_sha_mismatch',
             pins_mut={'guard_sha256': '0' * 64})
    run_case('guard job mismatch', 'guard_job_mismatch',
             guard_mut=lambda g, fx: g.update(job='deadbeef'))
    run_case('guard preexisting sha mismatch', 'guard_preexisting_sha_mismatch',
             guard_mut=lambda g, fx: g.update(known_c2_sha256='1' * 64))
    run_case('guard size mismatch', 'guard_size_mismatch',
             guard_mut=lambda g, fx: g.update(size_bytes=CKPT_SIZE - 1))
    run_case('guard source path mismatch', 'guard_source_path_mismatch',
             guard_mut=lambda g, fx: g.update(source_path='/tmp/other/checkpoint.bin'))
    run_case('guard preserved path mismatch', 'guard_preserved_path_mismatch',
             guard_mut=lambda g, fx: g.update(preserved_path='/tmp/other.bin'))
    run_case('guard missing', 'guard_missing', guard=False)
    run_case('preserved copy missing', 'preserved_preexisting_missing', preserved=False)
    run_case('preserved copy sha mismatch', 'preserved_preexisting_mismatch',
             preserved_data=base.ckpt_bytes('b1-other-preserved'))

    # --- config pins ---
    run_case('a1-pool flag present', 'a1_pool_flag_present',
             pins_mut={'extra': EXTRA + ' --a1-pool'},
             done_mut=lambda d, fx: d.update(extra=EXTRA + ' --a1-pool'))
    run_case('time budget mismatch', 'time_budget_mismatch',
             done_mut=lambda d, fx: d.update(time_budget=4200.0))
    run_case('wrong num_steps', 'num_steps_mismatch',
             done_mut=lambda d, fx: d['metrics'].update(num_steps=38399))
    run_case('wrong image_id', 'image_id_mismatch',
             env={'MODAL_STUB_IMAGE': 'im-WRONGIMAGE000000000000'})
    run_case('app URL one segment', 'app_id_count_not_one',
             log_mut=lambda log, fx: log.replace(
                 'https://modal.com/apps/carlid-dev/main/',
                 'https://modal.com/apps/main/'))
    # fail-closed on trailing suffixes after the captured app id (od-review-4
    # ISSUES fix: whitespace/end required immediately after ap-<id>)
    run_case('app URL trailing /extra suffix', 'app_id_count_not_one',
             log_mut=lambda log, fx: log.replace(
                 f'/main/{base.APP_ID}\n', f'/main/{base.APP_ID}/extra\n'))
    run_case('app URL query suffix', 'app_id_count_not_one',
             log_mut=lambda log, fx: log.replace(
                 f'/main/{base.APP_ID}\n', f'/main/{base.APP_ID}?foo=bar\n'))

    # hostile prefixes BEFORE https:// (lead prefix-edge evidence SHA5912ec3c)
    # plus string-start positive control
    def run_prefix(fx, log_mut):
        fx.write_b1(log_mut=log_mut)
        return run_b1(fx, fx.pins_json_b1())
    base.check_prefix_attacks('b1', B1Fixture, run_prefix, RESULT_REL, DEST_REL)
    run_case('commit prefix mismatch', 'commit_prefix_mismatch',
             done_mut=lambda d, fx: d.update(commit='aaaaaaa'))
    # exact-prefix regression for the HEAD pin correction (lead-b1-runstart-identity.json):
    # the superseded c2a377fc pin must be REJECTED (this is the real prior
    # fail-closed result: commit_prefix_mismatch, no checkpoint copied), the
    # corrected a490c99f run-start pin is accepted by every PASS test above,
    # and near-miss prefixes are rejected.
    run_case('old HEAD pin c2a377f rejected (exact regression)', 'commit_prefix_mismatch',
             done_mut=lambda d, fx: d.update(commit=OLD_HEAD[:7]))
    run_case('near-miss commit prefix rejected', 'commit_prefix_mismatch',
             done_mut=lambda d, fx: d.update(commit='a490c98'))
    run_case('pinned_commit present but wrong', 'pinned_commit_mismatch',
             done_mut=lambda d, fx: d.update(pinned_commit=OLD_HEAD))
    run_case('extra mismatch', 'extra_mismatch',
             done_mut=lambda d, fx: d.update(extra=d['extra'] + ' --foo'))
    run_case('provider mismatch', 'provider_mismatch',
             done_mut=lambda d, fx: d.update(provider='colab'))
    run_case('worktree mismatch', 'worktree_mismatch',
             done_mut=lambda d, fx: d.update(worktree='/tmp/other'))

    # --- missing evidence ---
    fx = B1Fixture('b1-missing-done')
    try:
        fx.write_b1()
        os.remove(fx.pool / 'done' / f'{JOB_B1}.json')
        p = run_b1(fx, fx.pins_json_b1())
        base.expect_fail('b1: done missing fails closed', p, fx, RESULT_REL, 'done_missing')
    finally:
        fx.cleanup()

    fx = B1Fixture('b1-missing-log')
    try:
        fx.write_b1()
        os.remove(fx.pool / 'logs' / f'{JOB_B1}.log')
        p = run_b1(fx, fx.pins_json_b1())
        base.expect_fail('b1: log missing fails closed', p, fx, RESULT_REL, 'log_missing')
    finally:
        fx.cleanup()

    run_case('source checkpoint missing', 'source_checkpoint_missing', source=False)

    # --- destination safety ---
    fx = B1Fixture('b1-destwrong')
    try:
        wrong = base.ckpt_bytes('b1-wrong-dest')
        fx.write_b1(dest=wrong)
        p = run_b1(fx, fx.pins_json_b1())
        dest = fx.root / DEST_REL
        base.expect_fail('b1: pre-existing wrong dest fails closed, not overwritten',
                         p, fx, RESULT_REL, 'dest_checkpoint_sha_mismatch',
                         lambda: dest.is_file()
                         and base.sha(dest) == hashlib.sha256(wrong).hexdigest())
    finally:
        fx.cleanup()

    fx = B1Fixture('b1-desteqpreserved')
    try:
        fx.write_b1()
        pins = fx.pins_json_b1(dest_rel=PRESERVED_REL)
        preserved = fx.root / PRESERVED_REL
        preserved_sha_before = base.sha(preserved)
        p = run_b1(fx, pins)
        base.expect_fail('b1: dest equals preserved path fails closed', p, fx,
                         RESULT_REL, 'dest_equals_preserved',
                         lambda: base.sha(preserved) == preserved_sha_before)
    finally:
        fx.cleanup()


def test_b1_exact_real_url():
    """Exact real-URL positive control (od-review-4 anchor fix): the fixture log
    carries the byte-exact production URL form
    https://modal.com/apps/carlid-dev/main/ap-E6b1AmsGmjvQNBe6RJOBx0 (two path
    segments, real app id, whitespace right after the id) and the collector
    must extract that id and PASS end-to-end."""
    fx = B1Fixture('b1-realurl')
    try:
        fx.write_b1(log_kwargs={'app_id': base.REAL_APP_ID})
        log_text = (fx.pool / 'logs' / f'{JOB_B1}.log').read_text()
        assert f'https://modal.com/apps/carlid-dev/main/{base.REAL_APP_ID}' in log_text
        p = run_b1(fx, fx.pins_json_b1())
        res_path = fx.root / RESULT_REL
        res = json.loads(res_path.read_text()) if res_path.is_file() else {}
        ok = (p.returncode == 0 and res.get('verdict') == 'PASS'
              and res.get('modal_app_id') == base.REAL_APP_ID
              and res.get('modal_image_ids') == [base.IMAGE_ID])
        base.check('b1: exact real-URL case (carlid-dev/main/ap-...) PASS', ok,
                   (p.stdout.strip() + p.stderr.strip())[:300])
    finally:
        fx.cleanup()


def main():
    test_b1_pass_and_idempotent()
    test_b1_exact_real_url()
    test_b1_fail_closed()
    failed = [r for r in base.RESULTS if not r[1]]
    print(f'\n{len(base.RESULTS) - len(failed)}/{len(base.RESULTS)} tests passed')
    if failed:
        print('FAILED:')
        for name, _, detail in failed:
            print(' -', name, detail[:200])
        return 1
    print('ALL B1 TESTS PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
