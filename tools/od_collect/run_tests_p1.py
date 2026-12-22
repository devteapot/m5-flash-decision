#!/usr/bin/env python3
"""Synthetic fail-closed test suite for the P1 eae90332 done-collector variant
(/tmp/lead_od_p1_collect.py, derived from lead_o1_p0_collect.py @ a0b0239).

P1-specific gate under test: the NEW checkpoint SHA-256 is parsed from the
anchored CHECKPOINT_VOLUME_SHA256 marker and cross-checked across the whole
chain (volume/local/remote/VERIFY OK markers, source file bytes, preserved
copy) - it is NOT pinned and NOT compared to the bfd3fc6a reference, which is
kept separate (own identity pin, read-only, never written, dest != reference).

Reuses the shared fixture infrastructure from run_tests.py (import-safe).
All fixtures are synthetic inside per-test temp dirs; no live pool jobs, no
real checkpoints, no GPU, no network.

Usage: python3 /tmp/od_collect_tests/run_tests_p1.py
Exit 0 only if every test passes.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_tests as base  # noqa: E402  (shared fixtures/infra; main() guarded)

P1_COLLECTOR = base._collector_path('lead_od_p1_collect.py')

JOB_P1 = 'eae90332'
HEAD = base.HEAD
EXTRA = base.EXTRA_P0  # identical training pins to P0/bfd3fc6a
DATA_MANIFEST = 'a71101ff4aaaaac46fefd709799f25bda6a2fde43525baef3237c6d068ad53c3'
WORKTREE_REL = 'wt/od-combine-p1-r1'
DEST_REL = 'checkpoints/eae90332.bin'
REFERENCE_REL = 'checkpoints/bfd3fc6a.bin'
RESULT_REL = 'logs/lead-od-p1-collection-result.json'
CKPT_SIZE = base.CKPT_SIZE


class P1Fixture(base.Fixture):
    """Synthetic rig root + pool + stub modal bin for the P1 job."""

    def __init__(self, seed='p1'):
        super().__init__(seed)
        # NEW P1 checkpoint content (sha differs from the reference content)
        self.new_ckpt = base.ckpt_bytes(seed + '-new')
        self.new_sha = hashlib.sha256(self.new_ckpt).hexdigest()
        # bfd3fc6a reference content (kept separate; own identity pin)
        self.ref_ckpt = base.ckpt_bytes(seed + '-ref')
        self.ref_sha = hashlib.sha256(self.ref_ckpt).hexdigest()
        assert self.new_sha != self.ref_sha
        (self.root / WORKTREE_REL).mkdir(parents=True, exist_ok=True)

    def p1_log(self, **kw):
        kw.setdefault('sha', self.new_sha)
        kw.setdefault('verify_path', str(self.root / WORKTREE_REL / 'checkpoint.bin'))
        return self.p0_log(**kw)

    def write_p1(self, done_mut=None, log_mut=None, source=True, reference=True,
                 dest=None, source_data=None, log_kwargs=None):
        wt = self.root / WORKTREE_REL
        if source:
            (wt / 'checkpoint.bin').write_bytes(
                source_data if source_data is not None else self.new_ckpt)
        if reference:
            (self.root / REFERENCE_REL).write_bytes(self.ref_ckpt)
        if dest is not None:
            (self.root / DEST_REL).write_bytes(dest)
        done = {
            'id': JOB_P1, 'arm': 'P1', 'provider': 'modal', 'gpu': 'T4',
            'time_budget': 4200.0, 'worktree': str(wt),
            'pinned_commit': HEAD, 'commit': HEAD[:7], 'extra': EXTRA,
            'data_manifest_sha256': DATA_MANIFEST, 'local_exit': 0,
            'log': str(self.pool / 'logs' / f'{JOB_P1}.log'),
            'metrics': {'exit_code': 0, 'num_steps': 38400, 'val_nll': 1.5},
        }
        if done_mut:
            done_mut(done, self)
        (self.pool / 'done' / f'{JOB_P1}.json').write_text(json.dumps(done, indent=2))
        log = self.p1_log(**(log_kwargs or {}))
        if log_mut:
            log = log_mut(log, self)
        (self.pool / 'logs' / f'{JOB_P1}.log').write_text(log)

    def pins_json_p1(self, **over):
        over.setdefault('reference_sha256', self.ref_sha)
        return self.pins_json(**over)


def run_p1(fx, pins=None, env=None):
    return base.run_collector(P1_COLLECTOR, *base.modal_argv(fx, pins), env=env)


def test_p1_pass_and_idempotent():
    fx = P1Fixture('p1-pass')
    try:
        fx.write_p1()
        pins = fx.pins_json_p1()
        p1 = run_p1(fx, pins)
        res_path = fx.root / RESULT_REL
        res = json.loads(res_path.read_text()) if res_path.is_file() else {}
        dest = fx.root / DEST_REL
        src = fx.root / WORKTREE_REL / 'checkpoint.bin'
        ref = fx.root / REFERENCE_REL
        ref_cfg = res.get('reference_checkpoint') or {}
        ok = (p1.returncode == 0 and res.get('verdict') == 'PASS'
              and res.get('failure_code') is None
              and res.get('collector') == 'lead_od_p1_collect.py'
              and res.get('job') == JOB_P1 and res.get('arm') == 'P1'
              and dest.is_file() and base.sha(dest) == fx.new_sha
              and base.mode_of(dest) == '0o600' and base.mode_of(src) == '0o600'
              and base.mode_of(dest.parent) == '0o700'
              and base.mode_of(res_path) == '0o600'
              # parsed new SHA recorded + cross-checked chain
              and res.get('new_checkpoint_sha256') == fx.new_sha
              and (res.get('checkpoint') or {}).get('sha256') == fx.new_sha
              and (res.get('checkpoint') or {}).get('sha256_source')
                  == 'parsed_from_log_chain_and_cross_checked'
              # bfd reference kept separate and untouched
              and base.sha(ref) == fx.ref_sha
              and ref_cfg.get('sha256') == fx.ref_sha
              and ref_cfg.get('kept_separate') is True
              and ref_cfg.get('never_written') is True
              and ref_cfg.get('required_to_match_new_checkpoint') is False
              and ref_cfg.get('new_sha_equals_reference_sha') is False
              and res.get('done_sha256') == base.sha(fx.pool / 'done' / f'{JOB_P1}.json')
              and res.get('log_sha256') == base.sha(fx.pool / 'logs' / f'{JOB_P1}.log')
              and res.get('modal_app_id') == base.APP_ID
              and res.get('modal_image_ids') == [base.IMAGE_ID]
              and res.get('checks', {}).get('dest_copied') is True
              and res.get('checks', {}).get('reference_kept_separate') is True
              and res.get('raw_content_included') is False
              and res.get('eval_submission_performed') is False)
        base.check('p1: PASS happy path (parsed new SHA, cross-check, separate ref, modes)',
                   ok, (p1.stdout.strip() + p1.stderr.strip())[:300])

        ref_sha_before = base.sha(ref)
        p2 = run_p1(fx, pins)
        res2 = json.loads(res_path.read_text())
        ok2 = (p2.returncode == 0 and res2.get('verdict') == 'PASS'
               and res2.get('checks', {}).get('dest_preexisting_identical') is True
               and base.sha(dest) == fx.new_sha and base.sha(ref) == ref_sha_before
               and base.mode_of(res_path) == '0o600')
        base.check('p1: idempotent re-run PASS (preexisting identical dest)', ok2,
                   (p2.stdout.strip() + p2.stderr.strip())[:300])
    finally:
        fx.cleanup()


def test_p1_fail_closed():
    def run_case(label, code, pins_override=True, env=None, extra_assert=None,
                 **write_kwargs):
        fx = P1Fixture('p1-' + label.replace(' ', '-'))
        try:
            fx.write_p1(**write_kwargs)
            pins = fx.pins_json_p1() if pins_override else None
            p = run_p1(fx, pins, env=env)
            base.expect_fail(f'p1: {label} fails closed', p, fx, RESULT_REL, code,
                             extra_assert)
        finally:
            fx.cleanup()

    # chain cross-check defects
    run_case('inconsistent local marker', 'local_marker_mismatch',
             log_mut=lambda log, fx: log.replace(
                 f'local  size={CKPT_SIZE} sha256={fx.new_sha}',
                 f'local  size={CKPT_SIZE} sha256={"0" * 64}'))
    run_case('inconsistent remote sidecar marker', 'remote_marker_sha_mismatch',
             log_mut=lambda log, fx: log.replace(
                 f'remote size={CKPT_SIZE} sha256={fx.new_sha} (sidecar',
                 f'remote size={CKPT_SIZE} sha256={"0" * 64} (sidecar'))
    run_case('source bytes differ from parsed chain SHA', 'source_checkpoint_sha_mismatch',
             source_data=base.ckpt_bytes('p1-other-source'))
    run_case('verify OK value mismatch', 'verify_ok_value_mismatch',
             log_mut=lambda log, fx: log.replace(
                 f'({CKPT_SIZE} bytes, sha256={fx.new_sha})',
                 f'({CKPT_SIZE} bytes, sha256={"0" * 64})'))

    # config pin defects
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
        fx.write_p1(log_mut=log_mut)
        return run_p1(fx, fx.pins_json_p1())
    base.check_prefix_attacks('p1', P1Fixture, run_prefix, RESULT_REL, DEST_REL)
    run_case('data manifest mismatch', 'data_manifest_mismatch',
             done_mut=lambda d, fx: d.update(data_manifest_sha256='0' * 64))
    run_case('extra mismatch', 'extra_mismatch',
             done_mut=lambda d, fx: d.update(extra=d['extra'] + ' --foo'))
    run_case('provider mismatch', 'provider_mismatch',
             done_mut=lambda d, fx: d.update(provider='colab'))

    # wrong size: markers + source consistently at size-1 (size pin unchanged)
    fx = P1Fixture('p1-wrongsize')
    try:
        small = fx.new_ckpt[:-1]
        fx.new_ckpt = small
        fx.new_sha = hashlib.sha256(small).hexdigest()
        fx.write_p1(log_kwargs={'size': len(small)})
        pins = fx.pins_json_p1()
        p = run_p1(fx, pins)
        base.expect_fail('p1: wrong size fails closed, no copy', p, fx, RESULT_REL,
                         'volume_size_marker_mismatch',
                         lambda: not (fx.root / DEST_REL).exists())
    finally:
        fx.cleanup()

    # missing evidence
    fx = P1Fixture('p1-missing-done')
    try:
        fx.write_p1()
        os.remove(fx.pool / 'done' / f'{JOB_P1}.json')
        p = run_p1(fx, fx.pins_json_p1())
        base.expect_fail('p1: done missing fails closed', p, fx, RESULT_REL, 'done_missing')
    finally:
        fx.cleanup()

    fx = P1Fixture('p1-missing-log')
    try:
        fx.write_p1()
        os.remove(fx.pool / 'logs' / f'{JOB_P1}.log')
        p = run_p1(fx, fx.pins_json_p1())
        base.expect_fail('p1: log missing fails closed', p, fx, RESULT_REL, 'log_missing')
    finally:
        fx.cleanup()

    run_case('source checkpoint missing', 'source_checkpoint_missing', source=False)
    run_case('reference missing', 'reference_missing', reference=False)

    # reference identity pin mismatch (no pins override -> builtin 3bcea5cf pin)
    run_case('reference sha mismatch vs pin', 'reference_sha_mismatch',
             pins_override=False)

    # pre-existing wrong dest must not be overwritten
    fx = P1Fixture('p1-destwrong')
    try:
        wrong = base.ckpt_bytes('p1-wrong-dest')
        fx.write_p1(dest=wrong)
        p = run_p1(fx, fx.pins_json_p1())
        dest = fx.root / DEST_REL
        base.expect_fail('p1: pre-existing wrong dest fails closed, not overwritten',
                         p, fx, RESULT_REL, 'dest_checkpoint_sha_mismatch',
                         lambda: dest.is_file()
                         and base.sha(dest) == hashlib.sha256(wrong).hexdigest())
    finally:
        fx.cleanup()

    # dest pinned onto the reference path must fail closed and never write it
    fx = P1Fixture('p1-desteqref')
    try:
        fx.write_p1()
        pins = fx.pins_json_p1(dest_rel=REFERENCE_REL)
        ref = fx.root / REFERENCE_REL
        ref_sha_before = base.sha(ref)
        p = run_p1(fx, pins)
        base.expect_fail('p1: dest equals reference path fails closed', p, fx,
                         RESULT_REL, 'dest_equals_reference',
                         lambda: base.sha(ref) == ref_sha_before)
    finally:
        fx.cleanup()


def test_p1_exact_real_url():
    """Exact real-URL positive control (od-review-4 anchor fix): the fixture log
    carries the byte-exact production URL form
    https://modal.com/apps/carlid-dev/main/ap-E6b1AmsGmjvQNBe6RJOBx0 (two path
    segments, real app id, whitespace right after the id) and the collector
    must extract that id and PASS end-to-end."""
    fx = P1Fixture('p1-realurl')
    try:
        fx.write_p1(log_kwargs={'app_id': base.REAL_APP_ID})
        log_text = (fx.pool / 'logs' / f'{JOB_P1}.log').read_text()
        assert f'https://modal.com/apps/carlid-dev/main/{base.REAL_APP_ID}' in log_text
        p = run_p1(fx, fx.pins_json_p1())
        res_path = fx.root / RESULT_REL
        res = json.loads(res_path.read_text()) if res_path.is_file() else {}
        ok = (p.returncode == 0 and res.get('verdict') == 'PASS'
              and res.get('modal_app_id') == base.REAL_APP_ID
              and res.get('modal_image_ids') == [base.IMAGE_ID])
        base.check('p1: exact real-URL case (carlid-dev/main/ap-...) PASS', ok,
                   (p.stdout.strip() + p.stderr.strip())[:300])
    finally:
        fx.cleanup()


def main():
    test_p1_pass_and_idempotent()
    test_p1_exact_real_url()
    test_p1_fail_closed()
    failed = [r for r in base.RESULTS if not r[1]]
    print(f'\n{len(base.RESULTS) - len(failed)}/{len(base.RESULTS)} tests passed')
    if failed:
        print('FAILED:')
        for name, _, detail in failed:
            print(' -', name, detail[:200])
        return 1
    print('ALL P1 TESTS PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
