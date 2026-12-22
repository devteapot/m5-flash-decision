#!/usr/bin/env python3
"""Synthetic fail-closed test suite for the P2 a88b2ea2 done-collector variant
(/tmp/lead_od_p2_collect.py, derived from lead_od_p1_collect.py @ 47c5603).

P2-specific gates under test (2x2 interaction cell, R1 data + lr 3e-4):
  - P1-pattern parse-and-cross-check of the NEW checkpoint SHA;
  - TWO reference checkpoints verified SEPARATELY read-only against their own
    identity pins: bfd3fc6a (3bcea5cf…, race/lr1e-4) and 28b36864 (7b4781f6…,
    race/lr3e-4) - never required to match the new checkpoint, never written,
    dest must differ from both, unchanged before/after;
  - config pins: wt/od-p2-r1-lr3e4, HEAD 5945f3bc (pinned_commit present),
    modal/T4/4200.0, exact extra with --lr 0.0003, R1 data manifest a71101ff…,
    num_steps 38400, size 12071516, image im-XWgXebJnHY7jUy0o8x5fqD, exact
    two-segment real app-URL form.

Reuses the shared fixture infrastructure from run_tests.py (import-safe).
All fixtures are synthetic inside per-test temp dirs; no live pool jobs, no
real checkpoints, no GPU, no network.

Usage: python3 /tmp/od_collect_tests/run_tests_p2.py
Exit 0 only if every test passes.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_tests as base  # noqa: E402  (shared fixtures/infra; main() guarded)

P2_COLLECTOR = base._collector_path('lead_od_p2_collect.py')

JOB_P2 = 'a88b2ea2'
HEAD = base.HEAD  # 5945f3bc15276c34b18389802b0f0ee0958a6c0c
EXTRA_P2 = ('--batch-size 1 --seq-len 1024 --strict-seq-len --max-steps 38400 '
            '--seed 42 --lr 0.0003 --a1-pool --keep')
EXTRA_P1 = base.EXTRA_P0  # lr 0.0001 variant - must be REJECTED for P2
DATA_MANIFEST = 'a71101ff4aaaaac46fefd709799f25bda6a2fde43525baef3237c6d068ad53c3'
WORKTREE_REL = 'wt/od-p2-r1-lr3e4'
DEST_REL = 'checkpoints/a88b2ea2.bin'
REF1_REL = 'checkpoints/bfd3fc6a.bin'   # bfd3fc6a (race, lr 1e-4)
REF2_REL = 'checkpoints/28b36864.bin'   # 28b36864 (race, lr 3e-4)
RESULT_REL = 'logs/lead-od-p2-collection-result.json'
CKPT_SIZE = base.CKPT_SIZE


class P2Fixture(base.Fixture):
    """Synthetic rig root + pool + stub modal bin for the P2 job."""

    def __init__(self, seed='p2'):
        super().__init__(seed)
        self.new_ckpt = base.ckpt_bytes(seed + '-new')
        self.new_sha = hashlib.sha256(self.new_ckpt).hexdigest()
        self.ref1_ckpt = base.ckpt_bytes(seed + '-bfd')   # bfd3fc6a reference
        self.ref1_sha = hashlib.sha256(self.ref1_ckpt).hexdigest()
        self.ref2_ckpt = base.ckpt_bytes(seed + '-28b')   # 28b36864 reference
        self.ref2_sha = hashlib.sha256(self.ref2_ckpt).hexdigest()
        assert len({self.new_sha, self.ref1_sha, self.ref2_sha}) == 3
        (self.root / WORKTREE_REL).mkdir(parents=True, exist_ok=True)

    def refs_pin(self, ref1_sha=None, ref2_sha=None):
        return {
            'bfd3fc6a': {'rel': REF1_REL, 'sha256': ref1_sha or self.ref1_sha},
            '28b36864': {'rel': REF2_REL, 'sha256': ref2_sha or self.ref2_sha},
        }

    def write_p2(self, done_mut=None, log_mut=None, source=True, source_data=None,
                 ref1=True, ref1_data=None, ref2=True, ref2_data=None, dest=None,
                 log_kwargs=None):
        wt = self.root / WORKTREE_REL
        if source:
            (wt / 'checkpoint.bin').write_bytes(
                source_data if source_data is not None else self.new_ckpt)
        if ref1:
            p = self.root / REF1_REL
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(ref1_data if ref1_data is not None else self.ref1_ckpt)
        if ref2:
            p = self.root / REF2_REL
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(ref2_data if ref2_data is not None else self.ref2_ckpt)
        if dest is not None:
            d = self.root / DEST_REL
            d.parent.mkdir(parents=True, exist_ok=True)
            d.write_bytes(dest)
        done = {
            'id': JOB_P2, 'arm': 'P2', 'provider': 'modal', 'gpu': 'T4',
            'time_budget': 4200.0, 'worktree': str(wt),
            'pinned_commit': HEAD, 'commit': HEAD[:7], 'extra': EXTRA_P2,
            'data_manifest_sha256': DATA_MANIFEST, 'local_exit': 0,
            'log': str(self.pool / 'logs' / f'{JOB_P2}.log'),
            'metrics': {'exit_code': 0, 'num_steps': 38400, 'val_nll': 1.5},
        }
        if done_mut:
            done_mut(done, self)
        (self.pool / 'done' / f'{JOB_P2}.json').write_text(json.dumps(done, indent=2))
        kw = dict(log_kwargs or {})
        kw.setdefault('sha', self.new_sha)
        kw.setdefault('verify_path', str(wt / 'checkpoint.bin'))
        log = self.p0_log(**kw)
        if log_mut:
            log = log_mut(log, self)
        (self.pool / 'logs' / f'{JOB_P2}.log').write_text(log)

    def pins_json_p2(self, **over):
        over.setdefault('references', self.refs_pin())
        return self.pins_json(**over)


def run_p2(fx, pins=None, env=None):
    return base.run_collector(P2_COLLECTOR, *base.modal_argv(fx, pins), env=env)


def test_p2_pass_and_idempotent():
    fx = P2Fixture('p2-pass')
    try:
        fx.write_p2()
        pins = fx.pins_json_p2()
        p1 = run_p2(fx, pins)
        res_path = fx.root / RESULT_REL
        res = json.loads(res_path.read_text()) if res_path.is_file() else {}
        dest = fx.root / DEST_REL
        src = fx.root / WORKTREE_REL / 'checkpoint.bin'
        ref1 = fx.root / REF1_REL
        ref2 = fx.root / REF2_REL
        refs = res.get('reference_checkpoints') or {}
        r1 = refs.get('bfd3fc6a') or {}
        r2 = refs.get('28b36864') or {}
        ok = (p1.returncode == 0 and res.get('verdict') == 'PASS'
              and res.get('failure_code') is None
              and res.get('collector') == 'lead_od_p2_collect.py'
              and res.get('job') == JOB_P2 and res.get('arm') == 'P2'
              and dest.is_file() and base.sha(dest) == fx.new_sha
              and base.mode_of(dest) == '0o600' and base.mode_of(src) == '0o600'
              and base.mode_of(dest.parent) == '0o700'
              and base.mode_of(res_path) == '0o600'
              and res.get('new_checkpoint_sha256') == fx.new_sha
              and (res.get('checkpoint') or {}).get('sha256') == fx.new_sha
              and (res.get('checkpoint') or {}).get('sha256_source')
                  == 'parsed_from_log_chain_and_cross_checked'
              # both references verified separately, read-only, untouched
              and base.sha(ref1) == fx.ref1_sha and base.sha(ref2) == fx.ref2_sha
              and r1.get('path') == str(ref1) and r1.get('sha256') == fx.ref1_sha
              and r2.get('path') == str(ref2) and r2.get('sha256') == fx.ref2_sha
              and r1.get('kept_separate') is True and r2.get('kept_separate') is True
              and r1.get('never_written') is True and r2.get('never_written') is True
              and r1.get('required_to_match_new_checkpoint') is False
              and r2.get('required_to_match_new_checkpoint') is False
              and r1.get('new_sha_equals_reference_sha') is False
              and r2.get('new_sha_equals_reference_sha') is False
              and res.get('done_sha256') == base.sha(fx.pool / 'done' / f'{JOB_P2}.json')
              and res.get('log_sha256') == base.sha(fx.pool / 'logs' / f'{JOB_P2}.log')
              and res.get('modal_app_id') == base.APP_ID
              and res.get('modal_image_ids') == [base.IMAGE_ID]
              and res.get('checks', {}).get('references_verified_separate') is True
              and res.get('checks', {}).get('references_unchanged_after') is True
              and res.get('checks', {}).get('dest_copied') is True
              and res.get('raw_content_included') is False
              and res.get('eval_submission_performed') is False)
        base.check('p2: PASS happy path (parsed SHA, two separate refs, modes)',
                   ok, (p1.stdout.strip() + p1.stderr.strip())[:300])

        ref1_before, ref2_before = base.sha(ref1), base.sha(ref2)
        p2 = run_p2(fx, pins)
        res2 = json.loads(res_path.read_text())
        ok2 = (p2.returncode == 0 and res2.get('verdict') == 'PASS'
               and res2.get('checks', {}).get('dest_preexisting_identical') is True
               and base.sha(dest) == fx.new_sha
               and base.sha(ref1) == ref1_before and base.sha(ref2) == ref2_before
               and base.mode_of(res_path) == '0o600')
        base.check('p2: idempotent re-run PASS (preexisting identical dest)', ok2,
                   (p2.stdout.strip() + p2.stderr.strip())[:300])
    finally:
        fx.cleanup()


def test_p2_fail_closed():
    def run_case(label, code, pins_mut=None, env=None, extra_assert=None,
                 **write_kwargs):
        fx = P2Fixture('p2-' + label.replace(' ', '-'))
        try:
            fx.write_p2(**write_kwargs)
            over = dict(pins_mut or {})
            if 'references' not in over:
                over['references'] = fx.refs_pin()
            pins = fx.pins_json(**over)
            p = run_p2(fx, pins, env=env)
            base.expect_fail(f'p2: {label} fails closed', p, fx, RESULT_REL, code,
                             extra_assert)
        finally:
            fx.cleanup()

    # --- two separate reference gates ---
    fx = P2Fixture('p2-ref1-sha')
    try:
        fx.write_p2()
        pins = fx.pins_json(references=fx.refs_pin(ref1_sha='0' * 64))
        p = run_p2(fx, pins)
        base.expect_fail('p2: bfd reference sha mismatch fails closed', p, fx,
                         RESULT_REL, 'reference_sha_mismatch:bfd3fc6a',
                         lambda: not (fx.root / DEST_REL).exists())
    finally:
        fx.cleanup()

    fx = P2Fixture('p2-ref2-sha')
    try:
        fx.write_p2()
        pins = fx.pins_json(references=fx.refs_pin(ref2_sha='0' * 64))
        p = run_p2(fx, pins)
        base.expect_fail('p2: 28b reference sha mismatch fails closed', p, fx,
                         RESULT_REL, 'reference_sha_mismatch:28b36864',
                         lambda: not (fx.root / DEST_REL).exists())
    finally:
        fx.cleanup()

    run_case('bfd reference missing', 'reference_missing:bfd3fc6a', ref1=False)
    run_case('28b reference missing', 'reference_missing:28b36864', ref2=False)
    fx = P2Fixture('p2-ref1-size')
    try:
        fx.write_p2(ref1_data=fx.ref1_ckpt[:-1])
        p = run_p2(fx, fx.pins_json_p2())
        base.expect_fail('p2: bfd reference size mismatch fails closed', p, fx,
                         RESULT_REL, 'reference_size_mismatch:bfd3fc6a')
    finally:
        fx.cleanup()

    # dest must differ from BOTH references
    fx = P2Fixture('p2-dest-eq-ref1')
    try:
        fx.write_p2()
        pins = fx.pins_json_p2(dest_rel=REF1_REL)
        ref1 = fx.root / REF1_REL
        before = base.sha(ref1)
        p = run_p2(fx, pins)
        base.expect_fail('p2: dest equals bfd reference fails closed', p, fx,
                         RESULT_REL, 'dest_equals_reference:bfd3fc6a',
                         lambda: base.sha(ref1) == before)
    finally:
        fx.cleanup()

    fx = P2Fixture('p2-dest-eq-ref2')
    try:
        fx.write_p2()
        pins = fx.pins_json_p2(dest_rel=REF2_REL)
        ref2 = fx.root / REF2_REL
        before = base.sha(ref2)
        p = run_p2(fx, pins)
        base.expect_fail('p2: dest equals 28b reference fails closed', p, fx,
                         RESULT_REL, 'dest_equals_reference:28b36864',
                         lambda: base.sha(ref2) == before)
    finally:
        fx.cleanup()

    # --- chain cross-check (P1 pattern) ---
    run_case('inconsistent local marker', 'local_marker_mismatch',
             log_mut=lambda log, fx: log.replace(
                 f'local  size={CKPT_SIZE} sha256={fx.new_sha}',
                 f'local  size={CKPT_SIZE} sha256={"0" * 64}'))
    run_case('source bytes differ from parsed chain SHA', 'source_checkpoint_sha_mismatch',
             source_data=base.ckpt_bytes('p2-other-source'))

    # --- config pins ---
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
        fx.write_p2(log_mut=log_mut)
        return run_p2(fx, fx.pins_json_p2())
    base.check_prefix_attacks('p2', P2Fixture, run_prefix, RESULT_REL, DEST_REL)
    run_case('data manifest mismatch', 'data_manifest_mismatch',
             done_mut=lambda d, fx: d.update(data_manifest_sha256='0' * 64))
    run_case('pinned_commit mismatch', 'pinned_commit_mismatch',
             done_mut=lambda d, fx: d.update(pinned_commit='0' * 40))
    # lr pin: the P1 extra (lr 0.0001) must be rejected for P2 (lr 0.0003)
    run_case('P1 lr extra rejected', 'extra_mismatch',
             done_mut=lambda d, fx: d.update(extra=EXTRA_P1))
    run_case('provider mismatch', 'provider_mismatch',
             done_mut=lambda d, fx: d.update(provider='colab'))
    run_case('worktree mismatch', 'worktree_mismatch',
             done_mut=lambda d, fx: d.update(worktree='/tmp/other'))

    # wrong size: markers + source consistently at size-1 (size pin unchanged)
    fx = P2Fixture('p2-wrongsize')
    try:
        small = fx.new_ckpt[:-1]
        fx.new_ckpt = small
        fx.new_sha = hashlib.sha256(small).hexdigest()
        fx.write_p2(log_kwargs={'size': len(small)})
        p = run_p2(fx, fx.pins_json_p2())
        base.expect_fail('p2: wrong size fails closed, no copy', p, fx, RESULT_REL,
                         'volume_size_marker_mismatch',
                         lambda: not (fx.root / DEST_REL).exists())
    finally:
        fx.cleanup()

    # --- missing evidence ---
    fx = P2Fixture('p2-missing-done')
    try:
        fx.write_p2()
        os.remove(fx.pool / 'done' / f'{JOB_P2}.json')
        p = run_p2(fx, fx.pins_json_p2())
        base.expect_fail('p2: done missing fails closed', p, fx, RESULT_REL, 'done_missing')
    finally:
        fx.cleanup()

    fx = P2Fixture('p2-missing-log')
    try:
        fx.write_p2()
        os.remove(fx.pool / 'logs' / f'{JOB_P2}.log')
        p = run_p2(fx, fx.pins_json_p2())
        base.expect_fail('p2: log missing fails closed', p, fx, RESULT_REL, 'log_missing')
    finally:
        fx.cleanup()

    run_case('source checkpoint missing', 'source_checkpoint_missing', source=False)

    # --- destination safety ---
    fx = P2Fixture('p2-destwrong')
    try:
        wrong = base.ckpt_bytes('p2-wrong-dest')
        fx.write_p2(dest=wrong)
        p = run_p2(fx, fx.pins_json_p2())
        dest = fx.root / DEST_REL
        base.expect_fail('p2: pre-existing wrong dest fails closed, not overwritten',
                         p, fx, RESULT_REL, 'dest_checkpoint_sha_mismatch',
                         lambda: dest.is_file()
                         and base.sha(dest) == hashlib.sha256(wrong).hexdigest())
    finally:
        fx.cleanup()


def test_p2_exact_real_url():
    """Exact real-URL positive control (od-review-4 anchor fix): the fixture log
    carries the byte-exact production URL form
    https://modal.com/apps/carlid-dev/main/ap-E6b1AmsGmjvQNBe6RJOBx0 (two path
    segments, real app id, whitespace right after the id) and the collector
    must extract that id and PASS end-to-end."""
    fx = P2Fixture('p2-realurl')
    try:
        fx.write_p2(log_kwargs={'app_id': base.REAL_APP_ID})
        log_text = (fx.pool / 'logs' / f'{JOB_P2}.log').read_text()
        assert f'https://modal.com/apps/carlid-dev/main/{base.REAL_APP_ID}' in log_text
        p = run_p2(fx, fx.pins_json_p2())
        res_path = fx.root / RESULT_REL
        res = json.loads(res_path.read_text()) if res_path.is_file() else {}
        ok = (p.returncode == 0 and res.get('verdict') == 'PASS'
              and res.get('modal_app_id') == base.REAL_APP_ID
              and res.get('modal_image_ids') == [base.IMAGE_ID])
        base.check('p2: exact real-URL case (carlid-dev/main/ap-...) PASS', ok,
                   (p.stdout.strip() + p.stderr.strip())[:300])
    finally:
        fx.cleanup()


def main():
    test_p2_pass_and_idempotent()
    test_p2_exact_real_url()
    test_p2_fail_closed()
    failed = [r for r in base.RESULTS if not r[1]]
    print(f'\n{len(base.RESULTS) - len(failed)}/{len(base.RESULTS)} tests passed')
    if failed:
        print('FAILED:')
        for name, _, detail in failed:
            print(' -', name, detail[:200])
        return 1
    print('ALL P2 TESTS PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
