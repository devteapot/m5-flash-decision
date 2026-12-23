#!/usr/bin/env python3
"""Dual-Python synthetic tests for pool/quote_preflight.py.

No provider, pool executable, daemon, network, GPU, or training call is made.
A process guard installed in main() fails the suite on any executable launch.
"""

import ctypes
import dataclasses
import hashlib
import importlib.util
import json
import os
import shlex
import socket
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from pool import quote_preflight as q

ROOT = Path(__file__).resolve().parent.parent
LOGS = Path('/home/carlid/dev/m5-rig/logs')
DURABLE = LOGS / 'pod-arch-dtype-stage-executing-pool-5242bcb4-20261223'
POOL_PATH = DURABLE / 'pool-5242bcb4.py'
HISTORICAL_RUNNER = DURABLE / 'colab-run-6e746111.py'
CANDIDATE_RUNNER = ROOT / 'colab_run.py'
MODULE_PATH = ROOT / 'pool' / 'quote_preflight.py'
PROTOCOL_PATH = LOGS / 'lead-pod-arch-dtype-stage-ruling-cc60df6-20261223.json'
POOL_SHA = '5242bcb4d44f2ac74dbfed9a0809dfeffa860d54a8e98d2beef26f815cfb2185'
HISTORICAL_SHA = '6e746111fbf794da7deeec37c8cd75a161eb9b8f2955af476de5264092a6328e'
CANDIDATE_SHA = 'b6cf2d7ec1441a1569d8482d0afe3eb2d85e2b8b3a7fde5d6bb807c489d0de9e'
PROTOCOL_SHA = '1f0cb8bde6fd1598425985296400669432c1ff25f2a5201a80fe2e28ee871c7d'
HEAD = '0123456789abcdef0123456789abcdef01234567'
OTHER_HEAD = 'fedcba9876543210fedcba9876543210fedcba98'
VALID_EXTRA = ('--batch-size 1 --seq-len 1024 --strict-seq-len '
               '--max-steps 4000 --seed 42 --train-args '
               '"--eval-every 50 --compute-dtype fp32"')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def argv_sha(tokens):
    raw = json.dumps(list(tokens), ensure_ascii=False,
                     separators=(',', ':')).encode('utf-8')
    return sha_bytes(raw)


def job_bytes(job):
    return json.dumps(job, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def base_job():
    return {
        'id': 'cpu01',
        'worktree': str(ROOT),
        'provider': 'colab',
        'gpu': 'T4',
        'time_budget': 1800,
        'extra': VALID_EXTRA,
        'desc': 'CPU synthetic fixture',
        'submitted': 1700000000,
    }


def direct_argv(job, extra_tokens):
    exec_timeout = float(job['time_budget']) + 1800.0
    return [
        'flock', '/tmp/m5-gpu-lock', 'python3', 'colab_run.py',
        '--gpu', str(job['gpu']),
        '--session', f"pool-{job['id']}",
        '--exec-timeout', str(exec_timeout),
        '--time-budget', str(job['time_budget']),
        *extra_tokens,
    ]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def render_direct(path, runner_argv):
    name = 'independent_runner_' + sha_bytes(str(path).encode() +
                                             argv_sha(runner_argv).encode())[:16]
    module = load_module(name, path)
    parser = module.build_parser()
    args = parser.parse_args(runner_argv)
    module.validate_args(parser, args)
    return module.build_run_command(args)


def train_tokens(runner_argv):
    indices = [index for index, token in enumerate(runner_argv)
               if token == '--train-args']
    if len(indices) != 1 or indices[0] + 1 >= len(runner_argv):
        return []
    return shlex.split(runner_argv[indices[0] + 1], posix=True)


def remote_train(command):
    marker = './build/train '
    if marker not in command:
        return []
    return shlex.split(command.split(marker, 1)[1], posix=True)


@dataclasses.dataclass
class Fixture:
    job: dict
    raw: bytes
    pins: q.Pins
    direct: list
    runner: list
    train: list
    remote: list
    command: str


def make_fixture(job_updates=None, protocol_updates=None,
                 runner_path=CANDIDATE_RUNNER, pool_path=POOL_PATH,
                 adapter_path=MODULE_PATH, protocol_path=PROTOCOL_PATH,
                 matched_protocols=(), daemon=None):
    job = base_job()
    job.update(job_updates or {})
    protocol = q.ProtocolPin(
        arm_id='arm-a', record_sha256=sha(protocol_path),
        interface='decision-v2', train_compute_dtype='fp32',
        train_time_eval_compute_dtype='fp32',
        standalone_eval_compute_dtype='fp32', gpu_sm_major=7)
    if protocol_updates:
        protocol = dataclasses.replace(protocol, **protocol_updates)
    raw = job_bytes(job)
    extra_tokens = shlex.split(job['extra'], posix=True)
    direct = direct_argv(job, extra_tokens)
    runner = direct[4:]
    train = train_tokens(runner)
    command = render_direct(runner_path, runner)
    remote = remote_train(command)
    pins = q.Pins(
        job_sha256=sha_bytes(raw),
        extra_sha256=sha_bytes(job['extra'].encode('utf-8')),
        parsed_extra_sha256=argv_sha(extra_tokens),
        direct_argv_sha256=argv_sha(direct),
        runner_argv_sha256=argv_sha(runner),
        train_argv_sha256=argv_sha(train),
        remote_train_argv_sha256=argv_sha(remote),
        rendered_command_sha256=sha_bytes(command.encode('utf-8')),
        pool=q.FilePin(str(pool_path), sha(pool_path)),
        runner=q.FilePin(str(runner_path), sha(runner_path)),
        adapter=q.FilePin(str(adapter_path), sha(adapter_path)),
        protocol_file=q.FilePin(str(protocol_path), sha(protocol_path)),
        worktree_path=str(ROOT), worktree_head=HEAD,
        protocol=protocol, matched_protocols=tuple(matched_protocols),
        daemon=daemon)
    return Fixture(job, raw, pins, direct, runner, train, remote, command)


def with_raw(fixture, raw):
    return dataclasses.replace(
        fixture, raw=raw,
        pins=dataclasses.replace(fixture.pins, job_sha256=sha_bytes(raw)))


def with_pins(fixture, **changes):
    return dataclasses.replace(
        fixture, pins=dataclasses.replace(fixture.pins, **changes))


def with_protocol(fixture, **changes):
    protocol = dataclasses.replace(fixture.pins.protocol, **changes)
    return with_pins(fixture, protocol=protocol)


def daemon_for(fixture, pid=12345):
    return q.DaemonPin(
        pid=pid, started_utc='2026-12-23T00:00:00Z',
        cmdline=('python3', '/durable/pool.py', 'daemon'),
        pool_sha256=fixture.pins.pool.sha256,
        adapter_sha256=fixture.pins.adapter.sha256)


class PreflightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert sha(POOL_PATH) == POOL_SHA
        assert sha(HISTORICAL_RUNNER) == HISTORICAL_SHA
        assert sha(CANDIDATE_RUNNER) == CANDIDATE_SHA
        assert sha(PROTOCOL_PATH) == PROTOCOL_SHA
        assert not str(HISTORICAL_RUNNER).startswith('/tmp/')

    def assertBlocked(self, result, code=None):
        self.assertEqual(result['verdict'], 'BLOCKED', result)
        self.assertFalse(result['evidence_valid'], result)
        if code is not None:
            self.assertEqual(result['reason_code'], code, result)
        cleaned = q.sanitize_evidence(result)
        self.assertEqual(cleaned['verdict'], 'BLOCKED', cleaned)

    def assertPass(self, result, stage):
        self.assertEqual(result['verdict'], 'PASS_PREFLIGHT_ONLY', result)
        self.assertEqual(result['stage'], stage, result)
        self.assertTrue(result['evidence_valid'], result)
        cleaned = q.sanitize_evidence(result)
        self.assertEqual(cleaned['verdict'], 'PASS_PREFLIGHT_ONLY', cleaned)


class HistoricalLexerTests(PreflightTest):
    def test_durable_historical_runner_and_forms_are_lexer_only(self):
        self.assertTrue(HISTORICAL_RUNNER.is_file())
        self.assertEqual(sha(HISTORICAL_RUNNER), HISTORICAL_SHA)
        historical = load_module('durable_historical_' + HISTORICAL_SHA[:12],
                                 HISTORICAL_RUNNER)
        for jid in ('49bbed7e', '6b313ab7'):
            path = Path('/home/carlid/dev/m5-flash-decision/pool/done') / f'{jid}.json'
            done = json.loads(path.read_text())
            with mock.patch.object(q, 'validate_protocol_with_train',
                                   side_effect=AssertionError('protocol called')):
                tokens = q.lex_extra(done['extra'])
                parser = historical.build_parser()
                args = parser.parse_args([
                    '--gpu', str(done['gpu']), '--time-budget',
                    str(done['time_budget']), *tokens,
                ])
                historical.validate_args(parser, args)
            self.assertIn('--train-args', tokens)
            self.assertEqual(tokens[tokens.index('--train-args') + 1],
                             '--eval-every 50')
            self.assertEqual(args.train_args, '--eval-every 50')
            self.assertFalse(hasattr(args, 'compute_dtype'))
            self.assertEqual(argv_sha(tokens), argv_sha(shlex.split(done['extra'])))
            self.assertEqual(done['local_exit'], 0)
            self.assertEqual(done['metrics']['num_steps'], 4000)

    def test_historical_lexer_does_not_require_dtype_or_gpu_pin(self):
        tokens = q.lex_extra('--train-args "--eval-every 50"')
        self.assertEqual(tokens, ['--train-args', '--eval-every 50'])
        self.assertNotIn('--compute-dtype', tokens)


class StrictJsonTests(PreflightTest):
    def test_valid_job_decodes(self):
        fixture = make_fixture()
        self.assertEqual(q.decode_job(fixture.raw)['id'], 'cpu01')

    def test_invalid_utf8_is_writable_blocked(self):
        fixture = make_fixture()
        result = q.preflight_submit(with_raw(fixture, b'\xff\xfe').raw,
                                    with_raw(fixture, b'\xff\xfe').pins,
                                    lambda: HEAD)
        self.assertBlocked(result, 'UTF8_INVALID')
        with tempfile.TemporaryDirectory() as td:
            path = q.write_evidence(result, td)
            self.assertEqual(json.loads(path.read_text())['verdict'], 'BLOCKED')

    def test_malformed_json(self):
        fixture = make_fixture()
        changed = with_raw(fixture, b'{"id":')
        self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                              lambda: HEAD), 'JSON_INVALID')

    def test_duplicate_json_key(self):
        fixture = make_fixture()
        raw = b'{"id":"cpu01","id":"cpu02"}'
        changed = with_raw(fixture, raw)
        self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                              lambda: HEAD), 'DUPLICATE_JSON_KEY')

    def test_unknown_and_missing_fields(self):
        fixture = make_fixture()
        unknown = dict(fixture.job, unexpected=True)
        changed = with_raw(fixture, job_bytes(unknown))
        self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                              lambda: HEAD), 'JOB_FIELD_UNKNOWN')
        missing = dict(fixture.job)
        del missing['desc']
        changed = with_raw(fixture, job_bytes(missing))
        self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                              lambda: HEAD), 'JOB_FIELD_MISSING')

    def test_wrong_types_and_provider(self):
        fixture = make_fixture()
        for updates, code in (
            ({'time_budget': True}, 'JOB_NUMBER_TYPE_INVALID'),
            ({'extra': []}, 'TYPE_INVALID'),
            ({'provider': 'modal'}, 'PROVIDER_NOT_ALLOWED'),
            ({'worktree': 'relative'}, 'WORKTREE_NOT_ABSOLUTE'),
            ({'id': '../bad'}, 'JOB_ID_INVALID'),
        ):
            with self.subTest(code=code):
                changed = with_raw(fixture, job_bytes(dict(fixture.job, **updates)))
                self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                                      lambda: HEAD), code)

    def test_nonfinite_and_huge_numbers(self):
        fixture = make_fixture()
        for raw in (b'{"time_budget":NaN}', b'{"time_budget":1e999}',
                    b'{"time_budget":' + b'9' * 10000 + b'}'):
            with self.subTest(raw=raw[:30]):
                changed = with_raw(fixture, raw)
                result = q.preflight_submit(changed.raw, changed.pins, lambda: HEAD)
                self.assertBlocked(result)
                self.assertIn(result['reason_code'],
                              ('JSON_INVALID', 'JOB_TYPE_INVALID', 'NONFINITE_NUMBER',
                               'JOB_FIELD_MISSING', 'INTERNAL_ERROR'))

    def test_non_byte_input_is_blocked_not_raised(self):
        fixture = make_fixture()
        result = q.preflight_submit(None, fixture.pins, lambda: HEAD)
        self.assertBlocked(result)
        self.assertIn('JOB_BYTES_INVALID', result['marks'])


class QuoteAndDuplicateTests(PreflightTest):
    def test_unclosed_quote_and_trailing_escape(self):
        fixture = make_fixture()
        for raw_extra in ('--train-args "--eval-every 50', '--train-args "abc\\'):
            with self.subTest(raw_extra=raw_extra):
                job = dict(fixture.job, extra=raw_extra)
                raw = job_bytes(job)
                changed = with_raw(fixture, raw)
                changed = with_pins(
                    changed, extra_sha256=sha_bytes(raw_extra.encode('utf-8')))
                self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                                      lambda: HEAD), 'QUOTE_MALFORMED')

    def test_control_characters(self):
        fixture = make_fixture()
        for extra in ('--seed 42\n--seed 43', '--seed 42\x00'):
            with self.subTest(extra=extra):
                changed = with_raw(fixture, job_bytes(dict(fixture.job, extra=extra)))
                changed = with_pins(
                    changed, extra_sha256=sha_bytes(extra.encode('utf-8')))
                self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                                      lambda: HEAD),
                                   'CONTROL_CHARACTER')

    def test_raw_and_parsed_extra_sha_mismatch(self):
        fixture = make_fixture()
        alternate = '--batch-size 1 --seq-len 1024 --strict-seq-len --max-steps 4000 --seed 42 --train-args "--eval-every 50 --compute-dtype fp32" '
        changed = with_raw(fixture, job_bytes(dict(fixture.job, extra=alternate)))
        self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                              lambda: HEAD), 'EXTRA_SHA_MISMATCH')
        changed = with_pins(fixture, parsed_extra_sha256='0' * 64)
        self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                              lambda: HEAD),
                           'PARSED_EXTRA_SHA_MISMATCH')

    def test_duplicate_runner_and_train_options(self):
        for extra in (
            VALID_EXTRA + ' --seed 43',
            VALID_EXTRA.replace('--eval-every 50',
                                '--eval-every 50 --eval-every 60'),
            VALID_EXTRA + ' --train-args "--eval-every 50"',
        ):
            with self.subTest(extra=extra):
                fixture = make_fixture({'extra': extra})
                self.assertBlocked(q.preflight_submit(fixture.raw, fixture.pins,
                                                      lambda: HEAD),
                                   'DUPLICATE_OPTION')

    def test_duplicate_dtype_and_equals_form(self):
        duplicate = VALID_EXTRA.replace('--compute-dtype fp32',
                                        '--compute-dtype fp32 --compute-dtype bf16')
        fixture = make_fixture({'extra': duplicate})
        self.assertBlocked(q.preflight_submit(fixture.raw, fixture.pins,
                                              lambda: HEAD), 'DUPLICATE_OPTION')
        equals = VALID_EXTRA.replace('--compute-dtype fp32',
                                     '--compute-dtype=fp32')
        fixture = make_fixture({'extra': equals})
        self.assertBlocked(q.preflight_submit(fixture.raw, fixture.pins,
                                              lambda: HEAD), 'DTYPE_COUNT_OR_FORM')

    def test_train_args_missing_empty_and_nested(self):
        for extra, code in (
            ('--seed 42', 'TRAIN_ARGS_COUNT'),
            ('--train-args ""', 'TRAIN_ARGS_EMPTY'),
            ('--train-args "--train-args \\"--eval-every 50\\""',
             'OPTION_MALFORMED'),
            ('--train-args "--train-args --eval-every 50 --compute-dtype fp32"',
             'DUPLICATE_OPTION'),
        ):
            with self.subTest(code=code):
                fixture = make_fixture({'extra': extra})
                self.assertBlocked(q.preflight_submit(fixture.raw, fixture.pins,
                                                      lambda: HEAD), code)

    def test_value_allowlist_and_whitespace(self):
        for tokens in (
            ['--checkpoint-out', '/tmp/a b'],
            ['--lr', '0.1;touch'],
            ['--lr', '$(touch)'],
            ['--lr', '0.1|other'],
            ['--lr', '0.1&&other'],
            ['--lr', '`touch`'],
            ['--checkpoint-out', '/tmp/a>b'],
        ):
            with self.subTest(tokens=tokens):
                with self.assertRaises(q.PreflightBlocked) as caught:
                    q.validate_tokens(tokens, 'fixture')
                self.assertIn(caught.exception.code,
                              ('WHITESPACE_VALUE_NOT_ALLOWED',
                               'VALUE_NOT_ALLOWLISTED'))

    def test_shell_value_is_blocked_before_render(self):
        extra = VALID_EXTRA.replace('--eval-every 50',
                                    '--eval-every 50 --lr 0.1;touch')
        fixture = make_fixture({'extra': extra})
        self.assertBlocked(q.preflight_submit(fixture.raw, fixture.pins,
                                              lambda: HEAD),
                           'VALUE_NOT_ALLOWLISTED')


class ProtocolTests(PreflightTest):
    def test_valid_fp32_submit_and_worker_pass(self):
        fixture = make_fixture()
        daemon = daemon_for(fixture)
        fixture = with_pins(fixture, daemon=daemon)
        head_calls = []
        daemon_calls = []
        job_calls = []

        def head():
            head_calls.append(1)
            return HEAD

        def daemon_identity():
            daemon_calls.append(1)
            return daemon

        def claimed_bytes():
            job_calls.append(1)
            return fixture.raw

        submit = q.preflight_submit(fixture.raw, fixture.pins, head)
        worker = q.preflight_worker(fixture.raw, fixture.pins, head,
                                    daemon_identity, claimed_bytes)
        self.assertPass(submit, 'submit')
        self.assertPass(worker, 'worker')
        self.assertEqual(submit['adapter_sha256'], worker['adapter_sha256'])
        self.assertEqual(submit['job_sha256'], worker['job_sha256'])
        self.assertEqual(worker['daemon']['pid'], 12345)
        self.assertEqual(len(head_calls), 4)
        self.assertEqual(len(daemon_calls), 2)
        self.assertEqual(len(job_calls), 2)
        with tempfile.TemporaryDirectory() as td:
            for result in (submit, worker):
                path = q.write_evidence(result, td)
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
                self.assertEqual(json.loads(path.read_text())['verdict'],
                                 'PASS_PREFLIGHT_ONLY')

    def test_valid_bf16_sm80_fixture(self):
        fixture = make_fixture(
            {'gpu': 'L4', 'extra': VALID_EXTRA.replace('fp32', 'bf16')},
            {'train_compute_dtype': 'bf16',
             'train_time_eval_compute_dtype': 'bf16', 'gpu_sm_major': 8})
        self.assertPass(q.preflight_submit(fixture.raw, fixture.pins,
                                           lambda: HEAD), 'submit')

    def test_bf16_sm75_and_invalid_gpu_major(self):
        fixture = make_fixture(
            {'extra': VALID_EXTRA.replace('fp32', 'bf16')},
            {'train_compute_dtype': 'bf16',
             'train_time_eval_compute_dtype': 'bf16', 'gpu_sm_major': 7})
        self.assertBlocked(q.preflight_submit(fixture.raw, fixture.pins,
                                              lambda: HEAD), 'BF16_REQUIRES_SM80')
        for value in (None, True, 7.0, 0, -7):
            with self.subTest(value=value):
                changed = with_protocol(fixture, train_compute_dtype='fp32',
                                        train_time_eval_compute_dtype='fp32',
                                        gpu_sm_major=value)
                self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                                      lambda: HEAD),
                                   'GPU_MAJOR_INVALID')

    def test_dtype_declaration_boundaries(self):
        fixture = make_fixture()
        for changes, code in (
            ({'train_time_eval_compute_dtype': 'bf16'}, 'TRAIN_EVAL_DTYPE_SPLIT'),
            ({'standalone_eval_compute_dtype': 'bf16'},
             'STANDALONE_EVAL_DTYPE_INVALID'),
            ({'train_compute_dtype': 'bf16',
              'train_time_eval_compute_dtype': 'bf16', 'gpu_sm_major': 8},
             'DTYPE_DECLARATION_MISMATCH'),
            ({'interface': 'rawlm-v1'}, 'INTERFACE_NOT_ALLOWED'),
        ):
            with self.subTest(code=code):
                changed = with_protocol(fixture, **changes)
                self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                                      lambda: HEAD), code)

    def test_missing_dtype_flag(self):
        fixture = make_fixture({'extra': '--train-args "--eval-every 50"'})
        self.assertBlocked(q.preflight_submit(fixture.raw, fixture.pins,
                                              lambda: HEAD), 'DTYPE_COUNT_OR_FORM')
        missing_value = make_fixture({
            'extra': '--train-args "--compute-dtype --eval-every 50"'})
        self.assertBlocked(q.preflight_submit(missing_value.raw, missing_value.pins,
                                              lambda: HEAD), 'DTYPE_VALUE_MISSING')

    def test_first_class_runner_dtype_flag_is_not_allowed(self):
        tokens = shlex.split(
            '--gpu T4 --compute-dtype fp32 '
            '--train-args "--compute-dtype fp32"')
        with self.assertRaises(q.PreflightBlocked) as caught:
            q.validate_runner_tokens(tokens)
        self.assertEqual(caught.exception.code, 'RUNNER_DTYPE_NOT_ALLOWED')

    def test_matched_arms(self):
        first = make_fixture()
        second_protocol = dataclasses.replace(first.pins.protocol, arm_id='arm-b')
        matched = make_fixture(matched_protocols=(second_protocol,))
        self.assertPass(q.preflight_submit(matched.raw, matched.pins,
                                           lambda: HEAD), 'submit')
        mismatch = dataclasses.replace(second_protocol, gpu_sm_major=8)
        matched = make_fixture(matched_protocols=(mismatch,))
        self.assertBlocked(q.preflight_submit(matched.raw, matched.pins,
                                              lambda: HEAD), 'MATCHED_ARM_MISMATCH')
        duplicate = make_fixture(matched_protocols=(first.pins.protocol,))
        self.assertBlocked(q.preflight_submit(duplicate.raw, duplicate.pins,
                                              lambda: HEAD), 'DUPLICATE_ARM_ID')


class FileAdapterAndDaemonTests(PreflightTest):
    def test_file_sha_mismatches(self):
        fixture = make_fixture()
        for field, code in (
            ('pool', 'FILE_SHA_MISMATCH'),
            ('runner', 'FILE_SHA_MISMATCH'),
            ('adapter', 'FILE_SHA_MISMATCH'),
            ('protocol_file', 'FILE_SHA_MISMATCH'),
        ):
            with self.subTest(field=field):
                pin = getattr(fixture.pins, field)
                changed = with_pins(fixture, **{
                    field: q.FilePin(pin.path, '0' * 64)})
                self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                                      lambda: HEAD), code)

    def test_job_and_argv_render_sha_mismatches(self):
        fixture = make_fixture()
        changed_raw = job_bytes(dict(fixture.job, desc='changed job bytes'))
        self.assertBlocked(q.preflight_submit(changed_raw, fixture.pins,
                                              lambda: HEAD), 'JOB_SHA_MISMATCH')
        for field, code in (
            ('direct_argv_sha256', 'DIRECT_ARGV_SHA_MISMATCH'),
            ('runner_argv_sha256', 'RUNNER_ARGV_SHA_MISMATCH'),
            ('train_argv_sha256', 'TRAIN_ARGV_SHA_MISMATCH'),
            ('remote_train_argv_sha256', 'REMOTE_TRAIN_SHA_MISMATCH'),
            ('rendered_command_sha256', 'RENDERED_COMMAND_SHA_MISMATCH'),
        ):
            with self.subTest(field=field):
                changed = with_pins(fixture, **{field: '0' * 64})
                self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                                      lambda: HEAD), code)

    def test_adapter_self_mismatch(self):
        fixture = make_fixture()
        with tempfile.TemporaryDirectory() as td:
            adapter = Path(td) / 'different_adapter.py'
            adapter.write_text('# not the executing reviewed module\n')
            changed = with_pins(
                fixture, adapter=q.FilePin(str(adapter), sha(adapter)))
            self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                                  lambda: HEAD),
                               'ADAPTER_SELF_MISMATCH')

    def test_protocol_record_and_file_pin_mismatch(self):
        fixture = make_fixture()
        changed = with_protocol(fixture, record_sha256='0' * 64)
        self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                              lambda: HEAD), 'PROTOCOL_PIN_MISMATCH')

    def test_symlink_rejected(self):
        fixture = make_fixture()
        with tempfile.TemporaryDirectory() as td:
            link = Path(td) / 'runner-link'
            link.symlink_to(fixture.pins.runner.path)
            changed = with_pins(
                fixture, runner=q.FilePin(str(link), fixture.pins.runner.sha256))
            self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                                  lambda: HEAD), 'FILE_TYPE_INVALID')

    def test_head_mismatch_and_change(self):
        fixture = make_fixture()
        self.assertBlocked(q.preflight_submit(fixture.raw, fixture.pins,
                                              lambda: OTHER_HEAD), 'HEAD_MISMATCH')
        values = iter((HEAD, OTHER_HEAD))
        self.assertBlocked(q.preflight_submit(fixture.raw, fixture.pins,
                                              lambda: next(values)), 'HEAD_CHANGED')

    def test_worker_job_record_provider_required_and_change(self):
        fixture = make_fixture()
        daemon = daemon_for(fixture)
        changed = with_pins(fixture, daemon=daemon)
        self.assertBlocked(q.preflight_worker(
            changed.raw, changed.pins, lambda: HEAD, lambda: daemon),
            'JOB_RECORD_PROVIDER_MISSING')
        values = iter((changed.raw, changed.raw + b'\n'))
        self.assertBlocked(q.preflight_worker(
            changed.raw, changed.pins, lambda: HEAD, lambda: daemon,
            lambda: next(values)), 'JOB_CHANGED')

    def test_worker_daemon_missing_mismatch_and_change(self):
        fixture = make_fixture()
        self.assertBlocked(q.preflight_worker(fixture.raw, fixture.pins,
                                              lambda: HEAD, None,
                                              lambda: fixture.raw),
                           'DAEMON_IDENTITY_MISSING')
        daemon = daemon_for(fixture)
        changed = with_pins(fixture, daemon=daemon)
        other = dataclasses.replace(daemon, pid=99999)
        self.assertBlocked(q.preflight_worker(changed.raw, changed.pins,
                                              lambda: HEAD, lambda: other,
                                              lambda: changed.raw),
                           'DAEMON_IDENTITY_MISMATCH')
        values = iter((daemon, other))
        self.assertBlocked(q.preflight_worker(changed.raw, changed.pins,
                                              lambda: HEAD, lambda: next(values),
                                              lambda: changed.raw),
                           'DAEMON_CHANGED')

    def test_daemon_file_pin_mismatch(self):
        fixture = make_fixture()
        daemon = daemon_for(fixture)
        daemon = dataclasses.replace(daemon, pool_sha256='0' * 64)
        changed = with_pins(fixture, daemon=daemon)
        self.assertBlocked(q.preflight_worker(changed.raw, changed.pins,
                                              lambda: HEAD, lambda: daemon,
                                              lambda: changed.raw),
                           'DAEMON_FILE_PIN_MISMATCH')

    def test_file_change_during_render_is_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            pool = temp / 'pool.py'
            pool.write_bytes(POOL_PATH.read_bytes())
            marker = temp / 'rendered-once'
            runner = temp / 'runner.py'
            runner.write_text(f'''import pathlib
class Parser:
    def parse_args(self, argv):
        return types.SimpleNamespace(argv=argv)
def build_parser():
    return Parser()
def validate_args(parser, args):
    return None
def build_run_command(args):
    marker = pathlib.Path({str(marker)!r})
    target = pathlib.Path({str(pool)!r})
    if marker.exists():
        target.write_text("changed during render")
    else:
        marker.write_text("once")
    return "cmake && ./build/train " + " ".join(args.argv)
''')
            runner.write_text('import types\n' + runner.read_text())
            fixture = make_fixture(runner_path=runner, pool_path=pool)
            result = q.preflight_submit(fixture.raw, fixture.pins, lambda: HEAD)
            self.assertBlocked(result)
            self.assertIn(result['reason_code'],
                          ('FILE_SHA_MISMATCH', 'FILE_CHANGED'))

    def test_invalid_runner_adapter(self):
        fixture = make_fixture()
        with tempfile.TemporaryDirectory() as td:
            runner = Path(td) / 'invalid_runner.py'
            runner.write_text('def build_parser():\n    return None\n')
            changed = with_pins(
                fixture, runner=q.FilePin(str(runner), sha(runner)))
            self.assertBlocked(q.preflight_submit(changed.raw, changed.pins,
                                                  lambda: HEAD), 'RUNNER_REJECTED')

    def test_runner_system_exit_is_writable_blocked(self):
        fixture = make_fixture()
        with tempfile.TemporaryDirectory() as td:
            runner = Path(td) / 'exit_runner.py'
            runner.write_text('raise SystemExit(7)\n')
            changed = with_pins(
                fixture, runner=q.FilePin(str(runner), sha(runner)))
            result = q.preflight_submit(changed.raw, changed.pins, lambda: HEAD)
            self.assertBlocked(result, 'RUNNER_IMPORT_INVALID')
            with tempfile.TemporaryDirectory() as evidence_dir:
                path = q.write_evidence(result, evidence_dir)
                self.assertEqual(json.loads(path.read_text())['verdict'], 'BLOCKED')

    def test_stateful_second_render_is_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            marker = temp / 'render-count'
            runner = temp / 'stateful_runner.py'
            runner.write_text(f'''import pathlib
import types
class Parser:
    def parse_args(self, argv):
        return types.SimpleNamespace(argv=argv)
def build_parser():
    return Parser()
def validate_args(parser, args):
    return None
def build_run_command(args):
    marker = pathlib.Path({str(marker)!r})
    count = int(marker.read_text()) if marker.exists() else 0
    marker.write_text(str(count + 1))
    suffix = " --stateful" if count >= 2 else ""
    return "cmake && ./build/train " + " ".join(args.argv) + suffix
''')
            fixture = make_fixture(runner_path=runner)
            self.assertBlocked(q.preflight_submit(fixture.raw, fixture.pins,
                                                  lambda: HEAD),
                               'RENDERED_COMMAND_CHANGED')


class EvidenceTests(PreflightTest):
    def test_oexcl_modes_and_second_write_blocked(self):
        fixture = make_fixture()
        result = q.preflight_submit(fixture.raw, fixture.pins, lambda: HEAD)
        with tempfile.TemporaryDirectory() as td:
            path = q.write_evidence(result, td)
            first = sha(path)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
            with self.assertRaises(q.PreflightBlocked) as caught:
                q.write_evidence(result, td)
            self.assertEqual(caught.exception.code, 'EVIDENCE_WRITE_FAILED')
            self.assertEqual(sha(path), first)

    def test_aggregate_allowlist_and_nested_objects(self):
        value = {
            'schema': q.RESULT_SCHEMA,
            'verdict': 'PASS_PREFLIGHT_ONLY',
            'stage': 'submit',
            'evidence_id': 'cpu01',
            'evidence_valid': True,
            'marks': [],
            'raw_rows': ['secret'],
            'details': {'tokens': ['secret']},
        }
        cleaned = q.sanitize_evidence(value)
        self.assertEqual(cleaned['verdict'], 'BLOCKED')
        self.assertNotIn('raw_rows', cleaned)
        self.assertNotIn('details', cleaned)
        self.assertIn('EVIDENCE_FIELD_NOT_ALLOWED', cleaned['marks'])
        with tempfile.TemporaryDirectory() as td:
            path = q.write_evidence(value, td)
            written = path.read_text()
            self.assertNotIn('secret', written)
            self.assertEqual(json.loads(written)['verdict'], 'BLOCKED')

    def test_nonfinite_values_are_writable_blocked(self):
        for number in (float('nan'), float('inf'), float('-inf')):
            with self.subTest(number=number):
                value = {'verdict': 'PASS_PREFLIGHT_ONLY', 'stage': 'submit',
                         'evidence_id': 'cpu01', 'evidence_valid': True,
                         'marks': [], 'job_sha256': number}
                with tempfile.TemporaryDirectory() as td:
                    path = q.write_evidence(value, td)
                    text = path.read_text()
                    cleaned = json.loads(text)
                    self.assertEqual(cleaned['verdict'], 'BLOCKED')
                    self.assertIn('NONFINITE_EVIDENCE', cleaned['marks'])
                    self.assertIn('EVIDENCE_HASH_INVALID', cleaned['marks'])
                    self.assertIsNone(cleaned['job_sha256'])
                    self.assertNotIn('NaN', text)
                    self.assertNotIn('Infinity', text)

    def test_invalid_marks_verdict_and_evidence_id(self):
        value = {'verdict': 'PASS_PREFLIGHT_ONLY', 'stage': 'submit',
                 'evidence_id': '../unsafe', 'evidence_valid': True,
                 'marks': ['raw secret']}
        with tempfile.TemporaryDirectory() as td:
            path = q.write_evidence(value, td)
            cleaned = json.loads(path.read_text())
            self.assertEqual(cleaned['verdict'], 'BLOCKED')
            self.assertNotIn('raw secret', cleaned['marks'])
            self.assertIn('EVIDENCE_ID_INVALID', cleaned['marks'])
            self.assertNotIn('..', path.name)

    def test_empty_and_non_dict_evidence_is_writable_blocked(self):
        for value in (None, [], 'bad'):
            with self.subTest(value=value):
                with tempfile.TemporaryDirectory() as td:
                    path = q.write_evidence(value, td)
                    self.assertEqual(json.loads(path.read_text())['verdict'],
                                     'BLOCKED')

    def test_incomplete_or_marked_pass_is_blocked(self):
        incomplete = {
            'schema': q.RESULT_SCHEMA, 'verdict': 'PASS_PREFLIGHT_ONLY',
            'stage': 'submit', 'evidence_id': 'cpu01',
            'evidence_valid': True, 'marks': [],
        }
        cleaned = q.sanitize_evidence(incomplete)
        self.assertEqual(cleaned['verdict'], 'BLOCKED')
        self.assertIn('EVIDENCE_MISSING', cleaned['marks'])
        fixture = make_fixture()
        result = q.preflight_submit(fixture.raw, fixture.pins, lambda: HEAD)
        self.assertPass(result, 'submit')
        marked = dict(result, marks=['PRIOR_BLOCK'])
        self.assertEqual(q.sanitize_evidence(marked)['verdict'], 'BLOCKED')
        contradictory = dict(result, reason_code='PRIOR_BLOCK')
        cleaned = q.sanitize_evidence(contradictory)
        self.assertEqual(cleaned['verdict'], 'BLOCKED')
        self.assertEqual(cleaned['reason_code'], 'EVIDENCE_VERDICT_INVALID')

    def test_worker_pass_requires_matching_daemon_evidence(self):
        fixture = make_fixture()
        daemon = daemon_for(fixture)
        fixture = with_pins(fixture, daemon=daemon)
        result = q.preflight_worker(fixture.raw, fixture.pins, lambda: HEAD,
                                    lambda: daemon, lambda: fixture.raw)
        self.assertPass(result, 'worker')
        missing = dict(result)
        del missing['daemon']
        cleaned = q.sanitize_evidence(missing)
        self.assertEqual(cleaned['verdict'], 'BLOCKED')
        self.assertIn('EVIDENCE_MISSING', cleaned['marks'])
        mismatched = json.loads(json.dumps(result))
        mismatched['daemon']['pool_sha256'] = '0' * 64
        cleaned = q.sanitize_evidence(mismatched)
        self.assertEqual(cleaned['verdict'], 'BLOCKED')
        self.assertIn('EVIDENCE_DAEMON_MISMATCH', cleaned['marks'])

    def test_huge_integer_and_circular_evidence_are_writable_blocked(self):
        huge = {'verdict': 'BLOCKED', 'marks': [],
                'job_sha256': 10 ** 10000}
        circular = {'verdict': 'BLOCKED', 'marks': []}
        circular['marks'].append(circular['marks'])
        for value in (huge, circular):
            with self.subTest(value=type(value)):
                with tempfile.TemporaryDirectory() as td:
                    path = q.write_evidence(value, td)
                    cleaned = json.loads(path.read_text())
                    self.assertEqual(cleaned['verdict'], 'BLOCKED')
                    self.assertFalse(cleaned['evidence_valid'])

    def test_symlink_evidence_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            real = Path(td) / 'real'
            real.mkdir()
            link = Path(td) / 'link'
            link.symlink_to(real, target_is_directory=True)
            with self.assertRaises(q.PreflightBlocked) as caught:
                q.write_evidence({}, link)
            self.assertEqual(caught.exception.code, 'EVIDENCE_DIR_INVALID')


class PoolConstructionTests(PreflightTest):
    def test_direct_argv_matches_durable_pool_with_mocked_processes(self):
        fixture = make_fixture()
        with tempfile.TemporaryDirectory() as td:
            pool_dir = Path(td) / 'pool'
            pool_dir.mkdir()
            pool_path = pool_dir / 'pool.py'
            pool_path.write_bytes(POOL_PATH.read_bytes())
            pool = load_module('durable_pool_under_test', pool_path)

            class FakeSubprocess:
                STDOUT = subprocess.STDOUT

                def __init__(self):
                    self.calls = []

                def run(self, argv, **kwargs):
                    self.calls.append((list(argv), kwargs))
                    if argv[0] == 'git':
                        return types.SimpleNamespace(stdout='02a530c\n')
                    if argv[0] == 'flock':
                        return types.SimpleNamespace(returncode=0)
                    raise AssertionError(argv)

            fake = FakeSubprocess()
            original = pool.subprocess
            pool.subprocess = fake
            job = dict(fixture.job)
            try:
                with mock.patch('builtins.print'):
                    pool.run_job(job, 'cpu-fixture')
            finally:
                pool.subprocess = original
            self.assertEqual(len(fake.calls), 2)
            captured = fake.calls[1][0]
            expected = q.build_colab_argv(
                job, shlex.split(job['extra'], posix=True))
            self.assertEqual(captured, expected)
            self.assertEqual(fake.calls[1][1]['cwd'], str(ROOT))


class UnexpectedProcess(BaseException):
    pass


class ProcessGuard:
    def __init__(self):
        self.calls = []
        self.originals = {}

    def _guarded(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        raise UnexpectedProcess(name)

    def install(self):
        targets = [
            (subprocess, ('run', 'Popen', 'call', 'check_call', 'check_output')),
            (os, ('system', 'execv', 'execve', 'execvp', 'execvpe',
                  'spawnl', 'spawnv', 'posix_spawn', 'posix_spawnp',
                  'fork', 'forkpty')),
            (socket, ('socket', 'create_connection', 'getaddrinfo', 'socketpair')),
            (ctypes, ('CDLL', 'PyDLL')),
            (ctypes.cdll, ('LoadLibrary',)),
            (ctypes.pydll, ('LoadLibrary',)),
        ]
        for owner, names in targets:
            for name in names:
                if hasattr(owner, name):
                    self.originals[(owner, name)] = getattr(owner, name)
                    setattr(owner, name,
                            lambda *args, _name=name, **kwargs:
                            self._guarded(_name, *args, **kwargs))

    def restore(self):
        for (owner, name), function in self.originals.items():
            setattr(owner, name, function)


def main():
    guard = ProcessGuard()
    guard.install()
    try:
        result = unittest.main(verbosity=2, exit=False)
    finally:
        guard.restore()
    if guard.calls:
        print('PROCESS_GUARD_FAIL', guard.calls, file=sys.stderr)
        return 99
    print('PROCESS_GUARD_OK calls=0')
    return 0 if result.result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
