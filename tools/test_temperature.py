#!/usr/bin/env python3
"""tools/test_temperature.py — hermetic CPU tests for the global inference
temperature (pod-calib-ts wave v1: --temperature T / --probs-full in
src/infer.cpp + src/temperature.h, forwarded by modal_run.py).

No GPU, no CUDA compiler, no provider, no OD data. Run from the repo root:
    python3 tools/test_temperature.py -v

Covers:
  1. C++ CPU harness (tools/temperature_cpu_test.cpp) built with ASan/UBSan
     when a working toolchain exists: default T=1 bit-identity, known-answer
     scaling vs an independent long-double reference, invalid-T fail-safe,
     degenerate rows, and emission ordering differential-tested against the
     original infer.cpp inline sort.
  2. CLI enforcement end-to-end: the real src/infer.cpp compiled with an
     exit-stub create_model — invalid --temperature tokens exit 2 before any
     data/model work (parse-first fail-closed), valid tokens and the default
     reach model creation, --probs-full parses.
  3. Full inference-loop end-to-end: the real src/infer.cpp compiled with a
     deterministic functional mock Model on synthetic fixtures —
     default-output byte-identity vs the parent infer.cpp (found via git),
     explicit --temperature 1.0 identity, known-answer tempering vs an
     independent Python reference at T above and below 1, official
     sorted/%.4f format preservation, option-indexed full-precision
     --probs-full format, sequential row order, and the --eval-only +
     --temperature OD-arm shape.
  4. modal_run.py forwarding and fail-closed validation: --temperature /
     --probs-full forwarded on infer only, absent by default, never leaked
     into train commands, --probs-full rejected with --eval-only, invalid
     temperature tokens rejected.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


phase1 = load_module('temp_phase1', REPO / 'tasks' / 'phase1' / 'gen.py')
modal_run = load_module('temp_modal', REPO / 'modal_run.py')

T = 64          # synthetic max_seq_len
K_MAX = 8       # synthetic k_max

# Test-only stub: proves how far the real infer main() gets before model
# creation without needing CUDA. Exits 0 with a marker when reached.
CREATE_MODEL_EXIT_STUB = r'''
#include "src/model.h"
#include <cstdio>
#include <cstdlib>
Model* create_model() {
    std::printf("STUB_CREATE_MODEL_REACHED\n");
    std::fflush(stdout);
    std::exit(0);
}
'''

# Functional deterministic mock Model: runs the REAL infer.cpp main() loop
# end-to-end on CPU. eval_probs emits a synthetic readout that Python
# reproduces exactly (double math, float32 store): for row b with valid
# length L and option count K,
#   logit_k = 0.31*k*k - 0.77*k + 0.05*(token_sum % 53) + 0.011*b
#   p_k = softmax(logit)_k over k < K; entries k >= K are exactly 0.
MOCK_MODEL_CPP = r'''
#include "src/model.h"
#include "src/param_init.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class MockModel final : public Model {
public:
    void init(const ModelConfig& cfg, uint64_t seed) override {
        (void)seed;
        config = cfg;
        num_params = param_init::compute_layout(cfg).num_params;
    }

    BatchResult train_batch(const uint16_t*, const int32_t*, const int32_t*,
                            const float*, int, int) override {
        throw std::logic_error("mock: train_batch not supported");
    }

    void eval_probs(const uint16_t* tokens, const int32_t* lens,
                    const int32_t* ks, int batch, int seq_len,
                    float* out_probs) override {
        const int k_max = config.k_max;
        for (int b = 0; b < batch; b++) {
            const int K = ks[b];
            const int L = lens[b];
            long long token_sum = 0;
            for (int t = 0; t < L; t++)
                token_sum += tokens[(size_t)b * (size_t)seq_len + (size_t)t];
            std::vector<double> logits((size_t)K);
            double max_logit = -1e300;
            for (int k = 0; k < K; k++) {
                const double dk = (double)k;
                logits[(size_t)k] = 0.31 * dk * dk - 0.77 * dk
                    + 0.05 * (double)(token_sum % 53) + 0.011 * (double)b;
                if (logits[(size_t)k] > max_logit) max_logit = logits[(size_t)k];
            }
            double z = 0.0;
            for (int k = 0; k < K; k++) {
                logits[(size_t)k] = std::exp(logits[(size_t)k] - max_logit);
                z += logits[(size_t)k];
            }
            for (int k = 0; k < k_max; k++)
                out_probs[(size_t)b * (size_t)k_max + (size_t)k] =
                    k < K ? (float)(logits[(size_t)k] / z) : 0.0f;
        }
    }

    void zero_grad() override { throw std::logic_error("mock: zero_grad"); }
    void step(float) override { throw std::logic_error("mock: step"); }
    void save(const std::string&) const override {
        throw std::logic_error("mock: save");
    }
    void load(const std::string& path) override {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("mock: cannot open " + path);
        std::fseek(f, 0, SEEK_END);
        const long size = std::ftell(f);
        std::fclose(f);
        if (size <= 0) throw std::runtime_error("mock: empty checkpoint " + path);
    }
    std::string device_name() const override { return "cpu-mock"; }
    float peak_memory_mb() const override { return 0.0f; }
};

}  // namespace

Model* create_model() { return new MockModel(); }
'''


def compile_cpp(sources, out: Path, extra=(), sanitizers='prefer'):
    """Build a C++ binary; returns (sanitizers_active, compiler).

    sanitizers='prefer': use ASan/UBSan when a working toolchain exists,
    else fall back to a plain build (some hosts have a broken libasan).
    """
    candidates = []
    if os.environ.get('CXX'):
        candidates.append(os.environ['CXX'])
    candidates += ['clang++', 'g++']
    tried = []
    for cxx in candidates:
        if not shutil.which(cxx):
            continue
        base = [cxx, '-std=c++17', '-O1', '-g', '-I', str(REPO),
                '-I', str(REPO / 'src')]
        base += list(extra)
        base += [str(s) for s in sources] + ['-o', str(out)]
        attempts = []
        if sanitizers != 'never':
            attempts.append(base[:1] + ['-fsanitize=address,undefined',
                                        '-fno-sanitize-recover=all',
                                        '-fno-omit-frame-pointer'] + base[1:])
        if sanitizers != 'require':
            attempts.append(base)
        for command in attempts:
            compiled = subprocess.run(command, capture_output=True, text=True,
                                      timeout=600)
            if compiled.returncode == 0:
                san = any('-fsanitize=address' in c for c in command)
                return san, cxx
            tried.append(f'{cxx} {"san" if "-fsanitize=address" in command else "plain"}: '
                         f'{compiled.stderr.strip()[:160]}')
    raise RuntimeError('no working C++ toolchain: ' + ' | '.join(tried))


def run_binary(argv, cwd=None):
    return subprocess.run(argv, capture_output=True, text=True, timeout=300,
                          cwd=cwd)


def build_fixtures(root: Path):
    """Synthetic vocab/meta/splits. Returns the token-id map used."""
    root.mkdir(parents=True, exist_ok=True)
    vocab = phase1.build_vocab()
    roles = phase1.build_option_roles(vocab, K_MAX)
    meta = {
        'vocab_size': len(vocab),
        'max_seq_len': T,
        'k_max': K_MAX,
        'num_train': 0,
        'num_val': 0,
        'pad_token': vocab['[PAD]'],
        'unk_token': vocab['[UNK]'],
        'cls_token': vocab['[CLS]'],
        'sep_token': vocab['[SEP]'],
        'decide_token': vocab['[DECIDE]'],
        'option_roles': roles,
    }
    (root / 'vocab.json').write_text(json.dumps(vocab))
    (root / 'meta.json').write_text(
        json.dumps(meta, indent=2, sort_keys=True) + '\n')

    kw = roles['option_keyword_ids'][0]
    excluded = ({vocab['[PAD]'], vocab['[UNK]'], vocab['[CLS]'],
                 vocab['[SEP]'], vocab['[DECIDE]'], kw}
                | set(roles['numeric_value_ids'])
                | set(roles['option_number_ids'].values())
                | set(roles['colon_ids']) | set(roles['option_keyword_ids']))
    prose = next(i for i in range(len(vocab)) if i not in excluded)
    prose2 = next(i for i in range(len(vocab))
                 if i not in excluded and i != prose)
    ids = {'cls': vocab['[CLS]'], 'sep': vocab['[SEP]'],
           'decide': vocab['[DECIDE]'], 'pad': vocab['[PAD]'],
           'prose': prose, 'prose2': prose2}

    def row(tokens, k):
        assert len(tokens) <= T
        assert tokens[-1] == ids['decide']
        return (tokens + [ids['pad']] * (T - len(tokens)), len(tokens), k)

    # Standard-mode split 'test' (with soft targets + outcomes): varied K and
    # lengths, every row ends with [DECIDE] at valid_len-1.
    test_rows = [
        row([ids['cls'], prose, prose2, ids['sep'], prose, ids['decide']], 1),
        row([ids['cls'], prose, ids['sep'], prose, prose2, ids['decide']], 2),
        row([ids['cls'], prose2, prose, prose2, ids['sep'], prose, prose,
             ids['decide']], 3),
        row([ids['cls'], prose, ids['sep'], prose2, ids['decide']], 4),
        row([ids['cls'], prose2, ids['sep'], prose, prose2, prose, ids['decide']], 2),
    ]
    # Eval-only split 'odreal' (no target/outcome files): the OD-arm shape.
    od_rows = [
        row([ids['cls'], prose, ids['sep'], prose2, ids['decide']], 2),
        row([ids['cls'], prose2, prose2, ids['sep'], prose, ids['decide']], 3),
        row([ids['cls'], prose, prose, ids['sep'], prose2, prose, ids['decide']], 1),
    ]

    def write_split(split, rows, labeled):
        n = len(rows)
        toks = []
        for tokens, _ln, _k in rows:
            toks.extend(tokens)
        (root / f'{split}_tokens.bin').write_bytes(
            struct.pack(f'<{len(toks)}H', *toks))
        (root / f'{split}_len.bin').write_bytes(
            struct.pack(f'<{n}i', *[r[1] for r in rows]))
        (root / f'{split}_k.bin').write_bytes(
            struct.pack(f'<{n}i', *[r[2] for r in rows]))
        if labeled:
            targets = []
            for _t, _ln, k in rows:
                targets.extend([1.0 / k] * k + [0.0] * (K_MAX - k))
            (root / f'{split}_target.bin').write_bytes(
                struct.pack(f'<{len(targets)}f', *targets))
            (root / f'{split}_outcome.bin').write_bytes(
                struct.pack(f'<{n}i', *([0] * n)))

    write_split('test', test_rows, labeled=True)
    write_split('odreal', od_rows, labeled=False)
    # Dummy checkpoint for the mock model's load() (content irrelevant).
    (root / 'checkpoint.bin').write_bytes(b'mock-checkpoint\n')
    return ids


def read_split(root: Path, split: str):
    """Read back a synthetic split as (tokens[T], len, K) per row."""
    n = (root / f'{split}_len.bin').stat().st_size // 4
    toks = struct.unpack(f'<{n * T}H',
                         (root / f'{split}_tokens.bin').read_bytes())
    lens = struct.unpack(f'<{n}i', (root / f'{split}_len.bin').read_bytes())
    ks = struct.unpack(f'<{n}i', (root / f'{split}_k.bin').read_bytes())
    rows = []
    for i in range(n):
        rows.append((list(toks[i * T:(i + 1) * T]), lens[i], ks[i]))
    return rows


def mock_probs(rows):
    """Independent Python replica of the mock model's eval_probs readout."""
    out = []
    for b, (tokens, L, K) in enumerate(rows):
        token_sum = sum(tokens[:L])
        logits = [0.31 * k * k - 0.77 * k + 0.05 * (token_sum % 53) + 0.011 * b
                  for k in range(K)]
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        z = sum(exps)
        probs = [struct.unpack('<f', struct.pack('<f', e / z))[0] for e in exps]
        out.append(probs + [0.0] * (K_MAX - K))
    return out


def temper(probs, K, T):
    """Independent Python temperature reference: softmax(log(p)/T) in double."""
    logits = [math.log(p) if p > 0 else -math.inf for p in probs[:K]]
    m = max(logits)
    w = [math.exp((x - m) / T) if x > -math.inf else 0.0 for x in logits]
    z = sum(w)
    return [x / z for x in w]


EXAMPLE_RE = re.compile(
    r"example (\d+): K=(\d+) len=(\d+) pred=(\d+)"
    r"(?: target=(\d+) outcome=(\d+))? probs=(.*)")
PROB_RE = re.compile(r"(\d+):([0-9.eE+-]+)")


def parse_examples(stdout: str):
    """Parse infer.cpp per-example lines into dicts."""
    rows = []
    for line in stdout.splitlines():
        m = EXAMPLE_RE.match(line.strip())
        if not m:
            continue
        probs = {}
        for pm in PROB_RE.finditer(m.group(7)):
            probs[int(pm.group(1))] = float(pm.group(2))
        rows.append({
            'idx': int(m.group(1)), 'K': int(m.group(2)),
            'len': int(m.group(3)), 'pred': int(m.group(4)),
            'target': m.group(5), 'outcome': m.group(6),
            'probs': probs, 'raw': m.group(7),
        })
    return rows


def find_parent_infer_cpp() -> str | None:
    """Newest committed src/infer.cpp WITHOUT the temperature feature.

    Works both before and after the feature commit: walks recent history and
    returns the first blob that lacks the --temperature marker.
    """
    try:
        shas = subprocess.run(['git', '-C', str(REPO), 'rev-list', '-n', '15',
                               'HEAD'], capture_output=True, text=True,
                              timeout=30, check=True).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    for sha in shas:
        blob = subprocess.run(['git', '-C', str(REPO), 'show',
                               f'{sha}:src/infer.cpp'],
                              capture_output=True, timeout=30)
        if blob.returncode == 0 and b'--temperature' not in blob.stdout:
            return blob.stdout.decode()
    return None


class CppHarnessTest(unittest.TestCase):
    """Build and run tools/temperature_cpu_test.cpp (ASan/UBSan preferred)."""

    def test_cpp_harness(self):
        with tempfile.TemporaryDirectory(prefix='temp-harness-') as tmp:
            out = Path(tmp) / 'temperature_cpu_test'
            san, cxx = compile_cpp([REPO / 'tools' / 'temperature_cpu_test.cpp'],
                                   out)
            print(f'CPU harness compiler={cxx} sanitizers={san}')
            r = run_binary([str(out)])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn('ALL CHECKS PASSED', r.stdout)


class CliEnforcementTest(unittest.TestCase):
    """Real infer.cpp + exit-stub create_model: argument-layer fail-closed."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='temp-cli-')
        root = Path(cls.tmp.name)
        cls.fix = root / 'fixtures'
        build_fixtures(cls.fix)
        stub = root / 'create_model_stub.cpp'
        stub.write_text(CREATE_MODEL_EXIT_STUB)
        cls.infer = root / 'infer_stub'
        compile_cpp([REPO / 'src' / 'infer.cpp', stub], cls.infer,
                    sanitizers='never')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_infer(self, *argv):
        return run_binary([str(self.infer)] + list(argv))

    def test_invalid_temperature_tokens_exit_2_before_any_data(self):
        # --data points at a nonexistent dir: a parse-first implementation
        # still exits 2 on the temperature error, never reaching meta load.
        for tok in ('0', '-1', '0.0', 'inf', '-inf', 'nan', 'abc', '1e999',
                    '0.5x', '1,5', '0x1p3', ''):
            r = self.run_infer('--data', '/nonexistent-temp-dir',
                               '--temperature', tok)
            self.assertEqual(r.returncode, 2,
                             f'token {tok!r}: {r.stdout}{r.stderr}')
            self.assertNotIn('STUB_CREATE_MODEL_REACHED', r.stdout)
            self.assertNotIn('meta load error', r.stderr)
            self.assertTrue(r.stderr.strip(), f'token {tok!r}: no error message')

    def test_invalid_temperature_message(self):
        r = self.run_infer('--data', '/nonexistent-temp-dir',
                           '--temperature', '-1')
        self.assertIn('--temperature must be finite and > 0', r.stderr)
        r = self.run_infer('--data', '/nonexistent-temp-dir',
                           '--temperature', 'abc')
        self.assertIn('invalid number for --temperature', r.stderr)

    def test_missing_temperature_value_exits_2(self):
        r = self.run_infer('--data', str(self.fix), '--temperature')
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn('missing value for --temperature', r.stderr)

    def test_valid_temperature_tokens_reach_model_creation(self):
        for tok in ('0.5', '2', '1.0', '1e-1', '+.5', '0.25', '1.', '.5'):
            r = self.run_infer('--data', str(self.fix), '--split', 'test',
                               '--num-examples', '0', '--temperature', tok)
            self.assertEqual(r.returncode, 0,
                             f'token {tok!r}: {r.stdout}{r.stderr}')
            self.assertIn('STUB_CREATE_MODEL_REACHED', r.stdout)

    def test_default_and_probs_full_reach_model_creation(self):
        for extra in ([], ['--probs-full'], ['--temperature', '1.0']):
            r = self.run_infer('--data', str(self.fix), '--split', 'test',
                               '--num-examples', '0', *extra)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn('STUB_CREATE_MODEL_REACHED', r.stdout)

    def test_help_documents_new_flags(self):
        r = self.run_infer('--help')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('--temperature', r.stdout)
        self.assertIn('--probs-full', r.stdout)
        # Regression: a bare '%.4f' inside the help printf format string is
        # UB (missing double argument) and prints garbage instead of the
        # literal text; the escaped '%%.4f' must render as '%.4f'.
        self.assertIn('official sorted/%.4f format unchanged', r.stdout)


class EndToEndMockTest(unittest.TestCase):
    """Real infer.cpp main() loop with a deterministic functional mock Model."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='temp-e2e-')
        root = Path(cls.tmp.name)
        cls.fix = root / 'fixtures'
        build_fixtures(cls.fix)
        cls.rows_test = read_split(cls.fix, 'test')
        cls.rows_od = read_split(cls.fix, 'odreal')
        cls.expected_test = mock_probs(cls.rows_test)
        cls.expected_od = mock_probs(cls.rows_od)

        mock = root / 'mock_model.cpp'
        mock.write_text(MOCK_MODEL_CPP)
        cls.infer_new = root / 'infer_new'
        compile_cpp([REPO / 'src' / 'infer.cpp', mock], cls.infer_new,
                    sanitizers='prefer')

        parent_src = find_parent_infer_cpp()
        cls.infer_parent = None
        if parent_src is not None:
            parent = root / 'infer_parent.cpp'
            parent.write_text(parent_src)
            cls.infer_parent = root / 'infer_parent'
            compile_cpp([parent, mock], cls.infer_parent, sanitizers='never')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_new(self, *argv, split='test'):
        return run_binary([str(self.infer_new), '--data', str(self.fix),
                           '--split', split, '--num-examples', '0',
                           '--seq-len', str(T), '--strict-seq-len',
                           *argv], cwd=str(self.fix))

    def test_default_output_byte_identical_to_parent(self):
        if self.infer_parent is None:
            self.skipTest('no pre-temperature parent infer.cpp found in git')
        argv = ['--data', str(self.fix), '--split', 'test', '--num-examples',
                '0', '--seq-len', str(T), '--strict-seq-len']
        new = run_binary([str(self.infer_new)] + argv, cwd=str(self.fix))
        parent = run_binary([str(self.infer_parent)] + argv, cwd=str(self.fix))
        self.assertEqual(new.returncode, 0, new.stdout + new.stderr)
        self.assertEqual(parent.returncode, 0, parent.stdout + parent.stderr)
        self.assertEqual(new.stdout, parent.stdout,
                         'default stdout must be byte-identical to parent')

    def test_explicit_temperature_1_is_byte_identical_to_default(self):
        base = self.run_new()
        explicit = self.run_new('--temperature', '1.0')
        self.assertEqual(base.returncode, 0, base.stdout + base.stderr)
        self.assertEqual(explicit.returncode, 0, explicit.stdout + explicit.stderr)
        self.assertEqual(base.stdout, explicit.stdout)
        self.assertNotIn('temperature:', base.stdout)

    def test_probs_full_option_indexed_full_precision(self):
        r = self.run_new('--probs-full')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('probs_format: option-indexed full-precision', r.stdout)
        self.assertNotIn('temperature:', r.stdout)
        rows = parse_examples(r.stdout)
        self.assertEqual(len(rows), len(self.rows_test))
        for i, (parsed, (_, L, K)) in enumerate(zip(rows, self.rows_test)):
            self.assertEqual(parsed['idx'], i, 'rows must stay in sequential order')
            self.assertEqual(parsed['K'], K)
            self.assertEqual(parsed['len'], L)
            # Option-indexed emission: keys exactly 0..K-1 in order.
            self.assertEqual(sorted(parsed['probs'].keys()), list(range(K)))
            keys_in_order = [int(m.group(1)) for m in
                             PROB_RE.finditer(parsed['raw'])]
            self.assertEqual(keys_in_order, list(range(K)),
                             'emission must be in option-index order')
            # Full precision: values match the mock readout to float32
            # round-trip precision (far tighter than the official %.4f).
            for k in range(K):
                want = self.expected_test[i][k]
                got = parsed['probs'][k]
                self.assertAlmostEqual(got, want, delta=max(1e-9, abs(want) * 1e-6),
                                       msg=f'row {i} k {k}')
            # pred is the argmax of the emitted row.
            argmax = max(range(K), key=lambda k: parsed['probs'][k])
            self.assertEqual(parsed['pred'], argmax)
        # At least one emitted value must carry more than 4 decimal places
        # (proves the full-precision format, not the official %.4f).
        self.assertTrue(any(
            len(m.group(2).split('.')[-1]) > 4
            for row in rows for m in PROB_RE.finditer(row['raw'])
            if '.' in m.group(2)),
            'full-precision emission must exceed %.4f precision')

    def test_known_answer_tempering_above_and_below_1(self):
        base = self.run_new('--probs-full')
        self.assertEqual(base.returncode, 0, base.stdout + base.stderr)
        base_rows = parse_examples(base.stdout)
        for T_val in ('2.0', '0.5', '4.0', '0.25'):
            r = self.run_new('--probs-full', '--temperature', T_val)
            self.assertEqual(r.returncode, 0,
                             f'T={T_val}: {r.stdout}{r.stderr}')
            marker = re.search(r'^temperature: (\S+)', r.stdout, re.M)
            self.assertIsNotNone(marker, f'T={T_val}: no temperature marker')
            self.assertEqual(float(marker.group(1)), float(T_val))
            rows = parse_examples(r.stdout)
            self.assertEqual(len(rows), len(base_rows))
            for i, (parsed, base_parsed) in enumerate(zip(rows, base_rows)):
                K = parsed['K']
                base_probs = [base_parsed['probs'][k] for k in range(K)]
                want = temper(base_probs, K, float(T_val))
                got = [parsed['probs'][k] for k in range(K)]
                for k in range(K):
                    self.assertAlmostEqual(
                        got[k], want[k],
                        delta=max(1e-9, abs(want[k]) * 3e-6),
                        msg=f'T={T_val} row {i} k {k}')
                self.assertAlmostEqual(sum(got), 1.0, delta=2e-6)
                # Argmax invariant under T > 0.
                self.assertEqual(parsed['pred'], base_parsed['pred'])
                # Option-index order preserved under tempering.
                keys_in_order = [int(m.group(1)) for m in
                                 PROB_RE.finditer(parsed['raw'])]
                self.assertEqual(keys_in_order, list(range(K)))

    def test_official_format_preserved_under_temperature(self):
        # Full-precision T=1 base (exact float32 values via %.9g round-trip).
        full = self.run_new('--probs-full')
        self.assertEqual(full.returncode, 0, full.stdout + full.stderr)
        full_rows = parse_examples(full.stdout)
        base = self.run_new()
        self.assertEqual(base.returncode, 0, base.stdout + base.stderr)
        base_rows = parse_examples(base.stdout)
        r = self.run_new('--temperature', '2.0')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        marker = re.search(r'^temperature: (\S+)', r.stdout, re.M)
        self.assertIsNotNone(marker)
        self.assertEqual(float(marker.group(1)), 2.0)
        self.assertNotIn('probs_format:', r.stdout)
        rows = parse_examples(r.stdout)
        self.assertEqual(len(rows), len(base_rows))
        for i, (parsed, base_parsed, full_parsed) in enumerate(
                zip(rows, base_rows, full_rows)):
            K = parsed['K']
            # Official format: every probability rendered with exactly 4
            # decimal places.
            for m in PROB_RE.finditer(parsed['raw']):
                self.assertRegex(m.group(2), r'^\d+\.\d{4}$',
                                 'official emission must stay %.4f')
            # Sorted descending by emitted probability.
            emitted = [float(m.group(2)) for m in PROB_RE.finditer(parsed['raw'])]
            self.assertEqual(emitted, sorted(emitted, reverse=True),
                             'official emission must be sorted descending')
            # Values match the independent Python tempering of the
            # full-precision base, rounded to %.4f.
            base_probs = [full_parsed['probs'][k] for k in range(K)]
            want = temper(base_probs, K, 2.0)
            got_by_pos = parsed['probs']
            for k in range(K):
                self.assertAlmostEqual(got_by_pos[k], want[k], delta=5.5e-5,
                                       msg=f'row {i} k {k}')
            # pred (argmax) unchanged vs the T=1 run.
            self.assertEqual(parsed['pred'], base_parsed['pred'])

    def test_eval_only_temperature_od_arm_shape(self):
        r = self.run_new('--eval-only', '--temperature', '2.0', split='odreal')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('eval_only_mode: predictions_only', r.stdout)
        marker = re.search(r'^temperature: (\S+)', r.stdout, re.M)
        self.assertIsNotNone(marker)
        self.assertEqual(float(marker.group(1)), 2.0)
        rows = parse_examples(r.stdout)
        self.assertEqual(len(rows), len(self.rows_od))
        for i, (parsed, (_, L, K)) in enumerate(zip(rows, self.rows_od)):
            self.assertEqual(parsed['idx'], i)
            self.assertIsNone(parsed['target'])
            self.assertIsNone(parsed['outcome'])
            self.assertEqual(parsed['K'], K)
            self.assertEqual(parsed['len'], L)
            want = temper(self.expected_od[i][:K], K, 2.0)
            for k in range(K):
                self.assertAlmostEqual(parsed['probs'][k], want[k], delta=5.5e-5,
                                       msg=f'row {i} k {k}')
            emitted = [float(m.group(2)) for m in PROB_RE.finditer(parsed['raw'])]
            self.assertEqual(emitted, sorted(emitted, reverse=True))

    def test_invalid_temperature_end_to_end(self):
        r = self.run_new('--temperature', '0')
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        r = self.run_new('--temperature', 'nan')
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)


class RunnerShipListTest(unittest.TestCase):
    """Every quoted include of a shipped source must itself be shipped.

    Regression gate for the 89e3f62b failure: src/temperature.h was added to
    infer.cpp but omitted from the runners' ship lists, so the remote build
    failed with 'temperature.h: No such file or directory' while all local
    CPU builds (which compile from the repo root) passed.
    """

    def _check(self, shipped, label):
        shipped_set = set(shipped)
        missing = []
        for rel in shipped:
            path = REPO / rel
            if not path.exists() or path.suffix not in ('.cpp', '.cu', '.h'):
                continue
            for m in re.finditer(r'#include\s+"([^"]+)"', path.read_text()):
                inc = m.group(1)
                candidates = [path.parent / inc, REPO / inc, REPO / 'src' / inc]
                resolved = next((c for c in candidates if c.exists()), None)
                if resolved is None:
                    continue  # system or generated header
                rel_resolved = resolved.relative_to(REPO).as_posix()
                if rel_resolved not in shipped_set:
                    missing.append(f'{rel} includes {inc} -> {rel_resolved} '
                                   f'not in ship list')
        self.assertEqual(missing, [], f'{label} ship-list gaps: {missing}')

    def test_modal_send_files_cover_quoted_includes(self):
        self.assertIn('src/temperature.h', modal_run.SEND_FILES)
        self._check(modal_run.SEND_FILES, 'modal_run.SEND_FILES')

    def test_colab_file_paths_cover_quoted_includes(self):
        colab_run = load_module('temp_colab', REPO / 'colab_run.py')
        self.assertIn('src/temperature.h', colab_run.FILE_PATHS)
        self._check(colab_run.FILE_PATHS, 'colab_run.FILE_PATHS')


class ModalRunnerForwardingTest(unittest.TestCase):
    """modal_run.py: forwarding, defaults, and fail-closed validation."""

    def setUp(self):
        # Hermetic: build_command must not require a real local checkpoint.
        self._orig_infer_checkpoint = modal_run.infer_checkpoint
        modal_run.infer_checkpoint = lambda args: ('checkpoint.bin', None)

    def tearDown(self):
        modal_run.infer_checkpoint = self._orig_infer_checkpoint

    def modal_args(self, **overrides):
        parser = modal_run.build_parser()
        args = parser.parse_args(
            ['--gpu', 'L4', '--time-budget', '600', '--infer',
             '--split', 'test', '--num-examples', '0', '--seq-len', '64'])
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_infer_forwards_temperature(self):
        cmd = modal_run.build_command(self.modal_args(temperature='0.7'))
        self.assertIn('./build/infer', cmd)
        self.assertIn('--temperature 0.7', cmd)

    def test_infer_temperature_absent_by_default(self):
        cmd = modal_run.build_command(self.modal_args())
        self.assertNotIn('--temperature', cmd)
        self.assertNotIn('--probs-full', cmd)

    def test_infer_forwards_probs_full(self):
        cmd = modal_run.build_command(self.modal_args(probs_full=True))
        self.assertIn('--probs-full', cmd)

    def test_eval_only_with_temperature_is_allowed(self):
        # The OD eval arm shape: --eval-only + --temperature, default format.
        # Backport note (rig/main ecc449c): the source commit's
        # expect_checkpoint_sha256='a' * 64 override only satisfied the newer
        # base's "--eval-only requires --expect-checkpoint-sha256" rule
        # (unrelated commit b1fdebb, intentionally NOT backported). On current
        # main that option does not exist and the override was inert (a setattr
        # no current-main code reads); it is removed so this test does not
        # imply the unlanded checkpoint-identity feature exists. Test intent
        # unchanged: eval-only + temperature is allowed and forwarded.
        args = self.modal_args(eval_only=True, temperature='0.87')
        modal_run.validate_args(modal_run.build_parser(), args)
        cmd = modal_run.build_command(args)
        self.assertIn('--eval-only', cmd)
        self.assertIn('--temperature 0.87', cmd)
        self.assertNotIn('--probs-full', cmd)

    def test_probs_full_rejected_with_eval_only(self):
        # Backport note (rig/main ecc449c): the source commit passed
        # --expect-checkpoint-sha256 here only to satisfy the newer base's
        # "--eval-only requires --expect-checkpoint-sha256" validation
        # (unrelated commit b1fdebb, intentionally NOT backported), so the
        # SystemExit could only come from the --probs-full + --eval-only
        # rejection. Current main has no such option (parse_args would fail
        # with "unrecognized arguments" OUTSIDE the assertRaises block) and no
        # such eval-only requirement, so the flag is dropped. Test intent
        # preserved exactly: parse_args now succeeds on current main and the
        # asserted SystemExit must come from validate_args rejecting
        # --probs-full with --eval-only; without that backported check the
        # test would fail, not pass. No checkpoint-identity check is weakened
        # or deleted (current main has none; none is added).
        parser = modal_run.build_parser()
        args = parser.parse_args(
            ['--gpu', 'L4', '--time-budget', '600', '--infer', '--eval-only',
             '--probs-full'])
        with self.assertRaises(SystemExit):
            modal_run.validate_args(parser, args)

    def test_temperature_rejected_without_infer(self):
        parser = modal_run.build_parser()
        args = parser.parse_args(['--gpu', 'L4', '--time-budget', '600',
                                  '--max-steps', '50', '--temperature', '0.7'])
        with self.assertRaises(SystemExit):
            modal_run.validate_args(parser, args)

    def test_probs_full_rejected_without_infer(self):
        parser = modal_run.build_parser()
        args = parser.parse_args(['--gpu', 'L4', '--time-budget', '600',
                                  '--max-steps', '50', '--probs-full'])
        with self.assertRaises(SystemExit):
            modal_run.validate_args(parser, args)

    def test_invalid_temperature_tokens_rejected(self):
        for tok in ('0', '-1', '0.0', 'inf', '-inf', 'nan', 'abc', '1e999',
                    '0.5x', '1,5', '0x1p3', ' 0.5', '0.5;rm', ''):
            parser = modal_run.build_parser()
            # Rejection may happen at parse time (argparse) or in
            # validate_args; both are fail-closed with exit code 2.
            with self.assertRaises(SystemExit, msg=f'token {tok!r}'):
                args = parser.parse_args(
                    ['--gpu', 'L4', '--time-budget', '600', '--infer',
                     '--temperature', tok])
                modal_run.validate_args(parser, args)

    def test_valid_temperature_tokens_accepted(self):
        for tok in ('0.7', '2', '1.0', '1e-1', '+.5', '0.25', '1.'):
            parser = modal_run.build_parser()
            args = parser.parse_args(
                ['--gpu', 'L4', '--time-budget', '600', '--infer',
                 '--temperature', tok])
            modal_run.validate_args(parser, args)  # must not raise

    def test_train_command_never_contains_flags(self):
        # Defense in depth: even if validation were bypassed, the flags are
        # only rendered in the infer branch.
        cmd = modal_run.build_command(
            self.modal_args(infer=False, max_steps=50, temperature='0.7',
                            probs_full=True))
        self.assertIn('./build/train', cmd)
        self.assertNotIn('--temperature', cmd)
        self.assertNotIn('--probs-full', cmd)


if __name__ == '__main__':
    unittest.main()
