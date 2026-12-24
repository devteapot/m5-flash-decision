"""Synthetic-only tests for expanded vocab, P1, verbatim spans, and strict T.

No OpenDecisions rows, generated OD vocabularies, or row-level artifacts are
used. Real-data producers must keep counts/vocabs/binaries in ignored storage.
"""

from __future__ import annotations

from collections import Counter
import copy
import hashlib
import importlib.util
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
import format as format_module  # noqa: E402
from format import (  # noqa: E402
    CLS_ID, DECIDE_ID, OPTION_ROLE_TOKENS, PAD_ID, SEP_ID, SPECIAL_TOKENS,
    UINT16_VOCAB_MAX, UNK_ID, a1_option_spans, build_metadata,
    build_option_roles, build_split, build_vocab, complete_option_roles_vocab,
    expand_vocab, format_a1_tokens, format_a1_tokens_stats,
    load_token_counts_json, load_vocab_json, options, state_text, tokenize,
    validate_metadata, validate_verbatim_option_lines, vocab_coverage_report,
)
from test_format import FORMAT_PY, REPO, make_synthetic_item, write_items  # noqa: E402

OPTION_HARNESS = Path(__file__).with_name("option_roles_cpu_test.cpp")
SEQ_HARNESS = Path(__file__).with_name("seq_len_cpu_test.cpp")
CHECKPOINT_HARNESS = Path(__file__).with_name("checkpoint_cpu_test.cpp")


def run_format(items_path: Path, out: Path, *args) -> subprocess.CompletedProcess:
    command = [sys.executable, str(FORMAT_PY), "--items", str(items_path),
               "--out", str(out), "--split", "val", *(str(arg) for arg in args)]
    return subprocess.run(command, capture_output=True, text=True, timeout=90)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def synthetic_choice(item_id: str, state: str, criteria: dict,
                     instructions: str = "Keep these instructions exactly") -> dict:
    return {
        "id": item_id,
        "state": state,
        "question": {
            "type": "choice",
            "instructions": instructions,
            "criteria": criteria,
        },
        "labels": list(criteria),
        "expected": next(iter(criteria)),
        "tier": "synthetic",
    }


def synthetic_counts(items: list[dict]) -> Counter:
    counts = Counter()
    for item in items:
        texts = [state_text(item["state"]),
                 str(item["question"]["instructions"])]
        texts.extend(opt["description"] for opt in options(item["question"]))
        for text in texts:
            counts.update(tokenize(text))
    return counts


def rank_tokens(counts: dict, supplied: dict) -> list[str]:
    return [token for token, _ in sorted(
        ((token, count) for token, count in counts.items() if token not in supplied),
        key=lambda item: (
            -item[1],
            hashlib.blake2b(item[0].encode("utf-8"), digest_size=16).hexdigest(),
            item[0],
        ),
    )]


class OutputMixin:
    def assert_no_outputs(self, out: Path):
        files = list(out.iterdir()) if out.exists() else []
        self.assertEqual(files, [])


class TestExpandedVocab(unittest.TestCase, OutputMixin):
    def setUp(self):
        self.base = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
        self.base["existing"] = 5
        self.counts = {
            "zzalpha": 5, "zzbeta": 5, "zzgamma": 2,
            "existing": 99, "[SEP]": 7, "zzdelta": 1,
        }

    def test_preserve_ids_rank_and_shuffle_independence(self):
        target = len(self.base) + 3
        expanded = expand_vocab(self.base, self.counts, target)
        expected = rank_tokens(self.counts, self.base)[:3]
        self.assertEqual([token for token in expanded if token not in self.base], expected)
        for token, token_id in self.base.items():
            self.assertEqual(expanded[token], token_id)
        self.assertEqual(expanded["[SEP]"], SEP_ID)
        self.assertEqual(sorted(expanded.values()), list(range(target)))
        shuffled = dict(reversed(list(self.counts.items())))
        self.assertEqual(list(expand_vocab(self.base, shuffled, target).items()),
                         list(expanded.items()))

    def test_target_bounds_and_candidate_exhaustion(self):
        for target in (len(self.base) - 1, UINT16_VOCAB_MAX + 1, True, 1.5):
            with self.subTest(target=target), self.assertRaises(ValueError):
                expand_vocab(self.base, self.counts, target)
        expanded = expand_vocab(self.base, self.counts, UINT16_VOCAB_MAX)
        self.assertLess(len(expanded), UINT16_VOCAB_MAX)
        self.assertEqual(len(expanded), len(self.base) + 4)

    def test_exact_uint16_boundary_and_role_cap_fail_closed(self):
        base = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
        counts = {f"t{index}": 1 for index in range(UINT16_VOCAB_MAX - len(base))}
        expanded = expand_vocab(base, counts, UINT16_VOCAB_MAX)
        self.assertEqual(len(expanded), UINT16_VOCAB_MAX)
        self.assertEqual(max(expanded.values()), UINT16_VOCAB_MAX - 1)
        with self.assertRaisesRegex(ValueError, "no uint16 ID"):
            complete_option_roles_vocab(expanded)

    def test_counts_validation_and_manifest_provenance(self):
        for counts in ({"two words": 1}, {"alpha": 0}, {"alpha": -1},
                       {"alpha": True}, {"alpha": 1.5}):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                expand_vocab(self.base, counts, len(self.base) + 1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "counts.json"
            write_json(manifest, {
                "schema": "od-token-counts-v1",
                "source_data_sha256": "a" * 64,
                "source_rows": 2,
                "counts": {"alpha": 1},
            })
            counts, provenance = load_token_counts_json(manifest)
            self.assertEqual(counts, {"alpha": 1})
            self.assertEqual(provenance["source_rows"], 2)
            self.assertEqual(provenance["source_data_sha256"], "a" * 64)
            duplicate = root / "duplicate.json"
            duplicate.write_text('{"alpha":1,"alpha":2}')
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                load_token_counts_json(duplicate)
            unknown = root / "unknown.json"
            write_json(unknown, {
                "schema": "od-token-counts-v1", "counts": {}, "unexpected": 1,
            })
            with self.assertRaisesRegex(ValueError, "unknown fields"):
                load_token_counts_json(unknown)

    def test_coverage_report_is_aggregate_only(self):
        expanded = expand_vocab(self.base, self.counts, len(self.base) + 1)
        report = vocab_coverage_report(self.counts, expanded)
        total = sum(self.counts.values())
        covered = sum(count for token, count in self.counts.items() if token in expanded)
        self.assertEqual(report["token_occurrences"], total)
        self.assertEqual(report["covered_occurrences"], covered)
        self.assertEqual(report["oov_occurrences"], total - covered)
        serialized = json.dumps(report, sort_keys=True)
        for token in self.counts:
            if token != "[SEP]":
                self.assertNotIn(token, serialized)


class TestP1Truncation(unittest.TestCase):
    def setUp(self):
        self.item = synthetic_choice(
            "synthetic-p1",
            "alpha beta gamma delta epsilon zeta eta theta",
            {"A:1": "First OPTION 2 : value", "b": "Second, verbatim!"},
        )
        self.vocab = build_vocab([self.item], include_option_roles=True)
        self.full_ids, self.full_len = format_a1_tokens(self.item, self.vocab, 512)
        self.state_len = len(tokenize(state_text(self.item["state"])))
        self.nonstate = self.full_len - self.state_len
        self.first_sep = self.full_ids.index(SEP_ID)

    def test_prefix_preservation_stats_and_noop(self):
        target = self.nonstate + 3
        ids, valid_len, stats = format_a1_tokens_stats(
            self.item, self.vocab, target, truncate_state=True)
        expected = ([CLS_ID] + self.full_ids[1:4]
                    + self.full_ids[self.first_sep:self.full_len])
        self.assertEqual(ids[:valid_len], expected)
        self.assertEqual(valid_len, target)
        self.assertEqual(ids[valid_len - 1], DECIDE_ID)
        self.assertEqual(stats["state_tokens_kept"], 3)
        self.assertEqual(stats["state_tokens_dropped"], self.state_len - 3)
        self.assertEqual(stats["original_len"], self.full_len)
        self.assertTrue(validate_verbatim_option_lines(
            self.item, self.vocab, ids, valid_len, truncate_state=True))
        with self.assertRaises(ValueError):
            validate_verbatim_option_lines(self.item, self.vocab, ids, valid_len)
        with self.assertRaises(ValueError):
            format_a1_tokens(self.item, self.vocab, target)

        noop_ids, noop_len, noop_stats = format_a1_tokens_stats(
            self.item, self.vocab, 512, truncate_state=True)
        self.assertEqual((noop_ids, noop_len), (self.full_ids, self.full_len))
        self.assertFalse(noop_stats["truncated"])

    def test_zero_state_budget_and_infeasible_row(self):
        ids, valid_len, stats = format_a1_tokens_stats(
            self.item, self.vocab, self.nonstate, truncate_state=True)
        self.assertEqual(valid_len, self.nonstate)
        self.assertEqual(stats["state_tokens_kept"], 0)
        self.assertEqual(stats["state_tokens_dropped"], self.state_len)
        self.assertEqual(ids[:valid_len],
                         [CLS_ID] + self.full_ids[self.first_sep:self.full_len])
        with self.assertRaisesRegex(ValueError, "P1 infeasible"):
            format_a1_tokens(self.item, self.vocab, self.nonstate - 1,
                             truncate_state=True)

    def test_drop_count_matches_independent_census_simulation(self):
        item = synthetic_choice(
            "synthetic-census-crosscheck",
            " ".join(f"w{index}" for index in range(400)),
            {"x": "gamma"}, "beta",
        )
        vocab = build_vocab([item], include_option_roles=True)
        full_len = format_a1_tokens(item, vocab, 1024)[1]
        self.assertGreater(full_len, 256)
        spec = importlib.util.spec_from_file_location(
            "od_measure_crosscheck", REPO / "evals" / "od-measure" / "measure.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        measured = module.cmd_measure(SimpleNamespace(current_vocab=None), rows=[item])
        p1 = measured["M7_truncation_policy_P1"]["256"]
        self.assertEqual(p1["rows_needing_state_truncation"], 1)
        self.assertEqual(p1["infeasible_rows_nonstate_over_T"], 0)
        self.assertEqual(p1["mean_state_tokens_dropped"], full_len - 256)
        _, valid_len, stats = format_a1_tokens_stats(
            item, vocab, 256, truncate_state=True)
        self.assertEqual(valid_len, 256)
        self.assertEqual(stats["state_tokens_dropped"], full_len - 256)

    def test_split_report_binary_invariants_and_tamper_rejection(self):
        target = self.nonstate + 3
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            meta = build_split([self.item], self.vocab, target, "val", out,
                               validate_k_bounds=True, p1_truncation=True,
                               emit_format_report=True)
            report = meta.pop("format_report")
            self.assertEqual(report["rows_truncated"], 1)
            self.assertEqual(report["state_tokens_dropped"], self.state_len - 3)
            self.assertEqual(report["max_original_len"], self.full_len)
            self.assertEqual(report["verbatim_option_spans"], 2)
            self.assertTrue(validate_metadata(build_metadata(meta, self.vocab), self.vocab))
            lens = struct.unpack("<i", (out / "val_len.bin").read_bytes())
            tokens = struct.unpack(f"<{target}H", (out / "val_tokens.bin").read_bytes())
            self.assertEqual(lens[0], target)
            self.assertEqual(tokens[target - 1], DECIDE_ID)
            serialized = json.dumps(report, sort_keys=True)
            self.assertNotIn(self.item["id"], serialized)
            self.assertNotIn(state_text(self.item["state"]), serialized)
            for opt in options(self.item["question"]):
                self.assertNotIn(opt["description"], serialized)

        ids, valid_len, _ = format_a1_tokens_stats(
            self.item, self.vocab, target, truncate_state=True)
        tampered = list(ids)
        tampered[valid_len - 2] = (tampered[valid_len - 2] + 1) % len(self.vocab)
        with self.assertRaises(ValueError):
            validate_verbatim_option_lines(
                self.item, self.vocab, tampered, valid_len, truncate_state=True)
        tampered = list(ids)
        tampered[valid_len - 1] = PAD_ID
        with self.assertRaises(ValueError):
            validate_verbatim_option_lines(
                self.item, self.vocab, tampered, valid_len, truncate_state=True)
        ids, valid_len, _ = format_a1_tokens_stats(self.item, self.vocab, 512)
        ids[valid_len] = UNK_ID
        with self.assertRaises(ValueError):
            validate_verbatim_option_lines(self.item, self.vocab, ids, valid_len)


class TestVerbatimOptionRoles(unittest.TestCase):
    def test_complex_ids_empty_id_and_numeric_score_id(self):
        item = synthetic_choice(
            "synthetic-verbatim-ids", "ordinary state",
            {"a:b": "Value one", "": "", "0": "Zero option 1 : 9"},
        )
        vocab = build_vocab([item], include_option_roles=True)
        ids, valid_len = format_a1_tokens(item, vocab, 512)
        roles = build_option_roles(vocab)
        spans = a1_option_spans(item, ids, valid_len, vocab, roles)
        self.assertEqual(len(spans), 3)
        for span, opt in zip(spans, options(item["question"])):
            prefix = f"{opt['id']}: "
            text = opt["description"][len(prefix):]
            id_start, id_end = span["id_span"]
            description_start, description_end = span["description_span"]
            self.assertEqual(ids[id_start:id_end],
                             [vocab.get(t, UNK_ID) for t in tokenize(str(opt["id"]))])
            self.assertEqual(ids[description_start:description_end],
                             [vocab.get(t, UNK_ID) for t in tokenize(text)])
            self.assertEqual(span["id_sha256"],
                             hashlib.sha256(str(opt["id"]).encode()).hexdigest())
            self.assertEqual(span["description_sha256"],
                             hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(spans[1]["id_span"][0], spans[1]["id_span"][1])
        zero_id = vocab["0"]
        self.assertIn(zero_id, roles["numeric_value_ids"])
        zero_start, zero_end = spans[2]["id_span"]
        self.assertEqual(ids[zero_start:zero_end], [zero_id])
        self.assertGreater(spans[2]["description_span"][0], zero_end)

    def test_noul_defaults_and_bare_list_keep_exact_spans(self):
        noul = {
            "id": "synthetic-noul-default", "state": "state",
            "question": {"type": "noul", "instructions": "decide", "criteria": {}},
            "labels": ["no", "yes"], "expected": "yes",
        }
        bare = synthetic_choice("synthetic-bare", "state", {"A": "A", "B": "B"})
        bare["question"]["criteria"] = ["A", "B"]
        bare["labels"] = ["A", "B"]
        for item in (noul, bare):
            with self.subTest(item=item["id"]):
                vocab = build_vocab([item], include_option_roles=True)
                ids, valid_len = format_a1_tokens(item, vocab, 512)
                spans = a1_option_spans(
                    item, ids, valid_len, vocab, build_option_roles(vocab))
                self.assertEqual(len(spans), len(options(item["question"])))
                self.assertTrue(validate_verbatim_option_lines(item, vocab, ids, valid_len))
        self.assertEqual(noul["labels"], ["no", "yes"])
        self.assertEqual(options(noul["question"])[0]["description"],
                         "true: The proposition is true.")

    def test_option_prose_is_post_sep_and_tamper_fails(self):
        item = synthetic_choice(
            "synthetic-post-sep", "ordinary state", {"x": "option 1 : 9"}, "pick")
        vocab = build_vocab([item], include_option_roles=True)
        ids, valid_len = format_a1_tokens(item, vocab, 512)
        roles = build_option_roles(vocab)
        spans = a1_option_spans(item, ids, valid_len, vocab, roles)
        first_sep = ids.index(SEP_ID)
        self.assertGreater(spans[0]["line_span"][0], first_sep)
        tampered = list(ids)
        start, end = spans[0]["description_span"]
        tampered[start] = (tampered[start] + 1) % len(vocab)
        with self.assertRaises(ValueError):
            a1_option_spans(item, tampered, valid_len, vocab, roles)


class TestExpandedCli(unittest.TestCase, OutputMixin):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="od-expanded-cli-")
        self.root = Path(self._tmp.name)
        self.items = [make_synthetic_item("choice", "cli-a"),
                      make_synthetic_item("noul", "cli-b")]
        self.items_path = self.root / "items.jsonl"
        write_items(self.items_path, self.items)
        self.counts = dict(synthetic_counts(self.items))

    def tearDown(self):
        self._tmp.cleanup()

    def write_counts(self, name="counts.json", extra=None, structured=True):
        counts = dict(self.counts)
        counts.update(extra or {})
        path = self.root / name
        if structured:
            write_json(path, {
                "schema": "od-token-counts-v1",
                "source_data_sha256": hashlib.sha256(
                    self.items_path.read_bytes()).hexdigest(),
                "source_rows": len(self.items),
                "counts": counts,
            })
        else:
            write_json(path, counts)
        return path

    def test_composition_determinism_report_and_metadata(self):
        counts_path = self.write_counts()
        stats = [format_a1_tokens_stats(
            item, build_vocab(self.items, include_option_roles=True), 4096)[2]
            for item in self.items]
        target_t = max(stat["nonstate_len"] for stat in stats)
        self.assertTrue(any(stat["original_len"] > target_t for stat in stats))
        target_v = len(SPECIAL_TOKENS) + len(self.counts)
        outputs = []
        for name in ("out1", "out2"):
            out = self.root / name
            result = run_format(
                self.items_path, out, "--emit-option-roles",
                "--expand-counts", counts_path, "--vocab-target", target_v,
                "--require-full-coverage", "--p1-truncate", "--max-seq-len", target_t)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            outputs.append(out)
        filenames = sorted(path.name for path in outputs[0].iterdir())
        self.assertEqual(filenames, sorted(path.name for path in outputs[1].iterdir()))
        for name in filenames:
            self.assertEqual((outputs[0] / name).read_bytes(),
                             (outputs[1] / name).read_bytes(), name)
        out = outputs[0]
        vocab = load_vocab_json(out / "vocab.json")
        meta = json.loads((out / "meta.json").read_text())
        self.assertTrue(validate_metadata(meta, vocab))
        report = json.loads((out / "format_report.json").read_text())
        self.assertEqual(report["expanded_vocab_sha256"],
                         hashlib.sha256((out / "vocab.json").read_bytes()).hexdigest())
        self.assertEqual(report["expanded_vocab_size"], len(vocab))
        self.assertEqual(report["append_count"], len(vocab) - len(SPECIAL_TOKENS))
        self.assertEqual(report["coverage"]["oov_unique_tokens"], 0)
        self.assertGreaterEqual(report["split"]["rows_truncated"], 1)
        self.assertEqual(report["split"]["infeasible_rows"], 0)
        self.assertEqual(report["source_rows"], len(self.items))
        serialized = json.dumps(report, sort_keys=True)
        for item in self.items:
            self.assertNotIn(item["id"], serialized)
            self.assertNotIn(state_text(item["state"]), serialized)
            for opt in options(item["question"]):
                self.assertNotIn(opt["description"], serialized)

    def test_supplied_vocab_bytes_and_ids_are_preserved(self):
        supplied = build_vocab(self.items, include_option_roles=False)
        vocab_path = self.root / "supplied.json"
        vocab_path.write_text(json.dumps(supplied, indent=3))
        before = vocab_path.read_bytes()
        counts_path = self.write_counts(extra={"zznewtoken": 4})
        out = self.root / "supplied-out"
        result = run_format(
            self.items_path, out, "--emit-option-roles", "--vocab", vocab_path,
            "--expand-counts", counts_path, "--vocab-target", len(supplied) + 1,
            "--require-full-coverage", "--max-seq-len", 512)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(vocab_path.read_bytes(), before)
        emitted = load_vocab_json(out / "vocab.json")
        for token, token_id in supplied.items():
            self.assertEqual(emitted[token], token_id)
        report = json.loads((out / "format_report.json").read_text())
        self.assertEqual(report["base_vocab_sha256"], hashlib.sha256(before).hexdigest())
        self.assertEqual(report["expanded_vocab_sha256"],
                         hashlib.sha256((out / "vocab.json").read_bytes()).hexdigest())

    def test_full_coverage_and_infeasible_fail_before_output(self):
        counts_path = self.write_counts(extra={"zzuncovered": 99})
        out = self.root / "oov-out"
        result = run_format(
            self.items_path, out, "--emit-option-roles",
            "--expand-counts", counts_path, "--vocab-target", len(SPECIAL_TOKENS),
            "--require-full-coverage", "--max-seq-len", 512)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("full-coverage", result.stderr)
        self.assert_no_outputs(out)

        out = self.root / "infeasible-out"
        result = run_format(self.items_path, out, "--emit-option-roles",
                            "--p1-truncate", "--max-seq-len", 1)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("P1 infeasible", result.stderr)
        self.assert_no_outputs(out)

    def test_invalid_flag_combinations(self):
        counts_path = self.write_counts(structured=False)
        cases = [
            ("--expand-counts", counts_path, "--vocab-target", 20),
            ("--emit-option-roles", "--vocab-target", 20),
            ("--emit-option-roles", "--require-full-coverage"),
        ]
        for index, args in enumerate(cases):
            with self.subTest(args=args):
                out = self.root / f"bad-flags-{index}"
                result = run_format(self.items_path, out, *args)
                self.assertEqual(result.returncode, 2)
                self.assert_no_outputs(out)


@unittest.skipUnless(shutil.which("g++"), "g++ not available")
class TestSeqLenCpp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._build_tmp = tempfile.TemporaryDirectory(prefix="od-seq-cpp-build-")
        cls.build = Path(cls._build_tmp.name)
        cls.seq_binary = cls.build / "seq_len_cpu_test"
        cls.option_binary = cls.build / "option_roles_cpu_test"
        cls.checkpoint_binary = cls.build / "checkpoint_cpu_test"
        cls.infer_binary = cls.build / "infer_strict_test"
        cls.infer_eval_binary = cls.build / "infer_eval_only_test"
        cls.train_binary = cls.build / "train_strict_test"
        for source, output in ((SEQ_HARNESS, cls.seq_binary),
                               (OPTION_HARNESS, cls.option_binary),
                               (CHECKPOINT_HARNESS, cls.checkpoint_binary)):
            result = subprocess.run(
                [shutil.which("g++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                 "-I", str(REPO), str(source), "-o", str(output)],
                capture_output=True, text=True, timeout=180)
            if result.returncode != 0:
                raise RuntimeError(result.stdout + result.stderr)
        driver = cls.build / "infer_driver.cpp"
        driver.write_text(
            '#include "src/infer.cpp"\n'
            'Model* create_model() {\n'
            '    std::fprintf(stderr, "CREATE_MODEL_CALLED\\n");\n'
            '    return nullptr;\n'
            '}\n')
        result = subprocess.run(
            [shutil.which("g++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-I", str(REPO), str(driver), "-o", str(cls.infer_binary)],
            capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            raise RuntimeError(result.stdout + result.stderr)
        eval_driver = cls.build / "infer_eval_driver.cpp"
        eval_driver.write_text(r'''#include "src/infer.cpp"
class FakeModel final : public Model {
public:
    void init(const ModelConfig& cfg, uint64_t) override {
        config = cfg;
        num_params = param_init::compute_layout(cfg).num_params;
    }
    BatchResult train_batch(const uint16_t*, const int32_t*, const int32_t*,
                            const float*, int, int) override { return {}; }
    void eval_probs(const uint16_t*, const int32_t*, const int32_t* ks,
                    int batch, int, float* out) override {
        for (int b = 0; b < batch; b++)
            for (int k = 0; k < config.k_max; k++)
                out[b * config.k_max + k] = k < ks[b] ? 1.0f / ks[b] : 0.0f;
    }
    void zero_grad() override {}
    void step(float) override {}
    void save(const std::string&) const override {}
    // Checkpoint codec tests are separate; this driver isolates split semantics.
    void load(const std::string&) override {}
    std::string device_name() const override { return "cpu-stub"; }
    float peak_memory_mb() const override { return 0.0f; }
};
Model* create_model() { return new FakeModel(); }
''')
        result = subprocess.run(
            [shutil.which("g++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-I", str(REPO), str(eval_driver), "-o", str(cls.infer_eval_binary)],
            capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            raise RuntimeError(result.stdout + result.stderr)
        train_driver = cls.build / "train_driver.cpp"
        train_driver.write_text(
            '#include "src/train.cpp"\n'
            'Model* create_model() {\n'
            '    std::fprintf(stderr, "CREATE_MODEL_CALLED\\n");\n'
            '    return nullptr;\n'
            '}\n')
        result = subprocess.run(
            [shutil.which("g++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-I", str(REPO), str(train_driver), "-o", str(cls.train_binary)],
            capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            raise RuntimeError(result.stdout + result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls._build_tmp.cleanup()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="od-seq-cpp-")
        self.root = Path(self._tmp.name)
        self.item = synthetic_choice("synthetic-cpp", "alpha beta gamma",
                                     {"x": "delta", "y": "epsilon"}, "choose")
        self.items_path = self.root / "items.jsonl"
        write_items(self.items_path, [self.item])
        self.fixture = self.root / "fixture"
        result = run_format(self.items_path, self.fixture, "--emit-option-roles",
                            "--max-seq-len", 64)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def tearDown(self):
        self._tmp.cleanup()

    def run_binary(self, binary, *args):
        return subprocess.run([str(binary), *(str(arg) for arg in args)],
                              capture_output=True, text=True, timeout=90)

    def copy_fixture(self, name):
        target = self.root / name
        shutil.copytree(self.fixture, target)
        return target

    def make_train_fixture(self, name="train-cal-fixture", cal_width=64):
        long_item = synthetic_choice(
            "synthetic-cal-long", " ".join(f"w{index}" for index in range(100)),
            {"x": "delta", "y": "epsilon"}, "choose")
        vocab = build_vocab([self.item, long_item], include_option_roles=True)
        short_len = format_a1_tokens(self.item, vocab, 64)[1]
        self.assertLess(short_len, 32)
        out = self.root / name
        for split, item, width in (("train", self.item, 64),
                                   ("val", self.item, 64),
                                   ("cal", long_item, cal_width)):
            build_split([item], vocab, width, split, out,
                        validate_k_bounds=True, p1_truncation=True)
        if cal_width == 64:
            self.assertEqual(format_a1_tokens(
                long_item, vocab, 64, truncate_state=True)[1], 64)
        meta = build_metadata({"max_seq_len": 64}, vocab)
        (out / "vocab.json").write_bytes(format_module._vocab_json_bytes(vocab))
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        return out

    def test_seq_len_helper_self_test(self):
        result = self.run_binary(self.seq_binary)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("SEQ_LEN_CPU_OK", result.stdout)

    def test_checkpoint_codec_self_test(self):
        result = self.run_binary(self.checkpoint_binary, "self-test")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("CHECKPOINT_CPU_OK", result.stdout)

    def test_expanded_role_checkpoint_contract(self):
        # Synthetic preserve-append-shaped vocab: existing role IDs stay fixed,
        # content is appended contiguously, and numeric IDs cross mask words.
        vocab = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
        for token in ("option", ":", *(str(k) for k in range(1, 9))):
            vocab[token] = len(vocab)
        for token_id in range(len(vocab), 130):
            token = (str(token_id) if token_id in {63, 64, 118, 119}
                     else f"filler{token_id}")
            vocab[token] = token_id
        self.assertEqual(len(vocab), 130)
        roles = build_option_roles(vocab)
        numeric_ids = set(roles["numeric_value_ids"])
        self.assertTrue({63, 64, 118, 119}.issubset(numeric_ids))
        # Header/value overlap is intentional and span-scoped, not disjointness.
        self.assertTrue(set(roles["option_number_ids"].values()).issubset(numeric_ids))

        meta = build_metadata({"max_seq_len": 64}, vocab, roles=roles)
        out = self.root / "checkpoint-expanded"
        out.mkdir()
        vocab_bytes = format_module._vocab_json_bytes(vocab)
        vocab_sha256 = hashlib.sha256(vocab_bytes).hexdigest()
        (out / "vocab.json").write_bytes(vocab_bytes)
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        result = self.run_binary(
            self.checkpoint_binary, "expanded", out,
            roles["role_image_sha256"], vocab_sha256)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("CHECKPOINT_EXPANDED_OK", result.stdout)
        self.assertIn("vocab=130", result.stdout)
        # Canonical Gem4 V130: incumbent 1,067,648 plus the reviewed -130,304
        # scan/SSM layout delta (three scan layers, r=32, d=128).
        self.assertIn("num_params=937344", result.stdout)
        self.assertIn("mask_words=3", result.stdout)
        self.assertIn(roles["role_image_sha256"], result.stdout)
        self.assertIn(vocab_sha256, result.stdout)

    def test_checkpoint_cross_vocab_load_meta_rejection(self):
        def make_dir(name: str, change_filler: bool):
            vocab = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
            for token in ("option", ":", *(str(k) for k in range(1, 9))):
                vocab[token] = len(vocab)
            for token_id in range(len(vocab), 130):
                if token_id in {63, 64, 118, 119}:
                    token = str(token_id)
                elif change_filler and token_id == 100:
                    token = "changed-filler-100"
                else:
                    token = f"filler{token_id}"
                vocab[token] = token_id
            roles = build_option_roles(vocab)
            meta = build_metadata({"max_seq_len": 64}, vocab, roles=roles)
            out = self.root / name
            out.mkdir()
            vocab_bytes = format_module._vocab_json_bytes(vocab)
            (out / "vocab.json").write_bytes(vocab_bytes)
            (out / "meta.json").write_text(json.dumps(meta, indent=2))
            return roles, hashlib.sha256(vocab_bytes).hexdigest()

        roles_a, sha_a = make_dir("checkpoint-a", False)
        roles_b, sha_b = make_dir("checkpoint-b", True)
        self.assertEqual(roles_a["role_image_sha256"], roles_b["role_image_sha256"])
        self.assertNotEqual(sha_a, sha_b)
        result = self.run_binary(
            self.checkpoint_binary, "cross", self.root / "checkpoint-a",
            self.root / "checkpoint-b")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("vocab_sha_differs=1 role_image_matches=1", result.stdout)
        self.assertIn("cross_vocab_decode_accepted=0", result.stdout)
        self.assertIn("CROSS_VOCAB_REJECTED", result.stdout)

    def test_eval_only_infer_contract(self):
        unlabeled = self.copy_fixture("eval-only-unlabeled")
        (unlabeled / "val_target.bin").unlink()
        (unlabeled / "val_outcome.bin").unlink()

        predictions = self.run_binary(
            self.infer_eval_binary, "--data", unlabeled, "--checkpoint", "unused",
            "--split", "val", "--num-examples", 1, "--eval-only")
        self.assertEqual(predictions.returncode, 0, predictions.stdout + predictions.stderr)
        self.assertIn("eval_only_mode: predictions_only", predictions.stdout)
        self.assertIn("infer_metrics: predictions_only", predictions.stdout)
        self.assertIn("pred=", predictions.stdout)
        self.assertNotIn("infer_nll:", predictions.stdout)
        self.assertNotIn("infer_acc:", predictions.stdout)
        self.assertNotIn("target=", predictions.stdout)
        self.assertNotIn("outcome=", predictions.stdout)

        missing_standard = self.run_binary(
            self.infer_eval_binary, "--data", unlabeled, "--checkpoint", "unused",
            "--split", "val", "--num-examples", 1)
        self.assertEqual(missing_standard.returncode, 1)
        self.assertIn("data load error:", missing_standard.stderr)
        self.assertIn("val_target.bin", missing_standard.stderr)

        labeled_eval_only = self.run_binary(
            self.infer_eval_binary, "--data", self.fixture, "--checkpoint", "unused",
            "--split", "val", "--num-examples", 1, "--eval-only")
        self.assertEqual(labeled_eval_only.returncode, 1)
        self.assertIn("eval-only split must omit target/outcome files", labeled_eval_only.stderr)

        standard = self.run_binary(
            self.infer_eval_binary, "--data", self.fixture, "--checkpoint", "unused",
            "--split", "val", "--num-examples", 1)
        self.assertEqual(standard.returncode, 0, standard.stdout + standard.stderr)
        self.assertIn("infer_nll:", standard.stdout)
        self.assertIn("infer_acc:", standard.stdout)
        self.assertIn("target=", standard.stdout)
        self.assertIn("outcome=", standard.stdout)

    def test_strict_overlong_and_missing_decide_fail_before_model(self):
        result = self.run_binary(
            self.infer_binary, "--data", self.fixture, "--checkpoint", "unused",
            "--split", "val", "--seq-len", 1, "--strict-seq-len")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("--strict-seq-len", result.stderr)
        self.assertIn("would truncate", result.stderr)
        self.assertNotIn("CREATE_MODEL_CALLED", result.stderr)

        changed = self.copy_fixture("missing-decide")
        len_path = changed / "val_len.bin"
        valid_len = struct.unpack("<i", len_path.read_bytes())[0]
        token_path = changed / "val_tokens.bin"
        tokens = list(struct.unpack("<64H", token_path.read_bytes()))
        tokens[valid_len - 1] = PAD_ID
        token_path.write_bytes(struct.pack("<64H", *tokens))
        result = self.run_binary(
            self.infer_binary, "--data", changed, "--checkpoint", "unused",
            "--split", "val", "--strict-seq-len")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("without [DECIDE]", result.stderr)
        self.assertNotIn("CREATE_MODEL_CALLED", result.stderr)

    def test_strict_larger_than_meta_fails_instead_of_clamping(self):
        result = self.run_binary(
            self.infer_binary, "--data", self.fixture, "--checkpoint", "unused",
            "--split", "val", "--seq-len", 128, "--strict-seq-len")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("exceeds meta.max_seq_len=64", result.stderr)
        self.assertNotIn("CREATE_MODEL_CALLED", result.stderr)

    def test_strict_train_preflights_calibration_before_model(self):
        fixture = self.make_train_fixture()
        common = ("--data", fixture, "--time-budget", 1,
                  "--fit-temperature", "--strict-seq-len")
        result = self.run_binary(self.train_binary, *common, "--seq-len", 32)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("would truncate 1 examples", result.stderr)
        self.assertNotIn("CREATE_MODEL_CALLED", result.stderr)

        len_path = fixture / "cal_len.bin"
        valid_len = struct.unpack("<i", len_path.read_bytes())[0]
        self.assertEqual(valid_len, 64)
        token_path = fixture / "cal_tokens.bin"
        tokens = list(struct.unpack("<64H", token_path.read_bytes()))
        tokens[valid_len - 1] = PAD_ID
        token_path.write_bytes(struct.pack("<64H", *tokens))
        result = self.run_binary(self.train_binary, *common)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("found 1 examples without [DECIDE]", result.stderr)
        self.assertNotIn("CREATE_MODEL_CALLED", result.stderr)

        mismatched = self.make_train_fixture("train-cal-width", cal_width=32)
        result = self.run_binary(
            self.train_binary, "--data", mismatched, "--time-budget", 1,
            "--fit-temperature", "--strict-seq-len")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("dataset/meta max_seq_len mismatch", result.stderr)
        self.assertNotIn("CREATE_MODEL_CALLED", result.stderr)

    def test_dataset_meta_width_mismatch_fails_even_without_strict(self):
        changed = self.copy_fixture("width-mismatch")
        meta_path = changed / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["max_seq_len"] = 128
        meta_path.write_text(json.dumps(meta, indent=2))
        result = self.run_binary(
            self.infer_binary, "--data", changed, "--checkpoint", "unused",
            "--split", "val")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("dataset/meta max_seq_len mismatch", result.stderr)
        self.assertNotIn("CREATE_MODEL_CALLED", result.stderr)

    def test_meta_seq_len_boundary_matches_model_limit(self):
        accepted = self.copy_fixture("len-65535")
        meta_path = accepted / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["max_seq_len"] = 65535
        meta_path.write_text(json.dumps(meta, indent=2))
        result = self.run_binary(self.option_binary, "load", accepted)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("max_seq_len=65535", result.stdout)

        rejected = self.copy_fixture("len-65536")
        meta_path = rejected / "meta.json"
        meta["max_seq_len"] = 65536
        meta_path.write_text(json.dumps(meta, indent=2))
        result = self.run_binary(self.option_binary, "expect-reject", rejected)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("65535", result.stdout)

    def test_vocab_65536_loads_and_65537_fails_closed(self):
        vocab = load_vocab_json(self.fixture / "vocab.json")
        index = 0
        while len(vocab) < UINT16_VOCAB_MAX:
            token = f"filler{index}"
            index += 1
            if token not in vocab:
                vocab[token] = len(vocab)
        roles = build_option_roles(vocab)
        meta = build_metadata({"max_seq_len": 64}, vocab, roles=roles)
        out = self.root / "vocab-65536"
        out.mkdir()
        (out / "vocab.json").write_bytes(format_module._vocab_json_bytes(vocab))
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        result = self.run_binary(self.option_binary, "load", out)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("vocab=65536", result.stdout)
        self.assertIn("mask_words=1024", result.stdout)

        meta["vocab_size"] = UINT16_VOCAB_MAX + 1
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        result = self.run_binary(self.option_binary, "expect-reject", out)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("vocab_size", result.stdout)

    def test_strict_flag_with_value_is_usage_error(self):
        result = self.run_binary(self.infer_binary, "--strict-seq-len", "true")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("unknown arg", result.stderr)
        self.assertNotIn("CREATE_MODEL_CALLED", result.stderr)


if __name__ == "__main__":
    unittest.main()
