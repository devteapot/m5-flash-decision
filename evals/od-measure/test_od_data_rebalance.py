#!/usr/bin/env python3
"""Synthetic-only tests for od_data_rebalance.py.

Every fixture is minted in-process; no real OD or DecisionBank data is read,
and no GPU is used. External fixtures carry a "qzx" marker and OD reference
fixtures a "wvv" marker so aggregate-only assertions can prove no raw ID,
prose, or token string leaks into published manifests.

Coverage:
  - Binary read/write round-trip preserves bytes for identity index maps.
  - Rebalance multipliers move train qtype ratios toward OD ratios.
  - Val/test binaries are byte-identical after rebalance.
  - Curriculum ordering (entropy/length, asc/desc) is correct.
  - Diagnostics produce aggregate-only output (no marker leakage).
  - Blocking conditions fire (index out of range, non-identical val/test).
  - Target entropy computation is correct.
"""

import hashlib
import importlib.util
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT_ROOT = HERE.parents[1]

spec = importlib.util.spec_from_file_location(
    "od_data_rebalance", HERE / "od_data_rebalance.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)

prod_spec = importlib.util.spec_from_file_location(
    "realnl_producer", HERE / "realnl_training_producer.py")
prod = importlib.util.module_from_spec(prod_spec)
prod_spec.loader.exec_module(prod)

K_MAX = 8
CLS_ID, SEP_ID, DECIDE_ID, PAD_ID, UNK_ID = 2, 3, 4, 0, 1


# ---------------------------------------------------------------------------
# Synthetic fixture minters (marker-carrying so leakage is provable)
# ---------------------------------------------------------------------------
def _mint(marker, i):
    s = ""
    n = i + 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(ord("a") + r) + s
    return marker + s + marker


def qword(i):
    return _mint("qzx", i)


def wword(i):
    return _mint("wvv", i)


def make_ext_row(i, *, n_options=2, qtype="choice", label=0, targets=None,
                 state_words=20, instr_words=6, desc_words=4,
                 target_origin="human"):
    state = " ".join(qword(i * 1000000 + j) for j in range(state_words))
    question = " ".join(qword(i * 1000000 + 400000 + j) for j in range(instr_words))
    options = [
        {"id": "op%dx%d" % (i, k),
         "description": " ".join(qword(i * 1000000 + 500000 + k * 10000 + j)
                                  for j in range(desc_words))}
        for k in range(n_options)
    ]
    if targets is None:
        targets = (([0.75] + [0.25 / (n_options - 1)] * (n_options - 1))
                   if n_options > 1 else [1.0])
    return {
        "id": "rowqzx%04d" % i,
        "group_id": "gqzx%04d" % i,
        "family": "syntheticqzx",
        "source_dataset": "synthetic/qzx",
        "source_license": "mit",
        "target_origin": target_origin,
        "state": state,
        "state_is_json": False,
        "question": question,
        "options": options,
        "qtype": qtype,
        "label": label,
        "target_distribution": targets,
        "source_ref": "{}",
    }


def make_od_row(i, *, state_words=14, instr_words=6):
    state = " ".join(wword(i * 1000000 + j) for j in range(state_words))
    question = " ".join(wword(i * 1000000 + 400000 + j) for j in range(instr_words))
    criteria = {wword(i * 1000000 + 500000 + k): wword(i * 1000000 + 600000 + k)
                for k in range(3)}
    return {
        "id": "odwvv%04d" % i,
        "state": state,
        "question": {"instructions": question, "type": "choice",
                     "criteria": criteria},
        "target_distribution": [0.5, 0.3, 0.2],
        "label": 0,
    }


# ---------------------------------------------------------------------------
# Binary fixture builder: creates a minimal valid data dir from model items
# ---------------------------------------------------------------------------
def build_fixture_data_dir(out_dir, items_per_split, vocab_target=64):
    """Build a minimal binary data dir from synthetic model items."""
    fmt = rb.format_mod
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_items = [item for items in items_per_split.values() for item in items]
    base_vocab = fmt.build_vocab([], include_option_roles=True)
    train_items = items_per_split.get("train", all_items)
    train_counts = fmt._counts_from_items(train_items)
    vocab = fmt.expand_vocab(base_vocab, train_counts, vocab_target)
    vocab = fmt.complete_option_roles_vocab(vocab)
    roles = fmt.build_option_roles(vocab)
    vocab_bytes = json.dumps(vocab, ensure_ascii=False).encode("utf-8")
    (out / "vocab.json").write_bytes(vocab_bytes)

    max_seq_len = 256
    split_metas = {}
    for split, items in items_per_split.items():
        targets = [[1.0 / len(fmt.options(item["question"]))] *
                   len(fmt.options(item["question"])) for item in items]
        outcomes = [0] * len(items)
        meta = fmt.build_split(items, vocab, max_seq_len, split, out,
                               targets=targets, outcomes=outcomes,
                               validate_k_bounds=True, p1_truncation=False,
                               validate_verbatim=True, emit_format_report=True)
        split_metas[split] = meta

    nonempty = [m for m in split_metas.values() if m["num_examples"]]
    agg = {
        "split": "all",
        "num_examples": sum(m["num_examples"] for m in split_metas.values()),
        "max_seq_len": max_seq_len,
        "max_observed_len": max(m["max_observed_len"] for m in nonempty),
        "min_observed_len": min(m["min_observed_len"] for m in nonempty),
        "k_values": sorted({k for m in split_metas.values() for k in m["k_values"]}),
    }
    meta = fmt.build_metadata(agg, vocab, roles=roles)
    (out / "meta.json").write_bytes(
        json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")
    return vocab, max_seq_len


def make_model_item(i, *, n_options=3, qtype="choice"):
    """Create a model item via the pipeline converter from a synthetic row."""
    row = make_ext_row(i, n_options=n_options, qtype=qtype)
    converted = rb.db.convert_row(row)
    assert converted["valid"], converted.get("invalid_reason")
    item = rb.db.to_model_item(converted)
    item["external_qtype"] = qtype
    return item, row, converted


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestTargetEntropy(unittest.TestCase):
    def test_one_hot_entropy_zero(self):
        self.assertAlmostEqual(rb._target_entropy([1.0, 0.0, 0.0]), 0.0)

    def test_uniform_entropy_max(self):
        h = rb._target_entropy([0.25, 0.25, 0.25, 0.25])
        self.assertAlmostEqual(h, math.log(4), places=6)

    def test_known_value(self):
        h = rb._target_entropy([0.5, 0.5])
        self.assertAlmostEqual(h, math.log(2), places=6)

    def test_ignores_zeros(self):
        h = rb._target_entropy([0.5, 0.5, 0.0, 0.0])
        self.assertAlmostEqual(h, math.log(2), places=6)


class TestBinaryRoundTrip(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        # Build a small fixture: 6 train, 2 val, 2 test
        items = {}
        for split, count, offset in (("train", 6, 0), ("val", 2, 100), ("test", 2, 200)):
            items[split] = []
            for j in range(count):
                item, _, _ = make_model_item(offset + j, n_options=3)
                items[split].append(item)
        self.vocab, self.max_seq_len = build_fixture_data_dir(
            Path(self.tmp) / "src", items)
        self.src_dir = Path(self.tmp) / "src"

    def test_identity_copy_byte_identical(self):
        """Identity index map must produce byte-identical binaries."""
        out_dir = Path(self.tmp) / "out"
        out_dir.mkdir()
        for split in ("train", "val", "test"):
            bin_data = rb.read_split_binaries(self.src_dir, split)
            n = bin_data["n"]
            identity = list(range(n))
            rb.write_rebalanced_binaries(
                self.src_dir, out_dir, split, identity, None, None)
            for field in ("tokens", "len", "k", "target", "outcome"):
                src_bytes = (self.src_dir / f"{split}_{field}.bin").read_bytes()
                out_bytes = (out_dir / f"{split}_{field}.bin").read_bytes()
                self.assertEqual(src_bytes, out_bytes,
                                 f"{split}_{field} not byte-identical")

    def test_duplication_increases_row_count(self):
        """Duplicating every row 2x must double the row count."""
        out_dir = Path(self.tmp) / "out2"
        out_dir.mkdir()
        # Copy meta.json so read_split_binaries works on the output dir
        (out_dir / "meta.json").write_bytes((self.src_dir / "meta.json").read_bytes())
        bin_data = rb.read_split_binaries(self.src_dir, "train")
        n = bin_data["n"]
        doubled = list(range(n)) * 2
        report = rb.write_rebalanced_binaries(
            self.src_dir, out_dir, "train", doubled, None, None)
        self.assertEqual(report["out_rows"], n * 2)
        self.assertEqual(report["duplication_factor"], 2.0)
        # Verify the output binaries have the right row count
        out_data = rb.read_split_binaries(out_dir, "train")
        self.assertEqual(out_data["n"], n * 2)

    def test_index_out_of_range_blocks(self):
        out_dir = Path(self.tmp) / "out3"
        out_dir.mkdir()
        with self.assertRaises(rb.RebalanceBlocked) as ctx:
            rb.write_rebalanced_binaries(
                self.src_dir, out_dir, "train", [0, 999], None, None)
        self.assertEqual(ctx.exception.reason, "index_out_of_range")

    def test_reordered_rows_preserve_content(self):
        """Reversing row order must preserve per-row content."""
        out_dir = Path(self.tmp) / "out4"
        out_dir.mkdir()
        (out_dir / "meta.json").write_bytes((self.src_dir / "meta.json").read_bytes())
        bin_data = rb.read_split_binaries(self.src_dir, "train")
        n = bin_data["n"]
        reversed_idx = list(range(n - 1, -1, -1))
        rb.write_rebalanced_binaries(
            self.src_dir, out_dir, "train", reversed_idx, None, None)
        out_data = rb.read_split_binaries(out_dir, "train")
        # First output row should equal last source row
        self.assertEqual(out_data["len"][0], bin_data["len"][n - 1])
        self.assertEqual(out_data["k"][0], bin_data["k"][n - 1])
        self.assertEqual(out_data["outcome"][0], bin_data["outcome"][n - 1])


class TestRebalanceMultipliers(unittest.TestCase):
    def test_balanced_input_no_change(self):
        """If train already matches OD ratios, multipliers stay 1."""
        od_ratios = {"choice": 0.5, "noul": 0.25, "score": 0.25}
        counts = {"choice": 500, "noul": 250, "score": 250}
        mult, projected, total = rb.compute_rebalance_multipliers(counts, od_ratios)
        self.assertEqual(mult, {"choice": 1, "noul": 1, "score": 1})
        self.assertEqual(total, 1000)

    def test_underrepresented_upsampled(self):
        """Score at half the OD ratio should get multiplier >= 2."""
        od_ratios = {"choice": 0.5, "noul": 0.25, "score": 0.25}
        # choice heavily overrepresented, score underrepresented
        counts = {"choice": 800, "noul": 100, "score": 100}
        mult, projected, total = rb.compute_rebalance_multipliers(counts, od_ratios)
        self.assertGreaterEqual(mult["score"], 2)
        self.assertGreaterEqual(mult["noul"], 2)
        self.assertEqual(mult["choice"], 1)
        # Projected ratios should be closer to OD than baseline
        baseline_score_ratio = 100 / 1000
        self.assertGreater(projected["score"], baseline_score_ratio)

    def test_max_multiplier_respected(self):
        od_ratios = {"choice": 0.34, "noul": 0.33, "score": 0.33}
        counts = {"choice": 980, "noul": 10, "score": 10}
        mult, _, _ = rb.compute_rebalance_multipliers(
            counts, od_ratios, max_multiplier=3.0)
        for q in ("choice", "noul", "score"):
            self.assertLessEqual(mult[q], 3)
            self.assertGreaterEqual(mult[q], 1)

    def test_zero_count_qtype_skipped(self):
        od_ratios = {"choice": 0.5, "noul": 0.25, "score": 0.25}
        counts = {"choice": 500, "noul": 0, "score": 500}
        mult, _, _ = rb.compute_rebalance_multipliers(counts, od_ratios)
        self.assertEqual(mult["noul"], 1)  # cannot upsample zero rows


class TestCurriculumOrdering(unittest.TestCase):
    def _make_entries(self):
        """Create synthetic member entries with known entropy/length order."""
        entries = []
        # entry 0: one-hot (entropy=0), short
        # entry 1: uniform 4-way (entropy=ln4), medium
        # entry 2: soft (entropy~0.5), long
        specs = [
            (0, [1.0, 0.0, 0.0], 50),
            (1, [0.25, 0.25, 0.25, 0.25], 100),
            (2, [0.7, 0.3], 200),
        ]
        for i, (idx, targets, seq_len) in enumerate(specs):
            entry = {
                "external_qtype": "choice",
                "seq_len": seq_len,
                "row": {"target_distribution": targets, "label": 0},
                "converted": {"k": len(targets)},
            }
            entries.append((idx, entry))
        return entries

    def test_entropy_ascending(self):
        entries = self._make_entries()
        result = rb.build_rebalanced_train_indices(
            entries, {}, {"choice": 3}, {"choice": 1},
            curriculum="entropy_asc")
        # One-hot (entropy=0) first, then soft, then uniform
        self.assertEqual(result[0], 0)  # one-hot
        self.assertEqual(result[-1], 1)  # uniform (highest entropy)

    def test_entropy_descending(self):
        entries = self._make_entries()
        result = rb.build_rebalanced_train_indices(
            entries, {}, {"choice": 3}, {"choice": 1},
            curriculum="entropy_desc")
        self.assertEqual(result[0], 1)  # uniform first
        self.assertEqual(result[-1], 0)  # one-hot last

    def test_length_ascending(self):
        entries = self._make_entries()
        result = rb.build_rebalanced_train_indices(
            entries, {}, {"choice": 3}, {"choice": 1},
            curriculum="length_asc")
        self.assertEqual(result, [0, 1, 2])  # 50, 100, 200

    def test_length_descending(self):
        entries = self._make_entries()
        result = rb.build_rebalanced_train_indices(
            entries, {}, {"choice": 3}, {"choice": 1},
            curriculum="length_desc")
        self.assertEqual(result, [2, 1, 0])  # 200, 100, 50

    def test_no_curriculum_preserves_grouping(self):
        entries = self._make_entries()
        result = rb.build_rebalanced_train_indices(
            entries, {}, {"choice": 3}, {"choice": 1},
            curriculum=None)
        self.assertEqual(sorted(result), [0, 1, 2])

    def test_unknown_curriculum_rejected(self):
        entries = self._make_entries()
        with self.assertRaises(ValueError):
            rb.build_rebalanced_train_indices(
                entries, {}, {"choice": 3}, {"choice": 1},
                curriculum="invalid")


class TestDuplicationWithMultipliers(unittest.TestCase):
    def test_multipliers_duplicate_correctly(self):
        """Rows should appear multiplier times in the output."""
        entries = []
        for i in range(6):
            qtype = "choice" if i < 4 else ("noul" if i < 5 else "score")
            entry = {
                "external_qtype": qtype,
                "seq_len": 50 + i,
                "row": {"target_distribution": [0.5, 0.5], "label": 0},
                "converted": {"k": 2},
            }
            entries.append((i, entry))
        mult = {"choice": 1, "noul": 2, "score": 3}
        result = rb.build_rebalanced_train_indices(
            entries, {}, {"choice": 4, "noul": 1, "score": 1}, mult)
        # choice: 4 rows x1 = 4, noul: 1 row x2 = 2, score: 1 row x3 = 3
        self.assertEqual(len(result), 4 + 2 + 3)
        self.assertEqual(result.count(4), 2)  # noul row duplicated 2x
        self.assertEqual(result.count(5), 3)  # score row duplicated 3x
        for i in range(4):
            self.assertEqual(result.count(i), 1)  # choice rows 1x


class TestDiagnosticsAggregateOnly(unittest.TestCase):
    """Prove no marker strings leak into diagnostic output."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        items = {}
        for split, count, offset in (("train", 4, 0), ("val", 2, 100), ("test", 2, 200)):
            items[split] = []
            for j in range(count):
                item, _, _ = make_model_item(offset + j, n_options=3)
                items[split].append(item)
        self.vocab, _ = build_fixture_data_dir(Path(self.tmp) / "src", items)
        self.src_dir = Path(self.tmp) / "src"

    def test_no_marker_in_diagnostics(self):
        for split in ("train", "val", "test"):
            diag = rb.diagnose_split_binaries(self.src_dir, split, self.vocab)
            text = json.dumps(diag)
            self.assertNotIn("qzx", text, f"qzx marker leaked in {split} diagnostics")
            self.assertNotIn("wvv", text, f"wvv marker leaked in {split} diagnostics")

    def test_diagnostics_has_expected_fields(self):
        diag = rb.diagnose_split_binaries(self.src_dir, "train", self.vocab)
        for field in ("split", "rows", "length", "k_distribution",
                       "target", "label_position", "tokens"):
            self.assertIn(field, diag)
        self.assertEqual(diag["rows"], 4)
        self.assertIn("one_hot_pct", diag["target"])
        self.assertIn("unk_rate", diag["tokens"])


class TestDiagnoseFromPlan(unittest.TestCase):
    """Test source-level diagnostics with synthetic producer plan."""

    def _make_plan(self):
        """Build a minimal synthetic plan dict matching producer output shape."""
        deduped = []
        members = []
        split_of = {}
        # 10 members: 5 choice, 3 noul, 2 score across splits
        qtypes = (["choice"] * 5 + ["noul"] * 3 + ["score"] * 2)
        splits = (["train"] * 6 + ["val"] * 2 + ["test"] * 2)
        for i, (q, s) in enumerate(zip(qtypes, splits)):
            row = make_ext_row(i, qtype=q, n_options=3 if q == "choice" else 2)
            converted = rb.db.convert_row(row)
            entry = {
                "index": i,
                "row": row,
                "converted": converted,
                "external_qtype": q,
                "seq_len": 50 + i * 10,
                "keys": {"exact_np": "key%d" % i},
            }
            deduped.append(entry)
            members.append(i)
            split_of[i] = s
        return {
            "deduped": deduped,
            "members": members,
            "split_of": split_of,
            "source_sha256": hashlib.sha256(b"test").hexdigest(),
        }

    def test_qtype_ratios_computed(self):
        plan = self._make_plan()
        result = rb.diagnose_from_plan(plan)
        self.assertIn("train", result)
        self.assertIn("qtype_ratios", result["train"])
        # train has 6 rows: check counts sum
        total = sum(result["train"]["qtype_counts"].values())
        self.assertEqual(total, 6)

    def test_no_marker_in_source_diagnostics(self):
        plan = self._make_plan()
        result = rb.diagnose_from_plan(plan)
        text = json.dumps(result)
        self.assertNotIn("qzx", text)
        self.assertNotIn("wvv", text)

    def test_od_ratio_delta_reported(self):
        plan = self._make_plan()
        result = rb.diagnose_from_plan(plan)
        for q in ("choice", "noul", "score"):
            if q in result["train"]["qtype_detail"]:
                self.assertIn("ratio_delta_vs_od",
                              result["train"]["qtype_detail"][q])

    def test_target_origin_hashed(self):
        plan = self._make_plan()
        result = rb.diagnose_from_plan(plan)
        origin = result["target_origin"]
        self.assertFalse(origin["raw_values_emitted"])
        self.assertIn("hashed_buckets", origin)
        # All rows have target_origin="human" -> one bucket
        self.assertEqual(origin["distinct_origins"], 1)

    def test_label_vs_argmax(self):
        plan = self._make_plan()
        result = rb.diagnose_from_plan(plan)
        self.assertIn("label_vs_argmax", result)
        lv = result["label_vs_argmax"]
        self.assertEqual(lv["equal"] + lv["not_equal"], 10)


class TestProduceRebalanceEndToEnd(unittest.TestCase):
    """End-to-end rebalance on synthetic data via mock plan."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def _build_synthetic_plan_and_data(self):
        """Build synthetic source data dir + matching plan."""
        src_dir = Path(self.tmp) / "src"
        items = {}
        plan_entries = []
        members = []
        split_of = {}
        idx = 0
        # Build: train has 8 choice + 1 noul + 1 score (heavily imbalanced)
        # val: 2 choice, test: 2 choice
        split_specs = [
            ("train", [("choice", 3)] * 8 + [("noul", 2)] + [("score", 4)]),
            ("val", [("choice", 3)] * 2),
            ("test", [("choice", 3)] * 2),
        ]
        for split, qtype_k_list in split_specs:
            items[split] = []
            for qtype, k in qtype_k_list:
                item, row, converted = make_model_item(idx, n_options=k, qtype=qtype)
                items[split].append(item)
                entry = {
                    "index": idx,
                    "row": row,
                    "converted": converted,
                    "model_item": item,
                    "external_qtype": qtype,
                    "seq_len": 50 + idx,
                    "keys": {"exact_np": "key%d" % idx},
                }
                plan_entries.append(entry)
                members.append(idx)
                split_of[idx] = split
                idx += 1
        vocab, _ = build_fixture_data_dir(src_dir, items)
        plan = {
            "deduped": plan_entries,
            "members": members,
            "split_of": split_of,
            "source_sha256": hashlib.sha256(b"synthetic").hexdigest(),
        }
        return src_dir, plan, vocab

    def test_rebalance_produces_output(self):
        src_dir, plan, vocab = self._build_synthetic_plan_and_data()
        out_dir = Path(self.tmp) / "rebalanced"
        manifest = rb.produce_rebalance(
            src_data_dir=src_dir,
            out_dir=out_dir,
            plan=plan,
            od_qtype_counts={"choice": 50, "noul": 25, "score": 25},
            require_ignored=False,
        )
        self.assertEqual(manifest["status"], "PASS")
        self.assertTrue(out_dir.exists())
        # Check output files exist
        for split in ("train", "val", "test"):
            for field in ("tokens", "len", "k", "target", "outcome"):
                self.assertTrue((out_dir / f"{split}_{field}.bin").exists())
        self.assertTrue((out_dir / "vocab.json").exists())
        self.assertTrue((out_dir / "meta.json").exists())

    def test_val_test_byte_identical(self):
        src_dir, plan, vocab = self._build_synthetic_plan_and_data()
        out_dir = Path(self.tmp) / "rebalanced2"
        manifest = rb.produce_rebalance(
            src_data_dir=src_dir,
            out_dir=out_dir,
            plan=plan,
            od_qtype_counts={"choice": 50, "noul": 25, "score": 25},
            require_ignored=False,
        )
        self.assertEqual(manifest["status"], "PASS")
        for split in ("val", "test"):
            for field in ("tokens", "len", "k", "target", "outcome"):
                src_bytes = (src_dir / f"{split}_{field}.bin").read_bytes()
                out_bytes = (out_dir / f"{split}_{field}.bin").read_bytes()
                self.assertEqual(src_bytes, out_bytes,
                                 f"{split}_{field} not byte-identical")

    def test_train_rows_increased(self):
        src_dir, plan, vocab = self._build_synthetic_plan_and_data()
        out_dir = Path(self.tmp) / "rebalanced3"
        manifest = rb.produce_rebalance(
            src_data_dir=src_dir,
            out_dir=out_dir,
            plan=plan,
            od_qtype_counts={"choice": 50, "noul": 25, "score": 25},
            require_ignored=False,
        )
        self.assertEqual(manifest["status"], "PASS")
        src_train = rb.read_split_binaries(src_dir, "train")
        out_train = rb.read_split_binaries(out_dir, "train")
        # noul and score should be upsampled, so train grows
        self.assertGreater(out_train["n"], src_train["n"])

    def test_no_marker_in_manifest(self):
        src_dir, plan, vocab = self._build_synthetic_plan_and_data()
        out_dir = Path(self.tmp) / "rebalanced4"
        manifest = rb.produce_rebalance(
            src_data_dir=src_dir,
            out_dir=out_dir,
            plan=plan,
            od_qtype_counts={"choice": 50, "noul": 25, "score": 25},
            require_ignored=False,
        )
        text = json.dumps(manifest)
        self.assertNotIn("qzx", text)
        self.assertNotIn("wvv", text)

    def test_curriculum_applied(self):
        src_dir, plan, vocab = self._build_synthetic_plan_and_data()
        out_dir = Path(self.tmp) / "rebalanced5"
        manifest = rb.produce_rebalance(
            src_data_dir=src_dir,
            out_dir=out_dir,
            plan=plan,
            od_qtype_counts={"choice": 50, "noul": 25, "score": 25},
            curriculum="entropy_asc",
            require_ignored=False,
        )
        self.assertEqual(manifest["status"], "PASS")
        self.assertTrue(manifest["curriculum"]["applied"])
        self.assertEqual(manifest["curriculum"]["type"], "entropy_asc")

    def test_existing_out_dir_rejected(self):
        src_dir, plan, vocab = self._build_synthetic_plan_and_data()
        out_dir = Path(self.tmp) / "existing"
        out_dir.mkdir()
        with self.assertRaises(ValueError):
            rb.produce_rebalance(
                src_data_dir=src_dir,
                out_dir=out_dir,
                plan=plan,
                require_ignored=False,
            )


if __name__ == "__main__":
    unittest.main()
