#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import build_data
import build_synthetic2357 as additive
import common

fmt = build_data.fmt


def good_row(plan: dict, index: int) -> dict:
    stem = " ".join(
        f"scenario{index} constraint{j} evidence{j} decision{j}" for j in range(6)
    ) + " which option should the team choose"
    options = [
        f"measure {j + 1} scenario {index} protects safety and funding"
        for j in range(plan["option_count"])
    ]
    k = len(options)
    if plan["calibration"] == "tie":
        weights = [1.0, 1.0] + [0.5] * (k - 2)
    elif plan["calibration"] == "uncertain":
        weights = [2.0] + [1.0] * (k - 1)
    else:
        weights = [6.0] + [1.0] * (k - 1)
    return {
        "row_id": plan["row_id"], "domain": plan["domain"],
        "reasoning_type": plan["reasoning_type"], "structure": plan["structure"],
        "question_stem": stem, "options": options,
        "soft_labels": common.normalize_labels(weights),
        "difficulty": plan["difficulty"],
    }


def make_rows(prefix: str, start: int, count: int) -> list[dict]:
    rows = []
    for index in range(start, start + count):
        plan = common.make_plan(1, seed=index + 17)[0]
        plan["row_id"] = f"{prefix}-{index:06d}"
        row = good_row(plan, index)
        rows.append(common.finalize_row(
            row, plan, call_id="call-test", model="test", total_tokens=10
        ))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows
    ))


def read_jsonl(path: Path) -> list[dict]:
    return common.load_jsonl(path)


def make_component(root: Path, name: str, rows: list[dict],
                   orders: dict[str, list[str]]) -> additive.Component:
    rows_path = root / f"{name}-rows.jsonl"
    write_jsonl(rows_path, rows)
    source_sha = additive.sha_file(rows_path)
    source_indexes = {row["row_id"]: index for index, row in enumerate(rows)}
    row_by_id = {row["row_id"]: row for row in rows}
    map_paths = {}
    for split, order in orders.items():
        records = []
        for index, row_id in enumerate(order):
            records.append({
                "component": name, "split": split, "row_index": index,
                "row_id": row_id,
                "source_row": f"{source_sha}:{source_indexes[row_id]}",
                "row_sha256": additive.canonical_row_sha(row_by_id[row_id]),
            })
        path = root / f"{name}-{split}-map.jsonl"
        write_jsonl(path, records)
        map_paths[split] = path
    return additive.Component(name, rows_path, map_paths)


class Fixture:
    def __init__(self, root: Path):
        self.root = root
        self.max_seq_len = 256
        existing_rows = make_rows("existing", 0, 10)
        new_a_rows = make_rows("new-a", 100, 2)
        new_b_rows = make_rows("new-b", 200, 1)
        existing_entries = [
            build_data.convert_row(row, index) for index, row in enumerate(existing_rows)
        ]
        assignments = build_data.assign_splits(existing_entries, 42, False)
        existing_orders = {
            split: [entry["item"]["id"] for entry in assignments[split]]
            for split in additive.SPLITS
        }
        self.existing = make_component(root, "existing", existing_rows, existing_orders)
        self.new_a = make_component(
            root, "new-a", new_a_rows,
            {"train": [row["row_id"] for row in reversed(new_a_rows)]},
        )
        self.new_b = make_component(
            root, "new-b", new_b_rows, {"train": [new_b_rows[0]["row_id"]]}
        )
        self.new_components = [self.new_a, self.new_b]

        all_rows = existing_rows + new_a_rows + new_b_rows
        all_entries = [build_data.convert_row(row, index) for index, row in enumerate(all_rows)]
        vocab = fmt.build_vocab(
            [entry["item"] for entry in all_entries], include_option_roles=True
        )
        roles = fmt.build_option_roles(vocab, fmt.K_MAX)
        vocab_bytes = json.dumps(vocab, sort_keys=True).encode()
        vocab_sha = additive.sha_bytes(vocab_bytes)
        role_sha = roles["role_image_sha256"]
        self.vocab_path = root / "vocab.json"
        self.vocab_path.write_bytes(vocab_bytes)
        base_meta = {
            "vocab_sha256": vocab_sha,
            "role_image_sha256": role_sha,
            "checkpoint_identity_sha256": build_data.checkpoint_identity(role_sha, vocab_sha),
            "option_roles": roles,
            "tokenizer": {"name": "unit-test"},
        }
        self.base_meta_path = root / "base-meta.json"
        self.base_meta_path.write_text(json.dumps(base_meta))
        self.base_pack = root / "base-pack"
        report = build_data.build_pack(argparse.Namespace(
            rows=[self.existing.rows_path], out=self.base_pack,
            vocab=self.vocab_path, base_meta=self.base_meta_path,
            max_seq_len=self.max_seq_len, seed=42, all_train=False, no_dedup=True,
        ))
        assert report["split_rows"] == {"train": 8, "val": 1, "test": 1}
        self.prior_pack = None

    def build_prior_pack(self) -> Path:
        records = read_jsonl(self.new_a.map_paths["train"])
        rows = read_jsonl(self.new_a.rows_path)
        by_id = {row["row_id"]: row for row in rows}
        ordered = [by_id[record["row_id"]] for record in records]
        rows_path = self.root / "prior-rows.jsonl"
        write_jsonl(rows_path, ordered)
        out = self.root / "prior-pack"
        report = build_data.build_pack(argparse.Namespace(
            rows=[rows_path], out=out, vocab=self.vocab_path,
            base_meta=self.base_meta_path, max_seq_len=self.max_seq_len,
            seed=42, all_train=True, no_dedup=True,
        ))
        assert report["split_rows"] == {"train": 2, "val": 0, "test": 0}
        self.prior_pack = out
        return out

    def build(self, out: Path, *, prior: bool = False,
              new_components: list[additive.Component] | None = None,
              split_counts: dict[str, int] | None = None) -> dict:
        if prior and self.prior_pack is None:
            self.build_prior_pack()
        return additive.build_additive_pack(
            base_pack=self.base_pack,
            existing=self.existing,
            new_components=self.new_components if new_components is None else new_components,
            out=out,
            prior_train_pack=(self.prior_pack, 2) if prior else None,
            max_seq_len=self.max_seq_len,
            seed=42,
            dataset_name="unit-test",
            expected_split_counts=split_counts or {"train": 11, "val": 1, "test": 1},
            expected_existing_counts={"train": 8, "val": 1, "test": 1},
            expected_component_rows={"existing": 10, "new-a": 2, "new-b": 1},
        )


class AdditivePackTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.fixture = Fixture(self.root)
        self.out = self.root / "out"

    def tearDown(self):
        self.temporary.cleanup()

    def assert_no_output_or_work(self):
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.root.glob(".out.work-*")), [])

    def test_end_to_end_preserves_bytes_and_uses_map_order(self):
        sources = [self.fixture.existing.rows_path, self.fixture.new_a.rows_path,
                   self.fixture.new_b.rows_path]
        before = {path: additive.sha_file(path) for path in sources}
        result = self.fixture.build(self.out, prior=True)
        self.assertEqual(result["split_rows"], {"train": 11, "val": 1, "test": 1})
        self.assertEqual(result["component_rows"], {"existing": 10, "new-a": 2, "new-b": 1})
        self.assertEqual(result["manifest_sha256"], additive.sha_file(self.out / "manifest.json"))
        self.assertEqual(len(result["files"]), 20)
        self.assertEqual({path: additive.sha_file(path) for path in sources}, before)

        for split in additive.SPLITS:
            for kind in additive.KINDS:
                name = f"{split}_{kind}.bin"
                base = (self.fixture.base_pack / name).read_bytes()
                final = (self.out / name).read_bytes()
                if split == "train":
                    self.assertEqual(final[:len(base)], base, name)
                    self.assertEqual(
                        len(final), len(base) + 3 * additive.row_width(kind, self.fixture.max_seq_len)
                    )
                else:
                    self.assertEqual(final, base, name)
        self.assertEqual((self.out / "vocab.json").read_bytes(),
                         (self.fixture.base_pack / "vocab.json").read_bytes())

        mapped = read_jsonl(self.out / "split_map.jsonl")
        self.assertEqual(len(mapped), 13)
        for split in additive.SPLITS:
            records = [record for record in mapped if record["split"] == split]
            self.assertEqual([record["row_index"] for record in records],
                             list(range(len(records))))
        existing_train = read_jsonl(self.fixture.existing.map_paths["train"])
        new_a = read_jsonl(self.fixture.new_a.map_paths["train"])
        new_b = read_jsonl(self.fixture.new_b.map_paths["train"])
        expected_train = ([record["row_id"] for record in existing_train]
                          + [record["row_id"] for record in new_a + new_b])
        actual_train = [record["row_id"] for record in mapped if record["split"] == "train"]
        self.assertEqual(actual_train, expected_train)
        self.assertEqual([record["component_row_index"] for record in mapped[8:10]], [0, 1])

        first_new_id = new_a[0]["row_id"]
        first_new_row = next(row for row in read_jsonl(self.fixture.new_a.rows_path)
                             if row["row_id"] == first_new_id)
        entry = build_data.convert_row(first_new_row, 0)
        vocab = fmt.load_vocab_json(self.out / "vocab.json")
        ids, valid_len = fmt.format_a1_tokens(entry["item"], vocab, self.fixture.max_seq_len)
        tokens = np.fromfile(self.out / "train_tokens.bin", dtype="<u2").reshape(-1, self.fixture.max_seq_len)
        lens = np.fromfile(self.out / "train_len.bin", dtype="<i4")
        self.assertEqual(int(lens[8]), valid_len)
        self.assertEqual(tokens[8].tolist(), ids)

        meta = json.loads((self.out / "meta.json").read_text())
        self.assertEqual((meta["num_examples"], meta["num_train"], meta["num_val"], meta["num_test"]),
                         (13, 11, 1, 1))
        report = json.loads((self.out / "format_report.json").read_text())
        self.assertTrue(report["preservation"]["prior_train_pack_prefix_byte_identical"])
        for split in additive.SPLITS:
            self.assertEqual(report["format_reports"][split]["rows_truncated"], 0)
            self.assertEqual(report["format_reports"][split]["state_tokens_dropped"], 0)
        manifest = json.loads((self.out / "manifest.json").read_text())
        additive.verify_manifest(self.out, manifest)
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        for path in self.out.iterdir():
            self.assertFalse(path.is_symlink())
            self.assertEqual(path.stat().st_mode & 0o777, 0o600, path)

    def test_existing_map_cannot_resplit(self):
        path = self.fixture.existing.map_paths["train"]
        records = read_jsonl(path)
        records[0], records[1] = records[1], records[0]
        for index, record in enumerate(records):
            record["row_index"] = index
        write_jsonl(path, records)
        with self.assertRaisesRegex(ValueError, "existing_resplit:train"):
            self.fixture.build(self.out)
        self.assert_no_output_or_work()

    def test_missing_new_map_row_fails_closed(self):
        path = self.fixture.new_a.map_paths["train"]
        records = read_jsonl(path)
        write_jsonl(path, records[:-1])
        with self.assertRaisesRegex(ValueError, "new_row_coverage:new-a"):
            self.fixture.build(self.out)
        self.assert_no_output_or_work()

    def test_base_byte_drift_fails_closed(self):
        path = self.fixture.base_pack / "val_tokens.bin"
        data = bytearray(path.read_bytes())
        data[0] ^= 1
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "base_rebuild:val:tokens"):
            self.fixture.build(self.out)
        self.assert_no_output_or_work()

    def test_prior_pack_byte_drift_fails_closed(self):
        prior = self.fixture.build_prior_pack()
        path = prior / "train_tokens.bin"
        data = bytearray(path.read_bytes())
        data[0] ^= 1
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "prior_pack_prefix:tokens"):
            self.fixture.build(self.out, prior=True)
        self.assert_no_output_or_work()

    def test_overlong_new_row_fails_instead_of_truncating(self):
        rows = read_jsonl(self.fixture.new_b.rows_path)
        rows[0]["question_stem"] = " ".join(f"extra{index}" for index in range(400))
        replacement = make_component(
            self.root, "new-b", rows, {"train": [rows[0]["row_id"]]}
        )
        with self.assertRaisesRegex(ValueError, "row_too_long|seq len"):
            self.fixture.build(self.out, new_components=[self.fixture.new_a, replacement])
        self.assert_no_output_or_work()

    def test_wrong_expected_count_fails_before_publish(self):
        with self.assertRaisesRegex(ValueError, "final_split_counts"):
            self.fixture.build(self.out, split_counts={"train": 12, "val": 1, "test": 1})
        self.assert_no_output_or_work()

    def test_expected_sha_mismatch_fails_closed(self):
        path = self.root / "input.jsonl"
        path.write_bytes(b"{}\n")
        with self.assertRaisesRegex(ValueError, "sha_mismatch"):
            additive.require_file_sha(path, hashlib.sha256(b"different").hexdigest())


if __name__ == "__main__":
    unittest.main()
