#!/usr/bin/env python3
"""Synthetic end-to-end tests for k_max plumbing in realnl_training_producer."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixtures = _load("realnl_producer_fixtures", HERE / "test_realnl_training_producer.py")
prod = fixtures.prod


class ProducerKMax16Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="realnl-kmax16-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def mixed_rows(self):
        rows = []
        index = 0
        for component, n_options in enumerate((16, 10, 2) * 7):
            if component >= 20:
                break
            for _ in range(2):
                rows.append(fixtures.make_ext_row(
                    index, gid=f"gqzx-k16-comp-{component:02d}",
                    n_options=n_options, state_words=20 + index))
                index += 1
        return rows, [fixtures.make_od_row(500 + k) for k in range(8)]

    def produce(self, rows, od_rows, name, **kwargs):
        return prod.produce_training_set(
            rows, od_rows, source_sha256=fixtures.SRC,
            out_dir=self.tmp / name, require_ignored=False,
            vocab_target=256, **kwargs)

    def test_kmax16_end_to_end_binaries_roles_and_targets(self):
        rows, od_rows = self.mixed_rows()
        plan = prod.plan_training_set(rows, od_rows, source_sha256=fixtures.SRC, k_max=16)
        manifest = self.produce(rows, od_rows, "out16", k_max=16)
        self.assertEqual(manifest["status"], "PASS", manifest)
        self.assertEqual(manifest["feasibility"]["k_max"], 16)
        out = self.tmp / "out16"
        meta = json.loads((out / "meta.json").read_text())
        vocab = prod.format_mod.load_vocab_json(out / "vocab.json")
        self.assertEqual(meta["k_max"], 16)
        self.assertTrue(prod.format_mod.validate_metadata(meta, vocab, k_max=16))
        self.assertEqual(
            set(meta["option_roles"]["option_number_ids"]),
            {str(k) for k in range(1, 17)})
        for split in ("train", "val", "test"):
            idxs = [i for i in plan["members"] if plan["split_of"][i] == split]
            n = (out / f"{split}_len.bin").stat().st_size // 4
            self.assertEqual(n, len(idxs))
            self.assertEqual((out / f"{split}_target.bin").stat().st_size, n * 16 * 4)
            ks = struct.unpack(f"<{n}i", (out / f"{split}_k.bin").read_bytes())
            targets = struct.unpack(f"<{n * 16}f", (out / f"{split}_target.bin").read_bytes())
            for pos, i in enumerate(idxs):
                entry = plan["deduped"][i]
                k = entry["converted"]["k"]
                self.assertEqual(ks[pos], k)
                expected = list(entry["row"]["target_distribution"]) + [0.0] * (16 - k)
                for got, want in zip(targets[pos * 16:(pos + 1) * 16], expected):
                    self.assertAlmostEqual(got, want, places=6)

    def test_kmax8_control_marks_wide_rows_and_kmax17_fails_closed(self):
        rows, od_rows = self.mixed_rows()
        entry = prod.validate_and_convert(rows[0], 0)[0]
        self.assertEqual(entry["converted"]["k"], 16)
        self.assertEqual(prod.feasibility_exclusion(entry, 1024, 8), "k_over_max")
        self.assertIsNone(prod.feasibility_exclusion(entry, 1024, 16))
        with self.assertRaises(ValueError):
            self.produce(rows, od_rows, "out17", k_max=17)

    def test_cli_kmax16_end_to_end_and_kmax17_rejection(self):
        rows, od_rows = self.mixed_rows()
        rows_path = self.tmp / "rows.jsonl"
        od_path = self.tmp / "od.jsonl"
        rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        od_path.write_text("".join(json.dumps(row) + "\n" for row in od_rows))
        source_sha = hashlib.sha256(rows_path.read_bytes()).hexdigest()

        def args(out_name, k_max):
            return [
                "--rows-jsonl", str(rows_path), "--od-jsonl", str(od_path),
                "--allow-synthetic-od", "--source-sha256", source_sha,
                "--out-dir", str(self.tmp / out_name), "--vocab-target", "256",
                "--k-max", str(k_max), "--no-require-ignored",
            ]

        with contextlib.redirect_stdout(io.StringIO()):
            rc = prod.main(args("cli16", 16))
        self.assertEqual(rc, 0)
        meta = json.loads((self.tmp / "cli16" / "meta.json").read_text())
        self.assertEqual(meta["k_max"], 16)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            prod.main(args("cli17", 17))

    def test_default_and_explicit_kmax8_outputs_are_byte_identical(self):
        rows, od_rows = fixtures.make_small_dataset()
        default_manifest = self.produce(rows, od_rows, "default8")
        explicit_manifest = self.produce(rows, od_rows, "explicit8", k_max=8)
        self.assertEqual(default_manifest["status"], "PASS")
        self.assertEqual(explicit_manifest["status"], "PASS")
        default_files = sorted(p.name for p in (self.tmp / "default8").iterdir())
        explicit_files = sorted(p.name for p in (self.tmp / "explicit8").iterdir())
        self.assertEqual(default_files, explicit_files)
        for name in default_files:
            self.assertEqual(
                (self.tmp / "default8" / name).read_bytes(),
                (self.tmp / "explicit8" / name).read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
