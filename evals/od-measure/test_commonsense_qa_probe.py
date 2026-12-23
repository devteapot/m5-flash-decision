"""Synthetic-only tests for commonsense_qa_probe.py (no network/real OD)."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = _load("test_csqa_probe", HERE / "commonsense_qa_probe.py")
fixtures = _load("test_csqa_fixtures", HERE / "test_external_source_adapters.py")


class CommonsenseQAProbeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="csqa-probe-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_raw_sha_verification_and_tamper_rejection(self):
        rows = [fixtures.make_csqa_row(1), fixtures.make_csqa_row(2)]
        data = probe.canonical_jsonl(rows)
        pin = hashlib.sha256(data).hexdigest()
        self.assertEqual(probe.parse_jsonl(data), rows)
        self.assertEqual(
            probe.verify_raw_bytes(data, expected_sha=pin, expected_rows=2), rows)
        with self.assertRaises(ValueError):
            probe.verify_raw_bytes(data + b"\n", expected_sha=pin, expected_rows=2)
        with self.assertRaises(ValueError):
            probe.verify_raw_bytes(data, expected_sha=pin, expected_rows=3)
        malformed = b"{not-json}\n"
        malformed_pin = hashlib.sha256(malformed).hexdigest()
        with self.assertRaises(ValueError):
            probe.verify_raw_bytes(
                malformed, expected_sha=malformed_pin, expected_rows=1)

    def test_download_raw_mocked_and_fail_closed(self):
        rows = [fixtures.make_csqa_row(10), fixtures.make_csqa_row(11)]
        data = probe.canonical_jsonl(rows)
        raw_pin = hashlib.sha256(data).hexdigest()
        readme = b"The dataset is licensed under the MIT License.\n"
        readme_pin = hashlib.sha256(readme).hexdigest()
        row_params = []

        def fake_get(url, *, params=None, raw=False):
            if "/api/datasets/" in url:
                return {"sha": probe.REVISION}
            if url.endswith("/README.md"):
                return readme
            if url.endswith("/rows"):
                row_params.append(dict(params))
                return {"rows": [{"row": row} for row in rows]}
            raise AssertionError(url)

        with mock.patch.object(probe, "_get", side_effect=fake_get), \
                mock.patch.object(probe, "require_git_ignored",
                                  side_effect=lambda path: Path(path)), \
                mock.patch.object(probe, "ROW_COUNT", 2), \
                mock.patch.object(probe, "PAGE_SIZE", 2), \
                mock.patch.object(probe, "RAW_JSONL_SHA256", raw_pin), \
                mock.patch.object(probe, "README_SHA256", readme_pin):
            raw_path, loaded, metadata = probe.download_raw(self.tmp)
            self.assertEqual(loaded, rows)
            self.assertEqual(raw_path.read_bytes(), data)
            self.assertEqual(os.stat(raw_path).st_mode & 0o777, 0o600)
            self.assertEqual(len(metadata["request_urls"]), 1)
            self.assertEqual(row_params[0]["revision"], probe.REVISION)
            self.assertIn("revision=" + probe.REVISION,
                          metadata["request_urls"][0])
            raw_path.write_bytes(probe.canonical_jsonl([rows[0]]))
            with self.assertRaises(ValueError):
                probe.download_raw(self.tmp)

    def test_cache_ignore_is_enforced_before_any_write_or_fetch(self):
        ignored = probe.REPO_ROOT / "evals/od-measure/.cache/csqa-probe-test"
        self.assertEqual(probe.require_git_ignored(ignored), ignored.resolve())
        not_ignored = probe.HERE / "csqa-probe-test-not-ignored"
        with self.assertRaises(ValueError):
            probe.require_git_ignored(not_ignored)
        with self.assertRaises(ValueError):
            probe.require_git_ignored(self.tmp)
        with mock.patch.object(probe, "_get") as get:
            with self.assertRaises(ValueError):
                probe.download_raw(not_ignored)
            get.assert_not_called()
        args = SimpleNamespace(
            cache_dir=str(not_ignored), od_jsonl="unused",
            provenance=str(self.tmp / "provenance.json"),
            out=str(self.tmp / "report.json"), materialize=True)
        with mock.patch.object(probe, "load_verified_raw") as load:
            with self.assertRaises(ValueError):
                probe.cmd_adapt(args)
            load.assert_not_called()
        self.assertFalse((self.tmp / "report.json").exists())

    def test_adapt_rows_deterministic_and_skip_counts(self):
        good_a = fixtures.make_csqa_row(20)
        good_b = fixtures.make_csqa_row(21)
        bad = fixtures.make_csqa_row(22)
        bad["question"] = ""
        rows = [good_a, bad, good_b]
        adapted_a, details_a = probe.adapt_rows(rows)
        adapted_b, details_b = probe.adapt_rows(rows)
        self.assertEqual(adapted_a, adapted_b)
        self.assertEqual(details_a, details_b)
        self.assertEqual(details_a["input_rows"], 3)
        self.assertEqual(details_a["adapted_rows"], 2)
        self.assertEqual(details_a["skip_reasons"], {"missing_question": 1})
        self.assertEqual(details_a["k_histogram"], {5: 2})
        self.assertEqual(details_a["native_separation"]["unique_ids"], 3)
        report, repeated = probe.build_adaptation_report(
            rows, {"raw_jsonl_sha256": "synthetic"}, "synthetic-provenance")
        self.assertEqual(repeated, adapted_a)
        self.assertTrue(report["deterministic_repeat_identical"])
        self.assertFalse(report["producer_plan_executed"])
        self.assertFalse(report["pack_produced"])
        self.assertEqual(report["adapted_sha256"], details_a["adapted_sha256"])

    def test_load_verified_raw_and_code_mismatch(self):
        rows = [fixtures.make_csqa_row(30), fixtures.make_csqa_row(31)]
        data = probe.canonical_jsonl(rows)
        pin = hashlib.sha256(data).hexdigest()
        (self.tmp / "raw.jsonl").write_bytes(data)
        provenance = {
            "schema": "commonsense-qa-input-provenance-v1",
            "dataset": probe.DATASET,
            "revision": probe.REVISION,
            "readme_sha256": probe.README_SHA256,
            "raw_jsonl_sha256": pin,
            "row_count": 2,
            "code_hashes": {},
        }
        path = self.tmp / "provenance.json"
        path.write_text(json.dumps(provenance))
        loaded, _ = probe.load_verified_raw(
            self.tmp, path, expected_sha=pin, expected_rows=2,
            require_code_match=False)
        self.assertEqual(loaded, rows)
        with self.assertRaises(ValueError):
            probe.load_verified_raw(
                self.tmp, path, expected_sha=pin, expected_rows=2,
                require_code_match=True)
        (self.tmp / "raw.jsonl").write_bytes(
            probe.canonical_jsonl([rows[0]]))
        with self.assertRaises(ValueError):
            probe.load_verified_raw(
                self.tmp, path, expected_sha=pin, expected_rows=2,
                require_code_match=False)

    def test_write_new_or_identical_refuses_overwrite(self):
        path = self.tmp / "report.json"
        probe._write_new_or_identical(path, b"same\n", mode=0o600)
        probe._write_new_or_identical(path, b"same\n", mode=0o600)
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        with self.assertRaises(ValueError):
            probe._write_new_or_identical(path, b"different\n", mode=0o600)

    def test_final_byte_sidecar_and_explicit_od_path(self):
        od_rows = [fixtures.make_od_row(901), fixtures.make_od_row(902)]
        od_path = self.tmp / "synthetic-od.jsonl"
        od_path.write_bytes(probe.canonical_jsonl(od_rows))
        od_sha = hashlib.sha256(od_path.read_bytes()).hexdigest()
        out = self.tmp / "aggregate.json"
        sidecar = self.tmp / "aggregate.audit.json"
        report = {"schema": "synthetic-aggregate-v1", "aggregate_only": True,
                  "row_count": 2}
        with mock.patch.object(probe, "OD_JSONL_SHA256", od_sha):
            data = probe.write_aggregate_report(report, out, od_jsonl=od_path)
            self.assertEqual(out.read_bytes(), data)
            self.assertEqual(sidecar, probe.audit_sidecar_path(out))
            evidence = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(evidence["report_file"], out.name)
            self.assertEqual(evidence["report_sha256"],
                             hashlib.sha256(data).hexdigest())
            self.assertEqual(evidence["report_bytes"], len(data))
            self.assertEqual(evidence["audit"]["artifacts"], [out.name])
            self.assertTrue(evidence["audit"]["ok"])
            self.assertEqual(evidence["od_reference"]["path"],
                             str(od_path.resolve()))
            self.assertEqual(evidence["od_reference"]["sha256"], od_sha)
            self.assertEqual(evidence["od_reference"]["rows"], 2)
            self.assertNotIn("aggregate_output_audit",
                             json.loads(data.decode("utf-8")))
            report_audit = probe.prod.measure.aggregate_output_audit(
                {out.name: out.read_text(encoding="utf-8")}, rows=od_rows)
            sidecar_audit = probe.prod.measure.aggregate_output_audit(
                {sidecar.name: sidecar.read_text(encoding="utf-8")}, rows=od_rows)
            self.assertEqual(report_audit, evidence["audit"])
            self.assertTrue(sidecar_audit["ok"])
            self.assertEqual(sidecar_audit["artifacts"], [sidecar.name])
            with self.assertRaises(ValueError):
                probe.load_od_reference(None)
            with self.assertRaises(ValueError):
                probe.load_od_reference(self.tmp / "missing.jsonl")

    def test_final_byte_audit_failure_writes_neither_artifact(self):
        od_rows = [fixtures.make_od_row(911)]
        od_path = self.tmp / "synthetic-od.jsonl"
        od_path.write_bytes(probe.canonical_jsonl(od_rows))
        od_sha = hashlib.sha256(od_path.read_bytes()).hexdigest()
        out = self.tmp / "leaking.json"
        sidecar = self.tmp / "leaking.audit.json"
        report = {"schema": "synthetic-aggregate-v1", "leak": od_rows[0]["id"]}
        with mock.patch.object(probe, "OD_JSONL_SHA256", od_sha):
            with self.assertRaises(RuntimeError):
                probe.write_aggregate_report(report, out, od_jsonl=od_path)
        self.assertFalse(out.exists())
        self.assertFalse(sidecar.exists())
        source = (probe.HERE / "commonsense_qa_probe.py").read_text(encoding="utf-8")
        self.assertNotIn("DEFAULT_OD_JSONL", source)

    def test_exact_review_pins(self):
        self.assertEqual(probe.REVISION,
                         "94630fe30dad47192a8546eb75f094926d47e155")
        self.assertEqual(probe.RAW_JSONL_SHA256,
                         "59fff658cd2f6a9332473c021b693827346f67036dadc2cdaaf1d2ad5751128b")
        self.assertEqual(probe.EXPECTED_ADAPTED_SHA256,
                         "c7fe508c08962006e9e29f15b702979b07385f368af9a0739287ec172a39a95b")
        self.assertEqual(
            probe.adapters.LICENSE_EVIDENCE["commonsense_qa"]["revision"],
            probe.REVISION)


if __name__ == "__main__":
    unittest.main()
