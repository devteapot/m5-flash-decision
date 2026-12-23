"""Deterministic CommonsenseQA fetch/adapt provenance probe (review only).

Scope is deliberately limited to the lead's exact-SHA review request:
- fetch: pin the HF revision, MIT README, and canonical raw-input SHA-256;
- adapt: verify that raw input and deterministically route rows through
  external_source_adapters.adapt_commonsense_qa, emitting aggregate counts and
  SHA-256 evidence only.

There is no plan or pack command and no training path. Optional adapted JSONL
materialization is only for a reviewer's independent private rerun; it is
written mode 0600 inside a mode 0700 git-ignored cache and is never tracked.

Usage:
  python3 commonsense_qa_probe.py fetch --cache-dir <ignored> \
    --od-jsonl <pinned-od.jsonl> --out <report.json>
  python3 commonsense_qa_probe.py adapt --cache-dir <ignored> \
    --od-jsonl <pinned-od.jsonl> --provenance <report.json> \
    --out <report.json> [--materialize]

The OD reference path is an explicit CLI parameter, never a machine-specific
default. Each aggregate report has a detached <report-stem>.audit.json sidecar
that audits the exact final report bytes; neither file contains raw rows/IDs/text.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DATASET = "tau/commonsense_qa"
REVISION = "94630fe30dad47192a8546eb75f094926d47e155"
README_SHA256 = "172917e887dcc013fe0f0bd6aa8c810aea1e2be67d3bc7ff63e9b9d92075cc34"
RAW_JSONL_SHA256 = "59fff658cd2f6a9332473c021b693827346f67036dadc2cdaaf1d2ad5751128b"
EXPECTED_ADAPTED_SHA256 = "c7fe508c08962006e9e29f15b702979b07385f368af9a0739287ec172a39a95b"
ROW_COUNT = 1000
PAGE_SIZE = 100
DS_SERVER = "https://datasets-server.huggingface.co"
HF_API = "https://huggingface.co"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapters = _load("csqa_probe_adapters", HERE / "external_source_adapters.py")
smoke = _load("csqa_probe_smoke", HERE / "external_source_smoke.py")
prod = _load("csqa_probe_producer", HERE / "realnl_training_producer.py")
OD_JSONL_SHA256 = prod.db.OD_JSONL_SHA256


def require_git_ignored(cache_dir: Path) -> Path:
    """Fail closed before any caller-supplied cache write.

    Raw and adapted JSONL may only live below an ignored path inside this
    worktree.  ``git check-ignore`` also works for a not-yet-created directory
    when an existing ignore rule covers it.
    """
    path = Path(cache_dir).expanduser().resolve()
    try:
        relative = path.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise ValueError(
            "cache directory must be inside the repository and git-ignored: %s"
            % path) from exc
    result = subprocess.run(
        ["git", "check-ignore", "--", str(relative)], cwd=str(REPO_ROOT),
        capture_output=True, text=True)
    if result.returncode != 0:
        raise ValueError(
            "cache directory is not git-ignored: %s" % path)
    return path


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    return _sha256(Path(path).read_bytes())


def _get(url: str, *, params=None, raw=False):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        url, headers={"User-Agent": "pod-corpora-csqa-probe/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = response.read()
    return payload if raw else json.loads(payload.decode("utf-8"))


def canonical_jsonl(rows) -> bytes:
    """Canonical raw/adapted serialization used by the SHA provenance pins."""
    return b"".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n"
        for row in rows)


def parse_jsonl(data: bytes):
    rows = []
    for line_number, raw in enumerate(data.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("invalid JSONL at line %d: %s" % (line_number, exc)) from exc
        if not isinstance(value, dict):
            raise ValueError("JSONL line %d is not an object" % line_number)
        rows.append(value)
    return rows


def verify_raw_bytes(data: bytes, *, expected_sha: str, expected_rows: int):
    actual_sha = _sha256(data)
    if actual_sha != expected_sha:
        raise ValueError("raw input SHA-256 mismatch: got %s, pinned %s"
                         % (actual_sha, expected_sha))
    rows = parse_jsonl(data)
    if len(rows) != expected_rows:
        raise ValueError("raw input row count mismatch: got %d, pinned %d"
                         % (len(rows), expected_rows))
    return rows


def download_raw(cache_dir: Path):
    """Fetch and verify the exact pinned sample; no adaptation or pack output."""
    cache_dir = require_git_ignored(cache_dir)
    info = _get("%s/api/datasets/%s" % (HF_API, DATASET))
    if info.get("sha") != REVISION:
        raise ValueError("dataset revision mismatch: got %s, pinned %s"
                         % (info.get("sha"), REVISION))
    readme_url = "%s/datasets/%s/raw/%s/README.md" % (HF_API, DATASET, REVISION)
    readme = _get(readme_url, raw=True)
    readme_sha = _sha256(readme)
    if readme_sha != README_SHA256:
        raise ValueError("README SHA-256 mismatch: got %s, pinned %s"
                         % (readme_sha, README_SHA256))

    rows = []
    urls = []
    for offset in range(0, ROW_COUNT, PAGE_SIZE):
        params = {"dataset": DATASET, "config": "default", "split": "train",
                  "revision": REVISION, "offset": offset, "length": PAGE_SIZE}
        payload = _get("%s/rows" % DS_SERVER, params=params)
        batch = [entry["row"] for entry in payload.get("rows", [])]
        urls.append("%s/rows?%s" % (DS_SERVER, urllib.parse.urlencode(params)))
        rows.extend(batch)
        if len(batch) < PAGE_SIZE:
            break
    data = canonical_jsonl(rows)
    rows = verify_raw_bytes(
        data, expected_sha=RAW_JSONL_SHA256, expected_rows=ROW_COUNT)

    cache_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(cache_dir, 0o700)
    raw_path = cache_dir / "raw.jsonl"
    if raw_path.exists() and raw_path.read_bytes() != data:
        raise ValueError("existing raw.jsonl differs from the pinned fetch")
    raw_path.write_bytes(data)
    os.chmod(raw_path, 0o600)
    metadata = {
        "dataset": DATASET,
        "revision": REVISION,
        "readme_sha256": readme_sha,
        "readme_url": readme_url,
        "request_urls": urls,
        "row_keys": sorted(set().union(*(row.keys() for row in rows))),
        "config": "default",
        "split": "train",
    }
    return raw_path, rows, metadata


def build_provenance(rows, metadata) -> dict:
    return {
        "schema": "commonsense-qa-input-provenance-v1",
        "aggregate_only": True,
        "raw_rows_ids_text_emitted": False,
        "training_authorized": False,
        "integration_go": False,
        "pack_produced": False,
        "dataset": DATASET,
        "revision": REVISION,
        "config": metadata["config"],
        "split": metadata["split"],
        "row_count": len(rows),
        "raw_jsonl_sha256": RAW_JSONL_SHA256,
        "raw_sha256_verified": True,
        "readme_sha256": metadata["readme_sha256"],
        "readme_url": metadata["readme_url"],
        "request_urls": metadata["request_urls"],
        "row_keys": metadata["row_keys"],
        "serialization": "json.dumps(sort_keys=True, ensure_ascii=False) + newline per row",
        "raw_cache_file": "raw.jsonl",
        "license_evidence": adapters.LICENSE_EVIDENCE["commonsense_qa"],
        "code_hashes": {
            "commonsense_qa_probe.py": _file_sha256(HERE / "commonsense_qa_probe.py"),
            "external_source_adapters.py": _file_sha256(HERE / "external_source_adapters.py"),
        },
    }


def load_verified_raw(cache_dir: Path, provenance_path: Path, *,
                      expected_sha=RAW_JSONL_SHA256, expected_rows=ROW_COUNT,
                      require_code_match=True):
    provenance = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
    expected = {
        "schema": "commonsense-qa-input-provenance-v1",
        "dataset": DATASET,
        "revision": REVISION,
        "readme_sha256": README_SHA256,
        "raw_jsonl_sha256": expected_sha,
        "row_count": expected_rows,
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise ValueError("provenance %s mismatch: got %r, expected %r"
                             % (key, provenance.get(key), value))
    if require_code_match:
        current = {
            "commonsense_qa_probe.py": _file_sha256(HERE / "commonsense_qa_probe.py"),
            "external_source_adapters.py": _file_sha256(HERE / "external_source_adapters.py"),
        }
        if provenance.get("code_hashes") != current:
            raise ValueError("provenance code hashes do not match the exact submission")
    data = (Path(cache_dir) / "raw.jsonl").read_bytes()
    rows = verify_raw_bytes(
        data, expected_sha=expected_sha, expected_rows=expected_rows)
    return rows, provenance


def adapt_rows(rows):
    adapted = []
    skip_reasons = Counter()
    for row in rows:
        converted, reason = adapters.adapt_commonsense_qa(row)
        if reason is not None:
            skip_reasons[reason] += 1
        if converted is not None:
            adapted.append(converted)
    native = {
        "unique_ids": len({json.dumps(row.get("id"), sort_keys=True,
                                      ensure_ascii=False) for row in rows}),
        "unique_questions": len({json.dumps(row.get("question"), sort_keys=True,
                                            ensure_ascii=False) for row in rows}),
        "unique_choice_text_lists": len({json.dumps(
            (row.get("choices") or {}).get("text"), sort_keys=True,
            ensure_ascii=False) for row in rows}),
        "choice_count_histogram": dict(Counter(
            len((row.get("choices") or {}).get("text") or []) for row in rows)),
    }
    details = {
        "input_rows": len(rows),
        "adapted_rows": len(adapted),
        "skip_reasons": dict(sorted(skip_reasons.items())),
        "adapted_sha256": smoke._canonical_jsonl_sha(adapted),
        "k_histogram": dict(Counter(len(row["options"]) for row in adapted)),
        "native_separation": native,
    }
    return adapted, details


def build_adaptation_report(rows, provenance, provenance_sha256: str):
    adapted, details = adapt_rows(rows)
    repeated, repeated_details = adapt_rows(rows)
    deterministic = adapted == repeated and details == repeated_details
    if not deterministic:
        raise RuntimeError("non-deterministic adaptation detected")
    report = {
        "schema": "commonsense-qa-adaptation-v1",
        "aggregate_only": True,
        "raw_rows_ids_text_emitted": False,
        "training_authorized": False,
        "integration_go": False,
        "producer_plan_executed": False,
        "pack_produced": False,
        "dataset": DATASET,
        "revision": REVISION,
        "raw_input_sha256": provenance["raw_jsonl_sha256"],
        "raw_provenance_sha256": provenance_sha256,
        "deterministic_repeat_identical": deterministic,
        "adaptation": {
            "input_rows": details["input_rows"],
            "adapted_rows": details["adapted_rows"],
            "skip_reasons": details["skip_reasons"],
        },
        "adapted_sha256": details["adapted_sha256"],
        "k_histogram": details["k_histogram"],
        "native_separation": details["native_separation"],
        "mapping_note": adapters.MAPPING_NOTES["commonsense_qa"],
        "license_evidence": adapters.LICENSE_EVIDENCE["commonsense_qa"],
        "code_hashes": {
            "commonsense_qa_probe.py": _file_sha256(HERE / "commonsense_qa_probe.py"),
            "external_source_adapters.py": _file_sha256(HERE / "external_source_adapters.py"),
        },
    }
    return report, adapted


def _report_bytes(report) -> bytes:
    return (json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False)
            .encode("utf-8") + b"\n")


def _write_new_or_identical(path: Path, data: bytes, *, mode: int) -> None:
    path = Path(path)
    if path.exists() and path.read_bytes() != data:
        raise ValueError("refusing to overwrite a different artifact: %s" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.chmod(path, mode)


def audit_sidecar_path(out: Path) -> Path:
    out = Path(out)
    if out.suffix == ".json":
        return out.with_name(out.stem + ".audit.json")
    return out.with_name(out.name + ".audit.json")


def load_od_reference(path) -> tuple:
    """Read the explicit, caller-supplied OD reference once and verify its pin."""
    if not path:
        raise ValueError("--od-jsonl is required; no machine-specific OD default")
    od_path = Path(path).expanduser().resolve()
    try:
        od_rows, od_sha = prod._read_jsonl_single_buffer(od_path)
    except OSError as exc:
        raise ValueError("unable to read explicit OD reference: %s" % od_path) from exc
    if od_sha != OD_JSONL_SHA256:
        raise ValueError(
            "pinned OD reference SHA-256 mismatch: got %s, pinned %s"
            % (od_sha, OD_JSONL_SHA256))
    return od_rows, od_path, od_sha


def write_aggregate_report(report, out: Path, *, od_jsonl) -> bytes:
    """Publish aggregate bytes only after auditing those exact final bytes.

    The report cannot contain its own final-byte hash, so evidence is detached
    in ``<report-stem>.audit.json``.  Both the report and sidecar are audited
    under their real artifact names before either is written.
    """
    out = Path(out)
    sidecar_path = audit_sidecar_path(out)
    od_rows, od_path, od_sha = load_od_reference(od_jsonl)
    data = _report_bytes(report)
    audit = prod.measure.aggregate_output_audit(
        {out.name: data.decode("utf-8")}, rows=od_rows)
    if not audit["ok"]:
        raise RuntimeError("aggregate output audit failed; report not written")
    audit_record = {
        "schema": "commonsense-qa-final-byte-audit-v1",
        "aggregate_only": True,
        "raw_rows_ids_text_emitted": False,
        "report_file": out.name,
        "report_sha256": _sha256(data),
        "report_bytes": len(data),
        "audit": audit,
        "od_reference": {
            "path": str(od_path),
            "sha256": od_sha,
            "rows": len(od_rows),
            "sha256_verified": True,
        },
    }
    sidecar_data = _report_bytes(audit_record)
    sidecar_audit = prod.measure.aggregate_output_audit(
        {sidecar_path.name: sidecar_data.decode("utf-8")}, rows=od_rows)
    if not sidecar_audit["ok"]:
        raise RuntimeError("aggregate audit sidecar failed; report not written")
    for path, payload in ((out, data), (sidecar_path, sidecar_data)):
        if path.exists() and path.read_bytes() != payload:
            raise ValueError("refusing to overwrite a different artifact: %s" % path)
    _write_new_or_identical(out, data, mode=0o644)
    _write_new_or_identical(sidecar_path, sidecar_data, mode=0o644)
    return data


def _print_report_result(args, data, **extra) -> None:
    sidecar = audit_sidecar_path(Path(args.out))
    print(json.dumps({
        "out": args.out,
        "out_sha256": _sha256(data),
        "audit_sidecar": str(sidecar),
        "audit_sidecar_sha256": _file_sha256(sidecar),
        "final_report_bytes_audited": True,
        **extra,
    }, indent=2, sort_keys=True))


def cmd_fetch(args) -> int:
    raw_path, rows, metadata = download_raw(Path(args.cache_dir))
    report = build_provenance(rows, metadata)
    data = write_aggregate_report(report, Path(args.out), od_jsonl=args.od_jsonl)
    _print_report_result(
        args, data, raw_path=str(raw_path), raw_jsonl_sha256=RAW_JSONL_SHA256,
        rows=len(rows), revision=REVISION, readme_sha256=README_SHA256,
        pack_produced=False)
    return 0


def cmd_adapt(args) -> int:
    cache_dir = require_git_ignored(Path(args.cache_dir))
    provenance_path = Path(args.provenance)
    rows, provenance = load_verified_raw(cache_dir, provenance_path)
    report, adapted = build_adaptation_report(
        rows, provenance, _file_sha256(provenance_path))
    if report["adapted_sha256"] != EXPECTED_ADAPTED_SHA256:
        raise ValueError("adapted SHA-256 mismatch: got %s, expected %s"
                         % (report["adapted_sha256"], EXPECTED_ADAPTED_SHA256))
    data = write_aggregate_report(report, Path(args.out), od_jsonl=args.od_jsonl)
    materialized = None
    if args.materialize:
        materialized = cache_dir / "adapted.jsonl"
        adapted_bytes = canonical_jsonl(adapted)
        if _sha256(adapted_bytes) != report["adapted_sha256"]:
            raise RuntimeError("materialized adapted SHA-256 mismatch")
        _write_new_or_identical(materialized, adapted_bytes, mode=0o600)
        os.chmod(cache_dir, 0o700)
    _print_report_result(
        args, data, raw_input_sha256=report["raw_input_sha256"],
        adapted_sha256=report["adapted_sha256"],
        adapted_rows=report["adaptation"]["adapted_rows"],
        deterministic_repeat_identical=report["deterministic_repeat_identical"],
        materialized_private_jsonl=str(materialized) if materialized else None,
        producer_plan_executed=False, pack_produced=False)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="fetch and pin raw-input provenance only")
    fetch.add_argument("--cache-dir", required=True)
    fetch.add_argument("--od-jsonl", required=True,
                       help="explicit pinned OD reference JSONL; no default path")
    fetch.add_argument("--out", required=True)
    fetch.set_defaults(func=cmd_fetch)
    adapt = sub.add_parser("adapt", help="verify raw input and adapt deterministically")
    adapt.add_argument("--cache-dir", required=True)
    adapt.add_argument("--od-jsonl", required=True,
                       help="explicit pinned OD reference JSONL; no default path")
    adapt.add_argument("--provenance", required=True)
    adapt.add_argument("--out", required=True)
    adapt.add_argument("--materialize", action="store_true",
                       help="optional private adapted JSONL for independent review")
    adapt.set_defaults(func=cmd_adapt)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
