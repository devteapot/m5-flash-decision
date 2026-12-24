#!/usr/bin/env python3
"""Independent real-artifact tests for the D256 Stage-2 V2 transfer driver."""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile

ROOT = Path("/home/carlid/dev/m5-rig/private/pod-arch-d256-stage2-20261224T2308Z")
SOURCE_META = Path("/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223/meta.json")
SOURCE_VOCAB = Path("/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json")
TARGET = Path("/mnt/ssd/m5-datasets/synth-stage2-synthetic2357-20261224")
SOURCE_META_SHA = "e4ec9733b42d7fbdd6da86db1db48374e3d1bf904bc3e027766083ae92014cd5"
SOURCE_VOCAB_SHA = "fb4e0399e85d833d01b53d5d59fb107fedb8e49a6b1b33704929082e6557c565"
TARGET_META_SHA = "452c5878bc322525c8b2f5a3067af5fa0ea6336f9178a900317447459a1dced1"
TARGET_VOCAB_SHA = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac"
TARGET_ROLE_SHA = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a"
D128_LAYOUT = "d1a7250e4fcae2913c24a2fd2e600509eaf882c80e10edf7f9b2d165ae82f504"
D128_IDENTITY = "559c9c36ca1658a41cf16c27959a00c89f7188769844dbe62cb29ebf83d6c1d4"
D256_LAYOUT = "9bb4e46913aff7e09b95a1c8f01bf39765079812405ec0c69135876d251733fa"
D256_IDENTITY = "45219d24ce885299a3b7081e2e441832880925c5b5b93726b3e1ca9105fa6cfa"

ARMS = [
    {
        "name": "d256-best36864",
        "source": Path("/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d256-best28672-lowlr8192-20261224T2138Z/checkpoint-best.bin"),
        "source_sha": "df6504dfd5fc78d8236d8c94a63b77b66e9e51fd82449ef9a96712d64d1cbce9",
        "evidence": Path("/home/carlid/dev/m5-rig/logs/pod-oov-stage1-d256-best28672-lowlr8192-39f3f72f-collection-20261224.json"),
        "evidence_sha": "06c8044fd57db633b7373aa4abde17100dba333b85220ca14e0ff954420938d5",
        "local_step": 8192, "global_step": 36864,
        "d_model": 256, "n_heads": 8, "n_layers": 4, "d_ff": 1024,
        "source_params": 12580096, "target_params": 7837952,
        "layout": D256_LAYOUT, "identity": D256_IDENTITY,
        "init_sha": "469bebec2016344d0f6bbb1573d87a99fd476c197144e69ec090afbfb4f4df55",
        "report_sha": "2fb58efbbf548bfbec994f0088a0b36585c2b5d95b52bbeeebce74c22b08af6d",
    },
    {
        "name": "d128-best141312",
        "source": Path("/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-best131072-constant16384-20261224T165100Z/checkpoint-best.bin"),
        "source_sha": "1a185d572cf33cad6713ff4a5a90887b2b91215f6fb4f797fbe2036d3b7fb47f",
        "evidence": Path("/home/carlid/dev/m5-rig/logs/pod-oov-stage1-best131072-constant16384-0792f060-collection-20261224.json"),
        "evidence_sha": "fb6a196be0d2f762c67a4ba9634edb8715fbc95c5636d5acb994f738f15f0623",
        "local_step": 10240, "global_step": 141312,
        "d_model": 128, "n_heads": 4, "n_layers": 4, "d_ff": 512,
        "source_params": 5241472, "target_params": 3017856,
        "layout": D128_LAYOUT, "identity": D128_IDENTITY,
        "init_sha": "37b70cbe1358ad50704b4f9b162d21f7143adf2411e0fd7beaa1fb287f6aa98a",
        "report_sha": "94028b311d3b531d6862f0aeb600611f7a4db0710e4e67a2f5f076a22b87487e",
    },
    {
        "name": "d128-step36864",
        "source": Path("/mnt/ssd/m5-rig-heavy-archive/20261224T1510Z/m5-rig/artifacts/pod-oov-stage1-65536-20261224T1109Z-f28f23f-capture/checkpoint-step00036864.bin"),
        "source_sha": "3ad607cad9e25acc15c4c6aec1b4b9c13dca2486484b5abb18e46545c77b0a27",
        "evidence": Path("/home/carlid/dev/m5-rig/logs/pod-oov-stage1-scale65536-de9af630-collection-20261224.json"),
        "evidence_sha": "6baec54bb7f68419a8e9baea70b42aa959004880f6eee82ef238650348816f2d",
        "local_step": 36864, "global_step": 36864,
        "d_model": 128, "n_heads": 4, "n_layers": 4, "d_ff": 512,
        "source_params": 5241472, "target_params": 3017856,
        "layout": D128_LAYOUT, "identity": D128_IDENTITY,
        "init_sha": "189143c73a0d9e4ec3c3e59179b9c1c310e3d68c037e7fdca68ef34c9b083225",
        "report_sha": "f0db6526b506fa2936bb5385d7a3113b137abccd46d82495973c6dd18a6b3822",
    },
]
for arm in ARMS:
    arm["init"] = ROOT / "real" / f"{arm['name']}-v2.bin"
    arm["report"] = ROOT / "real" / f"{arm['name']}-v2-report.json"


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_private(path: Path, *, private_parent: bool = True) -> bytes:
    info = path.lstat()
    parent = path.parent.lstat()
    assert stat.S_ISREG(info.st_mode) and not path.is_symlink(), path
    assert stat.S_IMODE(info.st_mode) == 0o600, (path, oct(info.st_mode))
    assert stat.S_ISDIR(parent.st_mode) and not path.parent.is_symlink(), path.parent
    if private_parent:
        assert stat.S_IMODE(parent.st_mode) == 0o700, (path.parent, oct(parent.st_mode))
    return path.read_bytes()


def write_new_json(path: Path, document: dict) -> None:
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
    os.chmod(path, 0o600)


def finite_floats(payload: bytes, expected: int) -> None:
    values = array.array("f")
    values.frombytes(payload)
    if sys.byteorder != "little":
        values.byteswap()
    assert len(values) == expected, (len(values), expected)
    assert all(math.isfinite(value) for value in values)


def parse_raw(data: bytes, arm: dict) -> None:
    fields = struct.unpack("<8sI11iQQQ", data[:80])
    (magic, version, vocab, d_model, heads, layers, ff, seq, pad, unk, bos, eos,
     rejected, seed, step, num_params) = fields
    assert magic == b"M5RAWLM1" and version == 1
    assert (vocab, d_model, heads, layers, ff, seq) == (
        16374, arm["d_model"], arm["n_heads"], arm["n_layers"], arm["d_ff"], 1024)
    assert (pad, unk, bos, eos, rejected) == (0, 1, 2, 3, 4)
    assert seed == 44 and step == arm["local_step"]
    assert num_params == arm["source_params"]
    assert len(data) == 80 + num_params * 4
    finite_floats(data[80:], num_params)


def parse_init(data: bytes, arm: dict) -> None:
    magic, fingerprint_size, identity, num_params, payload_bytes = struct.unpack(
        "<8sI64sQQ", data[:92])
    assert magic == b"M5CKPT2\0" and fingerprint_size == 64
    assert identity.decode() == arm["identity"]
    assert num_params == arm["target_params"] and payload_bytes == num_params * 4
    assert len(data) == 92 + payload_bytes
    finite_floats(data[92:], num_params)


def driver_argv(binary: Path, arm: dict, output: Path, report: Path,
                overrides: dict[str, str] | None = None) -> list[str]:
    values = {
        "--source-checkpoint": str(arm["source"]),
        "--source-evidence": str(arm["evidence"]),
        "--source-meta": str(SOURCE_META),
        "--source-vocab": str(SOURCE_VOCAB),
        "--target-data-dir": str(TARGET),
        "--output": str(output),
        "--report": str(report),
        "--expected-source-name": arm["name"],
        "--expected-source-step": str(arm["local_step"]),
        "--expected-source-global-step": str(arm["global_step"]),
        "--expected-source-checkpoint-sha256": arm["source_sha"],
        "--expected-source-evidence-sha256": arm["evidence_sha"],
        "--expected-source-meta-sha256": SOURCE_META_SHA,
        "--expected-source-vocab-sha256": SOURCE_VOCAB_SHA,
        "--expected-target-meta-sha256": TARGET_META_SHA,
        "--expected-target-vocab-sha256": TARGET_VOCAB_SHA,
        "--expected-target-role-image-sha256": TARGET_ROLE_SHA,
        "--expected-target-layout-sha256": arm["layout"],
        "--expected-target-identity-sha256": arm["identity"],
    }
    values.update(overrides or {})
    argv = [str(binary)]
    for key, value in values.items():
        argv.extend((key, value))
    return argv


def run_driver(binary: Path, arm: dict, output: Path, report: Path,
               overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(driver_argv(binary, arm, output, report, overrides),
                          capture_output=True, text=True, timeout=240)


def mark(coverage: bytearray, offset: int, count: int) -> None:
    assert offset >= 0 and count >= 0 and offset + count <= len(coverage), (offset, count, len(coverage))
    assert not any(coverage[offset:offset + count]), ("overlap", offset, count)
    coverage[offset:offset + count] = b"\x01" * count


def compare_bytes(actual: bytes, actual_offset: int, expected: bytes,
                  expected_offset: int, count: int) -> None:
    assert actual_offset >= 0 and expected_offset >= 0 and count >= 0
    assert actual[actual_offset:actual_offset + count] == expected[expected_offset:expected_offset + count]


def verify_evidence(arm: dict) -> None:
    # Central collection reports are mode 0600 in shared m5-rig/logs (0755).
    # Checkpoints and private adapted artifacts retain the 0700-parent check.
    evidence_bytes = read_private(arm["evidence"], private_parent=False)
    assert sha_bytes(evidence_bytes) == arm["evidence_sha"]
    document = json.loads(evidence_bytes)
    matches = [record for record in document["checkpoints"]
               if record.get("sha256") == arm["source_sha"]
               and record.get("name") == arm["source"].name]
    assert len(matches) == 1, arm["name"]
    record = matches[0]
    assert record["bytes"] == 80 + arm["source_params"] * 4
    assert record["mode"] == "0600"
    if arm["name"] == "d128-step36864":
        assert Path(record["path"]).name == arm["source"].name
        assert record["step"] == arm["local_step"] == arm["global_step"]
        assert record["header"]["step"] == arm["local_step"]
        assert record["header"]["num_params"] == arm["source_params"]
        assert record["remote_local_sha_match"] is True
    else:
        assert Path(record["path"]) == arm["source"]
        assert record["global_step"] == arm["global_step"]
        local = record.get("header_step", record.get("local_step"))
        assert local == arm["local_step"], (arm["name"], local)


def verify_arm(arm: dict, control: bytes) -> dict:
    source = read_private(arm["source"])
    assert sha_bytes(source) == arm["source_sha"]
    parse_raw(source, arm)
    verify_evidence(arm)
    init = read_private(arm["init"])
    assert sha_bytes(init) == arm["init_sha"]
    parse_init(init, arm)
    report_bytes = read_private(arm["report"])
    assert sha_bytes(report_bytes) == arm["report_sha"]
    report = json.loads(report_bytes)
    assert report["schema"] == "pod-arch-d256-stage2-adapter-report-v2"
    assert report["source"]["name"] == arm["name"]
    assert report["source"]["global_step"] == arm["global_step"]
    assert report["source"]["evidence_sha256"] == arm["evidence_sha"]
    assert report["source"]["config"]["step"] == arm["local_step"]
    assert report["source"]["num_params"] == arm["source_params"]
    assert report["target"]["identity_version"] == 2
    assert report["target"]["layout_sha256"] == arm["layout"]
    assert report["target"]["checkpoint_identity_sha256"] == arm["identity"]
    assert report["target"]["num_params"] == arm["target_params"]
    assert report["output"]["sha256"] == arm["init_sha"]
    assert report["output"]["bytes"] == len(init) and report["output"]["mode"] == "0600"
    assert all(report["verification"][key] for key in
               ("v1_rejected", "wrong_layout_rejected", "source_domain_rejected"))
    assert len(report["blocks"]) == 61 and len(report["aliases"]) == 5

    d = arm["d_model"]
    source_vocab = json.loads(read_private(SOURCE_VOCAB))
    target_vocab = json.loads(read_private(TARGET / "vocab.json"))
    assert len(source_vocab) == 16374 and len(target_vocab) == 16384
    assert set(source_vocab.values()) == set(range(16374))
    assert set(target_vocab.values()) == set(range(16384))
    target_by_id = {index: token for token, index in target_vocab.items()}
    assert len(set(source_vocab) & set(target_vocab)) == 7444
    source_coverage = bytearray(arm["source_params"])
    target_coverage = bytearray(arm["target_params"])
    mapping = []
    used_source = set()
    copied_rows = fresh_rows = 0
    for target_id in range(16384):
        token = target_by_id[target_id]
        source_id = source_vocab.get(token, -1) if target_id != 4 else -1
        action = "C" if source_id >= 0 else "F"
        mapping.append(f"T{target_id},{source_id},{action}\n")
        target_offset = target_id * d
        if action == "C":
            source_offset = source_id * d
            compare_bytes(init, 92 + target_offset * 4, source, 80 + source_offset * 4, d * 4)
            mark(target_coverage, target_offset, d)
            mark(source_coverage, source_offset, d)
            used_source.add(source_id)
            copied_rows += 1
        else:
            compare_bytes(init, 92 + target_offset * 4, control, target_offset * 4, d * 4)
            mark(target_coverage, target_offset, d)
            fresh_rows += 1
    unused_rows = [source_id for source_id in range(16374) if source_id not in used_source]
    for source_id in unused_rows:
        mark(source_coverage, source_id * d, d)
        mapping.append(f"U{source_id}\n")
    assert (copied_rows, fresh_rows, len(unused_rows)) == (7443, 8941, 8931)
    assert sha_bytes("".join(mapping).encode()) == report["embedding_map_sha256"]

    sums = {"copy": copied_rows * d, "fresh_seed42": fresh_rows * d,
            "unused_source": len(unused_rows) * d}
    for block in report["blocks"]:
        action = block["action"]
        count = block["floats"]
        sums[action] += count if not block["name"].startswith("tok_emb.") else 0
        if block["name"].startswith("tok_emb."):
            continue
        source_offset = block["source_offset"]
        target_offset = block["target_offset"]
        if action == "copy":
            compare_bytes(init, 92 + target_offset * 4, source, 80 + source_offset * 4, count * 4)
            mark(target_coverage, target_offset, count)
            mark(source_coverage, source_offset, count)
        elif action == "fresh_seed42":
            assert source_offset == -1
            compare_bytes(init, 92 + target_offset * 4, control, target_offset * 4, count * 4)
            mark(target_coverage, target_offset, count)
        elif action == "unused_source":
            assert target_offset == -1
            mark(source_coverage, source_offset, count)
        else:
            raise AssertionError(action)
    accounting = report["accounting"]
    assert sums["copy"] == accounting["copied_floats"]
    assert sums["fresh_seed42"] == accounting["fresh_floats"]
    assert sums["unused_source"] == accounting["unused_source_floats"]
    assert accounting["copied_floats"] + accounting["fresh_floats"] == arm["target_params"]
    assert accounting["copied_floats"] + accounting["unused_source_floats"] == arm["source_params"]
    assert accounting["copied_embedding_rows"] == copied_rows
    assert accounting["fresh_embedding_rows"] == fresh_rows
    assert accounting["unused_source_embedding_rows"] == len(unused_rows)
    assert all(source_coverage), "source coverage gap"
    assert all(target_coverage), "target coverage gap"
    return {
        "name": arm["name"], "init_sha256": arm["init_sha"],
        "report_sha256": arm["report_sha"], "source_sha256": arm["source_sha"],
        "evidence_sha256": arm["evidence_sha"], "local_step": arm["local_step"],
        "global_step": arm["global_step"], "target_params": arm["target_params"],
        "layout_sha256": arm["layout"], "v2_identity": arm["identity"],
        "accounting": accounting, "full_float_and_coverage_verify": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--init-dump", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert stat.S_IMODE(args.work_dir.lstat().st_mode) == 0o700
    assert stat.S_IMODE(args.out.parent.lstat().st_mode) == 0o700
    assert not args.out.exists()
    source_hashes_before = {arm["name"]: sha_file(arm["source"]) for arm in ARMS}

    with tempfile.TemporaryDirectory(prefix="transfer-verify-", dir=args.work_dir) as temporary:
        work = Path(temporary)
        os.chmod(work, 0o700)
        controls = {}
        for d_model, heads, ff, layout, identity, count in (
            (128, 4, 512, D128_LAYOUT, D128_IDENTITY, 3017856),
            (256, 8, 1024, D256_LAYOUT, D256_IDENTITY, 7837952),
        ):
            output = work / f"control-{d_model}.bin"
            result = subprocess.run(
                [str(args.init_dump), str(TARGET), str(d_model), str(heads), "4", str(ff), str(output)],
                capture_output=True, text=True, timeout=180)
            assert result.returncode == 0, result.stdout + result.stderr
            assert f"num_params={count}" in result.stdout
            assert f"layout_sha256={layout}" in result.stdout
            assert f"v2_identity={identity}" in result.stdout
            controls[d_model] = read_private(output)
            assert len(controls[d_model]) == count * 4
            finite_floats(controls[d_model], count)

        results = [verify_arm(arm, controls[arm["d_model"]]) for arm in ARMS]

        for arm in ARMS:
            output = work / f"{arm['name']}-repeat.bin"
            report = work / f"{arm['name']}-repeat.json"
            result = run_driver(args.binary, arm, output, report)
            assert result.returncode == 0, result.stdout + result.stderr
            assert read_private(output) == read_private(arm["init"])
            repeated_report = json.loads(read_private(report))
            production_report = json.loads(read_private(arm["report"]))
            repeated_report["output"]["path"] = production_report["output"]["path"]
            assert repeated_report == production_report
            before = read_private(output)
            result = run_driver(args.binary, arm, output, report)
            assert result.returncode != 0
            assert read_private(output) == before

        negative_names = []
        negative_overrides = [
            {"--expected-source-name": "d128-best141312"},
            {"--expected-source-step": "8193"},
            {"--expected-source-global-step": "36865"},
            {"--expected-source-checkpoint-sha256": "0" * 64},
            {"--expected-source-evidence-sha256": "0" * 64},
            {"--expected-source-meta-sha256": "0" * 64},
            {"--expected-target-meta-sha256": "0" * 64},
            {"--expected-target-layout-sha256": "0" * 64},
            {"--expected-target-identity-sha256": "0" * 64},
            {"--source-checkpoint": str(ARMS[1]["source"])},
            {"--source-evidence": str(ARMS[1]["evidence"])},
        ]
        treatment = ARMS[0]
        for index, overrides in enumerate(negative_overrides):
            output = work / f"negative-{index}.bin"
            report = work / f"negative-{index}.json"
            result = run_driver(args.binary, treatment, output, report, overrides)
            assert result.returncode != 0, (index, result.stdout)
            assert not output.exists() and not report.exists(), index
            negative_names.append(next(iter(overrides)))

        legacy_v2 = read_private(ROOT / "work" / "d128-legacy-migration-v2.bin")
        assert legacy_v2 == read_private(ARMS[1]["init"])
        legacy_v1_path = Path("/home/carlid/dev/m5-rig/private/pod-oov-adapter-bbest10240-20261224/real/bbest-step10240-adapted.bin")
        legacy_v1 = read_private(legacy_v1_path)
        assert sha_bytes(legacy_v1) == "8a1e0b8b99e5a8119a755012d97aecdf519e36775f8ff8040ad90eb3c1739ba4"
        assert legacy_v2[92:] == legacy_v1[92:]

    for arm in ARMS:
        assert sha_file(arm["source"]) == source_hashes_before[arm["name"]]
    document = {
        "schema": "pod-arch-d256-stage2-transfer-verify-v1",
        "status": "PASS",
        "arms": results,
        "deterministic_repeat_and_no_clobber": True,
        "negative_tests": negative_names,
        "negative_tests_passed": len(negative_names),
        "legacy_d128_v1_payload_and_v2_byte_identity": True,
        "legacy_v2_sha256": sha_bytes(legacy_v2),
        "source_preservation": True,
        "layout_cpu_log_sha256": sha_file(ROOT / "logs" / "layout-cpu.log"),
        "data_screen_sha256": sha_file(ROOT / "logs" / "od-screen-synthetic2357.json"),
        "raw_od_content": False,
        "quality_or_promotion_claim": False,
    }
    write_new_json(args.out, document)
    print(f"TRANSFER_VERIFY_PASS arms={len(results)} negatives={len(negative_names)} "
          f"sha256={sha_file(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
