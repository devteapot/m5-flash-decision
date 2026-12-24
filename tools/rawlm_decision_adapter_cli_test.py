#!/usr/bin/env python3
"""Full-shape synthetic CLI integration test; never reads OD or a trained checkpoint.

Required inputs are the accepted Raw-LM meta/vocab and scale03 target data dir.
The Raw-LM checkpoint itself is generated synthetically with the production shape.
"""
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

SOURCE_SHA = "fb4e0399e85d833d01b53d5d59fb107fedb8e49a6b1b33704929082e6557c565"
TARGET_VOCAB_SHA = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac"
TARGET_ROLE_SHA = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a"
TARGET_IDENTITY = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874"
TARGET_META_SHA = "b8e9df065ba56655579f4e7cc3bd392b0d1fcbea651c8aef3d87cbaf5191e748"
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_private(path: Path) -> bytes:
    st = path.lstat()
    assert stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode), path
    assert stat.S_IMODE(st.st_mode) == 0o600, (path, oct(st.st_mode))
    assert stat.S_IMODE(path.parent.lstat().st_mode) == 0o700, path.parent
    return path.read_bytes()


def write_private(path: Path, data: bytes, mode: int = 0o600) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
    finally:
        os.close(fd)
    os.chmod(path, mode)


def raw_layout(v: int, d: int, layers: int, ff: int) -> int:
    return v * d + layers * (2 * d + 4 * d * d + 3 * d * ff) + d + d * v


def make_source() -> tuple[bytes, array.array]:
    v, d, h, layers, ff, seq = 16374, 128, 4, 4, 512, 1024
    count = raw_layout(v, d, layers, ff)
    assert count == 5241472
    header = struct.pack(
        "<8sI11iQQQ", b"M5RAWLM1", 1,
        v, d, h, layers, ff, seq, 0, 1, 2, 3, 4,
        44, 32768, count,
    )
    assert len(header) == 80
    values = array.array("f", (float(i % 19 - 9) + 0.125 * (i % 4) for i in range(count)))
    if sys.byteorder != "little":
        values.byteswap()
    return header + values.tobytes(), values


def parse_output(data: bytes) -> tuple[str, int, array.array]:
    assert len(data) == 12071516
    magic, fingerprint_len, identity_raw, count, payload_bytes = struct.unpack("<8sI64sQQ", data[:92])
    assert magic == b"M5CKPT1\0" and fingerprint_len == 64
    assert count == 3017856 and payload_bytes == count * 4
    assert len(data) == 92 + payload_bytes
    values = array.array("f")
    values.frombytes(data[92:])
    if sys.byteorder != "little":
        values.byteswap()
    assert len(values) == count
    assert all(math.isfinite(x) for x in values)
    return identity_raw.decode("ascii"), count, values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--source-meta", required=True)
    parser.add_argument("--source-vocab", required=True)
    parser.add_argument("--target-data-dir", required=True)
    args = parser.parse_args()
    binary = str(Path(args.binary).resolve())
    source_meta_path = Path(args.source_meta)
    source_vocab_path = Path(args.source_vocab)
    target_dir = Path(args.target_data_dir)
    assert stat.S_IMODE(target_dir.lstat().st_mode) == 0o700

    source_meta_bytes = read_private(source_meta_path)
    source_vocab_bytes = read_private(source_vocab_path)
    target_meta_bytes = read_private(target_dir / "meta.json")
    target_vocab_bytes = read_private(target_dir / "vocab.json")
    assert sha(source_vocab_bytes) == SOURCE_SHA
    assert sha(target_meta_bytes) == TARGET_META_SHA
    assert sha(target_vocab_bytes) == TARGET_VOCAB_SHA
    source_meta = json.loads(source_meta_bytes)
    target_meta = json.loads(target_meta_bytes)
    source_vocab = json.loads(source_vocab_bytes)
    target_vocab = json.loads(target_vocab_bytes)
    assert source_meta["tokenizer_identity"]["vocab_sha256"] == SOURCE_SHA
    assert target_meta["option_roles"]["role_image_sha256"] == TARGET_ROLE_SHA
    identity = sha(b"m5-checkpoint-identity-v1\n" + TARGET_ROLE_SHA.encode() + b"\n" + TARGET_VOCAB_SHA.encode())
    assert identity == TARGET_IDENTITY == target_meta["checkpoint_identity_sha256"]
    assert len(source_vocab) == 16374 and len(target_vocab) == 16384
    assert [source_vocab[x] for x in SPECIALS] == list(range(5))
    assert [target_vocab[x] for x in SPECIALS] == list(range(5))

    root = Path(tempfile.mkdtemp(prefix="rawlm-adapter-cli-test-"))
    os.chmod(root, 0o700)
    source_bytes, source_values = make_source()
    source_path = root / "synthetic-source.bin"
    write_private(source_path, source_bytes)
    source_sha = sha(source_bytes)
    output = root / "adapted.bin"
    report = root / "report.json"

    def command(out: Path, rep: Path) -> list[str]:
        return [
            binary,
            "--source-checkpoint", str(source_path),
            "--source-meta", str(source_meta_path),
            "--source-vocab", str(source_vocab_path),
            "--target-data-dir", str(target_dir),
            "--output", str(out), "--report", str(rep),
            "--expected-source-checkpoint-sha256", source_sha,
            "--expected-source-meta-sha256", sha(source_meta_bytes),
            "--expected-source-vocab-sha256", SOURCE_SHA,
            "--expected-target-meta-sha256", TARGET_META_SHA,
            "--expected-target-vocab-sha256", TARGET_VOCAB_SHA,
            "--expected-target-role-image-sha256", TARGET_ROLE_SHA,
            "--expected-target-identity-sha256", TARGET_IDENTITY,
        ]

    def run(out: Path, rep: Path) -> subprocess.CompletedProcess:
        return subprocess.run(command(out, rep), text=True, capture_output=True, timeout=120)

    def rejected(out: Path, rep: Path, label: str) -> None:
        result = run(out, rep)
        assert result.returncode != 0, (label, result.stdout, result.stderr)
        assert not out.exists() and not rep.exists(), (label, "unexpected output", result.stderr)

    result = run(output, report)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "RAWLM_DECISION_ADAPTER_PASS" in result.stdout
    assert stat.S_IMODE(output.lstat().st_mode) == 0o600
    assert stat.S_IMODE(report.lstat().st_mode) == 0o600
    output_bytes = output.read_bytes()
    report_bytes = report.read_bytes()
    report_data = json.loads(report_bytes)
    identity_actual, count, target_values = parse_output(output_bytes)
    assert identity_actual == TARGET_IDENTITY and count == 3017856
    assert sha(output_bytes) == report_data["output"]["sha256"]
    assert report_data["accounting"] == {
        "copied_floats": report_data["accounting"]["copied_floats"],
        "fresh_floats": report_data["accounting"]["fresh_floats"],
        "unused_source_floats": report_data["accounting"]["unused_source_floats"],
        "copied_embedding_rows": 7443,
        "fresh_embedding_rows": 8941,
        "unused_source_embedding_rows": 8931,
    }
    accounting = report_data["accounting"]
    assert accounting["copied_floats"] + accounting["fresh_floats"] == 3017856
    assert accounting["copied_floats"] + accounting["unused_source_floats"] == 5241472
    assert report_data["aliases"][4]["action"] == "fresh_seed42_rawlm_rejected_decide"
    assert sha(source_path.read_bytes()) == source_sha

    # Independently check every reported embedding mapping against token strings.
    expected_unused = set(range(16374))
    target_by_id = {v: k for k, v in target_vocab.items()}
    for row in report_data["embedding_rows"]:
        target_id = row["target_id"]
        token = target_by_id[target_id]
        expected_source = -1 if target_id == 4 else source_vocab.get(token, -1)
        assert row["source_id"] == expected_source, (target_id, token, row, expected_source)
        assert row["action"] == ("fresh_seed42" if expected_source < 0 else "copy")
        if expected_source >= 0:
            expected_unused.discard(expected_source)
            d = 128
            assert target_values[target_id*d:(target_id+1)*d] == source_values[expected_source*d:(expected_source+1)*d]
    assert set(report_data["source_unused_embedding_rows"]) == expected_unused
    assert len(expected_unused) == 8931

    # Existing outputs are never overwritten.
    before = (output_bytes, report_bytes)
    result = run(output, report)
    assert result.returncode != 0 and (output.read_bytes(), report.read_bytes()) == before

    bad_out, bad_report = root / "bad.bin", root / "bad.json"
    wrong = command(bad_out, bad_report)
    wrong[wrong.index("--expected-source-checkpoint-sha256") + 1] = "0" * 64
    result = subprocess.run(wrong, text=True, capture_output=True, timeout=120)
    assert result.returncode != 0 and not bad_out.exists() and not bad_report.exists()

    wrong = command(bad_out, bad_report)
    wrong[wrong.index("--expected-target-identity-sha256") + 1] = "0" * 64
    result = subprocess.run(wrong, text=True, capture_output=True, timeout=120)
    assert result.returncode != 0 and not bad_out.exists() and not bad_report.exists()

    os.symlink(source_path, bad_out)
    result = run(bad_out, bad_report)
    assert result.returncode != 0 and bad_out.is_symlink() and not bad_report.exists()
    bad_out.unlink()

    existing_report = root / "existing.json"
    write_private(existing_report, b"preserve-me")
    result = run(bad_out, existing_report)
    assert result.returncode != 0 and not bad_out.exists()
    assert existing_report.read_bytes() == b"preserve-me"

    public = root / "public"
    public.mkdir(mode=0o755)
    os.chmod(public, 0o755)
    result = run(public / "out.bin", public / "report.json")
    assert result.returncode != 0 and not (public / "out.bin").exists()

    insecure_source = root / "insecure-source.bin"
    write_private(insecure_source, source_bytes, mode=0o644)
    insecure_cmd = command(bad_out, bad_report)
    insecure_cmd[insecure_cmd.index("--source-checkpoint") + 1] = str(insecure_source)
    result = subprocess.run(insecure_cmd, text=True, capture_output=True, timeout=120)
    assert result.returncode != 0 and not bad_out.exists() and not bad_report.exists()

    linked_source = root / "linked-source.bin"
    os.symlink(source_path, linked_source)
    linked_cmd = command(bad_out, bad_report)
    linked_cmd[linked_cmd.index("--source-checkpoint") + 1] = str(linked_source)
    result = subprocess.run(linked_cmd, text=True, capture_output=True, timeout=120)
    assert result.returncode != 0 and not bad_out.exists() and not bad_report.exists()

    print("RAWLM_DECISION_ADAPTER_CLI_PASS checks=full_shape_mapping_and_7_rejections")
    print("synthetic_output_sha256=" + sha(output_bytes))
    print("report_sha256=" + sha(report_bytes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
