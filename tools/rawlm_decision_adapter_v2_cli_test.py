#!/usr/bin/env python3
"""Fail-closed CLI tests for the strict v2 real-source allowlist.

Full-shape synthetic mapping positives live in the companion C++ test. This
script proves that synthetic or otherwise unlisted SHA pairs never bypass the
real driver, and that every rejected invocation leaves no new output/report.
No OD row, trained synthetic substitute, CUDA device, or network is used.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile

SOURCE_META_SHA = "e4ec9733b42d7fbdd6da86db1db48374e3d1bf904bc3e027766083ae92014cd5"
SOURCE_VOCAB_SHA = "fb4e0399e85d833d01b53d5d59fb107fedb8e49a6b1b33704929082e6557c565"
TARGET_META_SHA = "b8e9df065ba56655579f4e7cc3bd392b0d1fcbea651c8aef3d87cbaf5191e748"
TARGET_VOCAB_SHA = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac"
TARGET_ROLE_SHA = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a"
TARGET_IDENTITY = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874"
SOURCE_SHAS = {
    10240: "1a185d572cf33cad6713ff4a5a90887b2b91215f6fb4f797fbe2036d3b7fb47f",
}
# Retired pins kept as explicit rejected negatives, following the removed-32768
# pattern: the real former source/SHA is used so that re-adding any of these pins
# would make the matching regression fail instead of passing on an unrelated
# mismatch. 122880/131072 are the retired predecessor pair; 45056/65536 the pair
# before it; 32768 was removed earlier; 8192 is the retired init 01ebf1e8; 16384
# is the rejected B final 5eb894bb; 12288 is another real step of the same run.
# Global step 141312 is external metadata only and is never a header-step pin.
RETIRED_SOURCE_SHAS = {
    122880: "5e189367b6292860dd0968ae496e5e90e73b8cbdf3e5329713fb9be526f3e93d",
    131072: "2642e1420de9719883693528fa939ea5a0e5a1284b200818f23dbadd118b022f",
    45056: "09692a3e558aeafc3360d825c744251e7eb1336dad2f3f686b4e464bd8e15128",
    65536: "b79f9cd5bc113841c3167c0d257e0295f4dd3c0f2906a05242486c33616d36ea",
    32768: "1aa2a4b758f34b03a007297afe4322d43177ae70e84f55f8be62aca36669d74d",
    8192: "01ebf1e8805f38cb3706f52b0574b36ea0bbdb44adb39df8b809befec80cedaa",
    16384: "5eb894bb23c8c2672d2f86fd8fb80ad2dd20e188bffb8bad9f00ac6a10057f46",
    12288: "539ce700e1d3ee642a721a36c6eabee783b1e11889ea2744b65080ffb28f6a7b",
}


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
            assert written > 0
            view = view[written:]
    finally:
        os.close(fd)
    os.chmod(path, mode)


def raw_layout(v: int, d: int, layers: int, ff: int) -> int:
    return v * d + layers * (2 * d + 4 * d * d + 3 * d * ff) + d + d * v


def make_synthetic_source(step: int) -> bytes:
    v, d, h, layers, ff, seq = 16374, 128, 4, 4, 512, 1024
    count = raw_layout(v, d, layers, ff)
    assert count == 5241472
    header = struct.pack(
        "<8sI11iQQQ", b"M5RAWLM1", 1,
        v, d, h, layers, ff, seq, 0, 1, 2, 3, 4,
        44, step, count,
    )
    assert len(header) == 80
    values = array.array("f", (float(i % 19 - 9) + 0.125 * (i % 4) for i in range(count)))
    if sys.byteorder != "little":
        values.byteswap()
    return header + values.tobytes()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--source-meta", required=True)
    parser.add_argument("--source-vocab", required=True)
    parser.add_argument("--target-data-dir", required=True)
    parser.add_argument("--real-source-10240", required=True)
    parser.add_argument("--real-source-122880", required=True)
    parser.add_argument("--real-source-131072", required=True)
    parser.add_argument("--real-source-45056", required=True)
    parser.add_argument("--real-source-65536", required=True)
    parser.add_argument("--real-source-32768", required=True)
    parser.add_argument("--real-source-8192", required=True)
    parser.add_argument("--real-source-16384", required=True)
    parser.add_argument("--real-source-12288", required=True)
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args()

    binary = str(Path(args.binary).resolve())
    source_meta_path = Path(args.source_meta)
    source_vocab_path = Path(args.source_vocab)
    target_dir = Path(args.target_data_dir)
    real_sources = {10240: Path(args.real_source_10240)}
    retired_sources = {122880: Path(args.real_source_122880),
                       131072: Path(args.real_source_131072),
                       45056: Path(args.real_source_45056),
                       65536: Path(args.real_source_65536),
                       32768: Path(args.real_source_32768),
                       8192: Path(args.real_source_8192),
                       16384: Path(args.real_source_16384),
                       12288: Path(args.real_source_12288)}
    work_dir = Path(args.work_dir)
    assert stat.S_IMODE(work_dir.lstat().st_mode) == 0o700
    assert stat.S_IMODE(target_dir.lstat().st_mode) == 0o700

    source_meta_bytes = read_private(source_meta_path)
    source_vocab_bytes = read_private(source_vocab_path)
    target_meta_bytes = read_private(target_dir / "meta.json")
    target_vocab_bytes = read_private(target_dir / "vocab.json")
    assert sha(source_meta_bytes) == SOURCE_META_SHA
    assert sha(source_vocab_bytes) == SOURCE_VOCAB_SHA
    assert sha(target_meta_bytes) == TARGET_META_SHA
    assert sha(target_vocab_bytes) == TARGET_VOCAB_SHA
    for step, path in real_sources.items():
        assert sha(read_private(path)) == SOURCE_SHAS[step]
    for step, path in retired_sources.items():
        assert sha(read_private(path)) == RETIRED_SOURCE_SHAS[step]

    root = Path(tempfile.mkdtemp(prefix="rawlm-adapter-v2-cli-", dir=work_dir))
    os.chmod(root, 0o700)
    rejections = 0

    def command(source: Path, step: int, source_sha: str, out: Path, rep: Path,
                target: Path = target_dir) -> list[str]:
        return [
            binary,
            "--source-checkpoint", str(source),
            "--source-meta", str(source_meta_path),
            "--source-vocab", str(source_vocab_path),
            "--target-data-dir", str(target),
            "--output", str(out), "--report", str(rep),
            "--expected-source-step", str(step),
            "--expected-source-checkpoint-sha256", source_sha,
            "--expected-source-meta-sha256", SOURCE_META_SHA,
            "--expected-source-vocab-sha256", SOURCE_VOCAB_SHA,
            "--expected-target-meta-sha256", TARGET_META_SHA,
            "--expected-target-vocab-sha256", TARGET_VOCAB_SHA,
            "--expected-target-role-image-sha256", TARGET_ROLE_SHA,
            "--expected-target-identity-sha256", TARGET_IDENTITY,
        ]

    def paths(label: str) -> tuple[Path, Path]:
        return root / f"{label}.bin", root / f"{label}.json"

    def rejected(label: str, argv: list[str], out: Path, rep: Path) -> None:
        nonlocal rejections
        result = subprocess.run(argv, text=True, capture_output=True, timeout=120)
        assert result.returncode != 0, (label, result.stdout, result.stderr)
        assert not out.exists() and not rep.exists(), (label, "unexpected output")
        rejections += 1

    def real_command(label: str, step: int = 10240, source_sha: str | None = None,
                     expected_step: int | None = None, target: Path = target_dir):
        out, rep = paths(label)
        argv = command(real_sources[step], expected_step or step,
                       source_sha or SOURCE_SHAS[step], out, rep, target)
        return argv, out, rep

    # The new required argument is genuinely required.
    argv, out, rep = real_command("missing-step")
    index = argv.index("--expected-source-step")
    del argv[index:index + 2]
    rejected("missing-step", argv, out, rep)

    argv, out, rep = real_command("wrong-step", expected_step=10241)
    rejected("wrong-step", argv, out, rep)

    # External global step 141312 must never substitute for header/local step 10240.
    argv, out, rep = real_command("global-step-as-header-step", expected_step=141312)
    rejected("global-step-as-header-step", argv, out, rep)

    argv, out, rep = real_command("unlisted-step", expected_step=2048)
    rejected("unlisted-step", argv, out, rep)

    # Lead review O1: use each actual former source/SHA so re-adding its pin
    # would make this regression fail instead of passing on an unrelated mismatch.
    for step, path in retired_sources.items():
        out, rep = paths(f"removed-{step}")
        argv = command(path, step, RETIRED_SOURCE_SHAS[step], out, rep)
        rejected(f"removed-{step}", argv, out, rep)

    argv, out, rep = real_command("wrong-source-sha", source_sha=RETIRED_SOURCE_SHAS[16384])
    rejected("wrong-source-sha", argv, out, rep)

    # A full-shape synthetic checkpoint at the pinned step has no real-driver bypass.
    for step in (10240,):
        synthetic = root / f"synthetic-{step}.bin"
        synthetic_bytes = make_synthetic_source(step)
        write_private(synthetic, synthetic_bytes)
        out, rep = paths(f"synthetic-{step}-unlisted-sha")
        argv = command(synthetic, step, sha(synthetic_bytes), out, rep)
        rejected(f"synthetic-{step}-unlisted-sha", argv, out, rep)

    # Cross-vocab: swap two non-special numeric interface IDs without emitting tokens.
    cross_vocab_dir = root / "cross-vocab-target"
    cross_vocab_dir.mkdir(mode=0o700)
    os.chmod(cross_vocab_dir, 0o700)
    write_private(cross_vocab_dir / "meta.json", target_meta_bytes)
    vocab = json.loads(target_vocab_bytes)
    by_id = {value: key for key, value in vocab.items()}
    left_token, right_token = by_id[100], by_id[101]
    vocab[left_token], vocab[right_token] = vocab[right_token], vocab[left_token]
    write_private(cross_vocab_dir / "vocab.json",
                  json.dumps(vocab, ensure_ascii=False, separators=(",", ":")).encode())
    argv, out, rep = real_command("cross-vocab", target=cross_vocab_dir)
    rejected("cross-vocab", argv, out, rep)

    # Cross-role: alter only the role identity in an otherwise copied target meta.
    cross_role_dir = root / "cross-role-target"
    cross_role_dir.mkdir(mode=0o700)
    os.chmod(cross_role_dir, 0o700)
    meta = json.loads(target_meta_bytes)
    meta["option_roles"]["role_image_sha256"] = "0" * 64
    write_private(cross_role_dir / "meta.json",
                  json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
    write_private(cross_role_dir / "vocab.json", target_vocab_bytes)
    argv, out, rep = real_command("cross-role", target=cross_role_dir)
    rejected("cross-role", argv, out, rep)

    # Numeric special-ID mismatch is rejected; companion C++ tests prove ID 4 stays fresh.
    special_dir = root / "special-id-target"
    special_dir.mkdir(mode=0o700)
    os.chmod(special_dir, 0o700)
    meta = json.loads(target_meta_bytes)
    meta["decide_id"] = 3
    write_private(special_dir / "meta.json",
                  json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
    write_private(special_dir / "vocab.json", target_vocab_bytes)
    argv, out, rep = real_command("special-id", target=special_dir)
    rejected("special-id", argv, out, rep)

    argv, out, rep = real_command("wrong-target-identity")
    argv[argv.index("--expected-target-identity-sha256") + 1] = "0" * 64
    rejected("wrong-target-identity", argv, out, rep)

    # Existing destinations are preserved and no counterpart is created.
    argv, out, rep = real_command("existing-output")
    write_private(out, b"preserve-output-sentinel")
    result = subprocess.run(argv, text=True, capture_output=True, timeout=120)
    assert result.returncode != 0 and out.read_bytes() == b"preserve-output-sentinel"
    assert not rep.exists()
    rejections += 1

    argv, out, rep = real_command("existing-report")
    write_private(rep, b"preserve-report-sentinel")
    result = subprocess.run(argv, text=True, capture_output=True, timeout=120)
    assert result.returncode != 0 and rep.read_bytes() == b"preserve-report-sentinel"
    assert not out.exists()
    rejections += 1

    argv, out, rep = real_command("symlink-output")
    sentinel = root / "symlink-sentinel.bin"
    write_private(sentinel, b"preserve-symlink-target")
    os.symlink(sentinel, out)
    result = subprocess.run(argv, text=True, capture_output=True, timeout=120)
    assert result.returncode != 0 and out.is_symlink() and not rep.exists()
    assert sentinel.read_bytes() == b"preserve-symlink-target"
    rejections += 1

    # Mode enforcement: a world-readable copy of the real source is rejected.
    real_bytes = read_private(real_sources[10240])
    wrong_mode = root / "wrong-mode-input.bin"
    write_private(wrong_mode, real_bytes, mode=0o644)
    out, rep = paths("wrong-mode-source")
    argv = command(wrong_mode, 10240, SOURCE_SHAS[10240], out, rep)
    rejected("wrong-mode-source", argv, out, rep)

    # Truncated/trailing real-derived payloads are rejected fail-closed (the
    # decode-level rejections themselves are proven in the C++ synthetic suite).
    truncated = root / "truncated-input.bin"
    write_private(truncated, real_bytes[:-1])
    out, rep = paths("truncated-source")
    argv = command(truncated, 10240, SOURCE_SHAS[10240], out, rep)
    rejected("truncated-source", argv, out, rep)

    trailing = root / "trailing-input.bin"
    write_private(trailing, real_bytes + b"\x00")
    out, rep = paths("trailing-source")
    argv = command(trailing, 10240, SOURCE_SHAS[10240], out, rep)
    rejected("trailing-source", argv, out, rep)

    print("RAWLM_DECISION_ADAPTER_V2_CLI_REJECTION_PASS "
          f"checks={rejections} synthetic_steps=1 no_output_on_failure=true "
          "no_synthetic_sha_bypass=true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
