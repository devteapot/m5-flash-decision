#!/usr/bin/env python3
"""Independent real-artifact tests for the Raw-LM -> decision V2 transfer driver.

Covers the five legacy arms (D128/D256/L8/D320) plus the same-geometry
D448/H14/L10/F1792 Stage-2 arm on the ORDER_R1 pack.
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
L8_LAYOUT = "9d4864bde686bfa73de2233aa6fc70aa95eea2a2937492300bc7f85f3342aa4c"
L8_IDENTITY = "4880e9aa0969c3388cfd53890e21ef3775afb82c9f3f87829e99090a533c2546"
L8_ROOT = Path("/home/carlid/dev/m5-rig/private/pod-arch-l8-unlock-20261225T0610Z")
D320_LAYOUT = "1c4fd456e959caebe34b7152cd554cec0d178692f9a62a81f9effeead711f043"
D320_IDENTITY = "18e48d4949653bebfce6c77cae7d7af219fa4295922231c6bfe3087da4a8fee0"
# ORDER_R1 v14-calls1-24 pack: byte-identical vocab/role image to synthetic2357
# but a distinct meta identity; the d320-f1280-best38912 pin binds this pack's
# meta (per-pin target meta), while the D128/D256/L8 pins keep the synthetic2357
# meta their preserved artifacts were materialized under.
ORDER_R1_TARGET = Path("/home/carlid/dev/m5-rig/private/pod-arch-order-r1-pack-20261226T0203Z")
ORDER_R1_META_SHA = "1398c8c115c970778c89e90c5dbc81f9a5dd9b5155cd33c4f30690598a58a076"
F1280_ROOT = Path("/home/carlid/dev/m5-rig/private/pod-stage2-bridge-f1280-d320-20261226T063949Z")
# Same-geometry D448/H14/L10/F1792 Stage-2 arm on the ORDER_R1 pack (the
# approved non-OD Stage-2 pack used by pair arm C). Layout/V2 identity were
# derived before pinning by the production CPU dump and this file's independent
# Python geometry reimplementation, which agree exactly.
D448_LAYOUT = "8fee689a18b0651e8a3785ec817e98c7faf8dc9127da75ee9c3c16959ab3aa23"
D448_IDENTITY = "0beebd692f6431b439db72c86564a27d8688ed541b475702362eaeee2af2d036"
D448_ROOT = Path("/home/carlid/dev/m5-rig/private/pod-d448-stage2")
SSM_R = 32
K_MAX = 8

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
        "expected_blocks": 61,
    },
    {
        "name": "d256-l8-best32768",
        "source": Path("/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d256-l8-best32768-lr3e5-8192-20261225T0308Z/checkpoint-best.bin"),
        "source_sha": "196d795e36dc22e188a39d499d67c524fc537294f7ee76f85cd72daf4d6fc98b",
        "evidence": Path("/home/carlid/dev/m5-rig/logs/pod-oov-stage1-d256-l8-best32768-lr3e5-8192-43a4d204-collection-20261225.json"),
        "evidence_sha": "063e0f234ac74f241ad290faac01555e97ccae1502d35aa01ba560170ca14f86",
        "local_step": 4096, "global_step": 36864,
        "d_model": 256, "n_heads": 8, "n_layers": 8, "d_ff": 341,
        "source_params": 12580096, "target_params": 7249664,
        "layout": L8_LAYOUT, "identity": L8_IDENTITY,
        "init_sha": "e47e0d60c9f5f4e1f88ce350ac1536b364a3588d7570f80f4c79c5cf8c699936",
        "report_sha": "4a42ba187d620497ed3007456f288d55a1a1a2dff513738ad07674493a18dd3e",
        "expected_blocks": 110,
        "artifact_root": L8_ROOT,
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
        "expected_blocks": 61,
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
        "expected_blocks": 61,
    },
    {
        "name": "d320-f1280-best38912",
        "source": Path("/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-f1280-best36864-lr1e5-20261225T1740Z/checkpoint-best.bin"),
        "source_sha": "22c5d209cc74998ad547c3da328fdaa1666cf686fcb91931ad8db2523d5084d5",
        "evidence": Path("/home/carlid/dev/m5-rig/logs/pod-oov-stage1-d320-f1280-best38912-1543163b-collection-20261226.json"),
        "evidence_sha": "3d16f9f6ddb4f1b3b8a751158e312c9fa5c8004a2716dbb1329c50b3d9310f28",
        "local_step": 2048, "global_step": 38912,
        "d_model": 320, "n_heads": 10, "n_layers": 10, "d_ff": 1280,
        "source_params": 26870080, "target_params": 19531840,
        "layout": D320_LAYOUT, "identity": D320_IDENTITY,
        "init_sha": "6c3217fd173ef6d06b45ba599749463c7b93c00d5353b4d253d7ee766b10b0e2",
        "report_sha": "88784121325668bc51acd38dff8eb67b215077ac4d4d3c8fccac61fafac9fc3f",
        "expected_blocks": 135,
        "artifact_root": F1280_ROOT,
        "target": ORDER_R1_TARGET,
        "target_meta_sha": ORDER_R1_META_SHA,
    },
    {
        "name": "d448-best36864",
        "source": Path("/home/carlid/dev/m5-rig/artifacts/pod-stage1-scale-d448-h14-l10-f1792-cos40960-20261226T062203Z/checkpoint-best.bin"),
        "source_sha": "5ad8ae3933dac3e381dc884c254e8cc330a8c9a0601acdeb479ccf273a7b9f4e",
        "evidence": Path("/home/carlid/dev/m5-rig/logs/pod-stage1-scale-d448-best36864-0f7eaa65-collection-20261226.json"),
        "evidence_sha": "f2343db1e6b2fd37f6481aa87e2bac9a0b3e6d4d65dab3154a11859cb77d4700",
        "local_step": 36864, "global_step": 36864,
        "d_model": 448, "n_heads": 14, "n_layers": 10, "d_ff": 1792,
        "source_params": 46793152, "target_params": 35315392,
        "layout": D448_LAYOUT, "identity": D448_IDENTITY,
        "init_sha": "641e737a77158fc97e77bb5e0d4c48ea37941a6b07e657217eedb112ac016cf5",
        "report_sha": "1761c50a7fa56362ee41d1ff9078760debbbf510fe14c932ca985476b0f5b41f",
        "expected_blocks": 135,
        "artifact_root": D448_ROOT,
        "target": ORDER_R1_TARGET,
        "target_meta_sha": ORDER_R1_META_SHA,
    },
]
for arm in ARMS:
    artifact_root = arm.get("artifact_root", ROOT)
    arm["init"] = artifact_root / "real" / f"{arm['name']}-v2.bin"
    arm["report"] = artifact_root / "real" / f"{arm['name']}-v2-report.json"
ARMS_BY_NAME = {arm["name"]: arm for arm in ARMS}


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
        "--target-data-dir": str(arm.get("target", TARGET)),
        "--output": str(output),
        "--report": str(report),
        "--expected-source-name": arm["name"],
        "--expected-source-step": str(arm["local_step"]),
        "--expected-source-global-step": str(arm["global_step"]),
        "--expected-source-checkpoint-sha256": arm["source_sha"],
        "--expected-source-evidence-sha256": arm["evidence_sha"],
        "--expected-source-meta-sha256": SOURCE_META_SHA,
        "--expected-source-vocab-sha256": SOURCE_VOCAB_SHA,
        "--expected-target-meta-sha256": arm.get("target_meta_sha", TARGET_META_SHA),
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


def geometry(arm: dict, source_vocab_size: int, target_vocab_size: int) -> tuple[dict, dict]:
    """Reconstruct raw and decision offsets directly from the architecture rule."""
    d, ff, layers = arm["d_model"], arm["d_ff"], arm["n_layers"]
    vector_names = ("ln1", "q", "k", "v", "out", "ln2", "gate", "up", "down")
    raw = {name: [] for name in vector_names}
    raw["tok_emb"] = 0
    offset = source_vocab_size * d
    for _ in range(layers):
        raw["ln1"].append(offset)
        offset += d
        for name in ("q", "k", "v", "out"):
            raw[name].append(offset)
            offset += d * d
        raw["ln2"].append(offset)
        offset += d
        for name in ("gate", "up", "down"):
            raw[name].append(offset)
            offset += d * ff
    raw["ln_final"] = offset
    offset += d
    raw["head"] = offset
    offset += d * source_vocab_size
    raw["num_params"] = offset

    decision = {name: [] for name in vector_names}
    decision["tok_emb"] = 0
    offset = target_vocab_size * d
    for layer in range(layers):
        decision["ln1"].append(offset)
        offset += d
        if layer % 3 == 2:
            for name in ("q", "k", "v"):
                decision[name].append(offset)
                offset += d * d
        else:
            for name in ("q", "k", "v"):
                decision[name].append(-1)
        decision["out"].append(offset)
        offset += d * d
        decision["ln2"].append(offset)
        offset += d
        for name in ("gate", "up", "down"):
            decision[name].append(offset)
            offset += d * ff
    decision["ln_final"] = offset
    offset += d
    decision["head"] = offset
    offset += d * K_MAX
    decision["mu"] = offset
    offset += d
    decision["tau"] = offset
    offset += d
    decision["ssm_wdown"] = offset
    offset += d * SSM_R
    for name in ("ssm_Ud", "ssm_Ub", "ssm_Uc"):
        decision[name] = offset
        offset += SSM_R * d
    decision["ssm_A"] = [-1] * layers
    decision["ssm_D"] = [-1] * layers
    for layer in range(layers):
        if layer % 3 != 2:
            decision["ssm_A"][layer] = offset
            offset += d
            decision["ssm_D"][layer] = offset
            offset += d
    decision["num_params"] = offset
    return raw, decision


def layout_payload(layout: dict) -> bytes:
    lines = ["m5-host-parameter-layout-v1", f"off_tok_emb={layout['tok_emb']}"]
    for name in ("ln1", "q", "k", "v", "out", "ln2", "gate", "up", "down"):
        lines.append(f"off_{name}=" + ",".join(str(value) for value in layout[name]))
    for name in ("ln_final", "head", "mu", "tau", "ssm_wdown", "ssm_Ud", "ssm_Ub", "ssm_Uc"):
        lines.append(f"off_{name}={layout[name]}")
    for name in ("ssm_A", "ssm_D"):
        lines.append(f"off_{name}=" + ",".join(str(value) for value in layout[name]))
    lines.append(f"num_params={layout['num_params']}")
    return ("\n".join(lines) + "\n").encode()


def expected_block_records(arm: dict, raw: dict, decision: dict,
                           copied_rows: int, fresh_rows: int, unused_rows: int) -> list[dict]:
    d, ff, layers = arm["d_model"], arm["d_ff"], arm["n_layers"]
    blocks = []
    copied_names = set()

    def add(name: str, action: str, source_offset: int, target_offset: int, count: int) -> None:
        if action == "copy":
            assert source_offset >= 0 and target_offset >= 0, name
        elif action == "fresh_seed42":
            assert source_offset == -1 and target_offset >= 0, name
        elif action == "unused_source":
            assert source_offset >= 0 and target_offset == -1, name
        else:
            raise AssertionError(action)
        blocks.append({"name": name, "action": action, "source_offset": source_offset,
                       "target_offset": target_offset, "floats": count})

    def copy(name: str, source_offset: int, target_offset: int, count: int) -> None:
        add(name, "copy", source_offset, target_offset, count)
        copied_names.add(name)

    def unused(name: str, source_offset: int, count: int) -> None:
        if name not in copied_names:
            assert source_offset >= 0, name
            add(name, "unused_source", source_offset, -1, count)

    def fresh(name: str, target_offset: int, count: int) -> None:
        if target_offset >= 0 and name not in copied_names:
            add(name, "fresh_seed42", -1, target_offset, count)

    add("tok_emb.exact_token_and_approved_aliases", "copy", raw["tok_emb"],
        decision["tok_emb"], copied_rows * d)
    add("tok_emb.target_only_and_rejected_decide", "fresh_seed42", -1,
        decision["tok_emb"], fresh_rows * d)
    add("tok_emb.source_only_and_rejected_decide", "unused_source", raw["tok_emb"],
        -1, unused_rows * d)
    copied_names.add("tok_emb")
    for layer in range(layers):
        prefix = f"layer{layer}."
        copy(prefix + "ln1", raw["ln1"][layer], decision["ln1"][layer], d)
        copy(prefix + "ln2", raw["ln2"][layer], decision["ln2"][layer], d)
        for name in ("gate", "up", "down"):
            copy(prefix + name, raw[name][layer], decision[name][layer], d * ff)
    copy("ln_final", raw["ln_final"], decision["ln_final"], d)
    for layer in range(layers):
        prefix = f"layer{layer}."
        for name in ("ln1", "q", "k", "v", "out", "ln2", "gate", "up", "down"):
            unused(prefix + name, raw[name][layer], d * d if name in ("q", "k", "v", "out") else
                   d * ff if name in ("gate", "up", "down") else d)
        for name in ("ln1", "q", "k", "v", "out", "ln2", "gate", "up", "down"):
            fresh(prefix + name, decision[name][layer], d * d if name in ("q", "k", "v", "out") else
                  d * ff if name in ("gate", "up", "down") else d)
    unused("ln_final", raw["ln_final"], d)
    unused("lm_head", raw["head"], raw["num_params"] - raw["head"])
    fresh("ln_final", decision["ln_final"], d)
    fresh("head", decision["head"], d * K_MAX)
    fresh("mu", decision["mu"], d)
    fresh("tau", decision["tau"], d)
    fresh("ssm_wdown", decision["ssm_wdown"], d * SSM_R)
    for name in ("ssm_Ud", "ssm_Ub", "ssm_Uc"):
        fresh(name, decision[name], SSM_R * d)
    for layer in range(layers):
        prefix = f"layer{layer}."
        fresh(prefix + "ssm_A", decision["ssm_A"][layer], d)
        fresh(prefix + "ssm_D", decision["ssm_D"][layer], d)
    return blocks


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
    alias_actions = ["copy_exact_pad_alias", "copy_exact_unk_alias",
                     "copy_rawlm_bos_to_decision_cls", "copy_rawlm_eos_to_decision_sep",
                     "fresh_seed42_rawlm_rejected_decide"]
    assert len(report["aliases"]) == len(alias_actions)
    for index, alias in enumerate(report["aliases"]):
        assert alias["id"] == alias["source_id"] == alias["target_id"] == index
        assert alias["action"] == alias_actions[index]

    d = arm["d_model"]
    source_vocab = json.loads(read_private(SOURCE_VOCAB))
    target_vocab = json.loads(read_private(arm.get("target", TARGET) / "vocab.json"))
    assert set(source_vocab.values()) == set(range(len(source_vocab)))
    assert set(target_vocab.values()) == set(range(len(target_vocab)))
    target_by_id = {index: token for token, index in target_vocab.items()}
    shared_strings = len(set(source_vocab) & set(target_vocab))
    source_coverage = bytearray(arm["source_params"])
    target_coverage = bytearray(arm["target_params"])
    mapping = []
    used_source = set()
    copied_rows = fresh_rows = 0
    for target_id in range(len(target_vocab)):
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
    unused_rows = [source_id for source_id in range(len(source_vocab)) if source_id not in used_source]
    for source_id in unused_rows:
        mark(source_coverage, source_id * d, d)
        mapping.append(f"U{source_id}\n")
    assert copied_rows + fresh_rows == len(target_vocab)
    assert copied_rows + len(unused_rows) == len(source_vocab)
    assert sha_bytes("".join(mapping).encode()) == report["embedding_map_sha256"]

    raw, decision = geometry(arm, len(source_vocab), len(target_vocab))
    assert raw["num_params"] == arm["source_params"]
    assert decision["num_params"] == arm["target_params"]
    assert sha_bytes(layout_payload(decision)) == arm["layout"]
    expected_blocks = expected_block_records(arm, raw, decision, copied_rows, fresh_rows, len(unused_rows))
    assert len(expected_blocks) == arm["expected_blocks"]
    assert report["blocks"] == expected_blocks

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
    assert accounting["shared_token_strings"] == shared_strings
    assert accounting["target_embedding_rows"] == len(target_vocab)
    assert accounting["block_records"] == len(expected_blocks)
    assert accounting["alias_records"] == len(report["aliases"])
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
        "derived_block_records": len(expected_blocks),
        "independent_layout_payload_sha256": sha_bytes(layout_payload(decision)),
        "accounting": accounting, "full_float_and_coverage_verify": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--binary-second", type=Path, required=True)
    parser.add_argument("--init-dump", type=Path, required=True)
    parser.add_argument("--init-dump-second", type=Path, required=True)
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
        control_identities = []
        for d_model, heads, layers, ff, layout, identity, count, target_dir in (
            (128, 4, 4, 512, D128_LAYOUT, D128_IDENTITY, 3017856, TARGET),
            (256, 8, 4, 1024, D256_LAYOUT, D256_IDENTITY, 7837952, TARGET),
            (256, 8, 8, 341, L8_LAYOUT, L8_IDENTITY, 7249664, TARGET),
            (320, 10, 10, 1280, D320_LAYOUT, D320_IDENTITY, 19531840, ORDER_R1_TARGET),
            (448, 14, 10, 1792, D448_LAYOUT, D448_IDENTITY, 35315392, ORDER_R1_TARGET),
        ):
            outputs = [work / f"control-{d_model}-L{layers}-{suffix}.bin" for suffix in ("a", "b")]
            for binary, output in zip((args.init_dump, args.init_dump_second), outputs):
                result = subprocess.run(
                    [str(binary), str(target_dir), str(d_model), str(heads), str(layers), str(ff), str(output)],
                    capture_output=True, text=True, timeout=180)
                assert result.returncode == 0, result.stdout + result.stderr
                assert f"num_params={count}" in result.stdout
                assert f"layout_sha256={layout}" in result.stdout
                assert f"v2_identity={identity}" in result.stdout
            control = read_private(outputs[0])
            assert control == read_private(outputs[1])
            assert len(control) == count * 4
            finite_floats(control, count)
            controls[(d_model, layers, ff)] = control
            control_identities.append({"d_model": d_model, "n_layers": layers, "d_ff": ff,
                                       "num_params": count, "layout_sha256": layout,
                                       "v2_identity": identity, "payload_sha256": sha_bytes(control),
                                       "double_build_byte_identity": True})

        results = [verify_arm(arm, controls[(arm["d_model"], arm["n_layers"], arm["d_ff"])])
                   for arm in ARMS]

        double_build_arms = []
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

            second_output = work / f"{arm['name']}-repeat-second.bin"
            second_report_path = work / f"{arm['name']}-repeat-second.json"
            second = run_driver(args.binary_second, arm, second_output, second_report_path)
            assert second.returncode == 0, second.stdout + second.stderr
            assert read_private(second_output) == read_private(output)
            second_report = json.loads(read_private(second_report_path))
            second_report["output"]["path"] = production_report["output"]["path"]
            assert second_report == production_report
            double_build_arms.append(arm["name"])

            before = read_private(output)
            report_before = read_private(report)
            result = run_driver(args.binary, arm, output, report)
            assert result.returncode != 0
            assert read_private(output) == before
            assert read_private(report) == report_before

        negative_names = []
        treatment = ARMS_BY_NAME["d256-best36864"]
        d128 = ARMS_BY_NAME["d128-best141312"]
        negative_overrides = [
            {"--expected-source-name": "d128-best141312"},
            {"--expected-source-step": "8193"},
            {"--expected-source-global-step": "36865"},
            {"--expected-source-checkpoint-sha256": "0" * 64},
            {"--expected-source-evidence-sha256": "0" * 64},
            {"--expected-source-meta-sha256": "0" * 64},
            {"--expected-source-vocab-sha256": "0" * 64},
            {"--expected-target-meta-sha256": "0" * 64},
            {"--expected-target-vocab-sha256": "0" * 64},
            {"--expected-target-role-image-sha256": "0" * 64},
            {"--expected-target-layout-sha256": "0" * 64},
            {"--expected-target-identity-sha256": "0" * 64},
            {"--source-checkpoint": str(d128["source"])},
            {"--source-evidence": str(d128["evidence"])},
        ]
        negative_cases = [(treatment, overrides) for overrides in negative_overrides]
        l8 = ARMS_BY_NAME["d256-l8-best32768"]
        l8_negative_overrides = [
            {"--expected-source-name": "d256-best36864"},
            {"--expected-source-step": "4095"},
            {"--expected-source-global-step": "36865"},
            {"--expected-source-checkpoint-sha256": "0" * 64},
            {"--expected-target-layout-sha256": D256_LAYOUT},
            {"--expected-target-identity-sha256": D256_IDENTITY},
            {"--source-checkpoint": str(treatment["source"])},
            {"--source-evidence": str(treatment["evidence"])},
        ]
        negative_cases.extend((l8, overrides) for overrides in l8_negative_overrides)
        f1280 = ARMS_BY_NAME["d320-f1280-best38912"]
        f1280_negative_overrides = [
            {"--expected-source-name": "d320-f1280-best36864"},
            {"--expected-source-step": "2049"},
            {"--expected-source-global-step": "38913"},
            {"--expected-source-checkpoint-sha256": "0" * 64},
            {"--expected-source-evidence-sha256": "0" * 64},
            {"--expected-target-meta-sha256": TARGET_META_SHA},
            {"--expected-target-layout-sha256": D256_LAYOUT},
            {"--expected-target-identity-sha256": D256_IDENTITY},
            {"--target-data-dir": str(TARGET)},
            {"--source-checkpoint": str(treatment["source"])},
            {"--source-evidence": str(treatment["evidence"])},
        ]
        negative_cases.extend((f1280, overrides) for overrides in f1280_negative_overrides)
        d448 = ARMS_BY_NAME["d448-best36864"]
        d448_negative_overrides = [
            {"--expected-source-name": "d448-best36865"},
            {"--expected-source-step": "36863"},
            {"--expected-source-global-step": "36865"},
            {"--expected-source-checkpoint-sha256": "0" * 64},
            {"--expected-source-evidence-sha256": "0" * 64},
            {"--expected-source-meta-sha256": "0" * 64},
            {"--expected-source-vocab-sha256": "0" * 64},
            {"--expected-target-meta-sha256": TARGET_META_SHA},
            {"--expected-target-vocab-sha256": "0" * 64},
            {"--expected-target-role-image-sha256": "0" * 64},
            {"--expected-target-layout-sha256": D320_LAYOUT},
            {"--expected-target-identity-sha256": D320_IDENTITY},
            {"--target-data-dir": str(TARGET)},
            {"--source-checkpoint": str(f1280["source"])},
            {"--source-evidence": str(f1280["evidence"])},
        ]
        negative_cases.extend((d448, overrides) for overrides in d448_negative_overrides)
        d256_geometry_negative_overrides = [
            {"--expected-target-meta-sha256": ORDER_R1_META_SHA},
            {"--target-data-dir": str(ORDER_R1_TARGET)},
            {"--expected-target-layout-sha256": D320_LAYOUT},
            {"--expected-target-identity-sha256": D320_IDENTITY},
        ]
        negative_cases.extend((treatment, overrides) for overrides in d256_geometry_negative_overrides)
        for index, (arm, overrides) in enumerate(negative_cases):
            for suffix, binary in (("a", args.binary), ("b", args.binary_second)):
                output = work / f"negative-{index}-{suffix}.bin"
                report = work / f"negative-{index}-{suffix}.json"
                result = run_driver(binary, arm, output, report, overrides)
                assert result.returncode != 0, (index, suffix, result.stdout)
                assert not output.exists() and not report.exists(), (index, suffix)
            negative_names.append(f"{arm['name']}:{next(iter(overrides))}")

        # Parent-mode failure: output under a non-0700 parent must be rejected
        # with no files created (new-geometry fail-closed control).
        public_dir = work / "public"
        public_dir.mkdir()
        os.chmod(public_dir, 0o755)
        for arm, tag in ((f1280, "d320-f1280-best38912"), (d448, "d448-best36864")):
            for suffix, binary in (("a", args.binary), ("b", args.binary_second)):
                output = public_dir / f"parent-mode-{tag}-{suffix}.bin"
                report = public_dir / f"parent-mode-{tag}-{suffix}.json"
                result = run_driver(binary, arm, output, report)
                assert result.returncode != 0, (tag, suffix, result.stdout)
                assert not output.exists() and not report.exists(), (tag, suffix)
            negative_names.append(f"{tag}:parent-mode-not-0700")

        # Truncated and trailing-byte source checkpoints must be rejected with
        # no files created: the actual-SHA pin check fails before any output is
        # written (new-geometry fail-closed control on the production path).
        full_source = read_private(d448["source"])
        for tag, mutated in (
            ("source-truncated", full_source[: len(full_source) // 2]),
            ("source-trailing-byte", full_source + b"\x00"),
        ):
            mutated_path = work / f"d448-{tag}.bin"
            with open(mutated_path, "wb") as handle:
                handle.write(mutated)
            os.chmod(mutated_path, 0o600)
            for suffix, binary in (("a", args.binary), ("b", args.binary_second)):
                output = work / f"{tag}-{suffix}.bin"
                report = work / f"{tag}-{suffix}.json"
                result = run_driver(binary, d448, output, report,
                                   {"--source-checkpoint": str(mutated_path)})
                assert result.returncode != 0, (tag, suffix, result.stdout)
                assert not output.exists() and not report.exists(), (tag, suffix)
            negative_names.append(f"d448-best36864:{tag}")

        legacy_v2 = read_private(ROOT / "work" / "d128-legacy-migration-v2.bin")
        assert legacy_v2 == read_private(d128["init"])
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
        "double_build_byte_identity": True,
        "double_build_arms": double_build_arms,
        "control_double_builds": control_identities,
        "driver_binary_sha256": sha_file(args.binary),
        "second_driver_binary_sha256": sha_file(args.binary_second),
        "init_dump_binary_sha256": sha_file(args.init_dump),
        "second_init_dump_binary_sha256": sha_file(args.init_dump_second),
        "cross_load_negative_contexts": "every distinct pinned target identity rejected in every positive run",
        "negative_tests": negative_names,
        "negative_tests_passed": len(negative_names),
        "negative_binary_executions": 2 * len(negative_names),
        "technical_unlock_only": True,
        "matched_efficacy_control": None,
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
          f"double_builds={len(double_build_arms)} sha256={sha_file(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
