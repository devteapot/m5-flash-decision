#!/usr/bin/env python3
"""Tests for the arm-1 warm-start expansion (src/warm_start.h via
evals/od-repr/arm1_warmstart.cpp, built under ASan/UBSan).

Synthetic fixtures build tiny append-only vocab pairs and source checkpoints
through an independent Python replica of the checkpoint format and the
param_init.h layout; the real test (skipUnless the pinned inputs exist)
expands checkpoints/bfd3fc6a.bin into the arm-1 identity and verifies every
safety property:

  - source decodes only under the pinned base identity (fail closed)
  - append-only prefix identity verified on the actual token maps
  - embedding prefix byte-identical; non-embedding region byte-identical
    after the exact (V_tgt - V_src) * d shift
  - appended rows deterministic per seed; seed change moves ONLY the
    appended region
  - output decodes under the arm-1 identity and MUST NOT decode under the
    base identity (old-V fail-closed)
  - num_params 3017856 -> 3019008 (= 920704 + 128 * V)
"""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import armcommon as ac  # noqa: E402
import arm1_build as ab  # noqa: E402
import test_arm_identity as ti  # noqa: E402

fmt = ac.load_format()
gen = ac.load_gen()

MAGIC = b"M5CKPT1\x00"
SSM_R = 32


# ---------------------------------------------------------------------------
# Independent Python replicas (checkpoint format + param_init.h layout)
# ---------------------------------------------------------------------------
def layer_window(l):
    return -1 if l % 3 == 2 else 128


def compute_num_params(V, d, L, ff, k_max, ssm_r=SSM_R):
    """Replica of param_init::compute_layout (offsets in floats)."""
    off = V * d  # tok_emb
    for l in range(L):
        off += d  # ln1
        if layer_window(l) == -1:
            off += 3 * d * d  # q, k, v
        off += d * d  # out
        off += d  # ln2
        off += d * ff  # gate
        off += d * ff  # up
        off += ff * d  # down
    off += d  # ln_final
    off += d * k_max  # head
    off += d  # mu
    off += d  # tau
    off += d * ssm_r  # ssm W_down
    off += 3 * ssm_r * d  # U_D, U_B, U_C
    for l in range(L):
        if layer_window(l) == -1:
            continue
        off += d  # A_l
        off += d  # D_l
    return off


def checkpoint_identity(role_image_sha, vocab_sha):
    return hashlib.sha256(
        ("m5-checkpoint-identity-v1\n" + role_image_sha + "\n" + vocab_sha)
        .encode()).hexdigest()


def encode_checkpoint_py(role_image_sha, vocab_sha, num_params, payload_floats):
    identity = checkpoint_identity(role_image_sha, vocab_sha)
    payload = struct.pack(f"<{len(payload_floats)}f", *payload_floats)
    out = bytearray()
    out += MAGIC
    out += struct.pack("<I", 64)
    out += identity.encode()
    out += struct.pack("<Q", num_params)
    out += struct.pack("<Q", len(payload))
    out += payload
    return bytes(out)


def decode_checkpoint_py(data):
    assert data[:8] == MAGIC, "bad magic"
    fp_size = struct.unpack("<I", data[8:12])[0]
    assert fp_size == 64
    identity = data[12:76].decode()
    num_params, payload_size = struct.unpack("<QQ", data[76:92])
    payload = data[92:]
    assert len(payload) == payload_size == num_params * 4
    return identity, num_params, payload


def make_synthetic_vocab(size, prefix_tokens):
    """Contiguous vocab: specials 0..4, role tokens, then filler tokens."""
    vocab = {tok: i for i, tok in enumerate(fmt.SPECIAL_TOKENS)}
    for tok in prefix_tokens:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    i = 0
    while len(vocab) < size:
        tok = f"filler{i}"
        if tok not in vocab:
            vocab[tok] = len(vocab)
        i += 1
    return vocab


ROLE_TOKENS_K2 = ["option", ":", "1", "2", "0", "3", "4", "5", "6", "7", "8",
                  "-", "."]


class WarmstartTool:
    """Compiled ASan/UBSan arm1_warmstart tool (shared build per test class)."""

    def __init__(self):
        self.harness = ti.IdentityHarness()
        self.tool = Path(self.harness._tmp.name) / "arm1_warmstart"
        cmd = [self.harness.cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror",
               "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
               "-I", str(ac.REPO),
               str(ac.REPO / "evals" / "od-repr" / "arm1_warmstart.cpp"),
               "-o", str(self.tool)]
        build = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if build.returncode != 0:
            self.harness.cleanup()
            raise RuntimeError("arm1_warmstart build failed:\n"
                               + build.stdout + build.stderr)

    def cleanup(self):
        self.harness.cleanup()

    def run(self, *argv):
        return subprocess.run([str(self.tool), *argv],
                              capture_output=True, text=True, timeout=120)


def write_vocab_file(path: Path, vocab: dict) -> str:
    data = json.dumps(vocab, ensure_ascii=False).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


class TestLayoutReplica(unittest.TestCase):
    def test_replica_matches_pinned_baseline_num_params(self):
        self.assertEqual(compute_num_params(16384, 128, 4, 512, 8), 3017856)
        self.assertEqual(compute_num_params(16393, 128, 4, 512, 8), 3019008)
        self.assertEqual(compute_num_params(162, 128, 4, 512, 8), 941440)


class TestSyntheticWarmstart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = WarmstartTool()

    @classmethod
    def tearDownClass(cls):
        cls.tool.cleanup()

    def _make_pair(self, tmp: Path, v_src=16, v_tgt=19, d=8, L=2, ff=16,
                   k_max=2, seed=7):
        """Create synthetic source/target vocabs + a source checkpoint.

        Returns a dict of paths/pins for the tool invocation."""
        src_vocab = make_synthetic_vocab(v_src, ROLE_TOKENS_K2[:6])
        # target = strict append-only extension
        tgt_vocab = dict(src_vocab)
        for i in range(v_tgt - v_src):
            tgt_vocab[f"appended{i}"] = len(tgt_vocab)
        src_roles = gen.build_option_roles(src_vocab, k_max)
        tgt_roles = gen.build_option_roles(tgt_vocab, k_max)
        src_vocab_path = tmp / "src_vocab.json"
        tgt_vocab_path = tmp / "tgt_vocab.json"
        src_vocab_sha = write_vocab_file(src_vocab_path, src_vocab)
        tgt_vocab_sha = write_vocab_file(tgt_vocab_path, tgt_vocab)
        num_params = compute_num_params(v_src, d, L, ff, k_max)
        payload = [((i * 7) % 13) - 6 + 0.25 for i in range(num_params)]
        ckpt = encode_checkpoint_py(src_roles["role_image_sha256"],
                                    src_vocab_sha, num_params, payload)
        ckpt_path = tmp / "src.bin"
        ckpt_path.write_bytes(ckpt)
        return {
            "src_vocab_path": src_vocab_path, "tgt_vocab_path": tgt_vocab_path,
            "src_vocab_sha": src_vocab_sha, "tgt_vocab_sha": tgt_vocab_sha,
            "src_role": src_roles["role_image_sha256"],
            "tgt_role": tgt_roles["role_image_sha256"],
            "ckpt_path": ckpt_path, "ckpt_sha": hashlib.sha256(ckpt).hexdigest(),
            "num_params_src": num_params,
            "num_params_tgt": compute_num_params(v_tgt, d, L, ff, k_max),
            "payload": payload, "d": d, "v_src": v_src, "v_tgt": v_tgt,
            "arch": ["--k-max", str(k_max), "--d-model", str(d),
                     "--n-heads", "2", "--n-layers", str(L),
                     "--d-ff", str(ff), "--max-seq-len", "64"],
        }

    def _run_tool(self, pair, out_path, append_seed=7, extra=()):
        return self.tool.run(
            "--source-checkpoint", str(pair["ckpt_path"]),
            "--source-vocab", str(pair["src_vocab_path"]),
            "--target-vocab", str(pair["tgt_vocab_path"]),
            "--out", str(out_path),
            "--append-seed", str(append_seed),
            *pair["arch"],
            "--expect-source-checkpoint-sha256", pair["ckpt_sha"],
            "--expect-source-vocab-sha256", pair["src_vocab_sha"],
            "--expect-source-role-image-sha256", pair["src_role"],
            "--expect-target-vocab-sha256", pair["tgt_vocab_sha"],
            "--expect-target-role-image-sha256", pair["tgt_role"],
            *extra)

    def test_synthetic_expansion_regions_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            pair = self._make_pair(Path(tmp))
            out = Path(tmp) / "out.bin"
            run = self._run_tool(pair, out)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("WARMSTART_SELF_CHECK=PASS", run.stdout)
            identity, num_params, payload = decode_checkpoint_py(out.read_bytes())
            self.assertEqual(identity,
                             checkpoint_identity(pair["tgt_role"],
                                                 pair["tgt_vocab_sha"]))
            self.assertEqual(num_params, pair["num_params_tgt"])
            d = pair["d"]
            emb_src = pair["v_src"] * d * 4
            emb_tgt = pair["v_tgt"] * d * 4
            src_payload = struct.pack(f"<{len(pair['payload'])}f", *pair["payload"])
            # embedding prefix verbatim
            self.assertEqual(payload[:emb_src], src_payload[:emb_src])
            # non-embedding region verbatim after the exact shift
            self.assertEqual(payload[emb_tgt:], src_payload[emb_src:])
            # appended region is exactly (v_tgt - v_src) * d floats
            self.assertEqual(len(payload[emb_src:emb_tgt]),
                             (pair["v_tgt"] - pair["v_src"]) * d * 4)

    def test_determinism_same_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            pair = self._make_pair(Path(tmp))
            out1 = Path(tmp) / "out1.bin"
            out2 = Path(tmp) / "out2.bin"
            self.assertEqual(self._run_tool(pair, out1).returncode, 0)
            self.assertEqual(self._run_tool(pair, out2).returncode, 0)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())

    def test_seed_change_moves_only_appended_region(self):
        with tempfile.TemporaryDirectory() as tmp:
            pair = self._make_pair(Path(tmp))
            out1 = Path(tmp) / "out1.bin"
            out2 = Path(tmp) / "out2.bin"
            self.assertEqual(self._run_tool(pair, out1, append_seed=7).returncode, 0)
            self.assertEqual(self._run_tool(pair, out2, append_seed=8).returncode, 0)
            _i1, _n1, p1 = decode_checkpoint_py(out1.read_bytes())
            _i2, _n2, p2 = decode_checkpoint_py(out2.read_bytes())
            d = pair["d"]
            emb_src = pair["v_src"] * d * 4
            emb_tgt = pair["v_tgt"] * d * 4
            self.assertEqual(p1[:emb_src], p2[:emb_src])       # prefix unchanged
            self.assertEqual(p1[emb_tgt:], p2[emb_tgt:])       # body unchanged
            self.assertNotEqual(p1[emb_src:emb_tgt], p2[emb_src:emb_tgt])  # appended differ

    def test_fail_closed_wrong_source_checkpoint_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            pair = self._make_pair(Path(tmp))
            run = self._run_tool(pair, Path(tmp) / "out.bin", extra=(
                "--expect-source-checkpoint-sha256", "0" * 64))
            # duplicate flag: the later one wins in our parser; use a fresh
            # invocation with a wrong pin instead
            run = self.tool.run(
                "--source-checkpoint", str(pair["ckpt_path"]),
                "--source-vocab", str(pair["src_vocab_path"]),
                "--target-vocab", str(pair["tgt_vocab_path"]),
                "--out", str(Path(tmp) / "out.bin"),
                "--append-seed", "7", *pair["arch"],
                "--expect-source-checkpoint-sha256", "0" * 64,
                "--expect-source-vocab-sha256", pair["src_vocab_sha"],
                "--expect-source-role-image-sha256", pair["src_role"],
                "--expect-target-vocab-sha256", pair["tgt_vocab_sha"],
                "--expect-target-role-image-sha256", pair["tgt_role"])
            self.assertEqual(run.returncode, 1)
            self.assertIn("mismatch", run.stderr)

    def test_fail_closed_non_append_only_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pair = self._make_pair(tmp_path)
            # remap one source token ID in the target vocab (breaks prefix)
            import json as _json
            tgt = _json.loads(pair["tgt_vocab_path"].read_text())
            victim = sorted(tgt, key=lambda t: tgt[t])[5]
            tgt[victim] = tgt[victim] + 1  # collide/shift -> not append-only
            # rebuild a contiguous but ID-changing target
            items = sorted(tgt.items(), key=lambda kv: kv[1])
            remapped = {t: i for i, (t, _v) in enumerate(items)}
            remapped[victim] = 0  # force a prefix violation
            # simpler: swap two prefix IDs
            tgt2 = _json.loads(pair["tgt_vocab_path"].read_text())
            keys = sorted(tgt2, key=lambda t: tgt2[t])
            tgt2[keys[5]], tgt2[keys[6]] = tgt2[keys[6]], tgt2[keys[5]]
            bad_path = tmp_path / "bad_tgt.json"
            bad_sha = write_vocab_file(bad_path, tgt2)
            bad_roles = gen.build_option_roles(tgt2, 2)
            run = self.tool.run(
                "--source-checkpoint", str(pair["ckpt_path"]),
                "--source-vocab", str(pair["src_vocab_path"]),
                "--target-vocab", str(bad_path),
                "--out", str(tmp_path / "out.bin"),
                "--append-seed", "7", *pair["arch"],
                "--expect-source-checkpoint-sha256", pair["ckpt_sha"],
                "--expect-source-vocab-sha256", pair["src_vocab_sha"],
                "--expect-source-role-image-sha256", pair["src_role"],
                "--expect-target-vocab-sha256", bad_sha,
                "--expect-target-role-image-sha256",
                bad_roles["role_image_sha256"])
            self.assertEqual(run.returncode, 1)
            self.assertIn("append", run.stderr.lower())

    def test_fail_closed_source_identity_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pair = self._make_pair(tmp_path)
            # source checkpoint encoded under a DIFFERENT identity than the
            # pinned source vocab/role -> decode must fail closed
            other = encode_checkpoint_py("ab" * 32, pair["src_vocab_sha"],
                                         pair["num_params_src"], pair["payload"])
            bad_ckpt = tmp_path / "bad_src.bin"
            bad_ckpt.write_bytes(other)
            pair["ckpt_path"] = bad_ckpt
            pair["ckpt_sha"] = hashlib.sha256(other).hexdigest()
            run = self._run_tool(pair, tmp_path / "out.bin")
            self.assertEqual(run.returncode, 1)


class TestRealWarmstart(unittest.TestCase):
    """Real pinned inputs: bfd3fc6a.bin -> arm-1 identity expansion."""

    @classmethod
    def setUpClass(cls):
        cls.tool = WarmstartTool()

    @classmethod
    def tearDownClass(cls):
        cls.tool.cleanup()

    @unittest.skipUnless(ab.BASE_CHECKPOINT_PATH.exists(),
                         "pinned base checkpoint absent")
    @unittest.skipUnless(ac.resolve_train_vocab_path().exists(),
                         "pinned train vocab absent")
    def test_real_expansion_all_safety_properties(self):
        base_vocab_path = ac.resolve_train_vocab_path()
        base = ac.load_pinned_train_vocab(fmt)
        arm_vocab, arm_roles, _ = ab._build_arm1_vocab_verified(fmt, gen, base)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            arm_vocab_path = tmp_path / "arm_vocab.json"
            arm_vocab_sha = write_vocab_file(arm_vocab_path, arm_vocab)
            self.assertEqual(arm_vocab_sha, ab.ARM1_VOCAB_SHA256)
            out = tmp_path / "init_checkpoint.bin"
            run = self.tool.run(
                "--source-checkpoint", str(ab.BASE_CHECKPOINT_PATH),
                "--source-vocab", str(base_vocab_path),
                "--target-vocab", str(arm_vocab_path),
                "--out", str(out),
                "--append-seed", str(ab.APPEND_SEED),
                "--k-max", "8", "--d-model", "128", "--n-heads", "4",
                "--n-layers", "4", "--d-ff", "512", "--max-seq-len", "1024",
                "--expect-source-checkpoint-sha256", ab.BASE_CHECKPOINT_SHA256,
                "--expect-source-vocab-sha256", ac.TRAIN_VOCAB_SHA256,
                "--expect-source-role-image-sha256", ac.TRAIN_ROLE_IMAGE_SHA256,
                "--expect-target-vocab-sha256", ab.ARM1_VOCAB_SHA256,
                "--expect-target-role-image-sha256", ab.ARM1_ROLE_IMAGE_SHA256)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn(f"WARMSTART_SOURCE_IDENTITY={ab.BASE_CHECKPOINT_IDENTITY}",
                          run.stdout)
            self.assertIn(f"WARMSTART_TARGET_IDENTITY={ab.ARM1_CHECKPOINT_IDENTITY}",
                          run.stdout)
            self.assertIn(f"WARMSTART_NUM_PARAMS_SRC={ab.BASE_NUM_PARAMS}", run.stdout)
            self.assertIn(f"WARMSTART_NUM_PARAMS_TGT={ab.ARM1_NUM_PARAMS}", run.stdout)
            self.assertIn(f"WARMSTART_APPENDED_TOKENS={ab.ARM1_APPENDED_COUNT}",
                          run.stdout)
            self.assertIn("WARMSTART_SELF_CHECK=PASS", run.stdout)

            # Independent content verification (Python side).
            src = ab.BASE_CHECKPOINT_PATH.read_bytes()
            out_bytes = out.read_bytes()
            src_identity, src_np, src_payload = decode_checkpoint_py(src)
            out_identity, out_np, out_payload = decode_checkpoint_py(out_bytes)
            self.assertEqual(src_identity, ab.BASE_CHECKPOINT_IDENTITY)
            self.assertEqual(out_identity, ab.ARM1_CHECKPOINT_IDENTITY)
            self.assertEqual(src_np, ab.BASE_NUM_PARAMS)
            self.assertEqual(out_np, ab.ARM1_NUM_PARAMS)
            d = 128
            emb_src = ac.TRAIN_VOCAB_SIZE * d * 4
            emb_tgt = ab.ARM1_VOCAB_SIZE * d * 4
            self.assertEqual(out_payload[:emb_src], src_payload[:emb_src])
            self.assertEqual(out_payload[emb_tgt:], src_payload[emb_src:])
            self.assertEqual(len(out_payload[emb_src:emb_tgt]),
                             ab.ARM1_APPENDED_COUNT * d * 4)
            # old identity must not decode the new checkpoint: verified by the
            # tool self-check; also assert the identity fingerprints differ.
            self.assertNotEqual(src_identity, out_identity)

    @unittest.skipUnless(ab.BASE_CHECKPOINT_PATH.exists(),
                         "pinned base checkpoint absent")
    @unittest.skipUnless(ac.resolve_train_vocab_path().exists(),
                         "pinned train vocab absent")
    def test_real_expansion_deterministic_sha(self):
        """Two independent runs must produce byte-identical output (the SHA
        is the reproduction anchor recorded in the package manifest)."""
        base_vocab_path = ac.resolve_train_vocab_path()
        base = ac.load_pinned_train_vocab(fmt)
        arm_vocab, _arm_roles, _ = ab._build_arm1_vocab_verified(fmt, gen, base)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            arm_vocab_path = tmp_path / "arm_vocab.json"
            write_vocab_file(arm_vocab_path, arm_vocab)
            shas = []
            for name in ("a.bin", "b.bin"):
                out = tmp_path / name
                run = self.tool.run(
                    "--source-checkpoint", str(ab.BASE_CHECKPOINT_PATH),
                    "--source-vocab", str(base_vocab_path),
                    "--target-vocab", str(arm_vocab_path),
                    "--out", str(out),
                    "--append-seed", str(ab.APPEND_SEED),
                    "--k-max", "8", "--d-model", "128", "--n-heads", "4",
                    "--n-layers", "4", "--d-ff", "512", "--max-seq-len", "1024",
                    "--expect-source-checkpoint-sha256", ab.BASE_CHECKPOINT_SHA256,
                    "--expect-source-vocab-sha256", ac.TRAIN_VOCAB_SHA256,
                    "--expect-source-role-image-sha256", ac.TRAIN_ROLE_IMAGE_SHA256,
                    "--expect-target-vocab-sha256", ab.ARM1_VOCAB_SHA256,
                    "--expect-target-role-image-sha256", ab.ARM1_ROLE_IMAGE_SHA256)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                shas.append(hashlib.sha256(out.read_bytes()).hexdigest())
            self.assertEqual(shas[0], shas[1])


if __name__ == "__main__":
    unittest.main()
