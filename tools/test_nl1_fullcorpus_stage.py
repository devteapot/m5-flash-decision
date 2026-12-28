#!/usr/bin/env python3
"""Host tests for tools/nl1_fullcorpus_stage_run.py (pod-nl1-fullcorpus-fix,
lead assignment private/lead-nl1-fullcorpus-fix-v1/ASSIGNMENT.md fix 2).

Covers, on deterministic synthetic sharded LM packs (no Colab, no GPU, no
OD/PMC/external data):
  - manifest verification + determinism (same pack -> same manifest bytes/SHA)
  - double assembly byte identity (assemble twice -> byte-identical data)
  - exact shard order (train shard-000 then shard-001 by byte-exact
    concatenation; row order within each shard unchanged; val is shard-000)
  - per-upload cap enforcement (fail closed above the cap)
  - permissions (0700 dirs / 0600 files, local and assembled)
  - missing / extra / corrupt / misordered / duplicate negatives, fail-closed
  - arm meta/vocab identity across shards
  - report.json cross-check (corruption/tamper detector)
  - chunked shard-tarball upload (UPLOAD_CHUNK_BYTES=64MiB parts): chunk-plan
    exact-multiple/remainder boundaries, real-shard plan (NL1 train000
    355529302 B => 6 parts, train001 99121301 B => 2, val000 50805708 B => 1),
    per-part cap enforcement, split+reconstruct byte identity (double
    reconstruction), exact ordered parts, missing/extra/corrupt/duplicate/
    misordered part negatives fail-closed, manifest upload-pin tamper
    negatives, full parts->reconstruct->extract->assemble pipeline, and
    upload-failure reporting of BOTH process streams
  - delegate shape: import-safe without colab_run (VM-safe), colab_run.py
    --help lists the opt-in flags (rig-argv-preflight discovery), and the
    manifest-only CLI mode works end-to-end with no session/GPU.

Run from the repo root: python3 tools/test_nl1_fullcorpus_stage.py
"""

import ast
import contextlib
import hashlib
import io
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import nl1_fullcorpus_stage_run as stage  # noqa: E402

T = 4    # synthetic max_seq_len
V = 64   # synthetic vocab_size

TRAIN_SHARD0_ROWS = [[2, 3], [4, 5, 6], [7]]
TRAIN_SHARD1_ROWS = [[8, 9], [10, 11, 12, 13]]
VAL_ROWS = [[14, 15], [16]]


def _meta_bytes(lm_mode_required=1):
    meta = {
        "vocab_size": V, "max_seq_len": T, "k_max": 4, "pad_token": 0,
        "unk_token": 1, "sep_token": 3, "decide_token": 4,
        "lm_mode_required": lm_mode_required, "option_roles": {},
    }
    return json.dumps(meta, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


VOCAB_BYTES = b'{"tokens":["[PAD]","[UNK]","a","b"]}\n'


def _write_shard(pack: Path, split: str, index: int, rows) -> Path:
    d = pack / f"{split}-shard-{index:03d}"
    d.mkdir()
    os.chmod(d, 0o700)
    (d / "meta.json").write_bytes(_meta_bytes())
    (d / "vocab.json").write_bytes(VOCAB_BYTES)
    toks, lens = [], []
    for r in rows:
        assert 1 <= len(r) <= T
        toks.extend(list(r) + [0] * (T - len(r)))
        lens.append(len(r))
    (d / f"{split}_tokens.bin").write_bytes(
        struct.pack(f"<{len(toks)}H", *toks))
    (d / f"{split}_len.bin").write_bytes(
        struct.pack(f"<{len(lens)}i", *lens))
    for f in d.iterdir():
        os.chmod(f, 0o600)
    return d


def _shard_record(pack: Path, split: str, index: int) -> dict:
    d = pack / f"{split}-shard-{index:03d}"
    tok = d / f"{split}_tokens.bin"
    ln = d / f"{split}_len.bin"
    return {
        "shard": index,
        "rows": ln.stat().st_size // 4,
        "tokens_bytes": tok.stat().st_size,
        "len_bytes": ln.stat().st_size,
        "dir_bytes": sum(f.stat().st_size for f in d.iterdir()),
        "tokens_sha256": stage.sha256_file(str(tok)),
        "len_sha256": stage.sha256_file(str(ln)),
    }


def _write_report(pack: Path, arm="nl1") -> None:
    first = pack / "train-shard-000"
    report = {
        "schema": "nl1-stage1-lm-pack-build-v1",
        "arm": arm,
        "meta_sha256": stage.sha256_file(str(first / "meta.json")),
        "vocab_sha256": stage.sha256_file(str(first / "vocab.json")),
        "producer_sha256": "0" * 64,
        "row_links_sha256": {"train": "1" * 64, "val": "2" * 64},
        "pins": {
            "role_image_sha256": "3" * 64,
            "vocab_sha256": stage.sha256_file(str(first / "vocab.json")),
            "manifest_sha256": "4" * 64,
            "split_rule": "nl1-stage1-split-v2-groups",
            "prereg_sha256": "5" * 64,
        },
        "shards": {
            "train": [_shard_record(pack, "train", 0),
                      _shard_record(pack, "train", 1)],
            "val": [_shard_record(pack, "val", 0)],
        },
    }
    (pack / "report.json").write_bytes(
        json.dumps(report, sort_keys=True, indent=1).encode("utf-8"))
    os.chmod(pack / "report.json", 0o600)
    for name, tag in (("row-links-train.jsonl", b"{}\n"),
                      ("row-links-val.jsonl", b"{}\n")):
        (pack / name).write_bytes(tag)
        os.chmod(pack / name, 0o600)


def _build_pack(root: Path, with_report=True) -> Path:
    pack = root / "build-a"
    pack.mkdir(parents=True)
    os.chmod(pack, 0o700)
    _write_shard(pack, "train", 0, TRAIN_SHARD0_ROWS)
    _write_shard(pack, "train", 1, TRAIN_SHARD1_ROWS)
    _write_shard(pack, "val", 0, VAL_ROWS)
    if with_report:
        _write_report(pack)
    return pack


def _concat_bytes(pack: Path, split: str, kind: str, indices) -> bytes:
    out = b""
    for i in indices:
        out += (pack / f"{split}-shard-{i:03d}" / f"{split}_{kind}.bin").read_bytes()
    return out


class StageTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="nl1-stage-test-")
        self.root = Path(self.tmp.name)
        os.chmod(self.root, 0o700)
        self.pack = _build_pack(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def _mutated_pack(self, name):
        """Fresh mutated copy of the pack for one negative case."""
        dst = self.root / name
        shutil.copytree(self.pack, dst)
        for dirpath, dirnames, filenames in os.walk(dst):
            os.chmod(dirpath, 0o700)
            for f in filenames:
                os.chmod(os.path.join(dirpath, f), 0o600)
        return dst


class TestVerifyPackDir(StageTestBase):
    def test_manifest_ok_and_deterministic(self):
        m1 = stage.verify_pack_dir(str(self.pack))
        m2 = stage.verify_pack_dir(str(self.pack))
        self.assertEqual(stage.manifest_bytes(m1), stage.manifest_bytes(m2))
        self.assertEqual(m1["schema"], stage.MANIFEST_SCHEMA)
        self.assertEqual(m1["cap_bytes"], 768 * 1024 * 1024)
        self.assertEqual(m1["arm"], "nl1")
        self.assertEqual(m1["max_seq_len"], T)
        self.assertEqual(m1["lm_mode_required"], 1)
        train = m1["splits"]["train"]
        self.assertEqual([r["dir"] for r in train["shards"]],
                         ["train-shard-000", "train-shard-001"])
        self.assertEqual([r["rows"] for r in train["shards"]], [3, 2])
        self.assertEqual(train["rows_total"], 5)
        val = m1["splits"]["val"]
        self.assertEqual([r["dir"] for r in val["shards"]], ["val-shard-000"])
        self.assertEqual(val["rows_total"], 2)
        # assembled records match an independent in-test concatenation
        for split, indices in (("train", (0, 1)), ("val", (0,))):
            for kind in ("tokens", "len"):
                fname = f"{split}_{kind}.bin"
                want = _concat_bytes(self.pack, split, kind, indices)
                rec = m1["splits"][split]["assembled"][fname]
                self.assertEqual(rec["bytes"], len(want))
                self.assertEqual(rec["sha256"], stage.sha256_bytes(want))
        # report pins collected for review
        self.assertEqual(m1["report_pins"]["arm"], "nl1")
        self.assertEqual(m1["report_pins"]["role_image_sha256"], "3" * 64)
        self.assertEqual(m1["report_pins"]["split_rule"], "nl1-stage1-split-v2-groups")

    def test_manifest_without_report(self):
        pack = _build_pack(self.root / "norep", with_report=False)
        m = stage.verify_pack_dir(str(pack))
        self.assertIsNone(m["report_pins"])
        self.assertIsNone(m["arm"])

    def test_write_manifest_permissions(self):
        m = stage.verify_pack_dir(str(self.pack))
        out = self.root / "ev" / "manifest.json"
        sha = stage.write_manifest(m, str(out))
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(out.parent.stat().st_mode), 0o700)
        self.assertEqual(sha, stage.sha256_bytes(out.read_bytes()))
        self.assertEqual(sha, stage.sha256_bytes(stage.manifest_bytes(m)))

    def test_negatives(self):
        def expect_fail(name, mutate):
            with self.subTest(case=name):
                pack = self._mutated_pack(name)
                mutate(pack)
                with self.assertRaises(stage.StageError):
                    stage.verify_pack_dir(str(pack))

        expect_fail("missing_train_shard",
                    lambda p: shutil.rmtree(p / "train-shard-001"))
        expect_fail("extra_train_shard",
                    lambda p: _write_shard(p, "train", 2, [[20, 21]]))
        expect_fail("misordered_gap",
                    lambda p: (p / "train-shard-000").rename(p / "train-shard-002"))
        expect_fail("extra_val_shard",
                    lambda p: _write_shard(p, "val", 1, [[20]]))
        expect_fail("extra_pack_entry",
                    lambda p: (p / "junk.txt").write_bytes(b"x"))
        expect_fail("extra_file_in_shard",
                    lambda p: (p / "train-shard-000" / "extra.bin").write_bytes(b"x"))
        expect_fail("missing_file_in_shard",
                    lambda p: (p / "train-shard-000" / "vocab.json").unlink())
        expect_fail("symlink_file",
                    lambda p: ((p / "train-shard-000" / "train_len.bin").unlink(),
                               os.symlink(p / "train-shard-001" / "train_len.bin",
                                          p / "train-shard-000" / "train_len.bin")))
        expect_fail("symlink_shard_dir",
                    lambda p: ((p / "val-shard-000").rename(p / "val-real"),
                               os.symlink(p / "val-real", p / "val-shard-000")))
        expect_fail("wrong_file_mode",
                    lambda p: os.chmod(p / "train-shard-000" / "meta.json", 0o644))
        expect_fail("wrong_dir_mode",
                    lambda p: os.chmod(p / "train-shard-001", 0o755))
        expect_fail("wrong_pack_dir_mode",
                    lambda p: os.chmod(p, 0o755))

        def meta_mismatch(p):
            (p / "train-shard-001" / "meta.json").write_bytes(
                _meta_bytes().replace(b'"k_max":4', b'"k_max":5'))
            os.chmod(p / "train-shard-001" / "meta.json", 0o600)
        expect_fail("meta_identity_mismatch", meta_mismatch)

        def vocab_mismatch(p):
            (p / "val-shard-000" / "vocab.json").write_bytes(b'{"other":true}\n')
            os.chmod(p / "val-shard-000" / "vocab.json", 0o600)
        expect_fail("vocab_identity_mismatch", vocab_mismatch)

        def corrupt_tokens(p):
            f = p / "train-shard-000" / "train_tokens.bin"
            data = bytearray(f.read_bytes())
            data[0] ^= 0xFF
            f.write_bytes(bytes(data))
            os.chmod(f, 0o600)
        expect_fail("corrupt_tokens_vs_report", corrupt_tokens)

        def tamper_report(p):
            rep = json.loads((p / "report.json").read_bytes())
            rep["shards"]["train"][0]["rows"] += 1
            (p / "report.json").write_bytes(
                json.dumps(rep, sort_keys=True, indent=1).encode())
            os.chmod(p / "report.json", 0o600)
        expect_fail("tampered_report", tamper_report)

        def bad_report_schema(p):
            rep = json.loads((p / "report.json").read_bytes())
            rep["schema"] = "other-schema"
            (p / "report.json").write_bytes(
                json.dumps(rep, sort_keys=True, indent=1).encode())
            os.chmod(p / "report.json", 0o600)
        expect_fail("bad_report_schema", bad_report_schema)

        def bad_row_shape(p):
            f = p / "train-shard-000" / "train_tokens.bin"
            f.write_bytes(f.read_bytes()[:-2])
            os.chmod(f, 0o600)
        expect_fail("tokens_size_not_rows_T_2", bad_row_shape)

        def bad_len_size(p):
            f = p / "train-shard-000" / "train_len.bin"
            f.write_bytes(f.read_bytes() + b"\x00")
            os.chmod(f, 0o600)
        expect_fail("len_size_not_multiple_of_4", bad_len_size)

        def zero_rows(p):
            f = p / "train-shard-001" / "train_len.bin"
            f.write_bytes(b"")
            os.chmod(f, 0o600)
            g = p / "train-shard-001" / "train_tokens.bin"
            g.write_bytes(b"")
            os.chmod(g, 0o600)
        expect_fail("zero_row_shard", zero_rows)

        def not_lm_pack(p):
            for d in ("train-shard-000", "train-shard-001", "val-shard-000"):
                f = p / d / "meta.json"
                f.write_bytes(_meta_bytes(lm_mode_required=0))
                os.chmod(f, 0o600)
        expect_fail("lm_mode_required_not_1", not_lm_pack)


class TestAssemble(StageTestBase):
    def setUp(self):
        super().setUp()
        self.manifest = stage.verify_pack_dir(str(self.pack))
        self.manifest_path = self.root / "manifest.json"
        stage.write_manifest(self.manifest, str(self.manifest_path))
        # extract shards through the exact tarball path the VM uses
        self.stage_src = self.root / "stage_src"
        self.stage_src.mkdir()
        os.chmod(self.stage_src, 0o700)
        self.tarballs = {}
        for split in ("train", "val"):
            for rec in self.manifest["splits"][split]["shards"]:
                name = rec["dir"]
                tar_path = self.root / f"{name}.tar.gz"
                stage.build_shard_tarball(str(self.pack / name), str(tar_path))
                self.tarballs[name] = tar_path
                with tarfile.open(tar_path) as t:
                    t.extractall(self.stage_src, filter="data")

    def test_double_assembly_byte_identity_and_order(self):
        data1 = self.root / "data1"
        data2 = self.root / "data2"
        rec1 = stage.assemble_stage(str(self.stage_src),
                                    str(self.manifest_path), str(data1))
        rec2 = stage.assemble_stage(str(self.stage_src),
                                    str(self.manifest_path), str(data2))
        # byte-identical double assembly
        names1 = sorted(os.listdir(data1))
        names2 = sorted(os.listdir(data2))
        self.assertEqual(names1, names2)
        self.assertEqual(names1, ["meta.json", "train_len.bin",
                                  "train_tokens.bin", "val_len.bin",
                                  "val_tokens.bin", "vocab.json"])
        for name in names1:
            self.assertEqual((data1 / name).read_bytes(),
                             (data2 / name).read_bytes(), name)
        # exact shard order: byte-exact concatenation, train 000 then 001
        self.assertEqual((data1 / "train_tokens.bin").read_bytes(),
                         _concat_bytes(self.pack, "train", "tokens", (0, 1)))
        self.assertEqual((data1 / "train_len.bin").read_bytes(),
                         _concat_bytes(self.pack, "train", "len", (0, 1)))
        self.assertEqual((data1 / "val_tokens.bin").read_bytes(),
                         _concat_bytes(self.pack, "val", "tokens", (0,)))
        self.assertEqual((data1 / "val_len.bin").read_bytes(),
                         _concat_bytes(self.pack, "val", "len", (0,)))
        # row order within shards unchanged: len sequence == shard lens in order
        lens = struct.unpack("<5i", (data1 / "train_len.bin").read_bytes())
        self.assertEqual(list(lens), [2, 3, 1, 2, 4])
        # arm files copied byte-identical
        self.assertEqual((data1 / "meta.json").read_bytes(), _meta_bytes())
        self.assertEqual((data1 / "vocab.json").read_bytes(), VOCAB_BYTES)
        # permissions
        self.assertEqual(stat.S_IMODE(data1.stat().st_mode), 0o700)
        for name in names1:
            self.assertEqual(stat.S_IMODE((data1 / name).stat().st_mode), 0o600,
                             name)
        # markers match the local expectation (local/remote identity shape)
        markers = dict(rec1["markers"])
        expected = stage.expected_markers(self.manifest)
        self.assertEqual({k: str(v) for k, v in markers.items()},
                         {k: str(v) for k, v in expected.items()})
        self.assertEqual(markers["STAGE_ASSEMBLED_TRAIN_ROWS"], 5)
        self.assertEqual(markers["STAGE_ASSEMBLED_VAL_ROWS"], 2)
        self.assertEqual(rec1["markers"], rec2["markers"])

    def test_tarball_deterministic_and_cap(self):
        name = "train-shard-000"
        t1 = self.root / "t1.tar.gz"
        t2 = self.root / "t2.tar.gz"
        stage.build_shard_tarball(str(self.pack / name), str(t1))
        stage.build_shard_tarball(str(self.pack / name), str(t2))
        self.assertEqual(t1.read_bytes(), t2.read_bytes())
        stage.check_upload_cap(str(t1))  # under the 768MiB cap
        with self.assertRaises(stage.StageError):
            stage.check_upload_cap(str(t1), cap=t1.stat().st_size - 1)
        with self.assertRaises(stage.StageError):
            stage.check_upload_cap(str(t1), cap=1)

    def test_assemble_negatives(self):
        def expect_fail(name, mutate_stage=None, mutate_manifest=None,
                        pre_data=False):
            with self.subTest(case=name):
                src = self.root / f"src_{name}"
                shutil.copytree(self.stage_src, src)
                for dirpath, dirnames, filenames in os.walk(src):
                    os.chmod(dirpath, 0o700)
                    for f in filenames:
                        os.chmod(os.path.join(dirpath, f), 0o600)
                if mutate_stage:
                    mutate_stage(src)
                mpath = self.root / f"m_{name}.json"
                m = json.loads(self.manifest_path.read_bytes())
                if mutate_manifest:
                    mutate_manifest(m)
                mpath.write_bytes(json.dumps(m, sort_keys=True).encode())
                data = self.root / f"data_{name}"
                if pre_data:
                    data.mkdir()
                with self.assertRaises(stage.StageError):
                    stage.assemble_stage(str(src), str(mpath), str(data))

        expect_fail("missing_shard",
                    lambda s: shutil.rmtree(s / "train-shard-001"))
        expect_fail("extra_shard",
                    lambda s: (s / "train-shard-002").mkdir())
        expect_fail("corrupt_extracted_file",
                    lambda s: (s / "train-shard-000" / "train_tokens.bin")
                    .write_bytes(b"\xff" * 24))
        expect_fail("wrong_extracted_mode",
                    lambda s: os.chmod(s / "train-shard-000" / "meta.json", 0o644))
        expect_fail("symlink_extracted",
                    lambda s: ((s / "val-shard-000" / "val_len.bin").unlink(),
                               os.symlink(s / "train-shard-000" / "train_len.bin",
                                          s / "val-shard-000" / "val_len.bin")))
        expect_fail("tampered_manifest_sha",
                    mutate_manifest=lambda m: m["splits"]["train"]["assembled"]
                    ["train_tokens.bin"].update(sha256="0" * 64))
        expect_fail("tampered_manifest_rows",
                    mutate_manifest=lambda m: m["splits"]["train"].update(
                        rows_total=99))
        expect_fail("preexisting_data_dir", pre_data=True)


class TestUploadChunks(StageTestBase):
    """Chunked shard-tarball upload (64MiB ordered parts) + fail-closed remote
    reconstruction. Host-only: no Colab, no GPU, no network. The production
    chunk size is stage.UPLOAD_CHUNK_BYTES (67108864); tests override it with
    a small chunk so multi-part ordering/boundary logic is exercised on the
    tiny synthetic pack."""

    CHUNK = 64  # test chunk size (production default: 64MiB)

    def setUp(self):
        super().setUp()
        self.manifest = stage.verify_pack_dir(str(self.pack))
        self.work = self.root / "plan_work"
        self.jobs = stage.compute_upload_plan(
            self.manifest, str(self.work), write_parts=True,
            chunk_bytes=self.CHUNK)
        self.manifest_path = self.root / "upload_manifest.json"
        stage.write_manifest(self.manifest, str(self.manifest_path))
        # Simulated remote stage dir: flat part files exactly as the canonical
        # colab CLI would leave them, created in REVERSE order to prove the
        # reconstruction order comes from the manifest pins, not the listing.
        self.parts_dir = self.root / "remote_parts"
        self.parts_dir.mkdir()
        os.chmod(self.parts_dir, 0o700)
        for job in reversed(self.jobs):
            for part in reversed(job["parts"]):
                dst = self.parts_dir / part["name"]
                shutil.copy(part["path"], dst)
                os.chmod(dst, 0o600)

    def _stage_copy(self, name):
        """Pristine copy of the simulated remote part dir for one case."""
        dst = self.root / name
        shutil.copytree(self.parts_dir, dst)
        for dirpath, dirnames, filenames in os.walk(dst):
            os.chmod(dirpath, 0o700)
            for f in filenames:
                os.chmod(os.path.join(dirpath, f), 0o600)
        return dst

    # -- chunk plan boundaries (pure) --------------------------------------

    def test_chunk_plan_boundaries(self):
        C = stage.UPLOAD_CHUNK_BYTES
        self.assertEqual(C, 64 * 1024 * 1024)
        self.assertEqual(C, 67108864)
        # exact multiples: NO empty trailing part
        self.assertEqual(stage.chunk_plan(C), [C])
        self.assertEqual(stage.chunk_plan(2 * C), [C, C])
        self.assertEqual(stage.chunk_plan(3 * C), [C, C, C])
        # remainder: one short final part
        self.assertEqual(stage.chunk_plan(C + 1), [C, 1])
        self.assertEqual(stage.chunk_plan(2 * C + 7), [C, C, 7])
        self.assertEqual(stage.chunk_plan(1), [1])
        self.assertEqual(stage.chunk_plan(C - 1), [C - 1])
        # invalid input fails closed
        for bad in (0, -5, "x", True, 1.5):
            with self.assertRaises(stage.StageError):
                stage.chunk_plan(bad)
        for bad_chunk in (0, -1, "x", True):
            with self.assertRaises(stage.StageError):
                stage.chunk_plan(10, bad_chunk)

    def test_real_shard_chunk_plan_pure(self):
        """Mission-pinned real NL1 shard tarball sizes -> 64MiB part counts:
        train000 355529302 B => 6 parts, train001 99121301 B => 2,
        val000 50805708 B => 1."""
        C = stage.UPLOAD_CHUNK_BYTES
        self.assertEqual(stage.chunk_plan(355529302), [C] * 5 + [19984982])
        self.assertEqual(len(stage.chunk_plan(355529302)), 6)
        self.assertEqual(stage.chunk_plan(99121301), [C, 32012437])
        self.assertEqual(len(stage.chunk_plan(99121301)), 2)
        self.assertEqual(stage.chunk_plan(50805708), [50805708])
        self.assertEqual(len(stage.chunk_plan(50805708)), 1)

    REAL_PACK = Path(
        "/home/carlid/dev/m5-rig/private/pod-nl1-stage1-evidence/packs/nl1/build-a")
    REAL_TAR_BYTES = {"train-shard-000": 355529302, "train-shard-001": 99121301,
                      "val-shard-000": 50805708}
    REAL_PART_COUNTS = {"train-shard-000": 6, "train-shard-001": 2,
                        "val-shard-000": 1}
    # train-shard-000 tarball sha256 pinned from the failed-run log
    # (private/lead-nl1-upload-chunks-v1/failed-1117763e.log) at base 79deeb2.
    REAL_TRAIN000_TAR_SHA = (
        "5b4a289c37415a0593d6566ee5f6104c1f462d4153cd259e064cc09897fbedf1")

    @unittest.skipUnless(REAL_PACK.is_dir(), "real NL1 pack not on this host")
    def test_real_shard_chunk_plan_integration(self):
        """Build the REAL deterministic shard tarballs at production chunk
        size and pin sizes, part counts, per-part caps, and the train000
        tarball sha from the failure log."""
        manifest = stage.verify_pack_dir(str(self.REAL_PACK))
        work = self.root / "real_plan_work"
        jobs = stage.compute_upload_plan(manifest, str(work), write_parts=False)
        by_name = {j["shard"]: j for j in jobs}
        self.assertEqual(set(by_name), set(self.REAL_TAR_BYTES))
        for name, want_bytes in self.REAL_TAR_BYTES.items():
            job = by_name[name]
            self.assertEqual(job["tar_bytes"], want_bytes, name)
            self.assertEqual(len(job["parts"]), self.REAL_PART_COUNTS[name], name)
            self.assertEqual([p["bytes"] for p in job["parts"]],
                             stage.chunk_plan(want_bytes), name)
            for p in job["parts"]:
                self.assertLessEqual(p["bytes"], stage.UPLOAD_CHUNK_BYTES)
                self.assertRegex(p["sha256"], r"^[0-9a-f]{64}$")
            rec = next(r for split in ("train", "val")
                       for r in manifest["splits"][split]["shards"]
                       if r["dir"] == name)
            self.assertEqual(rec["upload"]["chunk_bytes"], 67108864)
            self.assertEqual(rec["upload"]["tarball"]["bytes"], want_bytes)
        self.assertEqual(by_name["train-shard-000"]["tar_sha256"],
                         self.REAL_TRAIN000_TAR_SHA)
        # whole-tar 768MiB cap still holds for every real shard tarball
        for job in jobs:
            stage.check_upload_cap(job["tar_path"])

    # -- split boundaries at file level ------------------------------------

    def test_split_exact_multiple_and_remainder_file_level(self):
        probe_manifest = stage.verify_pack_dir(str(self.pack))
        probe = stage.compute_upload_plan(
            probe_manifest, str(self.root / "probe_work"), write_parts=False,
            chunk_bytes=1 << 20)
        tar_bytes = probe[0]["tar_bytes"]  # train-shard-000 deterministic tar
        self.assertEqual(tar_bytes % 2, 0,
                         "synthetic tarball must be even-sized for this test")
        half = tar_bytes // 2

        def plan_with(chunk, tag):
            m = stage.verify_pack_dir(str(self.pack))
            jobs = stage.compute_upload_plan(
                m, str(self.root / tag), write_parts=True, chunk_bytes=chunk)
            return m, jobs

        # exact multiple: two full parts, no empty trailing part
        m2, jobs2 = plan_with(half, "bw_exact")
        sizes = [p["bytes"] for p in jobs2[0]["parts"]]
        self.assertEqual(sizes, [half, half])
        self.assertEqual(sizes, stage.chunk_plan(tar_bytes, half))
        self._assert_roundtrip(m2, jobs2, "bw_exact")
        # remainder: short final part
        m3, jobs3 = plan_with(half + 1, "bw_rem")
        sizes3 = [p["bytes"] for p in jobs3[0]["parts"]]
        self.assertEqual(sizes3, stage.chunk_plan(tar_bytes, half + 1))
        self.assertEqual(sizes3, [half + 1, tar_bytes - half - 1])
        self.assertLess(sizes3[-1], half + 1)
        self._assert_roundtrip(m3, jobs3, "bw_rem")

    def _assert_roundtrip(self, manifest, jobs, tag):
        """Stage the written parts flat, reconstruct, compare byte identity."""
        mpath = self.root / f"{tag}_manifest.json"
        stage.write_manifest(manifest, str(mpath))
        src = self.root / f"{tag}_stage"
        src.mkdir()
        os.chmod(src, 0o700)
        for job in jobs:
            for part in job["parts"]:
                shutil.copy(part["path"], src / part["name"])
                os.chmod(src / part["name"], 0o600)
        recs = stage.reconstruct_shard_tarballs(str(src), str(mpath))
        self.assertEqual([r["name"] for r in recs], [j["shard"] for j in jobs])
        for rec, job in zip(recs, jobs):
            self.assertEqual(Path(rec["tar_path"]).read_bytes(),
                             Path(job["tar_path"]).read_bytes(), rec["name"])

    # -- caps ----------------------------------------------------------------

    def test_per_chunk_cap(self):
        big = self.root / "big.bin"
        with open(big, "wb") as f:
            f.truncate(stage.UPLOAD_CHUNK_BYTES)  # sparse: instant
        stage.check_part_cap(str(big))  # exactly at the cap passes
        stage.check_upload_cap(str(big))  # and under the 768MiB cap
        with open(big, "wb") as f:
            f.truncate(stage.UPLOAD_CHUNK_BYTES + 1)
        with self.assertRaises(stage.StageError):
            stage.check_part_cap(str(big))
        stage.check_upload_cap(str(big))  # still under 768MiB
        with open(big, "wb") as f:
            f.truncate(stage.CAP_BYTES + 1)
        with self.assertRaises(stage.StageError):
            stage.check_upload_cap(str(big))
        # the computed plan never exceeds the chunk cap
        for job in self.jobs:
            for p in job["parts"]:
                self.assertLessEqual(p["bytes"], self.CHUNK)
                stage.check_part_cap(p["path"], self.CHUNK)

    def test_default_chunk_plan_single_part_for_small_shards(self):
        m = stage.verify_pack_dir(str(self.pack))
        jobs = stage.compute_upload_plan(m, str(self.root / "default_work"),
                                         write_parts=False)
        for job in jobs:
            self.assertEqual(len(job["parts"]), 1)  # synthetic tars << 64MiB
            self.assertEqual(job["parts"][0]["bytes"], job["tar_bytes"])
        for split in ("train", "val"):
            for rec in m["splits"][split]["shards"]:
                self.assertEqual(rec["upload"]["chunk_bytes"], 67108864)

    # -- manifest upload metadata --------------------------------------------

    def test_upload_manifest_metadata_shape_and_determinism(self):
        for split in ("train", "val"):
            for rec in self.manifest["splits"][split]["shards"]:
                up = rec["upload"]
                self.assertEqual(up["chunk_bytes"], self.CHUNK)
                parts = up["parts"]
                self.assertEqual([p["index"] for p in parts],
                                 list(range(len(parts))))
                self.assertEqual([p["name"] for p in parts],
                                 [stage.part_name(rec["dir"], i)
                                  for i in range(len(parts))])
                self.assertEqual(sum(p["bytes"] for p in parts),
                                 up["tarball"]["bytes"])
                self.assertEqual(len(parts),
                                 len(stage.chunk_plan(up["tarball"]["bytes"],
                                                      self.CHUNK)))
                for p in parts:
                    self.assertLessEqual(p["bytes"], self.CHUNK)
                    self.assertRegex(p["sha256"], r"^[0-9a-f]{64}$")
        # no local work paths serialized into the shipped manifest
        mbytes = stage.manifest_bytes(self.manifest)
        self.assertNotIn(str(self.work).encode(), mbytes)
        # determinism: same pack + same work dir -> same manifest bytes
        m2 = stage.verify_pack_dir(str(self.pack))
        stage.compute_upload_plan(m2, str(self.work), write_parts=True,
                                  chunk_bytes=self.CHUNK)
        self.assertEqual(stage.manifest_bytes(m2), mbytes)

    # -- reconstruction positives --------------------------------------------

    def test_reconstruction_byte_identity_and_exact_order(self):
        src = self._stage_copy("pos_roundtrip")
        recs = stage.reconstruct_shard_tarballs(str(src), str(self.manifest_path))
        self.assertEqual([r["name"] for r in recs],
                         [j["shard"] for j in self.jobs])
        for rec, job in zip(recs, self.jobs):
            # temporary tar lives in the stage dir, OUTSIDE any extraction dir
            self.assertEqual(os.path.dirname(rec["tar_path"]), str(src))
            got = Path(rec["tar_path"]).read_bytes()
            # byte identity with the original deterministic tarball
            self.assertEqual(got, Path(job["tar_path"]).read_bytes(), rec["name"])
            # exact index order: ascending-index part concatenation
            ordered = b"".join(Path(p["path"]).read_bytes()
                               for p in job["parts"])
            self.assertEqual(got, ordered, rec["name"])
            self.assertEqual(len(rec["part_paths"]), len(job["parts"]))

    def test_double_reconstruction_byte_identity(self):
        src = self._stage_copy("pos_double")
        recs1 = stage.reconstruct_shard_tarballs(str(src), str(self.manifest_path))
        first = {r["name"]: Path(r["tar_path"]).read_bytes() for r in recs1}
        # second call on the same dir (stale same-name tars allowed/overwritten)
        recs2 = stage.reconstruct_shard_tarballs(str(src), str(self.manifest_path))
        for rec, job in zip(recs2, self.jobs):
            got = Path(rec["tar_path"]).read_bytes()
            self.assertEqual(got, first[rec["name"]], rec["name"])
            self.assertEqual(got, Path(job["tar_path"]).read_bytes(), rec["name"])

    def test_full_pipeline_parts_to_assembled(self):
        """parts -> reconstruct -> extract -> assemble_stage end to end:
        rows/order/arm identity/perms preserved through the chunked path."""
        src = self._stage_copy("pos_pipeline")
        recs = stage.reconstruct_shard_tarballs(str(src), str(self.manifest_path))
        stage_src = self.root / "pipeline_stage_src"
        stage_src.mkdir()
        os.chmod(stage_src, 0o700)
        for rec in recs:
            with tarfile.open(rec["tar_path"]) as t:
                t.extractall(stage_src, filter="data")
            os.remove(rec["tar_path"])
            for pp in rec["part_paths"]:
                os.remove(pp)
        data = self.root / "pipeline_data"
        record = stage.assemble_stage(str(stage_src), str(self.manifest_path),
                                      str(data))
        markers = dict(record["markers"])
        expected = stage.expected_markers(self.manifest)
        self.assertEqual({k: str(v) for k, v in markers.items()},
                         {k: str(v) for k, v in expected.items()})
        self.assertEqual((data / "train_tokens.bin").read_bytes(),
                         _concat_bytes(self.pack, "train", "tokens", (0, 1)))
        self.assertEqual((data / "train_len.bin").read_bytes(),
                         _concat_bytes(self.pack, "train", "len", (0, 1)))
        self.assertEqual((data / "meta.json").read_bytes(), _meta_bytes())
        self.assertEqual((data / "vocab.json").read_bytes(), VOCAB_BYTES)
        self.assertEqual(stat.S_IMODE(data.stat().st_mode), 0o700)
        for name in os.listdir(data):
            self.assertEqual(stat.S_IMODE((data / name).stat().st_mode), 0o600,
                             name)

    # -- reconstruction negatives (stage dir) ---------------------------------

    def test_reconstruct_stage_dir_negatives(self):
        job0 = self.jobs[0]
        shard = job0["shard"]
        p0 = job0["parts"][0]["name"]
        p1 = job0["parts"][1]["name"]
        idx1 = job0["parts"][1]["index"]

        def expect_fail(name, mutate):
            with self.subTest(case=name):
                src = self._stage_copy(f"neg_{name}")
                mutate(src)
                with self.assertRaises(stage.StageError):
                    stage.reconstruct_shard_tarballs(str(src),
                                                     str(self.manifest_path))

        expect_fail("missing_part", lambda s: (s / p0).unlink())
        expect_fail("extra_part_beyond_plan",
                    lambda s: (s / f"{shard}.part-00999").write_bytes(b"x"))
        expect_fail("unexpected_entry",
                    lambda s: (s / "junk.bin").write_bytes(b"x"))

        def corrupt(s):
            f = s / p0
            data = bytearray(f.read_bytes())
            data[0] ^= 0xFF
            f.write_bytes(bytes(data))
            os.chmod(f, 0o600)
        expect_fail("corrupt_part", corrupt)

        def duplicate(s):
            # same index as p1 under different (unpadded) name
            (s / f"{shard}.part-{idx1}").write_bytes((s / p1).read_bytes())
            os.chmod(s / f"{shard}.part-{idx1}", 0o600)
        expect_fail("duplicate_index_different_padding", duplicate)

        def misordered(s):
            a = (s / p0).read_bytes()
            b = (s / p1).read_bytes()
            (s / p0).write_bytes(b)
            (s / p1).write_bytes(a)
            os.chmod(s / p0, 0o600)
            os.chmod(s / p1, 0o600)
        expect_fail("misordered_part_contents", misordered)

        def symlink_part(s):
            (s / p0).unlink()
            os.symlink(s / p1, s / p0)
        expect_fail("symlink_part", symlink_part)

    # -- reconstruction negatives (manifest pins) ------------------------------

    def test_reconstruct_manifest_pin_negatives(self):
        def expect_fail(name, mutate):
            with self.subTest(case=name):
                m = json.loads(stage.manifest_bytes(self.manifest))
                mutate(m)
                mpath = self.root / f"tm_{name}.json"
                mpath.write_bytes(json.dumps(m, sort_keys=True).encode())
                src = self._stage_copy(f"tm_src_{name}")
                with self.assertRaises(stage.StageError):
                    stage.reconstruct_shard_tarballs(str(src), str(mpath))

        expect_fail("missing_upload_meta",
                    lambda m: m["splits"]["train"]["shards"][0].pop("upload"))
        expect_fail("tampered_whole_tar_sha",
                    lambda m: m["splits"]["train"]["shards"][0]["upload"]
                    ["tarball"].update(sha256="0" * 64))
        expect_fail("tampered_whole_tar_bytes",
                    lambda m: m["splits"]["train"]["shards"][0]["upload"]
                    ["tarball"].update(bytes=1))

        def swap_part_pins(m):
            parts = m["splits"]["train"]["shards"][0]["upload"]["parts"]
            parts[0], parts[1] = parts[1], parts[0]
        expect_fail("misordered_part_pins", swap_part_pins)

        expect_fail("noncanonical_part_name",
                    lambda m: m["splits"]["train"]["shards"][0]["upload"]
                    ["parts"][0].update(name="evil"))
        expect_fail("part_over_chunk_cap",
                    lambda m: m["splits"]["train"]["shards"][0]["upload"]
                    ["parts"][0].update(
                        bytes=m["splits"]["train"]["shards"][0]["upload"]
                        ["chunk_bytes"] + 1))
        expect_fail("part_sha_tampered",
                    lambda m: m["splits"]["train"]["shards"][0]["upload"]
                    ["parts"][0].update(sha256="0" * 64))

    # -- upload failure reporting ----------------------------------------------

    def test_upload_failure_prints_both_streams(self):
        class FakeUp:
            returncode = 1
            stdout = "PUT https://content-colab.googleapis.com 413 Payload Too Large"
            stderr = ""
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            stage._report_upload_failure("shard train-shard-000 part x", FakeUp())
        out = err.getvalue()
        self.assertIn("--- colab stdout ---", out)
        self.assertIn("--- colab stderr ---", out)
        self.assertIn("413 Payload Too Large", out)  # stdout content printed
        self.assertIn("(empty)", out)  # empty stderr still reported

    # -- main() full-run upload loop with a mocked transport --------------------

    def _main_ns(self):
        class NS:
            pass
        ns = NS()
        ns.lm_full_corpus_stage = str(self.pack)
        ns.lm_device_probe = False
        ns.infer = ns.build_only = ns.eval_only = False
        ns.role_row_fallback = ns.a1_pool = ns.strict_seq_len = False
        ns.probe_out = None
        ns.stage_manifest_only = None
        ns.checkpoint_out = None
        ns.time_budget = 60.0
        ns.auth = "adc"
        ns.session = "test-session"
        ns.gpu = "T4"
        ns.exec_timeout = 60
        ns.keep_session = False
        return ns

    def _mocked_main(self, fail_part_index=None, parent_mode="ok"):
        """Run stage.main() full-run path with a fully mocked colab transport.
        Uploads land in a fake /content tree and NEVER create parents; only
        the explicit parent exec may create the stage parent. Exec returns
        correct markers. Returns (rc, uploads, remote_root, stdout, stderr,
        operations)."""
        import colab_run

        remote_root = self.root / "fake_content"
        remote_root.mkdir(exist_ok=True)
        stage_parent = remote_root / os.path.relpath(stage.REMOTE_STAGE_DIR,
                                                      "/content")
        uploads = []
        operations = []

        class R:
            def __init__(self, rc=0, stdout="", stderr=""):
                self.returncode, self.stdout, self.stderr = rc, stdout, stderr

        part_counter = {"n": 0}

        def fake_run_colab(auth, argv, timeout=120):
            op = argv[0]
            if op == "upload":
                local, remote = argv[3], argv[4]
                uploads.append((local, remote))
                operations.append(("upload", remote))
                if remote != colab_run.REMOTE_TARBALL:
                    part_counter["n"] += 1
                    if fail_part_index is not None and \
                            part_counter["n"] == fail_part_index:
                        return R(1, "PUT https://x 413 Payload Too Large", "")
                rel = os.path.relpath(remote, "/content")
                dest = remote_root / rel
                if not dest.parent.is_dir():
                    return R(1, "PUT https://x 500 Server Error: "
                                 "missing parent", "")
                shutil.copy(local, dest)  # deliberately no parent auto-creation
                return R(0, "[colab] Uploaded", "")
            if op == "exec":
                runner = argv[argv.index("-f") + 1]
                operations.append(("exec", os.path.basename(runner)))
                runner_text = Path(runner).read_text()
                if "STAGE_PARENT_READY" in runner_text:
                    if parent_mode == "fail":
                        return R(1, "parent stdout", "parent stderr")
                    if parent_mode == "no_marker":
                        return R(0, "marker omitted", "")
                    if parent_mode != "missing_parent":
                        stage_parent.mkdir(parents=True, exist_ok=True)
                    marker = ("STAGE_PARENT_READY=" +
                              stage.REMOTE_STAGE_DIR + "\n")
                    return R(0, marker, "")
                m = stage.verify_pack_dir(str(self.pack))
                exp = stage.expected_markers(m)
                out = "".join(f"{k}={v}\n" for k, v in exp.items())
                return R(0, out + "STAGE_OK=1\n", "")
            return R(0, "", "")  # stop, status, ...

        out_buf, err_buf = io.StringIO(), io.StringIO()
        with mock.patch.object(stage, "_data_dir_guard", return_value=None), \
                mock.patch.object(stage, "_git_identity_guard",
                                  return_value=("deadbeefcafe", None)), \
                mock.patch.object(colab_run, "ensure_session", return_value=True), \
                mock.patch.object(colab_run, "run_colab",
                                  side_effect=fake_run_colab), \
                mock.patch.object(colab_run, "build_run_command",
                                  return_value="true"), \
                contextlib.redirect_stdout(out_buf), \
                contextlib.redirect_stderr(err_buf):
            rc = stage.main(self._main_ns())
        return (rc, uploads, remote_root, out_buf.getvalue(),
                err_buf.getvalue(), operations)

    def test_main_full_run_upload_order_and_shipped_manifest(self):
        import colab_run
        rc, uploads, remote_root, out, err, operations = self._mocked_main()
        self.assertEqual(rc, 0, err)
        self.assertIn("LM_FULL_CORPUS_STAGE_OK", out)
        # repo tarball first, then every part in exact deterministic order
        # (train shards by index, then val; parts by ascending index)
        self.assertEqual(uploads[0][1], colab_run.REMOTE_TARBALL)
        m = stage.verify_pack_dir(str(self.pack))
        jobs = stage.compute_upload_plan(m, str(self.root / "expect_work"),
                                         write_parts=False)
        want_remotes = [f"{stage.REMOTE_STAGE_DIR}/{p['name']}"
                        for job in jobs for p in job["parts"]]
        self.assertEqual([r for _l, r in uploads[1:]], want_remotes)
        self.assertEqual(len(uploads) - 1, sum(len(j["parts"]) for j in jobs))
        # Repo upload, explicit parent creation, then every part upload.
        self.assertEqual(operations[:3], [
            ("upload", colab_run.REMOTE_TARBALL),
            ("exec", "create_stage_parent.py"),
            ("upload", want_remotes[0]),
        ])
        parent_op = operations.index(("exec", "create_stage_parent.py"))
        self.assertTrue(all(
            i > parent_op for i, op in enumerate(operations)
            if op[0] == "upload" and op[1] != colab_run.REMOTE_TARBALL))
        self.assertIn(f"stage parent ready: {stage.REMOTE_STAGE_DIR}", out)
        # the manifest shipped inside the repo tarball reconstructs the
        # landed parts byte-identically to fresh deterministic tarballs
        repo_tar = remote_root / os.path.relpath(colab_run.REMOTE_TARBALL,
                                                 "/content")
        with tarfile.open(repo_tar) as t:
            mbytes = t.extractfile(stage.MANIFEST_ARCNAME).read()
        mpath = self.root / "shipped_manifest.json"
        mpath.write_bytes(mbytes)
        stage_dir = remote_root / os.path.relpath(stage.REMOTE_STAGE_DIR,
                                                  "/content")
        recs = stage.reconstruct_shard_tarballs(str(stage_dir), str(mpath))
        m2 = stage.verify_pack_dir(str(self.pack))
        jobs2 = stage.compute_upload_plan(m2, str(self.root / "verify_work"),
                                          write_parts=False)
        self.assertEqual([r["name"] for r in recs], [j["shard"] for j in jobs2])
        for rec, job in zip(recs, jobs2):
            self.assertEqual(Path(rec["tar_path"]).read_bytes(),
                             Path(job["tar_path"]).read_bytes(), rec["name"])

    def test_main_part_upload_failure_returns_1_with_both_streams(self):
        rc, uploads, _remote_root, _out, err, _operations = self._mocked_main(
            fail_part_index=2)
        self.assertEqual(rc, 1)
        self.assertIn("--- colab stdout ---", err)
        self.assertIn("--- colab stderr ---", err)
        self.assertIn("413 Payload Too Large", err)
        # uploads stopped at the failed part (repo tarball + 1 ok part + fail)
        self.assertEqual(len(uploads), 3)

    def test_main_parent_exec_failure_stops_before_part_uploads(self):
        import colab_run
        rc, uploads, _root, _out, err, operations = self._mocked_main(
            parent_mode="fail")
        self.assertEqual(rc, 1)
        self.assertEqual([r for _l, r in uploads], [colab_run.REMOTE_TARBALL])
        self.assertIn("stage parent creation fail-closed", err)
        self.assertIn("parent stdout", err)
        self.assertIn("parent stderr", err)
        self.assertFalse(any(
            op[0] == "upload" and op[1] != colab_run.REMOTE_TARBALL
            for op in operations))

    def test_main_parent_marker_missing_fails_closed(self):
        import colab_run
        rc, uploads, _root, _out, err, operations = self._mocked_main(
            parent_mode="no_marker")
        self.assertEqual(rc, 1)
        self.assertEqual([r for _l, r in uploads], [colab_run.REMOTE_TARBALL])
        self.assertIn("expected marker", err)
        self.assertIn("present=False", err)
        self.assertFalse(any(
            op[0] == "upload" and op[1] != colab_run.REMOTE_TARBALL
            for op in operations))

    def test_main_missing_parent_upload_fails_without_mock_autocreate(self):
        rc, uploads, remote_root, _out, err, _operations = self._mocked_main(
            parent_mode="missing_parent")
        self.assertEqual(rc, 1)
        # Repo upload plus the first failed part; no later part is attempted.
        self.assertEqual(len(uploads), 2)
        self.assertIn("500 Server Error: missing parent", err)
        stage_parent = remote_root / os.path.relpath(stage.REMOTE_STAGE_DIR,
                                                      "/content")
        self.assertFalse(stage_parent.exists())


class TestDelegateShape(StageTestBase):
    def test_module_import_safe_without_colab_run(self):
        """The shipped module must not import colab_run at module level (the
        VM has no colab_run); the import must be lazy inside main()."""
        src = (REPO / "tools" / "nl1_fullcorpus_stage_run.py").read_text()
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "colab_run")
            elif isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "colab_run")

    def test_colab_run_help_lists_opt_in_flags(self):
        """rig-argv-preflight discovers runner flags from `colab_run.py
        --help`; the opt-in flags must appear there."""
        r = subprocess.run([sys.executable, "-B", "colab_run.py", "--help"],
                           cwd=REPO, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--lm-full-corpus-stage", r.stdout)
        self.assertIn("--stage-manifest-only", r.stdout)

    def test_manifest_only_cli_end_to_end(self):
        """The manifest-only mode runs through the real colab_run.py dispatch
        with no session, no upload, no GPU. The emitted manifest carries the
        deterministic upload plan (whole-tar + per-part pins), byte-identical
        to a direct verify + compute_upload_plan of the same pack."""
        out = self.root / "cli_manifest.json"
        r = subprocess.run(
            [sys.executable, "-B", "colab_run.py",
             "--lm-full-corpus-stage", str(self.pack),
             "--stage-manifest-only", str(out)],
            cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("LM_FULL_CORPUS_STAGE_MANIFEST_OK", r.stdout)
        self.assertTrue(out.exists())
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
        written = json.loads(out.read_bytes())
        direct = stage.verify_pack_dir(str(self.pack))
        work = self.root / "plan_work"
        stage.compute_upload_plan(direct, str(work), write_parts=False)
        self.assertEqual(stage.manifest_bytes(written),
                         stage.manifest_bytes(direct))
        # upload pins present, deterministic, and free of local work paths
        mbytes = stage.manifest_bytes(written)
        self.assertIn(b'"upload"', mbytes)
        self.assertNotIn(str(work).encode(), mbytes)
        for split in ("train", "val"):
            for rec in written["splits"][split]["shards"]:
                up = rec["upload"]
                self.assertEqual(up["chunk_bytes"], stage.UPLOAD_CHUNK_BYTES)
                self.assertEqual(len(up["parts"]),
                                 len(stage.chunk_plan(up["tarball"]["bytes"])))
                self.assertEqual(sum(p["bytes"] for p in up["parts"]),
                                 up["tarball"]["bytes"])

    def test_manifest_only_requires_stage_flag(self):
        r = subprocess.run(
            [sys.executable, "-B", "colab_run.py",
             "--stage-manifest-only", str(self.root / "x.json")],
            cwd=REPO, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)

    def test_validate_args(self):
        class NS:
            pass
        ns = NS()
        ns.lm_full_corpus_stage = str(self.pack)
        ns.lm_device_probe = False
        ns.infer = ns.build_only = ns.eval_only = False
        ns.checkpoint_out = None
        ns.role_row_fallback = ns.a1_pool = ns.strict_seq_len = False
        ns.probe_out = None
        ns.stage_manifest_only = None
        ns.time_budget = None
        err = stage._validate_args(ns)
        self.assertIn("--time-budget", err)
        ns.time_budget = 60.0
        self.assertIsNone(stage._validate_args(ns))
        ns.checkpoint_out = str(self.root / "checkpoint.bin")
        self.assertIsNone(stage._validate_args(ns))  # training retention is supported
        ns.infer = True
        self.assertIn("--infer", stage._validate_args(ns))
        ns.infer = False
        ns.stage_manifest_only = str(self.root / "m.json")
        ns.time_budget = None
        self.assertIn("--checkpoint-out", stage._validate_args(ns))
        ns.checkpoint_out = None
        self.assertIsNone(stage._validate_args(ns))  # manifest-only needs no budget
        ns.stage_manifest_only = None
        ns.time_budget = 60.0
        ns.max_steps = 50
        ns.causal_attn_probe = True
        ns.train_args = "--lm-mode 1 --lm-sanity-probe 1 --init-batch 1"
        self.assertIsNone(stage._validate_args(ns))
        ns.train_args = "--lm-mode 1"
        self.assertIn("--lm-sanity-probe", stage._validate_args(ns))
        ns.train_args = "--lm-mode 1 --lm-sanity-probe 1 --init-from old.bin"
        self.assertIn("fresh initialization", stage._validate_args(ns))
        ns.train_args = "--lm-mode 1 --lm-sanity-probe 1 --eval-batches 1"
        self.assertIn("full probe-pack val", stage._validate_args(ns))
        ns.train_args = "--lm-mode 1 --lm-sanity-probe 1"
        ns.checkpoint_out = str(self.root / "held.bin")
        self.assertIn("does not retain", stage._validate_args(ns))

    def test_checkpoint_retention_and_missing_marker_negative(self):
        import colab_run
        payload = b"checkpoint-test"
        sha = hashlib.sha256(payload).hexdigest()
        markers = (f"CHECKPOINT_REMOTE_SIZE={len(payload)}\n"
                   f"CHECKPOINT_REMOTE_SHA256={sha}\n")

        class NS:
            pass

        class FakeTransport:
            parse_remote_checkpoint = staticmethod(colab_run.parse_remote_checkpoint)
            verify_checkpoint = staticmethod(colab_run.verify_checkpoint)
            calls = []

            @classmethod
            def download_checkpoint(cls, auth, session, path):
                cls.calls.append((auth, session, path))
                out = Path(path)
                out.write_bytes(payload)
                os.chmod(out.parent, 0o700)
                os.chmod(out, 0o600)

        ns = NS()
        ns.checkpoint_out = str(self.root / "nested" / "checkpoint.bin")
        rc = stage._retain_checkpoint(ns, FakeTransport, "adc", "session", markers)
        self.assertEqual(rc, 0)
        self.assertEqual(FakeTransport.calls,
                         [("adc", "session", ns.checkpoint_out)])
        out = Path(ns.checkpoint_out)
        self.assertEqual(out.read_bytes(), payload)
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(out.parent.stat().st_mode), 0o700)

        class MissingMarkerTransport(FakeTransport):
            @classmethod
            def download_checkpoint(cls, auth, session, path):
                raise AssertionError("download must not run without markers")

        ns.checkpoint_out = str(self.root / "missing" / "checkpoint.bin")
        rc = stage._retain_checkpoint(ns, MissingMarkerTransport,
                                      "adc", "session", "STAGE_OK=1\n")
        self.assertEqual(rc, 1)
        self.assertFalse(Path(ns.checkpoint_out).exists())

    def test_data_dir_guard(self):
        wt = self.root / "wt"
        wt.mkdir()
        self.assertIsNone(stage._data_dir_guard(str(wt)))
        (wt / "data").mkdir()
        self.assertIsNone(stage._data_dir_guard(str(wt)))  # empty dir is harmless
        (wt / "data" / "meta.json").write_bytes(b"{}")
        self.assertIn("non-empty", stage._data_dir_guard(str(wt)))

    def test_vm_runner_template_renders_and_parses(self):
        """The generated VM runner must render (no format-brace collisions)
        and be valid Python, with chunked reconstruction before extraction
        and the checkpoint-retention tail preserved."""
        src = stage.VM_RUNNER_TEMPLATE.format(
            workdir="/content/m5-flash-decision",
            repo_tarball="/content/m5-flash-decision.tar.gz",
            stage_dir="/content/m5-fullcorpus-stage",
            manifest_rel=stage.MANIFEST_ARCNAME,
            stage_src="/content/m5-flash-decision/.stage_src",
            data_dir="/content/m5-flash-decision/data",
            run_cmd="cmake -B build -S . && ./build/train --data data",
            want_checkpoint=True,
            init_expect_sha="a" * 64,
        )
        ast.parse(src)  # raises SyntaxError on a broken render
        self.assertIn("reconstruct_shard_tarballs", src)
        self.assertIn("STAGE_DIR = '/content/m5-fullcorpus-stage'", src)
        self.assertIn("assemble_stage", src)
        self.assertIn("STAGE_OK=1", src)
        self.assertIn("WANT_CHECKPOINT = True", src)
        self.assertIn("INIT_EXPECT_SHA = " + repr("a" * 64), src)
        self.assertIn("INIT_FROM_REMOTE_VERIFIED=1", src)
        self.assertIn("CHECKPOINT_REMOTE_SIZE=", src)
        self.assertIn("CHECKPOINT_REMOTE_SHA256=", src)
        self.assertIn("hashlib.sha256(data).hexdigest()", src)
        # reconstruction must run BEFORE any shard extraction
        self.assertLess(src.index("reconstruct_shard_tarballs(STAGE_DIR"),
                        src.index("t.extractall(STAGE_SRC"))


class TestIntegratedProbeVerification(unittest.TestCase):
    def setUp(self):
        self.role = "5562ba7b2bb82795e5a182aba848e6f54866c85ff0cf4f82ea017ba925b134f0"
        self.vocab = "86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d"
        self.manifest = {
            "vocab_size": 16543,
            "max_seq_len": 4096,
            "vocab_sha256": self.vocab,
            "report_pins": {"role_image_sha256": self.role},
            "splits": {"train": {"rows_total": 64}, "val": {"rows_total": 16}},
        }
        self.log = f"""loaded (LM): 64 train examples, 16 val examples, max_seq_len=4096
lm_meta: vocab_size=16543 max_seq_len=4096 k_max=8 pad=0 unk=1 sep=3 decide=4 lm_mode_required=1
role_image_sha256: {self.role}
vocab_sha256: {self.vocab}
LM_PROBE_TRAIN_SOURCE_ROW=0
LM_PROBE_INITIAL_TRAIN_NLL=9.500000000
LM_PROBE_INITIAL_TRAIN_ROWS=1
LM_PROBE_INITIAL_TRAIN_PREDICTED=100
LM_PROBE_INITIAL_VAL_NLL=9.700000000
LM_PROBE_INITIAL_VAL_ROWS=16
LM_PROBE_INITIAL_VAL_PREDICTED=42801
LM_PROBE_INITIAL_VAL_ZERO_ROWS=0
LM_PROBE_FINAL_TRAIN_NLL=8.500000000
LM_PROBE_FINAL_TRAIN_ROWS=1
LM_PROBE_FINAL_TRAIN_PREDICTED=100
LM_PROBE_FINAL_VAL_NLL=8.000000000
LM_PROBE_FINAL_VAL_ROWS=16
LM_PROBE_FINAL_VAL_PREDICTED=42801
LM_PROBE_FINAL_VAL_ZERO_ROWS=0
LM_SANITY_PROBE_MARKERS_OK=1
num_steps:        50
val_lm_nll:       8.000000
train_lm_nll:     8.400000
val_predicted:    42801
CAUSAL_ATTN_DEVICE_PROBE_OK checks=45028
"""

    def test_valid_integrated_log(self):
        error, details = stage.verify_integrated_probe(self.log, self.manifest, 50)
        self.assertIsNone(error, error)
        self.assertEqual(details["causal_checks"], 45028)
        self.assertEqual(details["steps"], 50)
        self.assertEqual(details["val_rows"], 16)
        self.assertEqual(details["val_predicted"], 42801)
        self.assertEqual(details["initial_val_nll"], 9.7)
        self.assertEqual(details["final_val_nll"], 8.0)

    def test_mutations_fail_closed(self):
        cases = [
            ("host-sim", self.log.replace(
                "CAUSAL_ATTN_DEVICE_PROBE_OK checks=45028",
                "CAUSAL_ATTN_PROBE_HOST_SIM_OK checks=45028"), "device marker"),
            ("missing-nll", self.log.replace(
                "LM_PROBE_FINAL_VAL_NLL=8.000000000\n", ""), "LM_PROBE_FINAL_VAL_NLL"),
            ("nonfinite", self.log.replace(
                "LM_PROBE_FINAL_VAL_NLL=8.000000000",
                "LM_PROBE_FINAL_VAL_NLL=nan"), "nonfinite"),
            ("steps", self.log.replace("num_steps:        50",
                                       "num_steps:        49"), "num_steps"),
            ("role", self.log.replace(self.role, "0" * 64), "role image"),
            ("counter", self.log.replace(
                "LM_PROBE_INITIAL_VAL_PREDICTED=42801",
                "LM_PROBE_INITIAL_VAL_PREDICTED=42800"), "predicted counter"),
            ("envelope", self.log.replace(
                "LM_PROBE_FINAL_VAL_NLL=8.000000000",
                "LM_PROBE_FINAL_VAL_NLL=0.500000000").replace(
                "val_lm_nll:       8.000000", "val_lm_nll:       0.500000"),
             "outside"),
            ("collapse", self.log.replace(
                "LM_PROBE_INITIAL_VAL_NLL=9.700000000",
                "LM_PROBE_INITIAL_VAL_NLL=20.000000000").replace(
                "LM_PROBE_FINAL_VAL_NLL=8.000000000",
                "LM_PROBE_FINAL_VAL_NLL=1.500000000").replace(
                "val_lm_nll:       8.000000", "val_lm_nll:       1.500000"),
             "collapsed"),
            ("duplicate-device", self.log +
             "CAUSAL_ATTN_DEVICE_PROBE_OK checks=45028\n", "device marker"),
        ]
        for name, text, expected in cases:
            with self.subTest(case=name):
                error, details = stage.verify_integrated_probe(text, self.manifest, 50)
                self.assertIsNotNone(error, name)
                self.assertIsNone(details, name)
                self.assertIn(expected, error)


if __name__ == "__main__":
    unittest.main()
