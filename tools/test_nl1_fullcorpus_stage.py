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
  - delegate shape: import-safe without colab_run (VM-safe), colab_run.py
    --help lists the opt-in flags (rig-argv-preflight discovery), and the
    manifest-only CLI mode works end-to-end with no session/GPU.

Run from the repo root: python3 tools/test_nl1_fullcorpus_stage.py
"""

import ast
import hashlib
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
            "split_rule": "nl1-stage1-split-v1",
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
        self.assertEqual(m1["report_pins"]["split_rule"], "nl1-stage1-split-v1")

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
        with no session, no upload, no GPU."""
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
        self.assertEqual(stage.manifest_bytes(written),
                         stage.manifest_bytes(direct))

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
        and be valid Python."""
        src = stage.VM_RUNNER_TEMPLATE.format(
            workdir="/content/m5-flash-decision",
            repo_tarball="/content/m5-flash-decision.tar.gz",
            shard_tarballs=[("/content/m5-fullcorpus-stage/train-shard-000.tar.gz",
                             "train-shard-000")],
            manifest_rel=stage.MANIFEST_ARCNAME,
            stage_src="/content/m5-flash-decision/.stage_src",
            data_dir="/content/m5-flash-decision/data",
            run_cmd="cmake -B build -S . && ./build/train --data data",
            want_checkpoint=True,
        )
        ast.parse(src)  # raises SyntaxError on a broken render
        self.assertIn("assemble_stage", src)
        self.assertIn("STAGE_OK=1", src)
        self.assertIn("WANT_CHECKPOINT = True", src)
        self.assertIn("CHECKPOINT_REMOTE_SIZE=", src)
        self.assertIn("CHECKPOINT_REMOTE_SHA256=", src)
        self.assertIn("hashlib.sha256(data).hexdigest()", src)


if __name__ == "__main__":
    unittest.main()
