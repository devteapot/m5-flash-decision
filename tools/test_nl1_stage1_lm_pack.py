#!/usr/bin/env python3
"""tools/test_nl1_stage1_lm_pack.py — lean CPU tests for the NL1 Stage-1
raw-LM pack producer (tools/nl1_stage1_lm_pack.py) and its production-loader
host validation (tools/nl1_stage1_pack_host_test.cpp).

Synthetic fixtures only: temporary text files + mini manifests built in
temp dirs; the pinned arm vocabs/tokenizer modules are read-only inputs
(SHA-verified by the producer itself). No OD, no GPU, no network.

Run: python3 tools/test_nl1_stage1_lm_pack.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WT = Path(__file__).resolve().parents[1]
RIG = WT.parents[1]  # /home/carlid/dev/m5-rig
sys.path.insert(0, str(WT / "tools"))

import nl1_stage1_lm_pack as P  # noqa: E402

MANIFEST = RIG / "private" / "pod-nl-data-pmc-v1" / "pmc-source-manifest.jsonl"
NL1_VOCAB = RIG / "private" / "pod-nl-tokenizer-v1" / "final-vocab-2026-12-27" / "build-a" / "vocab.json"
INC_VOCAB = RIG / "private" / "pod-nl-p0-final-evidence" / "packs" / "incumbent-control-v2" / "train" / "build-1" / "vocab.json"
NL1_MODULE = WT / "tools" / "nl1_stage1_testdata" / "nl_tokenizer.py"
FMT = WT / "evals" / "od-adapter" / "format.py"
F1 = WT / "evals" / "od-adapter" / "format_nl1.py"

NL1_VOCAB_SHA = "86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d"
NL1_ROLE = "5562ba7b2bb82795e5a182aba848e6f54866c85ff0cf4f82ea017ba925b134f0"
NL1_MODULE_SHA = "27f45e0d171a3bc4d7de115dc02edefc885ccd035357b217725a767bc6d7f7d8"
INC_VOCAB_SHA = "0d1f53a3ec4c6899430648f6af6d3036c9d05a213df79b242d60e1a59908af00"
INC_ROLE = "113f0aa513e7c4211e468a4b9d44a303700bf5762c684881a7eed67063a0a2af"
DUMMY_PREREG = "0" * 64


def sha256_file(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_mini_manifest(dirpath: Path, files: list[Path],
                        name: str = "mini-manifest.jsonl") -> tuple[Path, str]:
    records = []
    for f in files:
        data = f.read_bytes()
        records.append({"bytes": len(data), "path": str(f),
                        "sha256": P.sha256_bytes(data)})
    mpath = dirpath / name
    mpath.write_bytes(b"".join(
        json.dumps(r, sort_keys=True).encode("utf-8") + b"\n" for r in records))
    return mpath, sha256_file(mpath)


def fixture_split(rec: dict) -> str:
    """Deterministic fixture split rule for synthetic test assignments
    (NOT the production rule; production splits come only from the pinned
    whole-group assignment file)."""
    bucket = int(rec["sha256"][:8], 16) % 100
    return "train" if bucket < 90 else "val"


def write_mini_assignment(dirpath: Path, records: list[dict],
                          name: str = "mini-assignment.jsonl") -> tuple[Path, str]:
    """One group per document (synthetic fixture); split via fixture_split."""
    lines = []
    for i, rec in enumerate(records):
        gkey = hashlib.sha256(rec["sha256"].encode("utf-8")).hexdigest()
        lines.append(json.dumps({
            "ordinal": i, "src_sha256": rec["sha256"], "group": i,
            "group_key": gkey, "split": fixture_split(rec),
        }, sort_keys=True))
    apath = dirpath / name
    apath.write_bytes(b"".join(l.encode("utf-8") + b"\n" for l in lines))
    return apath, sha256_file(apath)


def read_manifest_records(mpath: Path) -> list[dict]:
    return [json.loads(l) for l in mpath.read_text().splitlines() if l.strip()]


def run_producer(argv: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(WT / "tools" / "nl1_stage1_lm_pack.py"), *argv],
        capture_output=True, text=True, timeout=600)


def build_argv(arm: str, manifest: Path, msha: str, out: Path,
               assign: Path, assign_sha: str) -> list[str]:
    if arm == "nl1":
        return ["build", "--arm", "nl1", "--manifest", str(manifest),
                "--manifest-sha256", msha, "--vocab", str(NL1_VOCAB),
                "--vocab-sha256", NL1_VOCAB_SHA,
                "--role-image-sha256", NL1_ROLE, "--unk-id", "1",
                "--tokenizer-module", str(NL1_MODULE), NL1_MODULE_SHA,
                "--prereg-sha256", DUMMY_PREREG,
                "--split-assignment", str(assign),
                "--split-assignment-sha256", assign_sha,
                "--out-dir", str(out), "--jobs", "4"]
    return ["build", "--arm", "incumbent", "--manifest", str(manifest),
            "--manifest-sha256", msha, "--vocab", str(INC_VOCAB),
            "--vocab-sha256", INC_VOCAB_SHA,
            "--role-image-sha256", INC_ROLE, "--unk-id", "-1",
            "--tokenizer-module", str(FMT), sha256_file(FMT),
            "--tokenizer-module", str(F1), sha256_file(F1),
            "--prereg-sha256", DUMMY_PREREG,
            "--split-assignment", str(assign),
            "--split-assignment-sha256", assign_sha,
            "--out-dir", str(out), "--jobs", "4"]


class AssignmentTests(unittest.TestCase):
    """Fail-closed loading of the pinned whole-group split assignment."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="nl1pack-assign-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.files = []
        for name, text in (("a.txt", "alpha bravo charlie delta "
                                        "echo foxtrot golf hotel"),
                           ("b.txt", "india juliet kilo lima mike "
                                    "november oscar papa")):
            f = self.tmp / name
            f.write_text(text, encoding="utf-8")
            self.files.append(f)
        self.manifest, self.msha = write_mini_manifest(self.tmp, self.files)
        self.records = read_manifest_records(self.manifest)
        self.assign, self.asha = write_mini_assignment(self.tmp, self.records)

    def _load(self, path: Path, sha: str):
        return P.load_split_assignment(str(path), sha, self.records)

    def test_pass(self):
        out = self._load(self.assign, self.asha)
        self.assertEqual(len(out), 2)
        for i, (group, split) in enumerate(out):
            self.assertEqual(group, i)
            self.assertEqual(split, fixture_split(self.records[i]))

    def test_sha_mismatch(self):
        with self.assertRaises(P.PackError) as ctx:
            self._load(self.assign, "f" * 64)
        self.assertEqual(ctx.exception.code, "ASSIGNMENT_SHA_MISMATCH")

    def test_order_violation(self):
        lines = self.assign.read_text().splitlines()
        lines[0], lines[1] = lines[1], lines[0]
        bad = self.tmp / "bad-order.jsonl"
        bad.write_text("\n".join(lines) + "\n")
        with self.assertRaises(P.PackError) as ctx:
            self._load(bad, sha256_file(bad))
        self.assertEqual(ctx.exception.code, "ASSIGNMENT_ORDER")

    def test_src_chain_mismatch(self):
        recs = [json.loads(l) for l in self.assign.read_text().splitlines()]
        recs[0]["src_sha256"] = "0" * 64
        bad = self.tmp / "bad-chain.jsonl"
        bad.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
        with self.assertRaises(P.PackError) as ctx:
            self._load(bad, sha256_file(bad))
        self.assertEqual(ctx.exception.code, "ASSIGNMENT_SRC_CHAIN")

    def test_group_spans_splits(self):
        recs = [json.loads(l) for l in self.assign.read_text().splitlines()]
        recs[1]["group"] = recs[0]["group"]
        recs[1]["split"] = ("val" if recs[0]["split"] == "train" else "train")
        bad = self.tmp / "bad-span.jsonl"
        bad.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
        with self.assertRaises(P.PackError) as ctx:
            self._load(bad, sha256_file(bad))
        self.assertEqual(ctx.exception.code, "ASSIGNMENT_GROUP_SPANS_SPLITS")

    def test_coverage_short(self):
        lines = self.assign.read_text().splitlines()
        bad = self.tmp / "bad-short.jsonl"
        bad.write_text(lines[0] + "\n")
        with self.assertRaises(P.PackError) as ctx:
            self._load(bad, sha256_file(bad))
        self.assertEqual(ctx.exception.code, "ASSIGNMENT_COVERAGE")

    def test_bad_split_value(self):
        recs = [json.loads(l) for l in self.assign.read_text().splitlines()]
        recs[0]["split"] = "test"
        bad = self.tmp / "bad-split.jsonl"
        bad.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
        with self.assertRaises(P.PackError) as ctx:
            self._load(bad, sha256_file(bad))
        self.assertEqual(ctx.exception.code, "ASSIGNMENT_BAD_SPLIT")


class RehashTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="nl1pack-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_rehash_pass(self):
        f = self.tmp / "a.txt"
        f.write_bytes(b"hello world\n")
        manifest, msha = write_mini_manifest(self.tmp, [f])
        outdir = self.tmp / "out"
        outdir.mkdir()
        r = run_producer(["rehash", "--manifest", str(manifest),
                          "--manifest-sha256", msha,
                          "--out", str(outdir / "report.json"), "--jobs", "2"])
        self.assertEqual(r.returncode, 0, r.stderr)
        report = json.loads((outdir / "report.json").read_text())
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["files_verified"], 1)
        self.assertEqual(report["files_failed"], 0)

    def test_rehash_fail_closed_codes(self):
        cases = {}
        # size mismatch
        f1 = self.tmp / "size.txt"
        f1.write_bytes(b"hello world\n")
        m1, s1 = write_mini_manifest(self.tmp, [f1], "m-size.jsonl")
        f1.write_bytes(b"hello world!!\n")  # force size mismatch
        cases["size"] = (m1, s1, "SIZE_MISMATCH")
        # sha mismatch (same size)
        f2 = self.tmp / "sha.txt"
        f2.write_bytes(b"aaaaaaaaaa")
        m2, s2 = write_mini_manifest(self.tmp, [f2], "m-sha.jsonl")
        f2.write_bytes(b"bbbbbbbbbb")
        cases["sha"] = (m2, s2, "SHA_MISMATCH")
        # symlink
        f3 = self.tmp / "real.txt"
        f3.write_bytes(b"hello world\n")
        link = self.tmp / "link.txt"
        os.symlink(f3, link)
        m3b, s3b = write_mini_manifest(self.tmp, [link], "m-symlink.jsonl")
        cases["symlink"] = (m3b, s3b, "SYMLINK")
        # missing (record constructed without reading the file)
        gone = self.tmp / "gone.txt"
        m4 = self.tmp / "m-missing.jsonl"
        m4.write_bytes(json.dumps({"bytes": 5, "path": str(gone),
                                   "sha256": "0" * 64},
                                  sort_keys=True).encode("utf-8") + b"\n")
        cases["missing"] = (m4, sha256_file(m4), "UNREADABLE")
        for name, (m, s, code) in cases.items():
            outdir = self.tmp / f"out-{name}"
            outdir.mkdir()
            r = run_producer(["rehash", "--manifest", str(m),
                              "--manifest-sha256", s,
                              "--out", str(outdir / "report.json"),
                              "--jobs", "2"])
            self.assertEqual(r.returncode, 2, f"{name}: {r.stderr}")
            report = json.loads((outdir / "report.json").read_text())
            self.assertEqual(report["verdict"], "FAIL", name)
            self.assertEqual(report["files_failed"], 1, name)
            self.assertIn(code, report["failure_codes"], name)

    def test_rehash_manifest_sha_mismatch_stops(self):
        f = self.tmp / "a.txt"
        f.write_bytes(b"hello\n")
        manifest, _ = write_mini_manifest(self.tmp, [f])
        outdir = self.tmp / "out2"
        outdir.mkdir()
        r = run_producer(["rehash", "--manifest", str(manifest),
                          "--manifest-sha256", "f" * 64,
                          "--out", str(outdir / "report.json")])
        self.assertEqual(r.returncode, 2)
        self.assertIn("MANIFEST_SHA_MISMATCH", r.stderr)


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="nl1pack-build-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        # Synthetic corpus: exact-token-count articles via the incumbent
        # word-level arm ("a" is a single in-vocab token), plus prose.
        self.files = []
        specs = [
            ("len1.txt", "a"),                       # 1 token
            ("len4095.txt", "a " * 4095),            # 4095 tokens
            ("len4096.txt", "a " * 4096),            # 4096 tokens
            ("len4097.txt", "a " * 4097),            # 4097 -> rows 4096+1
            ("len8192.txt", "a " * 8192),            # 2 full rows
            ("len8193.txt", "a " * 8193),            # 4096+4096+1
            ("prose.txt", "The quick brown fox jumps over the lazy dog. " * 50),
            ("oov.txt", "zzqxv plugh thetazeta qwark " * 20),  # OOV words
        ]
        for name, text in specs:
            f = self.tmp / name
            f.write_text(text, encoding="utf-8")
            self.files.append(f)
        self.manifest, self.msha = write_mini_manifest(self.tmp, self.files)
        self.records = read_manifest_records(self.manifest)
        self.assign, self.asha = write_mini_assignment(self.tmp, self.records)

    def _build(self, arm: str, out: Path) -> subprocess.CompletedProcess:
        return run_producer(build_argv(arm, self.manifest, self.msha, out,
                                       self.assign, self.asha))

    def _rows(self, pack: Path, split: str) -> tuple[list[int], bytes]:
        shard = pack / f"{split}-shard-000"
        lens = []
        raw = (shard / f"{split}_len.bin").read_bytes()
        import struct as st
        lens = list(st.unpack(f"<{len(raw)//4}i", raw))
        tokens = (shard / f"{split}_tokens.bin").read_bytes()
        return lens, tokens

    def test_incumbent_end_to_end_boundaries(self):
        out = self.tmp / "inc-a"
        r = self._build("incumbent", out)
        self.assertEqual(r.returncode, 0, r.stderr)
        # Every file's rows land in its assigned split; verify per-file
        # chunking math through the row links.
        per_file_rows = {}
        for split in ("train", "val"):
            p = out / f"row-links-{split}.jsonl"
            if not p.exists():
                continue
            for line in p.read_text().splitlines():
                rec = json.loads(line)
                self.assertEqual(split, fixture_split(self.records[rec["src"]]))
                self.assertEqual(rec["group"], rec["src"])
                per_file_rows.setdefault(rec["src"], []).append(rec)
        self.assertEqual(len(per_file_rows), len(self.files))
        expected_tokens = {
            "len1.txt": 1, "len4095.txt": 4095, "len4096.txt": 4096,
            "len4097.txt": 4097, "len8192.txt": 8192, "len8193.txt": 8193,
        }
        for i, rec in enumerate(self.records):
            name = os.path.basename(rec["path"])
            rows = sorted(per_file_rows[i], key=lambda r: r["tok_start"])
            if name in expected_tokens:
                n = expected_tokens[name]
                self.assertEqual(len(rows), (n + P.T_SEQ - 1) // P.T_SEQ, name)
                self.assertEqual(sum(r["len"] for r in rows), n, name)
                for r in rows:
                    self.assertEqual(r["tok_end"] - r["tok_start"], r["len"])
                    self.assertEqual(r["src_sha256"], rec["sha256"])
        # PAD-right structure + exact uint16 sizes on every emitted shard
        import array
        for split in ("train", "val"):
            shard = out / f"{split}-shard-000"
            if not (shard / f"{split}_tokens.bin").exists():
                continue
            lens, tokens = self._rows(out, split)
            self.assertEqual(len(tokens), len(lens) * P.T_SEQ * 2)
            arr = array.array("H")
            arr.frombytes(tokens)
            for i, ln in enumerate(lens):
                row = arr[i * P.T_SEQ:(i + 1) * P.T_SEQ]
                self.assertTrue(all(t == P.PAD_ID for t in row[ln:]),
                                f"{split} row {i} PAD-right violated")

    def test_nl1_end_to_end_and_unk_invariant(self):
        out = self.tmp / "nl1-a"
        r = self._build("nl1", out)
        self.assertEqual(r.returncode, 0, r.stderr)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["counts"]["unk_total"], 0,
                         "NL1 construction guarantees zero UNK")
        self.assertEqual(report["pins"]["role_image_sha256"], NL1_ROLE)
        self.assertEqual(report["pins"]["vocab_sha256"], NL1_VOCAB_SHA)
        meta = json.loads((out / "train-shard-000" / "meta.json").read_text())
        self.assertEqual(meta["lm_mode_required"], 1)
        self.assertEqual(meta["unk_token"], 1)
        self.assertEqual(meta["max_seq_len"], P.T_SEQ)
        self.assertEqual(meta["option_roles"]["role_image_sha256"], NL1_ROLE)

    def test_incumbent_unk_counted_and_meta_unk_gate_off(self):
        out = self.tmp / "inc-b"
        r = self._build("incumbent", out)
        self.assertEqual(r.returncode, 0, r.stderr)
        report = json.loads((out / "report.json").read_text())
        self.assertGreater(report["counts"]["unk_total"], 0,
                           "OOV synthetic words must count as UNK")
        meta = json.loads((out / "train-shard-000" / "meta.json").read_text())
        self.assertEqual(meta["unk_token"], -1)
        self.assertEqual(meta["option_roles"]["role_image_sha256"], INC_ROLE)

    def test_double_build_byte_identity(self):
        outa = self.tmp / "nl1-da"
        outb = self.tmp / "nl1-db"
        self.assertEqual(self._build("nl1", outa).returncode, 0)
        self.assertEqual(self._build("nl1", outb).returncode, 0)
        fa = sorted(p.relative_to(outa) for p in outa.rglob("*") if p.is_file())
        fb = sorted(p.relative_to(outb) for p in outb.rglob("*") if p.is_file())
        self.assertEqual(fa, fb)
        # Every pack artifact is byte-identical across fresh builds; the
        # report carries wall-clock metadata (generated_utc/elapsed_s), so
        # it is compared on its deterministic subset instead.
        for rel in fa:
            if str(rel) == "report.json":
                continue
            self.assertEqual(sha256_file(outa / rel), sha256_file(outb / rel),
                             str(rel))
        ra = json.loads((outa / "report.json").read_text())
        rb = json.loads((outb / "report.json").read_text())
        for key in ("generated_utc", "elapsed_s"):
            ra.pop(key)
            rb.pop(key)
        self.assertEqual(ra, rb)

    def test_fail_closed_forbidden_char(self):
        bad = self.tmp / "bad.txt"
        bad.write_bytes(b"hello \x01 world\n")
        manifest, msha = write_mini_manifest(self.tmp, self.files + [bad],
                                             "m-bad.jsonl")
        records = read_manifest_records(manifest)
        assign, asha = write_mini_assignment(self.tmp, records, "a-bad.jsonl")
        out = self.tmp / "inc-bad"
        r = run_producer(build_argv("incumbent", manifest, msha, out,
                                    assign, asha))
        self.assertEqual(r.returncode, 2)
        self.assertIn("FORBIDDEN_CHAR", r.stderr)

    def test_fail_closed_empty_encoding(self):
        bad = self.tmp / "empty.txt"
        bad.write_bytes(b"   \n\n\t \n")
        manifest, msha = write_mini_manifest(self.tmp, self.files + [bad],
                                             "m-empty.jsonl")
        records = read_manifest_records(manifest)
        assign, asha = write_mini_assignment(self.tmp, records, "a-empty.jsonl")
        out = self.tmp / "inc-empty"
        r = run_producer(build_argv("incumbent", manifest, msha, out,
                                    assign, asha))
        self.assertEqual(r.returncode, 2)
        self.assertIn("EMPTY_ENCODING", r.stderr)

    def test_fail_closed_source_tamper(self):
        # manifest records original bytes; file changes (same size) before
        # build -> sha mismatch must stop the build
        victim = self.files[0]  # len1.txt, content "a" (1 byte)
        original = victim.read_bytes()
        manifest, msha = write_mini_manifest(self.tmp, self.files, "m-tamper.jsonl")
        records = read_manifest_records(manifest)
        assign, asha = write_mini_assignment(self.tmp, records, "a-tamper.jsonl")
        victim.write_bytes(b"b")  # same size, different bytes
        self.addCleanup(lambda: victim.write_bytes(original))
        out = self.tmp / "inc-tamper"
        r = run_producer(build_argv("incumbent", manifest, msha, out,
                                    assign, asha))
        self.assertEqual(r.returncode, 2)
        self.assertIn("SHA_MISMATCH", r.stderr)

    def test_fail_closed_output_exists(self):
        out = self.tmp / "inc-exists"
        out.mkdir()
        r = self._build("incumbent", out)
        self.assertEqual(r.returncode, 2)
        self.assertIn("OUTPUT_EXISTS", r.stderr)

    def test_fail_closed_vocab_pin(self):
        argv = build_argv("nl1", self.manifest, self.msha, self.tmp / "x",
                          self.assign, self.asha)
        i = argv.index("--vocab-sha256")
        argv[i + 1] = "f" * 64
        r = run_producer(argv)
        self.assertEqual(r.returncode, 2)
        self.assertIn("VOCAB_PIN_MISMATCH", r.stderr)

    def test_fail_closed_assignment_pin(self):
        argv = build_argv("nl1", self.manifest, self.msha, self.tmp / "x",
                          self.assign, self.asha)
        i = argv.index("--split-assignment-sha256")
        argv[i + 1] = "f" * 64
        r = run_producer(argv)
        self.assertEqual(r.returncode, 2)
        self.assertIn("ASSIGNMENT_SHA_MISMATCH", r.stderr)

    def test_no_decision_files_and_link_schema(self):
        out = self.tmp / "inc-c"
        r = self._build("incumbent", out)
        self.assertEqual(r.returncode, 0, r.stderr)
        for p in out.rglob("*"):
            if p.is_file():
                self.assertNotIn(p.name, ("train_k.bin", "val_k.bin",
                                          "train_target.bin", "val_target.bin",
                                          "train_outcome.bin", "val_outcome.bin"))
        expected_keys = {"row", "shard", "row_in_shard", "len", "row_sha256",
                         "src", "src_sha256", "group", "tok_start", "tok_end"}
        for split in ("train", "val"):
            p = out / f"row-links-{split}.jsonl"
            if not p.exists():
                continue
            for line in p.read_text().splitlines():
                self.assertEqual(set(json.loads(line)), expected_keys)


    def test_probe_mode_deterministic_full_rows(self):
        out = self.tmp / "inc-probe-src"
        r = self._build("incumbent", out)
        self.assertEqual(r.returncode, 0, r.stderr)
        probe = self.tmp / "inc-probe"
        r = run_producer(["probe", "--build-dir", str(out),
                          "--out-dir", str(probe),
                          "--train-rows", "3", "--val-rows", "2"])
        self.assertEqual(r.returncode, 0, r.stderr)
        report = json.loads((probe / "probe-report.json").read_text())
        self.assertEqual(report["rows"], {"train": 3, "val": 2})
        # every selected row is full-length and byte-verified against the
        # source shard (the producer fails closed otherwise)
        for split in ("train", "val"):
            raw = (probe / f"{split}_len.bin").read_bytes()
            import struct as st
            lens = st.unpack(f"<{len(raw)//4}i", raw)
            self.assertTrue(all(n == P.T_SEQ for n in lens))
            toks = (probe / f"{split}_tokens.bin").read_bytes()
            self.assertEqual(len(toks), len(lens) * P.T_SEQ * 2)
        self.assertEqual(sha256_file(probe / "vocab.json"), INC_VOCAB_SHA)
        # probe pack is a complete loadable pack dir (both splits present)
        self.assertTrue((probe / "train_tokens.bin").exists())
        self.assertTrue((probe / "val_tokens.bin").exists())
        self.assertTrue((probe / "meta.json").exists())
        # deterministic: same selection on a second extraction
        probe2 = self.tmp / "inc-probe2"
        r = run_producer(["probe", "--build-dir", str(out),
                          "--out-dir", str(probe2),
                          "--train-rows", "3", "--val-rows", "2"])
        self.assertEqual(r.returncode, 0, r.stderr)
        for f in ("train_tokens.bin", "val_tokens.bin", "meta.json",
                  "vocab.json"):
            self.assertEqual(sha256_file(probe / f), sha256_file(probe2 / f), f)

    def test_probe_mode_short_full_rows_stops(self):
        out = self.tmp / "inc-probe-short-src"
        r = self._build("incumbent", out)
        self.assertEqual(r.returncode, 0, r.stderr)
        probe = self.tmp / "inc-probe-short"
        r = run_producer(["probe", "--build-dir", str(out),
                          "--out-dir", str(probe),
                          "--train-rows", "1000000", "--val-rows", "2"])
        self.assertEqual(r.returncode, 2)
        self.assertIn("PROBE_ROWS_SHORT", r.stderr)


class HostLoaderTests(unittest.TestCase):
    """Compile the production-loader host test and run it on producer
    output for both arms."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="nl1pack-host-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_production_loaders_accept_produced_packs(self):
        binary = self.tmp / "pack_host_test"
        cc = os.environ.get("CXX", "g++")
        build = subprocess.run(
            [cc, "-std=c++17", "-O1", "-I", str(WT), "-o", str(binary),
             str(WT / "tools" / "nl1_stage1_pack_host_test.cpp")],
            capture_output=True, text=True, timeout=300)
        self.assertEqual(build.returncode, 0, build.stderr)

        # Content-deterministic corpus spanning BOTH fixture splits:
        # candidate contents are fixed strings, so their sha256 (and thus
        # fixture split bucket) is stable across runs.
        files = []
        want = {"train": 2, "val": 2}
        idx = 0
        while min(want.values()) > 0 and idx < 200:
            text = (f"candidate article number {idx} with some prose "
                    f"and zzqxv oov tokens {idx}. ") * (1 + idx % 7)
            data = text.encode("utf-8")
            rec = {"sha256": P.sha256_bytes(data), "bytes": len(data),
                   "path": "x"}
            split = fixture_split(rec)
            if want[split] > 0:
                f = self.tmp / f"cand-{idx}.txt"
                f.write_bytes(data)
                files.append(f)
                want[split] -= 1
            idx += 1
        self.assertEqual(min(want.values()), 0,
                         "could not span both splits deterministically")
        # plus one multi-chunk article (5000 incumbent tokens -> 4096+904)
        big = self.tmp / "big.txt"
        big.write_text("a " * 5000, encoding="utf-8")
        files.append(big)
        manifest, msha = write_mini_manifest(self.tmp, files)
        records = read_manifest_records(manifest)
        assign, asha = write_mini_assignment(self.tmp, records)

        packs = []
        for arm in ("nl1", "incumbent"):
            out = self.tmp / f"{arm}-pack"
            r = run_producer(build_argv(arm, manifest, msha, out,
                                        assign, asha))
            self.assertEqual(r.returncode, 0, r.stderr)
            for shard in sorted(out.glob("*-shard-*")):
                packs.append(str(shard))
        self.assertTrue(packs)
        r = subprocess.run([str(binary), *packs], capture_output=True,
                           text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertEqual(r.stdout.count("PACK_HOST_TEST_PASS"), len(packs))
        self.assertIn(NL1_VOCAB_SHA, r.stdout)
        self.assertIn(NL1_ROLE, r.stdout)
        self.assertIn(INC_VOCAB_SHA, r.stdout)
        self.assertIn(INC_ROLE, r.stdout)
        self.assertIn("unk_id=1", r.stdout)
        self.assertIn("unk_id=-1", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
