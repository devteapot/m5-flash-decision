#!/usr/bin/env python3
"""Driver for tools/stage2_prep_cpu_test.cpp + tools/stage2_lineage.py
(seat pod-stage2-prep, HEAD cef509c7dc0a0f60868e3e74164728e45a0b92b7).

Host-only Stage-2 prep proofs on the REAL verified Stage-1 artifacts
(read-only): no CUDA, no GPU, no provider, no pool submit, no OD rows.

Coverage:
  TestContextDerivation       production context derived from the real pack
                              matches every lineage pin (both arms, lm+dec);
                              Python identity-formula replica cross-check.
  TestVerifiedCheckpointIdentity
                              both verified Stage-1 checkpoints pass the
                              exact SHA256 pin AND the production
                              identity-checked decode under the pack-derived
                              LM context; mode 0600; checkpoints dir holds
                              exactly the two verified files.
  TestWrongCheckpointRejection
                              cross-arm, cross-mode (decision context),
                              wrong num_params, truncated, trailing-byte,
                              corrupted-fingerprint decodes all fail closed;
                              Python path/mode gates fail closed.
  TestQuarantinedRejection    the real quarantined checkpoint (78122bcd...)
                              is characterized (same header fingerprint as
                              the verified nl1 checkpoint -- identity decode
                              alone does NOT reject it) and is rejected by
                              the exact-SHA256 lineage gate and argv builder.
  TestFailedRunArtifactExclusion
                              no failed-run artifact (job 1837b959 left no
                              checkpoint; seed202/seed303 absent) enters the
                              lineage.
  TestDefaultOff              no --init-from -> no load flag anywhere in the
                              built argv; verified Stage-1 argv carries no
                              --init-from; source-anchored no-op semantics in
                              src/train.cpp; opt-in path gated.
  TestStripLineage            production strip on both real verified
                              checkpoints: decision-context output decodes,
                              cross-mode decode rejected, base floats
                              verbatim, mode 0600, byte-deterministic,
                              manifest-bound init-from gate chain.
  TestLineageDocConsistency   docs/stage2-prep-lineage.md carries the pins.

Run from the repo root: python3 tools/test_stage2_prep.py
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import stage2_lineage as lin  # noqa: E402
import stage2_init_guard as guard  # noqa: E402

SRC = REPO / "tools" / "stage2_prep_cpu_test.cpp"
DOC = REPO / "docs" / "stage2-prep-lineage.md"
STAGE1_ARGV = lin.STAGE1_ROOT / "argv"

REAL_ARTIFACTS_PRESENT = all(
    record["checkpoint"].is_file() and record["pack_shard"].is_dir()
    for record in lin.VERIFIED_STAGE1.values()
) and lin.QUARANTINED_PATH.is_file()

SKIP_REASON = "real verified Stage-1 artifacts not present on this host"

ARCH_ARGS = [str(lin.ARCH["d_model"]), str(lin.ARCH["n_heads"]),
             str(lin.ARCH["n_layers"]), str(lin.ARCH["d_ff"])]

SAN_ENV = {"ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
           "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}


def _builds():
    cxx = os.environ.get("CXX", "g++")
    builds = [("plain-" + Path(cxx).name, [cxx], False)]
    clang = shutil.which("clang++")
    if clang and Path(clang).name != Path(cxx).name:
        builds.append(("plain-clang++", [clang], False))
    san_cxx = clang or cxx
    builds.append(("asan-ubsan-" + Path(san_cxx).name,
                   [san_cxx, "-fsanitize=address,undefined",
                    "-fno-omit-frame-pointer", "-fno-sanitize-recover=all",
                    "-g"], True))
    return builds


def compile_harness(out_path: Path, prefix, sanitized: bool) -> None:
    cmd = prefix + ["-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror"]
    if sanitized:
        cmd += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                "-fno-sanitize-recover=all", "-g"]
    cmd += ["-I", str(REPO), str(SRC), "-o", str(out_path)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError("harness build failed:\n" + p.stderr[-800:])


def run_harness(exe: Path, args, sanitized: bool, timeout=300):
    env = dict(os.environ)
    if sanitized:
        env.update(SAN_ENV)
    return subprocess.run([str(exe)] + [str(a) for a in args],
                          capture_output=True, text=True, timeout=timeout,
                          env=env)


def parse_kv(line: str) -> dict:
    out = {}
    for token in line.split():
        if "=" in token:
            k, v = token.split("=", 1)
            out[k] = v
    return out


def header_fields(path: Path) -> dict:
    """Parse the pinned 92-byte checkpoint header (src/option_roles.h)."""
    with open(path, "rb") as f:
        head = f.read(92)
    if len(head) < 92 or head[:8] != b"M5CKPT1\x00":
        raise ValueError(f"bad checkpoint header: {path}")
    return {
        "fingerprint": head[12:76].decode(),
        "num_params": struct.unpack("<Q", head[76:84])[0],
        "payload_size": struct.unpack("<Q", head[84:92])[0],
    }


_SHARED_TMP: tempfile.TemporaryDirectory | None = None


def shared_tmp() -> Path:
    """One session-lifetime temp dir so compiled harnesses stay valid across
    test classes (per-class tmp dirs would be deleted in tearDownClass)."""
    global _SHARED_TMP
    if _SHARED_TMP is None:
        _SHARED_TMP = tempfile.TemporaryDirectory(prefix="stage2-prep-test-")
        atexit.register(_SHARED_TMP.cleanup)
    return Path(_SHARED_TMP.name)


class HarnessBuild:
    """Compiles once per build variant and shares the binary across tests."""

    _cache: dict = {}

    @classmethod
    def get(cls, tag, prefix, sanitized) -> Path:
        if tag not in cls._cache:
            exe = shared_tmp() / f"stage2_prep_cpu_test-{tag}"
            compile_harness(exe, prefix, sanitized)
            cls._cache[tag] = exe
        return cls._cache[tag]


class Stage2PrepBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = shared_tmp()
        cls.builds = []
        for tag, prefix, sanitized in _builds():
            exe = HarnessBuild.get(tag, prefix, sanitized)
            cls.builds.append((tag, exe, sanitized))


# ---------------------------------------------------------------------------
# Context derivation from the real packs (production loaders).
# ---------------------------------------------------------------------------

@unittest.skipUnless(REAL_ARTIFACTS_PRESENT, SKIP_REASON)
class TestContextDerivation(Stage2PrepBase):
    def test_context_pins_both_arms(self):
        for arm, record in lin.VERIFIED_STAGE1.items():
            for which, want_params, want_off in (
                    ("lm", lin.LM_NUM_PARAMS, lin.DEC_NUM_PARAMS),
                    ("dec", lin.DEC_NUM_PARAMS, -1)):
                with self.subTest(arm=arm, which=which):
                    for tag, exe, san in self.builds:
                        p = run_harness(exe, ["context", record["pack_shard"], which]
                                        + ARCH_ARGS, san)
                        self.assertEqual(p.returncode, 0, tag + p.stdout + p.stderr)
                        meta = parse_kv(p.stdout.splitlines()[0])
                        self.assertEqual(int(meta["vocab_size"]), lin.ARCH["vocab_size"])
                        self.assertEqual(int(meta["k_max"]), lin.ARCH["k_max"])
                        self.assertEqual(int(meta["max_seq_len"]), lin.ARCH["max_seq_len"])
                        self.assertEqual(int(meta["lm_mode_required"]), 1)
                        ctx = parse_kv(p.stdout.splitlines()[1])
                        self.assertEqual(int(ctx["num_params"]), want_params)
                        self.assertEqual(int(ctx["off_lm_head"]), want_off)
                        self.assertEqual(ctx["role_image_sha256"], record["role_image_sha256"])
                        self.assertEqual(ctx["vocab_sha256"], record["vocab_sha256"])
                        self.assertEqual(ctx["identity_sha256"], record["identity_sha256"])

    def test_python_identity_replica_matches_production(self):
        for arm, record in lin.VERIFIED_STAGE1.items():
            with self.subTest(arm=arm):
                replica = lin.checkpoint_identity(record["role_image_sha256"],
                                                  record["vocab_sha256"])
                self.assertEqual(replica, record["identity_sha256"])
                # And the replica equals the fingerprint inside the real file.
                self.assertEqual(header_fields(record["checkpoint"])["fingerprint"],
                                 replica)

    def test_pack_file_pins(self):
        for arm, record in lin.VERIFIED_STAGE1.items():
            with self.subTest(arm=arm):
                shard = record["pack_shard"]
                self.assertEqual(lin.sha256_file(shard / "meta.json"),
                                 record["meta_sha256"])
                self.assertEqual(lin.sha256_file(shard / "vocab.json"),
                                 record["vocab_sha256"])
                self.assertEqual(lin.sha256_file(record["pack"] / "report.json"),
                                 record["report_sha256"])


# ---------------------------------------------------------------------------
# Verified-checkpoint identity.
# ---------------------------------------------------------------------------

@unittest.skipUnless(REAL_ARTIFACTS_PRESENT, SKIP_REASON)
class TestVerifiedCheckpointIdentity(Stage2PrepBase):
    def test_verify_mode_both_arms_all_builds(self):
        for arm, record in lin.VERIFIED_STAGE1.items():
            with self.subTest(arm=arm):
                for tag, exe, san in self.builds:
                    p = run_harness(exe, ["verify", record["pack_shard"],
                                          record["checkpoint"], record["sha256"]]
                                    + ARCH_ARGS, san)
                    self.assertEqual(p.returncode, 0, tag + p.stdout + p.stderr)
                    self.assertIn("VERIFY_OK", p.stdout)
                    kv = parse_kv(next(l for l in p.stdout.splitlines()
                                       if l.startswith("VERIFY_OK")))
                    self.assertEqual(kv["sha256"], record["sha256"])
                    self.assertEqual(kv["identity_sha256"], record["identity_sha256"])
                    self.assertEqual(int(kv["num_params"]), lin.LM_NUM_PARAMS)
                    self.assertEqual(int(kv["payload_bytes"]),
                                     lin.LM_NUM_PARAMS * 4)

    def test_sha_pin_mismatch_fails(self):
        record = lin.VERIFIED_STAGE1["nl1"]
        wrong = "0" * 64
        tag, exe, san = self.builds[0]
        p = run_harness(exe, ["verify", record["pack_shard"],
                              record["checkpoint"], wrong] + ARCH_ARGS, san)
        self.assertEqual(p.returncode, 4)
        self.assertIn("SHA_MISMATCH", p.stdout)

    def test_file_mode_and_gates(self):
        for arm, record in lin.VERIFIED_STAGE1.items():
            with self.subTest(arm=arm):
                st = os.lstat(record["checkpoint"])
                self.assertTrue(stat.S_ISREG(st.st_mode))
                self.assertEqual(stat.S_IMODE(st.st_mode), 0o600)
                self.assertEqual(lin.sha256_file(record["checkpoint"]),
                                 record["sha256"])
                got_arm, got = lin.gate_source_file(record["checkpoint"])
                self.assertEqual(got_arm, arm)
                self.assertEqual(got["sha256"], record["sha256"])
        lin.gate_checkpoint_dir()  # exactly the two verified files

    def test_header_fields_match_pins(self):
        for arm, record in lin.VERIFIED_STAGE1.items():
            with self.subTest(arm=arm):
                hdr = header_fields(record["checkpoint"])
                self.assertEqual(hdr["fingerprint"], record["identity_sha256"])
                self.assertEqual(hdr["num_params"], lin.LM_NUM_PARAMS)
                self.assertEqual(hdr["payload_size"], lin.LM_NUM_PARAMS * 4)
                self.assertEqual(record["checkpoint"].stat().st_size,
                                 92 + lin.LM_NUM_PARAMS * 4)


# ---------------------------------------------------------------------------
# Wrong-checkpoint rejection (fail-closed negatives).
# ---------------------------------------------------------------------------

@unittest.skipUnless(REAL_ARTIFACTS_PRESENT, SKIP_REASON)
class TestWrongCheckpointRejection(Stage2PrepBase):
    def _expect_rejected(self, ckpt: Path, vocab_size, num_params,
                         role, vocab, builds=None):
        for tag, exe, san in (builds or self.builds):
            p = run_harness(exe, ["expect-decode-fail", ckpt, vocab_size,
                                  num_params, role, vocab], san)
            self.assertEqual(p.returncode, 0, tag + p.stdout + p.stderr)
            self.assertIn("DECODE_REJECTED", p.stdout)

    def test_cross_arm_rejected(self):
        nl1 = lin.VERIFIED_STAGE1["nl1"]
        inc = lin.VERIFIED_STAGE1["incumbent"]
        # nl1 checkpoint under the incumbent context and vice versa.
        self._expect_rejected(nl1["checkpoint"], lin.ARCH["vocab_size"],
                              lin.LM_NUM_PARAMS, inc["role_image_sha256"],
                              inc["vocab_sha256"])
        self._expect_rejected(inc["checkpoint"], lin.ARCH["vocab_size"],
                              lin.LM_NUM_PARAMS, nl1["role_image_sha256"],
                              nl1["vocab_sha256"])

    def test_cross_mode_decision_context_rejected(self):
        # The LM checkpoint must not load into a decision-context model
        # (num_params binding; exactly what CudaModel::load enforces).
        for arm, record in lin.VERIFIED_STAGE1.items():
            with self.subTest(arm=arm):
                self._expect_rejected(record["checkpoint"], lin.ARCH["vocab_size"],
                                      lin.DEC_NUM_PARAMS, record["role_image_sha256"],
                                      record["vocab_sha256"])

    def test_wrong_num_params_rejected(self):
        record = lin.VERIFIED_STAGE1["nl1"]
        self._expect_rejected(record["checkpoint"], lin.ARCH["vocab_size"],
                              lin.LM_NUM_PARAMS + 1, record["role_image_sha256"],
                              record["vocab_sha256"])
        self._expect_rejected(record["checkpoint"], lin.ARCH["vocab_size"],
                              lin.LM_NUM_PARAMS - 1, record["role_image_sha256"],
                              record["vocab_sha256"])

    def test_truncated_and_trailing_rejected(self):
        record = lin.VERIFIED_STAGE1["nl1"]
        src = record["checkpoint"].read_bytes()
        trunc = self.tmp / "truncated.bin"
        trunc.write_bytes(src[:-1])
        trail = self.tmp / "trailing.bin"
        trail.write_bytes(src + b"X")
        for path in (trunc, trail):
            with self.subTest(path=path.name):
                self._expect_rejected(path, lin.ARCH["vocab_size"],
                                      lin.LM_NUM_PARAMS, record["role_image_sha256"],
                                      record["vocab_sha256"])

    def test_corrupted_fingerprint_rejected(self):
        record = lin.VERIFIED_STAGE1["nl1"]
        data = bytearray(record["checkpoint"].read_bytes())
        data[12] ^= 0xFF  # first fingerprint byte
        corrupt = self.tmp / "corrupt-fp.bin"
        corrupt.write_bytes(bytes(data))
        self._expect_rejected(corrupt, lin.ARCH["vocab_size"], lin.LM_NUM_PARAMS,
                              record["role_image_sha256"], record["vocab_sha256"])

    def test_python_path_and_mode_gates_fail_closed(self):
        record = lin.VERIFIED_STAGE1["nl1"]
        # Right bytes at a wrong path: rejected (path pin).
        copy = self.tmp / "nl1-seed101.bin"
        shutil.copyfile(record["checkpoint"], copy)
        os.chmod(copy, 0o600)
        self.assertEqual(lin.rejection_reason(copy), "path != pinned verified path")
        with self.assertRaises(lin.LineageError):
            lin.gate_source_file(copy)
        # Right path shape but wrong mode: rejected.
        os.chmod(copy, 0o644)
        self.assertEqual(lin.rejection_reason(copy), "mode != 0600")
        # Unknown bytes: rejected.
        blob = self.tmp / "blob.bin"
        blob.write_bytes(b"\x00" * 100)
        os.chmod(blob, 0o600)
        self.assertEqual(lin.rejection_reason(blob), "SHA256 not in verified allowlist")


# ---------------------------------------------------------------------------
# Quarantined checkpoint rejection.
# ---------------------------------------------------------------------------

@unittest.skipUnless(REAL_ARTIFACTS_PRESENT, SKIP_REASON)
class TestQuarantinedRejection(Stage2PrepBase):
    def test_quarantined_file_present_with_pinned_sha(self):
        self.assertEqual(lin.sha256_file(lin.QUARANTINED_PATH),
                         lin.QUARANTINED_SHA256)
        st = os.lstat(lin.QUARANTINED_PATH)
        self.assertEqual(stat.S_IMODE(st.st_mode), 0o600)

    def test_quarantined_shares_verified_header_identity(self):
        """Characterization: same fingerprint/num_params/payload as the
        verified nl1 checkpoint -- identity decode alone CANNOT reject it;
        only the exact-SHA256 lineage gate does."""
        q = header_fields(lin.QUARANTINED_PATH)
        v = header_fields(lin.VERIFIED_STAGE1["nl1"]["checkpoint"])
        self.assertEqual(q, v)
        self.assertNotEqual(lin.sha256_file(lin.QUARANTINED_PATH),
                            lin.VERIFIED_STAGE1["nl1"]["sha256"])

    def test_quarantined_decode_rejected_at_chokepoint(self):
        """T6 (reviewer FIX-SPEC-D1-D4): after the D1 denylist fix, production
        decode REJECTS the quarantined bytes under the nl1 LM context at the
        universal decode choke point (src/option_roles.h decode_checkpoint).
        History: at 33789f6 this decoded OK (DECODE_UNEXPECTED_OK) because
        identity+num_params alone cannot distinguish the quarantined file;
        the compiled-in exact-SHA denylist now fails it closed everywhere
        (train load, infer, host harnesses)."""
        record = lin.VERIFIED_STAGE1["nl1"]
        for tag, exe, san in self.builds:
            p = run_harness(exe, ["expect-decode-fail", lin.QUARANTINED_PATH,
                                  lin.ARCH["vocab_size"], lin.LM_NUM_PARAMS,
                                  record["role_image_sha256"],
                                  record["vocab_sha256"]], san)
            self.assertEqual(p.returncode, 0, tag + p.stdout + p.stderr)
            self.assertIn("DECODE_REJECTED", p.stdout)
            self.assertIn("denylisted", p.stdout)

    def test_lineage_gate_rejects_quarantined(self):
        self.assertEqual(lin.rejection_reason(lin.QUARANTINED_PATH),
                         "quarantined SHA256")
        # A byte-copy of the quarantined file anywhere is still rejected.
        copy = self.tmp / "quarantined-copy.bin"
        shutil.copyfile(lin.QUARANTINED_PATH, copy)
        os.chmod(copy, 0o600)
        self.assertEqual(lin.rejection_reason(copy), "quarantined SHA256")
        with self.assertRaises(lin.LineageError):
            lin.build_train_args(init_from=copy)
        with self.assertRaises(lin.LineageError):
            lin.build_train_args(init_from=lin.QUARANTINED_PATH)

    def test_quarantined_never_in_allowlist(self):
        self.assertNotIn(lin.QUARANTINED_SHA256, lin.verified_sha256s())


# ---------------------------------------------------------------------------
# Failed-run artifact exclusion.
# ---------------------------------------------------------------------------

@unittest.skipUnless(REAL_ARTIFACTS_PRESENT, SKIP_REASON)
class TestFailedRunArtifactExclusion(Stage2PrepBase):
    def test_checkpoints_dir_exactly_two_verified_files(self):
        lin.gate_checkpoint_dir()  # raises on any extra/missing file
        names = sorted(p.name for p in lin.CHECKPOINT_DIR.iterdir())
        self.assertEqual(names, ["incumbent-seed101.bin", "nl1-seed101.bin"])

    def test_failed_run_left_no_checkpoint(self):
        # Job 1837b959 (seed202 upload timeout) produced no checkpoint.
        self.assertIn("1837b959", lin.FAILED_RUN_JOBS)
        self.assertFalse((lin.CHECKPOINT_DIR / "nl1-seed202.bin").exists())
        self.assertFalse((lin.CHECKPOINT_DIR / "incumbent-seed202.bin").exists())
        self.assertFalse((lin.CHECKPOINT_DIR / "nl1-seed303.bin").exists())
        self.assertFalse((lin.CHECKPOINT_DIR / "incumbent-seed303.bin").exists())

    def test_never_retry_and_held_pins(self):
        for job in ("276d4ba2", "69759c0b", "f4d611e8", "1117763e",
                    "f17087c1", "23aaa3f6", "993b26e8", "4e6109f1"):
            self.assertIn(job, lin.FAILED_RUN_JOBS)
        self.assertIn("33b7304e", lin.HELD_JOBS)
        # The quarantined checkpoint's source job is in the never-retry set.
        self.assertIn("69759c0b", lin.FAILED_RUN_JOBS)


# ---------------------------------------------------------------------------
# Default-off behavior.
# ---------------------------------------------------------------------------

class TestDefaultOff(Stage2PrepBase):
    def test_train_args_default_has_no_init_from(self):
        args = lin.build_train_args()
        self.assertEqual(args, lin.STAGE1_TRAIN_ARGS)
        self.assertNotIn("--init-from", args)

    def test_stage2_extra_default_has_no_init_from(self):
        extra = lin.build_stage2_extra("nl1", Path("/tmp/out.bin"), seed=7,
                                       max_steps=100)
        self.assertNotIn("--init-from", extra)
        self.assertIn("--lm-full-corpus-stage", extra)
        self.assertIn("--seed 7", extra)
        self.assertIn("--max-steps 100", extra)

    def test_verified_stage1_argv_carries_no_init_from(self):
        manifest = (STAGE1_ARGV / "argv-manifest.json")
        if not manifest.is_file():
            self.skipTest("Stage-1 argv manifest not present")
        import json
        argv = json.loads(manifest.read_bytes())
        for run in argv["runs"]:
            extra = Path(run["extra_path"]).read_text()
            with self.subTest(arm=run["arm"], seed=run["seed"]):
                self.assertNotIn("--init-from", extra)
                self.assertEqual(hashlib.sha256(extra.encode()).hexdigest(),
                                 run["extra_sha256"])

    def test_source_anchors_default_off_noop(self):
        train = (REPO / "src" / "train.cpp").read_text()
        # load_init_from returns immediately and prints nothing when absent
        # (D1 hardening: a dangling --init-from-sha256 without --init-from
        # fails closed instead of being silently ignored; the empty/empty
        # default path still returns true with no output).
        self.assertIn("if (args.init_from.empty()) {", train)
        self.assertIn("--init-from-sha256 requires --init-from", train)
        # Exactly two call sites (decision + LM paths), both after init.
        self.assertEqual(train.count("load_init_from(model, args, cfg)"), 2)
        # The init-from load sits after model->init in both paths.
        self.assertEqual(train.count("model->init(cfg, args.seed);"), 2)
        # No resume/stepped-load surface exists.
        self.assertNotIn("--resume", train)
        # CudaModel::load touches params only (no optimizer state restore).
        model_cu = (REPO / "src" / "model.cu").read_text()
        load_body = model_cu.split("void load(const std::string& path) override {",
                                   1)[1].split("}", 1)[0]
        self.assertNotIn("d_m_", load_body)
        self.assertNotIn("d_v_", load_body)
        self.assertNotIn("adam_step_", load_body)
        # Optimizer state zeroed at init; data RNG fresh per process.
        self.assertIn("cudaMemset(d_m_, 0", model_cu)
        self.assertIn("cudaMemset(d_v_, 0", model_cu)
        self.assertEqual(train.count("Rng rng(args.seed + 1);"), 2)

    def test_opt_in_init_from_is_gated(self):
        record = lin.VERIFIED_STAGE1["nl1"]
        args = lin.build_train_args(init_from=record["checkpoint"])
        self.assertIn(f"--init-from {record['checkpoint']}", args)
        with self.assertRaises(lin.LineageError):
            lin.build_train_args(init_from=Path("/nonexistent.bin"))


# ---------------------------------------------------------------------------
# Strip lineage on the real verified checkpoints.
# ---------------------------------------------------------------------------

@unittest.skipUnless(REAL_ARTIFACTS_PRESENT, SKIP_REASON)
class TestStripLineage(Stage2PrepBase):
    def test_strip_both_arms_all_builds(self):
        for arm, record in lin.VERIFIED_STAGE1.items():
            with self.subTest(arm=arm):
                out_shas = set()
                for tag, exe, san in self.builds:
                    out = self.tmp / f"{arm}-stripped-{tag}.bin"
                    p = run_harness(exe, ["strip", record["pack_shard"],
                                          record["checkpoint"], out] + ARCH_ARGS,
                                    san, timeout=600)
                    self.assertEqual(p.returncode, 0, tag + p.stdout + p.stderr)
                    self.assertIn("STRIP_OUTPUT_CROSSMODE_REJECTED_OK", p.stdout)
                    self.assertIn("STRIP_PREFIX_VERBATIM_OK", p.stdout)
                    kv = parse_kv(next(l for l in p.stdout.splitlines()
                                       if l.startswith("STRIP_OK")))
                    self.assertEqual(int(kv["src_num_params"]), lin.LM_NUM_PARAMS)
                    self.assertEqual(int(kv["dst_num_params"]), lin.DEC_NUM_PARAMS)
                    self.assertEqual(kv["src_identity"], record["identity_sha256"])
                    self.assertEqual(kv["dst_identity"], record["identity_sha256"])
                    self.assertEqual(int(kv["out_bytes"]), 92 + lin.DEC_NUM_PARAMS * 4)
                    self.assertEqual(stat.S_IMODE(os.lstat(out).st_mode), 0o600)
                    out_shas.add(kv["out_sha256"])
                # Byte-deterministic across builds.
                self.assertEqual(len(out_shas), 1)

    def test_strip_rejects_quarantined_source(self):
        record = lin.VERIFIED_STAGE1["nl1"]
        out = self.tmp / "quarantined-stripped.bin"
        tag, exe, san = self.builds[0]
        # The harness itself does not SHA-gate (that is the Python lineage
        # gate's job); the Python gate must refuse before any strip runs.
        with self.assertRaises(lin.LineageError):
            lin.gate_source_file(lin.QUARANTINED_PATH)
        self.assertFalse(out.exists())

    def test_manifest_bound_init_from_chain(self):
        """T8 honest chain on the CODE-BOUND pinned stripped artifacts, BOTH
        arms (D2 fix: gate_stripped re-derives the strip from the verified
        source and requires the code-bound pin, so only the pinned artifacts
        pass)."""
        for arm in ("nl1", "incumbent"):
            with self.subTest(arm=arm):
                self._honest_chain_one_arm(arm)

    def _honest_chain_one_arm(self, arm: str):
        record = lin.VERIFIED_STAGE1[arm]
        pin = lin.STRIPPED_INIT[arm]
        out = pin["path"]
        self.assertTrue(out.is_file(), f"pinned stripped artifact missing: {out}")
        out_sha = lin.sha256_file(out)
        self.assertEqual(out_sha, pin["sha256"])
        manifest = lin.transfer_manifest(arm, out_sha, out)
        self.assertEqual(manifest["source_checkpoint_sha256"], record["sha256"])
        self.assertEqual(manifest["source_job"], record["job"])
        self.assertEqual(manifest["source_step"], 9000)
        self.assertEqual(manifest["lm_num_params"], lin.LM_NUM_PARAMS)
        self.assertEqual(manifest["dec_num_params"], lin.DEC_NUM_PARAMS)
        self.assertIn("tooling_commit", manifest)  # D4 fix
        # G4 gate chain passes on the honest manifest (with re-derivation).
        lin.gate_stripped(out, manifest)
        # T11: the LM-shape builder now REFUSES this combination (dec-context
        # strip under --lm-mode 1) at build time; the ruled decision-mode
        # builder emits it instead (ruled R3 entry shape).
        with self.assertRaises(lin.LineageError) as cm:
            lin.build_train_args(init_from=out, manifest=manifest)
        self.assertIn("T11", str(cm.exception))
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td) / "pack"
            pack.mkdir()
            (pack / "meta.json").write_text(json.dumps({"lm_mode_required": 0}))
            (pack / "vocab.json").write_text("{}")
            extra = lin.build_decision_extra(
                arm, pack, Path(td) / "out.bin", seed=7, max_steps=100,
                init_from=out, manifest=manifest)
        self.assertIn(f"--init-from {out}", extra)
        self.assertIn(f"--init-from-sha256 {out_sha}", extra)  # D1 fix
        # Tampered manifest: wrong stripped SHA -> rejected.
        bad = dict(manifest)
        bad["stripped_checkpoint_sha256"] = "0" * 64
        with self.assertRaises(lin.LineageError):
            lin.gate_stripped(out, bad)
        # Tampered manifest: wrong source -> rejected.
        bad2 = dict(manifest)
        bad2["source_checkpoint_sha256"] = "0" * 64
        with self.assertRaises(lin.LineageError):
            lin.gate_stripped(out, bad2)

    def test_g4_forgery_rejected(self):
        """D2/T7 executable negative: a forged strip with a self-consistent
        hand-forged manifest (simulating the reviewer's attack) must fail
        gate_stripped at the code-bound pin. Defense in depth after the D1
        denylist fix: (a) the production harness can no longer even PRODUCE
        a quarantined-derived strip (the decode choke point denies the
        source), and (b) the reviewer's exact forensic SHAs are code-bound
        denylisted at both the submit guard and the decode choke point."""
        arm = "nl1"
        record = lin.VERIFIED_STAGE1[arm]
        tag, exe, san = self.builds[0]
        # (a) The attack input can no longer be produced through the real
        # tooling: stripping the QUARANTINED source now throws at the decode
        # choke point (src/option_roles.h denylist) before any strip runs.
        forged = self.tmp / "forged-quarantined-strip.bin"
        p = run_harness(exe, ["strip", record["pack_shard"],
                              lin.QUARANTINED_PATH, forged] + ARCH_ARGS, san,
                        timeout=600)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("denylisted", p.stdout + p.stderr)
        self.assertFalse(forged.exists())
        # (b) The reviewer's exact forensic artifact SHAs are code-bound
        # denylisted at the submit guard and (via src/option_roles.h) at the
        # decode choke point.
        for sha in ("78122bcd617bb5588df35744966caa1e5b837082ae08a45f5b57a2ec1eda299a",
                    "5f4cfd969f29d82cba73d4bde56d58f9028f41c07689d911b2193d6619458c68",
                    "cb35b233da761ff8ddd88d6e7150e9e902e1411ae0347ae4cc17b551a53ea765"):
            self.assertIn(sha, guard.DENIED_SHA256)
        # (c) Forged artifact (byte-mutated copy of the pinned strip) with a
        # self-consistent hand-forged manifest claiming the verified source:
        # gate_stripped rejects at the code-bound pin (re-derivation would
        # fail too); transfer_manifest refuses to mint it.
        pinned = lin.STRIPPED_INIT[arm]["path"]
        data = bytearray(pinned.read_bytes())
        data[len(data) // 2] ^= 0xFF
        forged.write_bytes(bytes(data))
        os.chmod(forged, 0o600)
        forged_sha = lin.sha256_file(forged)
        self.assertNotEqual(forged_sha, lin.STRIPPED_INIT[arm]["sha256"])
        # Hand-forged manifest (attacker writes the JSON directly, bypassing
        # transfer_manifest which now refuses non-pinned strips).
        forged_manifest = {
            "schema": "nl1-transfer-manifest-v2",
            "head": lin.tooling_commit(),
            "arm": arm,
            "source_job": record["job"],
            "source_step": 9000,
            "source_checkpoint": str(record["checkpoint"]),
            "source_checkpoint_sha256": record["sha256"],
            "source_identity_sha256": record["identity_sha256"],
            "architecture": dict(lin.ARCH),
            "lm_num_params": lin.LM_NUM_PARAMS,
            "dec_num_params": lin.DEC_NUM_PARAMS,
            "stripped_checkpoint": str(forged),
            "stripped_checkpoint_sha256": forged_sha,
            "entry": "fresh-process --init-from at optimizer step 0",
        }
        with self.assertRaises(lin.LineageError) as cm:
            lin.gate_stripped(forged, forged_manifest)
        self.assertIn("pin", str(cm.exception))
        # transfer_manifest itself refuses to mint a non-pinned strip.
        with self.assertRaises(lin.LineageError):
            lin.transfer_manifest(arm, forged_sha, forged)
        # Mutated-body copy of the verified source: production decode accepts
        # it (no payload checksum), but every lineage gate must reject it.
        data = bytearray(record["checkpoint"].read_bytes())
        data[100] ^= 0xFF  # one body float flipped, header intact
        mutated = self.tmp / "mutated-body.bin"
        mutated.write_bytes(bytes(data))
        os.chmod(mutated, 0o600)
        self.assertEqual(lin.rejection_reason(mutated),
                         "SHA256 not in verified allowlist")
        with self.assertRaises(lin.LineageError):
            lin.gate_source_file(mutated)


# ---------------------------------------------------------------------------
# Doc/code consistency.
# ---------------------------------------------------------------------------

class TestLineageDocConsistency(unittest.TestCase):
    def test_doc_carries_the_pins(self):
        self.assertTrue(DOC.is_file(), f"missing {DOC}")
        text = DOC.read_text()
        for pin in (lin.HEAD,
                    lin.VERIFIED_STAGE1["nl1"]["sha256"],
                    lin.VERIFIED_STAGE1["incumbent"]["sha256"],
                    lin.QUARANTINED_SHA256,
                    lin.VERIFIED_STAGE1["nl1"]["identity_sha256"],
                    lin.VERIFIED_STAGE1["incumbent"]["identity_sha256"]):
            self.assertIn(pin, text)
        self.assertIn(str(lin.LM_NUM_PARAMS), text)
        self.assertIn(str(lin.DEC_NUM_PARAMS), text)


class TestFixSpecT11T12(Stage2PrepBase):
    """Reviewer FIX-SPEC-D1-D4 acceptance tests T11 and T12."""

    def _temp_decision_pack(self, root: Path) -> Path:
        pack = root / "pack"
        pack.mkdir()
        (pack / "meta.json").write_text(json.dumps({"lm_mode_required": 0}))
        (pack / "vocab.json").write_text("{}")
        return pack

    def test_t11_lm_mode_with_dec_context_strip_rejected_at_build(self):
        """T11: --lm-mode 1 + --init-from <decision-context stripped file>
        must be rejected at build time with a clear error (today it was
        emittable and only failed closed at load on num_params)."""
        arm = "nl1"
        pin = lin.STRIPPED_INIT[arm]
        manifest = lin.transfer_manifest(arm, pin["sha256"], pin["path"])
        with self.assertRaises(lin.LineageError) as cm:
            lin.build_train_args(init_from=pin["path"], manifest=manifest)
        self.assertIn("T11", str(cm.exception))
        self.assertIn("context-incompatible", str(cm.exception))

    def test_t11_decision_mode_with_lm_source_rejected_at_build(self):
        """T11 symmetric: decision-mode entry + verified LM source init is
        context-incompatible (lm vs dec num_params) — rejected at build."""
        with tempfile.TemporaryDirectory() as td:
            pack = self._temp_decision_pack(Path(td))
            with self.assertRaises(lin.LineageError) as cm:
                lin.build_decision_extra(
                    "nl1", pack, Path(td) / "out.bin", seed=1, max_steps=10,
                    init_from=lin.VERIFIED_STAGE1["nl1"]["checkpoint"])
            self.assertIn("T11", str(cm.exception))

    def test_t11_ruled_combination_still_emittable(self):
        """T10/T11 positive: the RULED combination (decision-mode builder +
        manifest-bound stripped dec-context init) still emits, with the
        --init-from-sha256 flag appended from the gate result."""
        arm = "nl1"
        pin = lin.STRIPPED_INIT[arm]
        manifest = lin.transfer_manifest(arm, pin["sha256"], pin["path"])
        with tempfile.TemporaryDirectory() as td:
            pack = self._temp_decision_pack(Path(td))
            extra = lin.build_decision_extra(
                arm, pack, Path(td) / "out.bin", seed=7, max_steps=100,
                init_from=pin["path"], manifest=manifest)
            self.assertIn(f"--init-from {pin['path']}", extra)
            self.assertIn(f"--init-from-sha256 {pin['sha256']}", extra)
            self.assertNotIn("--lm-mode", extra)

    def test_t12_manifest_head_tree_mismatch_fails_closed(self):
        """T12: the gate fails closed when the manifest head does not match
        the current entry-tree commit (manifest minted under another tree
        cannot authorize a run under this one)."""
        arm = "nl1"
        pin = lin.STRIPPED_INIT[arm]
        manifest = lin.transfer_manifest(arm, pin["sha256"], pin["path"])
        self.assertEqual(manifest["head"], lin.tooling_commit())
        # Honest manifest gates (head matches live tree) — rederive=False to
        # keep this test fast; the derivation-bound path is covered by
        # test_manifest_bound_init_from_chain.
        lin.gate_stripped(pin["path"], manifest, rederive=False)
        # Forged head (base commit instead of the entry-tree commit) -> reject
        bad = dict(manifest)
        bad["head"] = lin.HEAD
        with self.assertRaises(lin.LineageError) as cm:
            lin.gate_stripped(pin["path"], bad, rederive=False)
        self.assertIn("T12", str(cm.exception))
        # Forged head (arbitrary other commit) -> reject
        bad2 = dict(manifest)
        bad2["head"] = "0" * 40
        with self.assertRaises(lin.LineageError) as cm:
            lin.gate_stripped(pin["path"], bad2, rederive=False)
        self.assertIn("T12", str(cm.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
