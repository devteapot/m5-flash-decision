#!/usr/bin/env python3
"""Real-artifact and adversarial tests for the strict V1->V2 init migration."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parent.parent
SOURCE = Path("/home/carlid/dev/m5-rig/private/pod-oov-adapter-bbest10240-20261224/real/bbest-step10240-adapted.bin")
SOURCE_REPORT = SOURCE.with_name("bbest-step10240-report.json")
TARGET = Path("/home/carlid/dev/m5-rig/private/pod-arch-scale03-1809-seed42-data")
SOURCE_SHA = "8a1e0b8b99e5a8119a755012d97aecdf519e36775f8ff8040ad90eb3c1739ba4"
REPORT_SHA = "ab8e8dfe464e2fd5004e3d09185675b53e91fbd1d7b1b5386bfad82754e61d87"
PAYLOAD_SHA = "e57efb339f3f65fb76ee797598c3056ca0c9b2c26e7280cac72b0262e3708acf"
V1_IDENTITY = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874"
LAYOUT_SHA = "d1a7250e4fcae2913c24a2fd2e600509eaf882c80e10edf7f9b2d165ae82f504"
V2_IDENTITY = "559c9c36ca1658a41cf16c27959a00c89f7188769844dbe62cb29ebf83d6c1d4"
OUTPUT_SHA = "37b70cbe1358ad50704b4f9b162d21f7143adf2411e0fd7beaa1fb287f6aa98a"
META_SHA = "b8e9df065ba56655579f4e7cc3bd392b0d1fcbea651c8aef3d87cbaf5191e748"
VOCAB_SHA = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac"
ROLE_SHA = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class MigrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._build_tmp = tempfile.TemporaryDirectory(prefix="migration-build-")
        cls.build_root = Path(cls._build_tmp.name)
        os.chmod(cls.build_root, 0o700)
        cls.binary = cls.build_root / "migrate"
        compiled = subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
             "-I", str(REPO), str(REPO / "tools/checkpoint_v1_to_v2_migrate.cpp"),
             "-o", str(cls.binary)], capture_output=True, text=True, timeout=180)
        if compiled.returncode:
            raise RuntimeError(compiled.stdout + compiled.stderr)

    @classmethod
    def tearDownClass(cls):
        cls._build_tmp.cleanup()

    def workspace(self):
        temporary = tempfile.TemporaryDirectory(prefix="migration-test-")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        os.chmod(root, 0o700)
        return root

    def args(self, root, name="out", binary=None, **overrides):
        values = {
            "--source-checkpoint": str(SOURCE),
            "--source-report": str(SOURCE_REPORT),
            "--target-data-dir": str(TARGET),
            "--output": str(root / f"{name}.bin"),
            "--report": str(root / f"{name}.json"),
            "--expected-source-checkpoint-sha256": SOURCE_SHA,
            "--expected-source-report-sha256": REPORT_SHA,
            "--expected-source-payload-sha256": PAYLOAD_SHA,
            "--expected-source-identity-sha256": V1_IDENTITY,
            "--expected-target-meta-sha256": META_SHA,
            "--expected-target-vocab-sha256": VOCAB_SHA,
            "--expected-target-role-image-sha256": ROLE_SHA,
            "--expected-target-layout-sha256": LAYOUT_SHA,
            "--expected-target-identity-sha256": V2_IDENTITY,
        }
        values.update({"--" + key.replace("_", "-"): value for key, value in overrides.items()})
        argv = [str(binary or self.binary)]
        for key, value in values.items():
            argv.extend((key, str(value)))
        return argv

    def run_migration(self, argv, env=None):
        return subprocess.run(argv, capture_output=True, text=True,
                              timeout=120, env=env)

    def test_real_payload_identity_and_determinism(self):
        root = self.workspace()
        first = self.run_migration(self.args(root, "first"))
        second = self.run_migration(self.args(root, "second"))
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        first_bytes = (root / "first.bin").read_bytes()
        second_bytes = (root / "second.bin").read_bytes()
        source_bytes = SOURCE.read_bytes()
        self.assertEqual(first_bytes, second_bytes)
        self.assertEqual(hashlib.sha256(first_bytes).hexdigest(), OUTPUT_SHA)
        self.assertEqual(first_bytes[92:], source_bytes[92:])
        self.assertEqual(source_bytes[:8], b"M5CKPT1\0")
        self.assertEqual(first_bytes[:8], b"M5CKPT2\0")
        self.assertEqual(first_bytes[12:76].decode(), V2_IDENTITY)
        self.assertEqual(stat.S_IMODE((root / "first.bin").stat().st_mode), 0o600)
        report = json.loads((root / "first.json").read_text())
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["output_sha256"], OUTPUT_SHA)
        self.assertEqual(report["target_layout_sha256"], LAYOUT_SHA)
        self.assertEqual(report["target_identity_sha256"], V2_IDENTITY)
        self.assertEqual(report["finite_values"], 3017856)
        self.assertTrue(report["payload_byte_identical"])
        self.assertTrue(report["v1_source_rejected_by_v2"])
        self.assertTrue(report["v2_output_rejected_by_v1"])
        self.assertTrue(report["wrong_layout_rejected"])

    def test_output_no_clobber(self):
        root = self.workspace()
        first = self.run_migration(self.args(root, "same"))
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        second = self.run_migration(self.args(root, "same"))
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("output already exists", second.stderr)

    def test_wrong_pins_rejected(self):
        overrides = (
            {"expected_source_checkpoint_sha256": "0" * 64},
            {"expected_source_report_sha256": "0" * 64},
            {"expected_target_meta_sha256": "0" * 64},
            {"expected_target_vocab_sha256": "0" * 64},
            {"expected_target_role_image_sha256": "0" * 64},
            {"expected_target_layout_sha256": "0" * 64},
            {"expected_target_identity_sha256": "0" * 64},
        )
        for index, override in enumerate(overrides):
            with self.subTest(override=override):
                root = self.workspace()
                result = self.run_migration(self.args(root, f"bad{index}", **override))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("MIGRATION_ERROR", result.stderr)

    def test_version_truncation_trailing_and_nonfinite_rejected(self):
        root = self.workspace()
        valid = self.run_migration(self.args(root, "valid"))
        self.assertEqual(valid.returncode, 0, valid.stdout + valid.stderr)
        v2 = root / "valid.bin"
        source_bytes = SOURCE.read_bytes()

        v2_as_source = self.args(root, "v2-source",
                                 expected_source_checkpoint_sha256=sha(v2))
        v2_as_source[v2_as_source.index("--source-checkpoint") + 1] = str(v2)
        result = self.run_migration(v2_as_source)
        self.assertNotEqual(result.returncode, 0)

        for name, payload in (("truncated", source_bytes[:-1]),
                              ("trailing", source_bytes + b"\0")):
            with self.subTest(name=name):
                candidate = root / f"{name}.bin"
                candidate.write_bytes(payload)
                os.chmod(candidate, 0o600)
                argv = self.args(root, f"{name}-out",
                                 expected_source_checkpoint_sha256=sha(candidate))
                argv[argv.index("--source-checkpoint") + 1] = str(candidate)
                result = self.run_migration(argv)
                self.assertNotEqual(result.returncode, 0)

        nonfinite_bytes = bytearray(source_bytes)
        struct.pack_into("<f", nonfinite_bytes, 92, float("nan"))
        nonfinite = root / "nonfinite.bin"
        nonfinite.write_bytes(nonfinite_bytes)
        os.chmod(nonfinite, 0o600)
        argv = self.args(
            root, "nonfinite-out",
            expected_source_checkpoint_sha256=sha(nonfinite),
            expected_source_payload_sha256=hashlib.sha256(nonfinite_bytes[92:]).hexdigest())
        argv[argv.index("--source-checkpoint") + 1] = str(nonfinite)
        result = self.run_migration(argv)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("nonfinite source parameter", result.stderr)

    @unittest.skipUnless(shutil.which("clang++"), "clang++ not available")
    def test_sanitizer_build_byte_identity(self):
        root = self.workspace()
        binary = root / "migrate-asan"
        compiled = subprocess.run(
            ["clang++", "-std=c++17", "-O1", "-g",
             "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
             "-Wall", "-Wextra", "-Werror", "-I", str(REPO),
             str(REPO / "tools/checkpoint_v1_to_v2_migrate.cpp"), "-o", str(binary)],
            capture_output=True, text=True, timeout=180)
        self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
        env = os.environ.copy()
        env["ASAN_OPTIONS"] = "detect_leaks=1"
        result = self.run_migration(self.args(root, "asan", binary=binary), env=env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(sha(root / "asan.bin"), OUTPUT_SHA)


if __name__ == "__main__":
    unittest.main(verbosity=2)
