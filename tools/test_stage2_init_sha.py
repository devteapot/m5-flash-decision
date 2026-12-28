#!/usr/bin/env python3
"""test_stage2_init_sha.py — functional binary-level proof of the D1 fix
(lead ruling 2026-12-28, private/pod-stage2-prep-evidence/lead-entry-denied-20261228.md):
the REAL src/train.cpp main (FakeModel backend, evals/od-repr/nl1_fresh_load_cpu_test.cpp)
verifies the --init-from file bytes against --init-from-sha256 BEFORE model->load
and before any training step, and fails closed on mismatch.

Reuses the fresh-load helpers (compile_harness / compile_gen_harness /
build_fixture / run_train / parse_events) from evals/od-repr/test_nl1_fresh_load.py
so the fixture, arch args and event parsing stay identical to the accepted
Stage-2 init-from proof. Synthetic fixtures only; no OD rows; no real
checkpoints; CPU only.

Scenarios:
  A  --init-from <good> --init-from-sha256 <correct>  -> exit 0,
     init_from_sha256_verified: 1 marker, expected==actual printed, load at
     steps=0 BEFORE the first train_batch/step (optimizer step0 preserved)
  B  --init-from <good> --init-from-sha256 <wrong>    -> exit != 0, stderr
     "init-from sha256 mismatch", NO train_batch/step event, no verified marker
  C  uppercase hex pin                                -> accepted (tolower)
  D  --init-from without --init-from-sha256           -> exit != 0, stderr
     "init-from requires --init-from-sha256 (pin-required loading, R3)";
     NO load/step event (R3: no unverified load path; lead global hold
     eee83c8b…9fbfc permits this iteration)
  E  --init-from-sha256 without --init-from           -> exit != 0 (dangling
     pin fails closed, never silently ignored)
  F  --init-from <missing> --init-from-sha256 <pin>   -> exit != 0 (read error)
  G  mutated init file (1 byte flipped) + original pin -> exit != 0, mismatch
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
ODREPR = REPO / "evals" / "od-repr"
sys.path.insert(0, str(ODREPR))
sys.path.insert(0, str(REPO))

import test_nl1_fresh_load as nfl  # noqa: E402


class InitShaPinTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix="stage2-init-sha-"))
        cls.gen = cls.root / "gen_harness"
        nfl.compile_gen_harness(cls.gen)
        cls.bin = cls.root / "train_harness"
        nfl.compile_harness(cls.bin, sanitize=False)
        cls.fx = nfl.build_fixture(cls.root, cls.gen)
        cls.good_sha = hashlib.sha256(cls.fx["good"].read_bytes()).hexdigest()
        cls.wrong_sha = hashlib.sha256(cls.fx["wrong"].read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def run_train(self, *extra: str):
        return nfl.run_train(self.bin, self.fx["data"], self.root, *extra)

    def test_a_good_sha_verifies_and_trains(self):
        p = self.run_train("--init-from", str(self.fx["good"]),
                           "--init-from-sha256", self.good_sha)
        self.assertEqual(p.returncode, 0, p.stderr[-500:])
        self.assertIn("init_from_sha256_verified: 1", p.stdout)
        self.assertIn(f"init_from_sha256_expected: {self.good_sha}", p.stdout)
        self.assertIn(f"init_from_sha256_actual: {self.good_sha}", p.stdout)
        self.assertNotIn("INIT_FROM_SHA256_UNVERIFIED", p.stdout)
        events = nfl.parse_events(p.stdout)
        loads = [e for e in events if e[0] == "load"]
        self.assertEqual(len(loads), 1, events)
        self.assertEqual(loads[0][1], 0, "load must happen at optimizer step0")
        first_step_idx = next(i for i, e in enumerate(events)
                              if e[0] in ("train_batch", "step"))
        load_idx = events.index(loads[0])
        self.assertLess(load_idx, first_step_idx,
                        "load must precede the first training step")

    def test_b_wrong_sha_fails_closed_before_any_step(self):
        p = self.run_train("--init-from", str(self.fx["good"]),
                           "--init-from-sha256", self.wrong_sha)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("init-from sha256 mismatch", p.stderr)
        self.assertNotIn("init_from_sha256_verified: 1", p.stdout)
        events = nfl.parse_events(p.stdout)
        self.assertFalse([e for e in events if e[0] in ("train_batch", "step")],
                         f"no training step may run on mismatch: {events}")
        self.assertFalse([e for e in events if e[0] == "load"],
                         f"model->load must not run on mismatch: {events}")

    def test_c_uppercase_pin_accepted(self):
        p = self.run_train("--init-from", str(self.fx["good"]),
                           "--init-from-sha256", self.good_sha.upper())
        self.assertEqual(p.returncode, 0, p.stderr[-500:])
        self.assertIn("init_from_sha256_verified: 1", p.stdout)

    def test_d_missing_flag_fails_closed_pin_required(self):
        """R3: --init-from without --init-from-sha256 fails closed — there is
        no unverified load path (the old INIT_FROM_SHA256_UNVERIFIED audit
        marker + load behavior was removed)."""
        p = self.run_train("--init-from", str(self.fx["good"]))
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("init-from requires --init-from-sha256", p.stderr)
        self.assertIn("pin-required", p.stderr)
        self.assertNotIn("INIT_FROM_SHA256_UNVERIFIED", p.stdout)
        self.assertNotIn("init_from_sha256_verified: 1", p.stdout)
        events = nfl.parse_events(p.stdout)
        self.assertFalse([e for e in events if e[0] in ("load", "train_batch", "step")],
                         f"no load/step may run without the pin: {events}")

    def test_e_dangling_pin_fails_closed(self):
        p = self.run_train("--init-from-sha256", self.good_sha)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--init-from-sha256 requires --init-from", p.stderr)
        events = nfl.parse_events(p.stdout)
        self.assertFalse([e for e in events if e[0] in ("train_batch", "step")],
                         f"no training step may run: {events}")

    def test_f_missing_file_with_pin_fails_closed(self):
        p = self.run_train("--init-from", str(self.fx["missing"]),
                           "--init-from-sha256", self.good_sha)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("init-from sha256 read error", p.stderr)

    def test_g_mutated_init_file_rejected(self):
        mut = self.root / "mutated.bin"
        body = bytearray(self.fx["good"].read_bytes())
        body[len(body) // 2] ^= 0xFF
        mut.write_bytes(bytes(body))
        p = self.run_train("--init-from", str(mut),
                           "--init-from-sha256", self.good_sha)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("init-from sha256 mismatch", p.stderr)
        events = nfl.parse_events(p.stdout)
        self.assertFalse([e for e in events if e[0] in ("train_batch", "step")],
                         f"no training step may run on mutation: {events}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
