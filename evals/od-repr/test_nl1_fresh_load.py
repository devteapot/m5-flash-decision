#!/usr/bin/env python3
"""test_nl1_fresh_load.py — CPU fresh-load / optimizer-step0 proof for the
Stage-2 init-from path (seat pod-nl-native; lead G3 ruling 2026-12-27:
"Stage-2 init-from is fresh-process only, optimizer step0; stepped-load/
resume forbidden").

Drives the REAL src/train.cpp main (FakeModel backend,
evals/od-repr/nl1_fresh_load_cpu_test.cpp) on a synthetic fixture (NL1 mock by
default; the published final vocab when NL1_FINAL_VOCAB_DIR is set) and asserts
the ordered event stream:

  A  default run (no --init-from)      -> no load events; steps happen
  B  --init-from matching identity     -> exactly one load, after init,
                                          BEFORE the first train_batch/step,
                                          steps=0 at load  => optimizer step0
  C  --init-from wrong identity        -> exit 1 before any step (fail closed)
  D  --init-from missing file          -> exit 1 before any step (fail closed)
  E  --best-output (post-loop restore) -> the only other load site in
                                          train.cpp (src/train.cpp:706-716)
                                          fires AFTER the last step; no
                                          train_batch/step follows it —
                                          characterized as post-loop only,
                                          not a resume
  F  --resume <bogus>                   -> exit 1 "unknown arg": the argv
                                          parser fail-closes on any
                                          unrecognized flag, so no
                                          stepped-load/resume flag exists
  G  --init-from + --best-output       -> init-from load at steps=0 before
                                          the first step; best-restore load
                                          after the last step; NO load event
                                          ever occurs strictly between two
                                          step events
  R3 --init-from WITHOUT --init-from-sha256 -> exit 1 before any load/step
                                          (pin-required loading; lead global
                                          hold eee83c8b…9fbfc, 2026-12-28).
                                          Scenarios B/C/D/G carry the fixture
                                          pin so their original properties
                                          (ordering, identity/read fail-closed)
                                          are unchanged.

Plus source-anchored assertions on the production lines (the CPU proof of
the adam_step_ semantics that cannot be instantiated without CUDA):
  - src/model.cu: `int adam_step_ = 0;` zero-initialized host member (:1819)
  - CudaModel::load body (src/model.cu:3047-3054) never references adam_step_
  - step() increments adam_step_ and uses it for bias correction (:2986-2989)
  - init zeroes optimizer m/v (src/model.cu:2087-2089)
  - src/train.cpp has exactly two model->load( sites: the init-from site
    (:594) before the training loop (:636) and the post-loop best restore
    (:709); no model->step(/train_batch( call appears after the restore site
  - src/train.cpp parse_args throws on any unknown arg (no resume surface);
    no resume/restart flag strings exist in train.cpp or infer.cpp

Runs every scenario under BOTH the plain and the ASan/UBSan harness build.
Synthetic fixtures only; no OD rows; no old checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "od-adapter"))

import format_nl1 as f1  # noqa: E402
import nl1_mock_tokenizer as mock  # noqa: E402
import nl1_synthetic_items as si  # noqa: E402
import nl1_transfer_proof as proof  # noqa: E402

CPP = HERE / "nl1_fresh_load_cpu_test.cpp"
GEN_HARNESS = HERE / "nl1_transfer_cpu_test.cpp"

# Small synthetic fixture shape (host-only; exercised through real code).
# T=256 fits the synthetic items under the mock tokenizer (observed lens
# 103..205); the strict producer rejects anything longer by design.
D_MODEL, N_HEADS, N_LAYERS, D_FF, K_MAX, MAX_SEQ_LEN = 8, 2, 2, 16, 8, 256
ARCH_ARGS = [str(D_MODEL), str(N_HEADS), str(N_LAYERS), str(D_FF)]

SAN_ENV = {"ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
           "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
FINAL_VOCAB_DIR = os.environ.get("NL1_FINAL_VOCAB_DIR")
FINAL_TOKENIZER_MODULE = Path(os.environ.get(
    "NL1_TOKENIZER_MODULE") or
    "/home/carlid/dev/m5-rig/wt/pod-nl-tokenizer/tools/nl_tokenizer.py")


def _fixture_tokenizer():
    """Default mock fixture, or the explicitly selected final vocab."""
    if not FINAL_VOCAB_DIR:
        return mock.load_mock_tokenizer()
    vocab_path = Path(FINAL_VOCAB_DIR) / "build-a" / "vocab.json"
    vocab = json.loads(vocab_path.read_bytes().decode("utf-8"))
    tok = f1.load_tokenizer_module(FINAL_TOKENIZER_MODULE, vocab)
    expected = os.environ.get("NL1_TOKENIZER_FIXTURE_SHA256")
    actual = hashlib.sha256(vocab_path.read_bytes()).hexdigest()
    if expected and actual != expected:
        raise ValueError(f"final vocab SHA mismatch: {actual} != {expected}")
    return tok


def compile_harness(out_path: Path, sanitize: bool) -> str:
    base = ["-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
            "-I", str(REPO)]
    san = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all",
           "-fno-omit-frame-pointer"]
    last_err = ""
    for cxx in ("g++", "clang++"):
        cmd = [cxx] + base + (san if sanitize else []) + [str(CPP), "-o", str(out_path)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if p.returncode == 0:
            return cxx
        last_err = p.stderr[-300:]
    raise RuntimeError(f"fresh-load harness build failed (sanitize={sanitize}): {last_err}")


def compile_gen_harness(out_path: Path) -> None:
    cmd = ["g++", "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
           "-I", str(REPO), str(GEN_HARNESS), "-o", str(out_path)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError("gen harness build failed:\n" + p.stderr[-500:])


def build_fixture(root: Path, gen_binary: Path) -> dict:
    """Synthetic data dir (train+val) + matching/wrong checkpoints.

    Default uses the NL1 mock; NL1_FINAL_VOCAB_DIR explicitly selects the
    published final vocab through the real swap-in loader.
    """
    tok = _fixture_tokenizer()
    vocab = tok.vocab
    vocab_bytes = json.dumps(vocab, ensure_ascii=False).encode("utf-8")
    data = root / "data"
    data.mkdir()
    (data / "vocab.json").write_bytes(vocab_bytes)
    vocab_path = root / "vocab.json"
    vocab_path.write_bytes(vocab_bytes)

    items = si.make_items(6, seed=31)
    for split in ("train", "val"):
        meta = f1.build_split(items, tok, MAX_SEQ_LEN, split, data, k_max=K_MAX)
        with open(data / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    # Matching Stage-1 synthetic checkpoint under this vocab+arch identity.
    good = root / "stage1_good.bin"
    p = subprocess.run([str(gen_binary), "gen", str(vocab_path), str(K_MAX),
                        "101", str(good)] + ARCH_ARGS,
                       capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError("gen good failed: " + p.stderr[-300:])

    # Wrong-identity checkpoint: same arch, different vocab (incumbent arm).
    other_vocab = proof.build_arm_vocabs()["incumbent-control"]["vocab"]
    other_path = root / "other_vocab.json"
    other_path.write_bytes(proof.canonical_vocab_bytes(other_vocab))
    wrong = root / "stage1_wrong.bin"
    p = subprocess.run([str(gen_binary), "gen", str(other_path), str(K_MAX),
                        "101", str(wrong)] + ARCH_ARGS,
                       capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError("gen wrong failed: " + p.stderr[-300:])

    return {"data": data, "good": good, "wrong": wrong,
            "missing": root / "does_not_exist.bin"}


def parse_events(stdout: str) -> list[tuple[str, int]]:
    """Parse FAKE_EVENT lines into (name, steps_at_event) in order."""
    events = []
    for line in stdout.splitlines():
        m = re.match(r"FAKE_EVENT (\w+)(?: steps=(\d+))?", line)
        if m:
            events.append((m.group(1), int(m.group(2) or 0)))
    return events


def run_train(binary: Path, data: Path, root: Path, *extra: str,
              env: dict | None = None) -> subprocess.CompletedProcess:
    # --a1-pool is mandatory here: the format_nl1-emitted fixture meta declares
    # a1_pool_required=1 (lead ruling 2026-12-27), and train.cpp now rejects
    # runs without the flag at preflight. Scenario F (bogus flags) and the
    # a1-pool preflight tests in test_nl1_a1_pool_preflight.py cover the
    # rejection direction.
    cmd = [str(binary), "--data", str(data),
           "--time-budget", "60", "--max-steps", "2",
           "--batch-size", "1", "--seq-len", str(MAX_SEQ_LEN),
           "--d-model", str(D_MODEL), "--n-heads", str(N_HEADS),
           "--n-layers", str(N_LAYERS), "--d-ff", str(D_FF),
           "--seed", "42", "--eval-every", "1", "--val-every", "1",
           "--a1-pool",
           "--output", str(root / "final.bin"), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                          env={**dict(**__import__("os").environ), **(env or {})})


def assert_load_ordering(test: unittest.TestCase, events: list[tuple[str, int]],
                         context: str) -> None:
    """Core G3 invariant: no load event occurs strictly between two step
    events; init-from loads happen at steps=0 before the first step."""
    names = [n for n, _ in events]
    test.assertIn("init", names, context)
    first_step_idx = next((i for i, (n, _) in enumerate(events)
                           if n in ("train_batch", "step")), None)
    last_step_idx = next((i for i in range(len(events) - 1, -1, -1)
                          if events[i][0] in ("train_batch", "step")), None)
    for i, (name, steps) in enumerate(events):
        if name != "load":
            continue
        if steps == 0:
            # fresh-process init-from load: must precede the first step
            test.assertIsNotNone(first_step_idx, context)
            test.assertLess(i, first_step_idx,
                            f"{context}: steps=0 load must precede first step")
        else:
            # post-loop best-checkpoint restore: must follow the last step
            test.assertIsNotNone(last_step_idx, context)
            test.assertGreater(i, last_step_idx,
                               f"{context}: steps>0 load must follow last step "
                               f"(post-loop restore only, never mid-training)")


class TestFreshLoadOrdering(unittest.TestCase):
    """Driver-level fresh-load proof through the real train.cpp main."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="nl1-fresh-load-")
        root = Path(cls._tmp.name)
        cls.gen_binary = root / "gen_harness"
        compile_gen_harness(cls.gen_binary)
        cls.fixture = build_fixture(root, cls.gen_binary)
        # R3 (pin-required loading, lead global hold eee83c8b…9fbfc): every
        # --init-from invocation must carry --init-from-sha256; precompute the
        # fixture pins so scenarios B/C/D/G keep proving their original
        # properties (load ordering / identity fail-closed / read fail-closed).
        cls.fixture["good_sha"] = hashlib.sha256(
            cls.fixture["good"].read_bytes()).hexdigest()
        cls.fixture["wrong_sha"] = hashlib.sha256(
            cls.fixture["wrong"].read_bytes()).hexdigest()
        cls.binaries = {}
        for tag, sanitize in (("plain", False), ("asan_ubsan", True)):
            binary = root / f"fresh_load_{tag}"
            cxx = compile_harness(binary, sanitize)
            cls.binaries[tag] = (binary, cxx, SAN_ENV if sanitize else None)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _run(self, tag: str, *extra: str) -> subprocess.CompletedProcess:
        binary, _cxx, env = self.binaries[tag]
        return run_train(binary, self.fixture["data"],
                         Path(self._tmp.name), *extra, env=env)

    def test_A_default_no_load(self):
        for tag in self.binaries:
            with self.subTest(build=tag):
                run = self._run(tag)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                events = parse_events(run.stdout)
                self.assertNotIn("load", [n for n, _ in events])
                self.assertIn("step", [n for n, _ in events])

    def test_B_init_from_fresh_load_step0(self):
        for tag in self.binaries:
            with self.subTest(build=tag):
                run = self._run(tag, "--init-from", str(self.fixture["good"]),
                                "--init-from-sha256", self.fixture["good_sha"])
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                events = parse_events(run.stdout)
                loads = [(i, s) for i, (n, s) in enumerate(events) if n == "load"]
                self.assertEqual(len(loads), 1, f"{tag}: {events}")
                idx, steps = loads[0]
                self.assertEqual(steps, 0, f"{tag}: init-from load must be at "
                                             f"optimizer step0, got {steps}")
                names = [n for n, _ in events]
                self.assertLess(names.index("init"), idx)
                first_step = next(i for i, (n, _) in enumerate(events)
                                  if n in ("train_batch", "step"))
                self.assertLess(idx, first_step,
                                f"{tag}: load must precede the first step")
                self.assertIn("load_ok", names)
                assert_load_ordering(self, events, tag)

    def test_C_wrong_identity_fails_closed_before_any_step(self):
        for tag in self.binaries:
            with self.subTest(build=tag):
                # pin verifies (wrong file's own sha) so the IDENTITY check is
                # what fails closed — preserving this scenario's proof intent
                run = self._run(tag, "--init-from", str(self.fixture["wrong"]),
                                "--init-from-sha256", self.fixture["wrong_sha"])
                self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
                events = parse_events(run.stdout)
                names = [n for n, _ in events]
                self.assertNotIn("train_batch", names)
                self.assertNotIn("step", names)
                self.assertNotIn("load_ok", names)

    def test_D_missing_file_fails_closed_before_any_step(self):
        for tag in self.binaries:
            with self.subTest(build=tag):
                # any 64-hex pin: the read error fires before comparison
                run = self._run(tag, "--init-from", str(self.fixture["missing"]),
                                "--init-from-sha256", "0" * 64)
                self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
                names = [n for n, _ in parse_events(run.stdout)]
                self.assertNotIn("train_batch", names)
                self.assertNotIn("step", names)

    def test_E_post_loop_best_restore_characterized(self):
        """The only other load site (train.cpp:709) is the POST-LOOP
        best-checkpoint restore: it must fire after the last step with no
        train_batch/step after it — not a mid-training resume."""
        for tag in self.binaries:
            with self.subTest(build=tag):
                best = Path(self._tmp.name) / f"best_{tag}.bin"
                run = self._run(tag, "--best-output", str(best))
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                events = parse_events(run.stdout)
                names = [n for n, _ in events]
                self.assertIn("save", names)
                loads = [(i, s) for i, (n, s) in enumerate(events) if n == "load"]
                self.assertEqual(len(loads), 1, f"{tag}: {events}")
                idx, steps = loads[0]
                self.assertGreater(steps, 0, f"{tag}: post-loop restore "
                                              f"expected after steps, got {steps}")
                last_step = max(i for i, (n, _) in enumerate(events)
                                if n in ("train_batch", "step"))
                self.assertGreater(idx, last_step,
                                   f"{tag}: restore must follow the last step")
                self.assertNotIn("train_batch", names[idx + 1:])
                self.assertNotIn("step", names[idx + 1:])
                assert_load_ordering(self, events, tag)

    def test_F_resume_flag_rejected_by_parser(self):
        """Stepped-load/resume is forbidden: parse_args fail-closes on any
        unrecognized flag, so no resume flag can be passed silently."""
        for tag in self.binaries:
            for bogus in ("--resume", "--resume-from", "--restart"):
                with self.subTest(build=tag, flag=bogus):
                    run = self._run(tag, bogus, "x")
                    self.assertEqual(run.returncode, 1)
                    self.assertIn("unknown arg", run.stderr)
                    names = [n for n, _ in parse_events(run.stdout)]
                    self.assertNotIn("train_batch", names)

    def test_G_init_from_plus_best_output_ordering(self):
        for tag in self.binaries:
            with self.subTest(build=tag):
                best = Path(self._tmp.name) / f"best_g_{tag}.bin"
                run = self._run(tag, "--init-from", str(self.fixture["good"]),
                                "--init-from-sha256", self.fixture["good_sha"],
                                "--best-output", str(best))
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                events = parse_events(run.stdout)
                loads = [(i, s) for i, (n, s) in enumerate(events) if n == "load"]
                self.assertEqual(len(loads), 2, f"{tag}: {events}")
                (i0, s0), (i1, s1) = loads
                self.assertEqual(s0, 0, f"{tag}: init-from load at step0")
                self.assertGreater(s1, 0, f"{tag}: post-loop restore after steps")
                self.assertLess(i0, i1)
                assert_load_ordering(self, events, tag)


    def test_R3_pin_required_loading(self):
        """R3 (reviewer residual; lead global hold eee83c8b…9fbfc permits this
        iteration): --init-from WITHOUT --init-from-sha256 now fails closed —
        there is no unverified load path (the old INIT_FROM_SHA256_UNVERIFIED
        audit-marker-then-load behavior was removed from load_init_from)."""
        for tag in self.binaries:
            with self.subTest(build=tag):
                run = self._run(tag, "--init-from", str(self.fixture["good"]))
                self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
                self.assertIn("init-from requires --init-from-sha256",
                              run.stderr)
                names = [n for n, _ in parse_events(run.stdout)]
                self.assertNotIn("load", names)
                self.assertNotIn("load_ok", names)
                self.assertNotIn("train_batch", names)
                self.assertNotIn("step", names)


class TestSourceAnchors(unittest.TestCase):
    """Source-anchored assertions on the production adam_step_ semantics
    (CudaModel cannot be instantiated on CPU; these pin the exact lines the
    driver-level proof relies on)."""

    @classmethod
    def setUpClass(cls):
        cls.model_cu = (REPO / "src" / "model.cu").read_text()
        cls.train_cpp = (REPO / "src" / "train.cpp").read_text()
        cls.infer_cpp = (REPO / "src" / "infer.cpp").read_text()

    def test_adam_step_zero_initialized_member(self):
        self.assertIn("int adam_step_ = 0;", self.model_cu)

    def test_load_body_never_touches_adam_step(self):
        m = re.search(r"void load\(const std::string& path\) override \{(.*?)\n    \}",
                      self.model_cu, re.S)
        self.assertIsNotNone(m, "CudaModel::load not found")
        body = m.group(1)
        self.assertNotIn("adam_step_", body)
        self.assertIn("decode_checkpoint", body)

    def test_step_increments_and_uses_adam_step_for_bias_correction(self):
        self.assertIn("adam_step_++;", self.model_cu)
        self.assertRegex(self.model_cu,
                         r"bc1 = 1\.0f - std::pow\(beta1, adam_step_\)")
        self.assertRegex(self.model_cu,
                         r"bc2 = 1\.0f - std::pow\(beta2, adam_step_\)")

    def test_init_zeroes_optimizer_state(self):
        self.assertIn("cudaMemset(d_m_, 0", self.model_cu)
        self.assertIn("cudaMemset(d_v_, 0", self.model_cu)

    def test_train_cpp_load_sites_and_ordering(self):
        load_lines = [i + 1 for i, line in enumerate(self.train_cpp.splitlines())
                      if "model->load(" in line]
        self.assertEqual(len(load_lines), 2,
                         f"expected exactly 2 load sites, got {load_lines}")
        lines = self.train_cpp.splitlines()
        loop_line = next(i + 1 for i, l in enumerate(lines)
                         if "while (train_timer.elapsed()" in l)
        init_from_line, restore_line = load_lines
        self.assertLess(init_from_line, loop_line,
                        "init-from load must precede the training loop")
        self.assertGreater(restore_line, loop_line,
                           "best restore must follow the training loop")
        # no optimizer step or batch call after the post-loop restore site
        tail = "\n".join(lines[restore_line - 1:])
        self.assertNotIn("model->step(", tail)
        self.assertNotIn("model->train_batch(", tail)
        # the restore is the documented post-loop best-checkpoint restore
        comment_line = next(i + 1 for i, l in enumerate(lines)
                            if "Restore the selected parameters" in l)
        self.assertLess(comment_line, restore_line)
        self.assertGreater(comment_line, loop_line)

    def test_no_resume_surface_in_argv_parsers(self):
        for name, text in (("train.cpp", self.train_cpp),
                           ("infer.cpp", self.infer_cpp)):
            self.assertIsNone(
                re.search(r'"--(resume|restart|continue)[^"]*"', text),
                f"{name}: resume-like flag string found")
        self.assertIn('throw std::runtime_error("unknown arg: " + a)',
                      self.train_cpp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
