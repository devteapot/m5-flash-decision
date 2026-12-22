#!/usr/bin/env python3
"""Focused tests for the active-path remediation (turn 2): v2 infer source,
CMake infer target, runner file lists / CPU rejection, CLI budget validation,
and the legacy-scanner cleanliness goal.

Hermetic by construction: the runner modules are copied into a temp directory
and loaded from there, so their REPO_ROOT / POOL_DIR point at the temp copy.
Tests only call build_parser() / validate_args() / build_command() /
render_app_source() / cmd_status() on those copies — never main(), submit(),
run_job(), or any network/GPU path — and assert that no pool queue state
directories appear. Real pool state is never touched.

Run from the repo root:
    python3 tools/test_active_path.py
"""

import contextlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ActivePathTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        # Hermetic copies of the runners (pool.py keeps its pool/ layout so
        # POOL_DIR resolves inside the temp dir).
        shutil.copy(REPO / "modal_run.py", self.tmp / "modal_run.py")
        shutil.copy(REPO / "colab_run.py", self.tmp / "colab_run.py")
        (self.tmp / "pool").mkdir()
        shutil.copy(REPO / "pool" / "pool.py", self.tmp / "pool" / "pool.py")
        self.modal = load_module("modal_under_test", self.tmp / "modal_run.py")
        self.colab = load_module("colab_under_test", self.tmp / "colab_run.py")
        self.pool = load_module("pool_under_test", self.tmp / "pool" / "pool.py")

    def tearDown(self):
        self._tmp.cleanup()

    def expect_rejected(self, fn, *args):
        """Assert fn(*args) raises SystemExit (argparse parser.error), quietly."""
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                fn(*args)

    # --- v2 infer source + CMake target -----------------------------------
    def test_infer_source_is_v2(self):
        src = (REPO / "src" / "infer.cpp").read_text()
        for marker in ("eval_probs", "load_meta", "Dataset", "create_model",
                       "MODEL_INTERFACE_JEV_V2", "infer_nll", "infer_acc"):
            self.assertIn(marker, src)
        for legacy in ("eval_batch", "num_seqs", "seq_mask", "model_cpu",
                       "action_names", "loss_action", "num_tokens_action"):
            self.assertNotIn(legacy, src)

    def test_cmake_builds_train_and_infer_cuda_only(self):
        cmake = (REPO / "CMakeLists.txt").read_text()
        self.assertIn("add_executable(train", cmake)
        self.assertIn("add_executable(infer", cmake)
        self.assertIn("target_link_libraries(infer", cmake)
        self.assertIn("add_library(model_impl STATIC src/model.cu)", cmake)
        self.assertIn("FATAL_ERROR", cmake)
        self.assertNotIn("model_cpu", cmake)

    # --- turn-8 active-code cleanup contracts (IC-9) -------------------------
    def test_train_cpp_requires_explicit_budget(self):
        src = (REPO / "src" / "train.cpp").read_text()
        self.assertNotRegex(src, r"time_budget_sec\s*=\s*300")   # no 300 s default
        self.assertIn("time_budget_set", src)                     # supply tracked
        self.assertIn("--time-budget is required", src)           # clear error
        self.assertIn("time_budget_sec <= 0", src)                # nonpositive rejected

    def test_model_h_v1_compat_removed(self):
        src = (REPO / "src" / "model.h").read_text()
        for legacy in ("loss_all", "loss_action", "num_tokens_all",
                       "num_tokens_action", "num_correct_action"):
            self.assertNotIn(legacy, src)
        self.assertNotRegex(src, r"\bnum_params\s*\(")            # method removed
        self.assertNotRegex(src, r"\b(?:float|int|double)\s+accuracy\b")  # v1 field
        self.assertNotIn("source compatibility", src)             # comment removed
        for kept in ("float nll", "float brier", "int num_examples",
                     "int num_params = 0"):                       # v2 semantics kept
            self.assertIn(kept, src)

    def test_model_cu_no_removed_api_refs(self):
        src = (REPO / "src" / "model.cu").read_text()
        self.assertNotRegex(src, r"\bnum_params\s*\(")
        for legacy in ("loss_all", "loss_action", "num_tokens_all",
                       "num_tokens_action", "num_correct_action"):
            self.assertNotIn(legacy, src)

    @unittest.skipUnless(shutil.which("g++"), "g++ not available")
    def test_train_parse_args_behavioral(self):
        """Compile a harness that includes src/train.cpp (main renamed) with a
        create_model() stub and run the parse_args contract for real — no GPU
        needed because the driver main is never called."""
        harness = r'''
#include <cstdio>
#include <string>
#include <vector>
#define main train_driver_main
#include "src/train.cpp"
#undef main
Model* create_model() { return nullptr; }  // stub; driver main is never called

static int failures = 0;
static void expect_throw(const char* name, std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    TrainArgs a;
    try {
        parse_args((int)argv.size(), argv.data(), a);
        std::printf("FAIL: %s did not throw\n", name);
        failures++;
    } catch (const std::exception& e) {
        std::printf("ok: %s threw: %s\n", name, e.what());
    }
}
static void expect_ok(const char* name, std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    TrainArgs a;
    try {
        parse_args((int)argv.size(), argv.data(), a);
    } catch (const std::exception& e) {
        std::printf("FAIL: %s threw unexpectedly: %s\n", name, e.what());
        failures++;
    }
}
int main() {
    expect_throw("missing --time-budget", {"train"});
    expect_throw("zero budget", {"train", "--time-budget", "0"});
    expect_throw("negative budget", {"train", "--time-budget", "-5"});
    expect_throw("unknown arg still rejected",
                 {"train", "--time-budget", "7200", "--bogus"});
    expect_ok("canonical", {"train", "--time-budget", "7200",
                            "--max-steps", "38400", "--seed", "42"});
    expect_ok("strict seq-len", {"train", "--time-budget", "7200",
                                 "--strict-seq-len"});
    expect_throw("strict seq-len value rejected",
                 {"train", "--time-budget", "7200", "--strict-seq-len", "true"});
    {
        std::vector<std::string> args = {"train", "--time-budget", "7200",
                                         "--max-steps", "200", "--seed", "42"};
        std::vector<char*> argv;
        for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        TrainArgs a;
        parse_args((int)argv.size(), argv.data(), a);
        if (a.time_budget_sec != 7200.0 || !a.time_budget_set ||
            a.max_steps != 200 || a.seed != 42 || a.strict_seq_len) {
            std::printf("FAIL: canonical values not stored correctly\n");
            failures++;
        } else {
            std::printf("ok: canonical values stored (budget=%.1f set=%d steps=%d seed=%llu)\n",
                        a.time_budget_sec, (int)a.time_budget_set, a.max_steps,
                        (unsigned long long)a.seed);
        }
    }
    {
        std::vector<std::string> args = {"train", "--time-budget", "7200",
                                         "--strict-seq-len"};
        std::vector<char*> argv;
        for (auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
        TrainArgs a;
        parse_args((int)argv.size(), argv.data(), a);
        if (!a.strict_seq_len) {
            std::printf("FAIL: --strict-seq-len was not stored\n");
            failures++;
        } else {
            std::printf("ok: --strict-seq-len stored true\n");
        }
    }
    {
        TrainArgs a;  // default-constructed: must NOT carry a 300 s default
        if (a.time_budget_sec == 300.0 || a.time_budget_set) {
            std::printf("FAIL: default TrainArgs still carries a budget default\n");
            failures++;
        } else {
            std::printf("ok: default TrainArgs has no budget default\n");
        }
    }
    if (failures == 0) std::printf("PARSE_CONTRACT_OK\n");
    return failures ? 1 : 0;
}
'''
        with tempfile.TemporaryDirectory() as td:
            cpp = Path(td) / "harness.cpp"
            cpp.write_text(harness)
            exe = Path(td) / "harness"
            comp = subprocess.run(
                ["g++", "-std=c++17", "-I", str(REPO), "-o", str(exe), str(cpp)],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True,
                                 timeout=60)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("PARSE_CONTRACT_OK", run.stdout)

    # --- runner file lists --------------------------------------------------
    def test_runner_file_lists_clean(self):
        for mod, attr in ((self.modal, "SEND_FILES"), (self.colab, "FILE_PATHS")):
            files = getattr(mod, attr)
            self.assertNotIn("src/model_cpu.cpp", files)
            for needed in ("CMakeLists.txt", "src/model.cu", "src/train.cpp",
                           "src/infer.cpp", "src/common.h", "src/option_roles.h",
                           "src/model.h"):
                self.assertIn(needed, files)

    def test_send_lists_cover_local_includes(self):
        """Packaging regression test (gem4-port wave blocker 932c5492/4d261181):
        every local #include reached from a shipped source must itself be in
        BOTH runner send lists, or the remote build fails with a missing
        header. Catches new-header omissions like src/param_init.h."""
        import re
        include_re = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
        for mod, attr in ((self.modal, "SEND_FILES"), (self.colab, "FILE_PATHS")):
            files = set(getattr(mod, attr))
            shipped_srcs = [f for f in files if f.endswith((".h", ".cu", ".cpp"))]
            self.assertTrue(shipped_srcs, f"{attr}: no shipped sources")
            seen = set()
            stack = list(shipped_srcs)
            while stack:
                rel = stack.pop()
                if rel in seen:
                    continue
                seen.add(rel)
                text = (REPO / rel).read_text()
                for inc in include_re.findall(text):
                    # Resolve relative to the including file's directory,
                    # then to the repo root (both patterns exist in src/).
                    cands = [str((Path(rel).parent / inc)), inc]
                    resolved = next((c for c in cands if (REPO / c).exists()), None)
                    if resolved is None:
                        continue  # system/SDK header, not shipped
                    self.assertIn(resolved, files,
                                 f"{attr}: {rel} includes {inc} -> {resolved} "
                                 f"which is NOT in the send list (remote build "
                                 f"would fail)")
                    stack.append(resolved)

    def test_colab_tarball_contains_file_paths(self):
        """Tarball-contents proof: colab make_tarball must pack every
        FILE_PATHS entry (and data/ when present) — the exact artifact the
        remote VM builds from."""
        import tarfile
        real_colab = load_module("colab_real_repo", REPO / "colab_run.py")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "repo.tar.gz"
            real_colab.make_tarball(str(dest))
            with tarfile.open(dest) as tar:
                names = set(tar.getnames())
            for rel in real_colab.FILE_PATHS:
                self.assertIn(rel, names,
                             f"colab tarball missing {rel} (remote build "
                             f"would fail)")
            data_dir = REPO / "data"
            if data_dir.is_dir():
                for f in sorted(data_dir.iterdir()):
                    if f.is_file():
                        self.assertIn(f"data/{f.name}", names)

    # --- modal CLI budget behavior ------------------------------------------
    def test_modal_bare_training_rejected(self):
        p = self.modal.build_parser()
        args = p.parse_args([])
        self.expect_rejected(self.modal.validate_args, p, args)

    def test_modal_build_only_infer_fetch_need_no_budget(self):
        p = self.modal.build_parser()
        for argv in (["--build-only"], ["--infer"],
                     ["--fetch-checkpoint", str(self.tmp / "ck.bin")]):
            args = p.parse_args(argv)
            self.modal.validate_args(p, args)  # must not raise

    def test_modal_canonical_training_args_pass(self):
        p = self.modal.build_parser()
        args = p.parse_args(["--time-budget", "7200", "--max-steps", "38400",
                             "--seed", "42"])
        self.modal.validate_args(p, args)
        cmd = self.modal.build_command(args)
        self.assertIn("./build/train", cmd)
        self.assertIn("--time-budget 7200", cmd)
        self.assertIn("--max-steps 38400", cmd)

    def test_modal_nonpositive_budget_rejected(self):
        p = self.modal.build_parser()
        for bad in ("0", "-5"):
            args = p.parse_args(["--time-budget", bad])
            self.expect_rejected(self.modal.validate_args, p, args)

    def test_modal_infer_command_is_v2(self):
        p = self.modal.build_parser()
        args = p.parse_args(["--infer", "--num-examples", "8"])
        self.modal.validate_args(p, args)
        # no local checkpoint in the temp REPO_ROOT -> volume fallback
        cmd = self.modal.build_command(args)
        self.assertIn("./build/infer", cmd)
        self.assertNotIn("./build/train", cmd)
        self.assertIn("--num-examples 8", cmd)
        self.assertIn("latest/checkpoint.bin", cmd)
        self.assertNotIn("eval_batch", cmd)
        # with a local checkpoint present -> shipped as checkpoint.bin
        (self.tmp / "checkpoint.bin").write_bytes(b"fake")
        cmd = self.modal.build_command(args)
        self.assertIn("--checkpoint checkpoint.bin", cmd)

    def test_modal_generated_script_compiles(self):
        p = self.modal.build_parser()
        args = p.parse_args(["--infer", "--num-examples", "4"])
        self.modal.validate_args(p, args)
        cmd = self.modal.build_command(args)
        src = self.modal.render_app_source(args, cmd, "testtag", False)
        compile(src, "generated_modal_app.py", "exec")  # raises on syntax error
        for placeholder in ("__SEND_FILES__", "__COMMAND__", "__CHECKPOINT_FILE__",
                            "__GPU__", "__RUN_TAG__", "__VOLUME_NAME__"):
            self.assertNotIn(placeholder, src)
        self.assertNotIn("model_cpu", src)

    # --- regression: checkpoint shipping must be infer-only (mode isolation) --
    def rendered_ckpt_rel(self, src):
        """Extract the substituted checkpoint-shipping assignment line."""
        for line in src.splitlines():
            if line.strip().startswith("ckpt_rel ="):
                return line.strip()
        self.fail("rendered app source has no ckpt_rel assignment")

    def render(self, argv):
        """Parse+validate fixture argv and render the app source (all modes)."""
        p = self.modal.build_parser()
        args = p.parse_args(argv)
        self.modal.validate_args(p, args)
        cmd = self.modal.build_command(args)
        src = self.modal.render_app_source(args, cmd, "testtag", False)
        compile(src, "generated_modal_app.py", "exec")  # every mode must compile
        return args, cmd, src

    def test_render_ships_checkpoint_only_for_infer(self):
        # Regression scenario: a local checkpoint.bin EXISTS in REPO_ROOT
        # (the 4.3MB file). Non-infer modes must still render no shipping.
        (self.tmp / "checkpoint.bin").write_bytes(b"fake-checkpoint")

        _args, cmd, src = self.render(["--build-only"])
        self.assertEqual(self.rendered_ckpt_rel(src), "ckpt_rel = None")
        self.assertNotIn("./build/train", cmd)
        self.assertNotIn("./build/infer", cmd)

        _args, cmd, src = self.render(["--time-budget", "7200",
                                       "--max-steps", "38400", "--seed", "42"])
        self.assertEqual(self.rendered_ckpt_rel(src), "ckpt_rel = None")
        self.assertIn("./build/train", cmd)
        self.assertIn("--time-budget 7200", cmd)

        # fetch mode never renders in main(), but a direct render must be safe
        p = self.modal.build_parser()
        args = p.parse_args(["--fetch-checkpoint", str(self.tmp / "dl.bin")])
        self.modal.validate_args(p, args)
        src = self.modal.render_app_source(args, "true", "testtag", False)
        compile(src, "generated_modal_app.py", "exec")
        self.assertEqual(self.rendered_ckpt_rel(src), "ckpt_rel = None")

        # infer WITH a local checkpoint: the shipping path is active
        _args, cmd, src = self.render(["--infer", "--num-examples", "4"])
        self.assertEqual(self.rendered_ckpt_rel(src), "ckpt_rel = 'checkpoint.bin'")
        self.assertIn("--checkpoint checkpoint.bin", cmd)
        self.assertIn("./build/infer", cmd)

    def test_render_infer_without_local_checkpoint_falls_back_to_volume(self):
        # No checkpoint.bin in the temp REPO_ROOT: infer must ship nothing and
        # the command must point at the volume's latest checkpoint instead.
        self.assertFalse((self.tmp / "checkpoint.bin").exists())
        _args, cmd, src = self.render(["--infer", "--num-examples", "4"])
        self.assertEqual(self.rendered_ckpt_rel(src), "ckpt_rel = None")
        self.assertIn("latest/checkpoint.bin", cmd)
        self.assertIn(self.modal.VOLUME_MOUNT, cmd)
        self.assertIn("./build/infer", cmd)

    # --- colab CLI behavior ---------------------------------------------------
    def test_colab_cpu_rejected(self):
        p = self.colab.build_parser()
        for gpu in ("cpu", "none", ""):
            args = p.parse_args(["--gpu", gpu, "--time-budget", "7200"])
            self.expect_rejected(self.colab.validate_args, p, args)

    def test_colab_budget_validation(self):
        p = self.colab.build_parser()
        args = p.parse_args(["--gpu", "T4"])  # bare training
        self.expect_rejected(self.colab.validate_args, p, args)
        args = p.parse_args(["--build-only"])  # no budget needed
        self.colab.validate_args(p, args)
        args = p.parse_args(["--gpu", "T4", "--time-budget", "7200",
                             "--max-steps", "38400"])
        self.colab.validate_args(p, args)
        cmd = self.colab.build_run_command(args)
        self.assertIn("--time-budget 7200", cmd)
        self.assertIn("--max-steps 38400", cmd)

    def test_colab_runner_template_compiles(self):
        src = self.colab.RUNNER_TEMPLATE.format(
            workdir="/content/x", tarball="/content/x.tar.gz", run_cmd="true")
        compile(src, "colab_runner.py", "exec")

    def test_ensure_session_rejects_cpu_before_any_cli_call(self):
        """Defense in depth: ensure_session itself must refuse cpu/none/empty
        BEFORE any status/create call, even when the session already exists
        (the old code checked status first, letting a direct caller bypass the
        refusal). Normal GPU behavior must be unchanged."""
        calls = []

        class _Resp:
            def __init__(self, returncode, stdout=""):
                self.returncode = returncode
                self.stdout = stdout
                self.stderr = ""

        original = self.colab.run_colab
        try:
            # mock: the session already exists (status returns 0)
            def fake_existing(auth, args, timeout=120):
                calls.append(list(args))
                return _Resp(0, "session exists")

            self.colab.run_colab = fake_existing
            with contextlib.redirect_stdout(io.StringIO()):
                for gpu in ("cpu", "none", ""):
                    with self.assertRaises(SystemExit):
                        self.colab.ensure_session("adc", "existing-session", gpu)
            # rejected before ANY status/create call reached the CLI
            self.assertEqual(calls, [])

            # normal GPU behavior unchanged: existing session -> False after
            # exactly one status call, no create call
            with contextlib.redirect_stdout(io.StringIO()):
                result = self.colab.ensure_session("adc", "existing-session", "T4")
            self.assertFalse(result)
            self.assertEqual(calls, [["status", "-s", "existing-session"]])

            # new GPU session: status (miss) then create with --gpu
            calls.clear()

            def fake_new(auth, args, timeout=120):
                calls.append(list(args))
                return _Resp(0 if args[0] == "new" else 1, "ok")

            self.colab.run_colab = fake_new
            with contextlib.redirect_stdout(io.StringIO()):
                result = self.colab.ensure_session("adc", "new-session", "T4")
            self.assertTrue(result)
            self.assertEqual(calls[0], ["status", "-s", "new-session"])
            self.assertEqual(calls[1], ["new", "-s", "new-session", "--gpu", "T4"])
        finally:
            self.colab.run_colab = original

    # --- pool CLI behavior (parse-only; no state writes) ----------------------
    def test_pool_submit_requires_budget(self):
        p = self.pool.build_parser()
        self.expect_rejected(p.parse_args,
                             ["submit", "--worktree", "/tmp/x", "--desc", "t"])
        args = p.parse_args(["submit", "--worktree", "/tmp/x", "--desc", "t",
                             "--time-budget", "7200",
                             "--extra", "--max-steps 38400 --seed 42"])
        self.assertEqual(args.time_budget, 7200.0)
        self.assertEqual(args.extra, "--max-steps 38400 --seed 42")

    def test_pool_import_and_parse_write_no_state(self):
        # setUp already imported the temp-copy module; a parse must not write
        # queue state either (dirs are created lazily inside command functions,
        # which these tests never call).
        p = self.pool.build_parser()
        p.parse_args(["submit", "--worktree", "/tmp/x", "--desc", "t",
                      "--time-budget", "7200"])
        for d in ("queue", "claimed", "done", "logs"):
            self.assertFalse((self.tmp / "pool" / d).exists(),
                             f"unexpected pool state dir created: {d}")

    def test_pool_status_displays_v2_metrics(self):
        self.pool.ensure_dirs()  # temp copy only
        done = self.tmp / "pool" / "done"
        (done / "abc12345.json").write_text(json.dumps({
            "id": "abc12345", "worker": "modal-1", "desc": "fixture",
            "commit": "deadbeef",
            "metrics": {"val_nll": 0.712889, "val_acc": 0.94, "num_steps": 38400},
        }))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.pool.cmd_status(None)
        out = buf.getvalue()
        self.assertIn("val_nll=0.712889", out)
        self.assertIn("val_acc=0.94", out)

    # --- scanner goal ----------------------------------------------------------
    def test_scanner_clean_on_main_tracked_path(self):
        proc = subprocess.run(
            [sys.executable, str(REPO / "tools" / "legacy_scan.py"),
             "--once", "--json", "--root", str(REPO)],
            capture_output=True, text=True, timeout=120)
        report = json.loads(proc.stdout)
        self.assertEqual(proc.returncode, 0,
                         f"scanner findings: {report['findings']}")
        self.assertEqual(report["findings"], [])
        self.assertTrue(report["clean"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
