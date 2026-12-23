#!/usr/bin/env python3
"""Focused tests for tools/legacy_scan.py, using temporary fixture trees.

Run from the repo root:
    python3 tools/test_legacy_scan.py
or:
    python3 -m unittest discover -s tools -p "test_legacy_scan.py"

Each test builds a small fixture tree in a temp directory (no git repo, so the
scanner uses walk mode) and asserts on exit codes and findings. Fixtures quote
legacy strings on purpose; this file is exempt from scanning as enforcement
machinery (docs/legacy-policy.md section 3).
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCANNER = Path(__file__).resolve().parent / "legacy_scan.py"

CLEAN_CMAKE = """\
cmake_minimum_required(VERSION 3.18)
project(fixture CXX)
include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "CUDA required; no CPU fallback")
endif()
enable_language(CUDA)
add_library(model_impl STATIC src/model.cu)
add_executable(train src/train.cpp)
target_link_libraries(train PRIVATE model_impl)
add_executable(infer src/infer.cpp)
target_link_libraries(infer PRIVATE model_impl)
"""

CLEAN_INFER = """\
// v2 inference driver
#include "common.h"
#include "model.h"
int main() {
    MetaInfo meta = load_meta("data");
    Dataset d; d.load("data", "val", meta.k_max);
    Model* m = create_model();
    m->eval_probs(nullptr, nullptr, nullptr, 1, 256, nullptr);
    return 0;
}
"""

CLEAN_COLAB = """\
import argparse
def validate_args(parser, args):
    if not args.gpu or args.gpu.strip().lower() in ("cpu", "none", ""):
        parser.error("CUDA is required: --gpu cpu is not supported")
"""

CLEAN_TRAIN = """\
// v2 training driver (IC-9: explicit budget required)
struct TrainArgs {
    double time_budget_sec = 0.0;  // no default
    bool time_budget_set = false;
};
void parse_args(TrainArgs& args) {
    if (!args.time_budget_set)
        throw std::runtime_error("--time-budget is required (no default)");
    if (args.time_budget_sec <= 0)
        throw std::runtime_error("--time-budget must be > 0");
}
"""

LEGACY_CMAKE = """\
cmake_minimum_required(VERSION 3.18)
project(fixture CXX)
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    add_library(model_impl STATIC src/model.cu)
else()
    message(STATUS "CUDA not found, building CPU reference implementation")
    add_library(model_impl STATIC src/model_cpu.cpp)
endif()
add_executable(train src/train.cpp)
target_link_libraries(train PRIVATE model_impl)
"""

CLEAN_README = """\
# fixture

Canonical protocol: every run uses --max-steps 38400 --time-budget 7200
(safety cap) with paired seeds. Plain CUDA/C++ only.
"""

CLEAN_PROGRAM = """\
# fixture program

Submit every experiment with --max-steps 38400 --time-budget 7200.
Status is one of keep, discard, crash, diagnostic, inconclusive.
"""


def write(root, rel, content):
    path = Path(root) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def run_scan(root, *args):
    return subprocess.run(
        [sys.executable, str(SCANNER), "--root", str(root), *args],
        capture_output=True, text=True, timeout=120,
    )


def findings_of(proc):
    """Parse the JSON report of a scan run."""
    return json.loads(proc.stdout)["findings"]


class LegacyScanFixtureTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def make_clean_tree(self):
        write(self.root, "README.md", CLEAN_README)
        write(self.root, "program.md", CLEAN_PROGRAM)
        write(self.root, "CMakeLists.txt", CLEAN_CMAKE)
        write(self.root, "src/model.cu", "// plain CUDA model\n")
        write(self.root, "src/train.cpp", CLEAN_TRAIN)
        write(self.root, "src/infer.cpp", CLEAN_INFER)
        write(self.root, "colab_run.py", CLEAN_COLAB)
        write(self.root, "modal_run.py", 'parser.add_argument("--time-budget", type=float, default=None)\n')

    def test_clean_tree_passes(self):
        self.make_clean_tree()
        proc = run_scan(self.root)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("OK: no legacy findings", proc.stdout)

    def test_clean_tree_passes_once_and_json(self):
        self.make_clean_tree()
        proc = run_scan(self.root, "--once", "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads(proc.stdout)
        self.assertTrue(report["clean"])
        self.assertEqual(report["findings"], [])
        self.assertEqual(report["mode"], "walk")

    def test_cmake_cpu_fallback_fails(self):
        self.make_clean_tree()
        write(self.root, "CMakeLists.txt", LEGACY_CMAKE)
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("legacy-model-ref", rules)
        self.assertIn("cpu-fallback-build", rules)
        self.assertIn("cmake-fail-clearly-missing", rules)

    def test_legacy_model_reference_fails(self):
        self.make_clean_tree()
        write(self.root, "src/old_note.txt", "see src/model_cpu.cpp for the CPU path\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        hits = [f for f in findings_of(proc) if f["rule"] == "legacy-model-ref"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["file"], "src/old_note.txt")
        self.assertEqual(hits[0]["line"], 1)

    def test_gridworld_v1_api_fails(self):
        self.make_clean_tree()
        write(self.root, "src/infer.cpp",
              "int num_seqs = 5;\nauto r = model->eval_batch(tokens, mask, lens, 1, len);\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        hits = [f for f in findings_of(proc) if f["rule"] == "gridworld-v1-api"]
        self.assertEqual(len(hits), 2)
        # v2 identifier eval_batches (plural) must NOT false-positive
        write(self.root, "src/train.cpp", "int eval_batches = 0;\n")
        proc = run_scan(self.root, "--json")
        hits = [f for f in findings_of(proc)
                if f["rule"] == "gridworld-v1-api" and f["file"] == "src/train.cpp"]
        self.assertEqual(hits, [])

    def test_dl_framework_fails(self):
        self.make_clean_tree()
        write(self.root, "src/foo.py", "import torch\nx = torch.zeros(3)\n")
        write(self.root, "prepare.py", "from tensorflow import keras\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        hits = [f for f in findings_of(proc) if f["rule"] == "dl-framework"]
        self.assertEqual({f["file"] for f in hits}, {"src/foo.py", "prepare.py"})

    def test_superseded_protocol_phrases_fail(self):
        self.make_clean_tree()
        write(self.root, "README.md",
              "The repo is mid-pivot. Trains for a fixed budget of 300\n"
              "seconds. results-jev.tsv starts with the header row only.\n"
              "Runners do not yet pass a --seed argument.\n"
              "Build config: uses CUDA when nvcc exists, else the CPU reference.\n"
              "Faster kernels fit more steps into the same 300 seconds.\n")
        write(self.root, "program.md",
              "A probe is in flight. Each run should take about 5 minutes.\n"
              "If a run exceeds 15 minutes total, kill it.\n"
              "Canonical: --max-steps 38400 --time-budget 7200.\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        hits = [f for f in findings_of(proc) if f["rule"] == "superseded-protocol"]
        readme_lines = {f["line"] for f in hits if f["file"] == "README.md"}
        program_lines = {f["line"] for f in hits if f["file"] == "program.md"}
        self.assertEqual(readme_lines, {1, 2, 3, 4, 5})
        self.assertEqual(program_lines, {1, 2})

    def test_historical_gridworld_mentions_are_allowed(self):
        # Historical prose in active docs is history, not legacy: the rules
        # target code/build/instructions, so these must not fire.
        self.make_clean_tree()
        write(self.root, "program.md",
              "Canonical: --max-steps 38400 --time-budget 7200.\n"
              "Status is one of keep, discard, crash, diagnostic, inconclusive.\n"
              "The old 300 s baseline (2387 steps) was under-trained at 0.76 epochs.\n"
              "The gridworld target is history; starting constants come from gridworld.\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)

    def test_canonical_markers_required(self):
        self.make_clean_tree()
        write(self.root, "README.md", "# fixture\n\nNo protocol stated here.\n")
        write(self.root, "program.md", "# fixture\n\nAlso no protocol.\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("canonical-steps-missing", rules)
        self.assertIn("canonical-cap-missing", rules)

    def test_stale_runner_default_fails(self):
        self.make_clean_tree()
        write(self.root, "modal_run.py",
              'parser.add_argument("--time-budget", type=float, default=300.0)\n')
        write(self.root, "pool/pool.py",
              's.add_argument("--time-budget", type=float, default=300.0)\n')
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        hits = [f for f in findings_of(proc) if f["rule"] == "stale-time-budget-default"]
        self.assertEqual({f["file"] for f in hits}, {"modal_run.py", "pool/pool.py"})

    def test_frozen_history_allowlisted(self):
        self.make_clean_tree()
        legacy_text = ("model_cpu.cpp eval_batch num_seqs seq_mask gridworld "
                       "mid-pivot 300 seconds import torch\n")
        write(self.root, "results.tsv", legacy_text)
        write(self.root, "results-jev.tsv", legacy_text)
        write(self.root, "docs/pivot-jev-style.md", legacy_text)
        write(self.root, "docs/reflections.md", legacy_text)
        write(self.root, "docs/interface-changes.md", legacy_text)
        write(self.root, "docs/research/scout-brief.md", legacy_text)
        write(self.root, "docs/archive/program-through-wave8.md", legacy_text)
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        report = json.loads(proc.stdout)
        self.assertGreaterEqual(report["allowlisted_skipped"], 7)

    def test_bf16_stage0_fixture_allowlist_is_exact_and_narrow(self):
        self.make_clean_tree()
        legacy_text = "model_cpu.cpp eval_batch num_seqs seq_mask\n"
        fixtures = (
            "tools/bf16_stage0/model_cpu_test.cpp",
            "tools/bf16_stage0/run_model_tests.py",
        )
        for relative in fixtures:
            write(self.root, relative, legacy_text)
        active = (
            "tools/bf16_stage0/active_copy.txt",
            "src/active_note.txt",
        )
        for relative in active:
            write(self.root, relative, legacy_text)
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 1, proc.stdout)
        hit_files = {f["file"] for f in findings_of(proc)}
        for relative in active:
            self.assertIn(relative, hit_files)
        for relative in fixtures:
            self.assertNotIn(relative, hit_files)
        for relative in active:
            os.remove(self.root / relative)
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)

    def test_adapter_provenance_literal_exception_is_exact_and_narrow(self):
        self.make_clean_tree()
        adapter = "tools/bf16_l4_envelope_adapter.py"
        allowed = '    "tools/bf16_stage0/model_cpu_test.cpp",\n'
        write(self.root, adapter, allowed)
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)

        other = "tools/other_adapter.py"
        write(self.root, other, allowed)
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertEqual({f["file"] for f in findings_of(proc)}, {other})
        os.remove(self.root / other)

        write(self.root, adapter, allowed + "model_cpu adjacent active line\n")
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 1, proc.stdout)
        hits = findings_of(proc)
        self.assertEqual([(f["file"], f["line"]) for f in hits], [(adapter, 2)])

        write(self.root, adapter, allowed.lstrip())
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 1, proc.stdout)
        hits = findings_of(proc)
        self.assertEqual([(f["file"], f["line"]) for f in hits], [(adapter, 1)])

    def test_archive_is_skipped_but_active_copy_fires(self):
        self.make_clean_tree()
        legacy_text = "model_cpu.cpp eval_batch num_seqs seq_mask\n"
        write(self.root, "docs/archive/old-program.md", legacy_text)
        write(self.root, "src/active_note.txt", legacy_text)
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 1, proc.stdout)
        hit_files = {f["file"] for f in findings_of(proc)}
        self.assertIn("src/active_note.txt", hit_files)
        self.assertNotIn("docs/archive/old-program.md", hit_files)
        os.remove(self.root / "src" / "active_note.txt")
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)

    def test_old_worktrees_and_runtime_state_excluded(self):
        self.make_clean_tree()
        legacy_text = "model_cpu.cpp eval_batch import torch\n"
        write(self.root, "m5-loop8/src/model_cpu.cpp", legacy_text)
        write(self.root, "m5-loop13b/src/infer.cpp", legacy_text)
        write(self.root, "worktrees/w1/src/model.cu", legacy_text)
        write(self.root, "reviews/verdicts.md", legacy_text)
        write(self.root, "swarm/roster.json", legacy_text)
        write(self.root, "pool/queue/job1.json", legacy_text)
        write(self.root, "pool/agent-census.json", legacy_text)
        write(self.root, "build/CMakeCache.txt", legacy_text)
        write(self.root, "data/meta.json", legacy_text)
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)

    def test_pool_hold_excluded_in_walk_mode(self):
        """pool/hold/ is runtime state (docs/legacy-policy.md section 2):
        a held job JSON containing a legacy pattern must be skipped in
        --all-files/walk mode, while the same pattern in an active file fires."""
        self.make_clean_tree()
        legacy_text = "model_cpu.cpp eval_batch num_seqs\n"
        write(self.root, "pool/hold/47a59ea4.json",
              json.dumps({"id": "47a59ea4", "desc": legacy_text,
                          "extra": "--max-steps 38400"}))
        write(self.root, "pool/hold/50c032e7.json", legacy_text)
        # same pattern in an active file must still fire
        write(self.root, "src/active_note.txt", legacy_text)
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 1)
        hit_files = {f["file"] for f in findings_of(proc)}
        self.assertIn("src/active_note.txt", hit_files)
        self.assertNotIn("pool/hold/47a59ea4.json", hit_files)
        self.assertNotIn("pool/hold/50c032e7.json", hit_files)
        # held JSONs alone (active file removed) keep the scan clean
        os.remove(self.root / "src" / "active_note.txt")
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        report = json.loads(proc.stdout)
        self.assertEqual(report["mode"], "walk")

    def test_root_results_and_pool_daemon_wildcards_walk_mode(self):
        """Root results*.tsv and pool/daemon.* are frozen/runtime state in walk
        mode (with and without --all-files); nested src/results-*.tsv and
        ordinary active files still fire."""
        self.make_clean_tree()
        legacy_text = "model_cpu.cpp eval_batch num_seqs seq_mask\n"
        write(self.root, "results-archive.tsv", legacy_text)   # root wildcard
        write(self.root, "results.tsv", legacy_text)           # exact allowlist
        write(self.root, "pool/daemon.lock", legacy_text)      # daemon.* wildcard
        write(self.root, "pool/daemon.pid", legacy_text)       # exact name
        write(self.root, "src/results-archive.tsv", legacy_text)  # nested = ACTIVE
        write(self.root, "src/ordinary.txt", legacy_text)         # ordinary active
        for extra in ([], ["--all-files"]):
            proc = run_scan(self.root, *extra, "--json")
            self.assertEqual(proc.returncode, 1, proc.stdout)
            hit_files = {f["file"] for f in findings_of(proc)}
            self.assertIn("src/results-archive.tsv", hit_files)
            self.assertIn("src/ordinary.txt", hit_files)
            for skipped in ("results-archive.tsv", "results.tsv",
                            "pool/daemon.lock", "pool/daemon.pid"):
                self.assertNotIn(skipped, hit_files)
        # only the wildcard files left -> both walk variants clean
        os.remove(self.root / "src" / "results-archive.tsv")
        os.remove(self.root / "src" / "ordinary.txt")
        for extra in ([], ["--all-files"]):
            proc = run_scan(self.root, *extra, "--json")
            self.assertEqual(proc.returncode, 0, proc.stdout)

    def test_tracked_mode_wildcards_via_git_ls_files(self):
        """Tracked mode (git ls-files path) applies the same shared wildcards:
        even force-added root results-archive.tsv / pool/daemon.lock are
        skipped, while nested src/results-archive.tsv still fires."""
        self.make_clean_tree()
        legacy_text = "model_cpu.cpp eval_batch\n"
        write(self.root, "results-archive.tsv", legacy_text)
        write(self.root, "pool/daemon.lock", legacy_text)
        write(self.root, "src/results-archive.tsv", legacy_text)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "add", "-A"], cwd=self.root, check=True)
        proc = run_scan(self.root, "--json")  # .git present, no --all-files
        report = json.loads(proc.stdout)
        self.assertEqual(report["mode"], "tracked")
        self.assertEqual(proc.returncode, 1, proc.stdout)
        hit_files = {f["file"] for f in report["findings"]}
        self.assertIn("src/results-archive.tsv", hit_files)
        self.assertNotIn("results-archive.tsv", hit_files)
        self.assertNotIn("pool/daemon.lock", hit_files)

    def test_enforcement_machinery_exempt(self):
        self.make_clean_tree()
        # The scanner and policy must be allowed to quote legacy patterns.
        write(self.root, "tools/legacy_scan.py", "PATTERN = r'model_cpu'\n")
        write(self.root, "tools/test_legacy_scan.py", "legacy = 'eval_batch'\n")
        write(self.root, "docs/legacy-policy.md", "LEGACY includes model_cpu.cpp\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)

    def test_binary_files_skipped(self):
        self.make_clean_tree()
        blob = Path(self.root) / "checkpoint.bin"
        blob.write_bytes(b"\x00\x01model_cpu\x00eval_batch" * 100)
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)

    def test_scan_is_read_only(self):
        self.make_clean_tree()
        write(self.root, "src/legacy.txt", "model_cpu.cpp\n")
        before = {}
        for path in sorted(self.root.rglob("*")):
            if path.is_file():
                st = path.stat()
                before[str(path)] = (path.read_bytes(), st.st_mtime_ns)
        proc = run_scan(self.root)
        self.assertEqual(proc.returncode, 1)  # finding present, still read-only
        after = {}
        for path in sorted(self.root.rglob("*")):
            if path.is_file():
                st = path.stat()
                after[str(path)] = (path.read_bytes(), st.st_mtime_ns)
        self.assertEqual(before, after)

    def test_missing_root_is_error(self):
        proc = run_scan(self.root / "does-not-exist")
        self.assertEqual(proc.returncode, 2)

    def test_list_files_debug(self):
        self.make_clean_tree()
        write(self.root, "results.tsv", "frozen\n")
        proc = run_scan(self.root, "--list-files")
        self.assertEqual(proc.returncode, 0)
        listed = proc.stdout.split()
        self.assertIn("README.md", listed)
        self.assertNotIn("results.tsv", listed)

    def test_cmake_infer_target_required(self):
        self.make_clean_tree()
        write(self.root, "CMakeLists.txt", CLEAN_CMAKE.replace(
            "add_executable(infer src/infer.cpp)\n", ""))
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("cmake-infer-missing", rules)

    def test_infer_v2_interface_required(self):
        self.make_clean_tree()
        write(self.root, "src/infer.cpp", "// driver without the v2 entry point\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("infer-v2-interface-missing", rules)
        # v1 entry points in infer.cpp are flagged by gridworld-v1-api too
        write(self.root, "src/infer.cpp",
              "auto r = model->eval_batch(tokens, mask, lens, 1, len);\n")
        proc = run_scan(self.root, "--json")
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("infer-v2-interface-missing", rules)
        self.assertIn("gridworld-v1-api", rules)

    def test_colab_cuda_required_message_required(self):
        self.make_clean_tree()
        write(self.root, "colab_run.py", "import argparse\n# no GPU validation\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("colab-cuda-required-missing", rules)

    def test_cpu_fallback_doc_flagged_in_runners(self):
        self.make_clean_tree()
        write(self.root, "modal_run.py",
              "# On CPU runtimes cmake falls back to the CPU reference model\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        hits = [f for f in findings_of(proc) if f["rule"] == "cpu-fallback-doc"]
        self.assertEqual([f["file"] for f in hits], ["modal_run.py"])
        # the same phrase in an allowlisted history doc is not flagged
        write(self.root, "docs/reflections.md", "old note: CPU reference model\n")
        proc = run_scan(self.root, "--json")
        hits = [f for f in findings_of(proc) if f["rule"] == "cpu-fallback-doc"]
        self.assertEqual([f["file"] for f in hits], ["modal_run.py"])

    def test_program_status_set_required(self):
        self.make_clean_tree()
        # full set on the status line -> clean
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        # missing inconclusive -> finding
        write(self.root, "program.md",
              "# fixture\n\nSubmit with --max-steps 38400 --time-budget 7200.\n"
              "Status is one of keep, discard, crash, diagnostic.\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("program-status-set-incomplete", rules)
        # a wrapped list still satisfies the rule (bounded window crosses \n)
        write(self.root, "program.md",
              "# fixture\n\nSubmit with --max-steps 38400 --time-budget 7200.\n"
              "Status is one of keep, discard, crash,\n"
              "   diagnostic, inconclusive.\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        # a distant 'inconclusive' (>160 chars from the status line) must NOT
        # satisfy the rule
        write(self.root, "program.md",
              "# fixture\n\nSubmit with --max-steps 38400 --time-budget 7200.\n"
              "Status is one of keep, discard, crash, diagnostic.\n"
              + "x" * 200 + " inconclusive\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("program-status-set-incomplete", rules)

    def test_train_budget_rules(self):
        self.make_clean_tree()
        # 300 s default reintroduced -> finding
        write(self.root, "src/train.cpp",
              "struct TrainArgs { double time_budget_sec = 300.0;"
              " bool time_budget_set = false; };\n")
        proc = run_scan(self.root, "--json")
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("train-time-budget-default", rules)
        # explicit-budget tracking removed -> presence finding
        write(self.root, "src/train.cpp",
              "struct TrainArgs { double time_budget_sec = 0.0; };\n")
        proc = run_scan(self.root, "--json")
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("train-budget-validation-missing", rules)
        self.assertNotIn("train-time-budget-default", rules)
        # clean version -> no train rules fire
        write(self.root, "src/train.cpp", CLEAN_TRAIN)
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)

    def test_v1_compat_api_rule(self):
        self.make_clean_tree()
        # v1 BatchResult field reintroduced -> finding
        write(self.root, "src/model.h",
              "struct BatchResult { float loss_all = 0.0f; float nll = 0.0f; };\n")
        proc = run_scan(self.root, "--json")
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("v1-compat-api-reintroduced", rules)
        # v1 num_params() method reintroduced -> finding
        write(self.root, "src/model.h",
              "struct ModelConfig { int num_params() const { return 0; } };\n")
        proc = run_scan(self.root, "--json")
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("v1-compat-api-reintroduced", rules)
        # member-style accuracy field -> finding
        write(self.root, "src/model.h",
              "struct BatchResult { float accuracy = 0.0f; float nll = 0.0f; };\n")
        proc = run_scan(self.root, "--json")
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertIn("v1-compat-api-reintroduced", rules)
        # prose use of the word 'accuracy' must NOT fire (member patterns only)
        write(self.root, "src/model.h", "// clean v2 header\n")
        write(self.root, "src/infer.cpp",
              CLEAN_INFER + "// aggregate soft-target NLL and argmax accuracy.\n")
        proc = run_scan(self.root, "--json")
        rules = {f["rule"] for f in findings_of(proc)}
        self.assertNotIn("v1-compat-api-reintroduced", rules)

    def test_docs_data_scanned_root_data_excluded(self):
        """Manager disposition option (c): the walk-mode 'data' directory
        exclusion is narrowed to the repository-root dataset dir only.
        (a) docs/data/ citation URLs (tensorflow.org, github.com/tensorflow,
        github-hosted torch URLs) produce zero findings; (b) a real framework
        reference inside docs/data/ IS found; (c) root data/ stays excluded."""
        self.make_clean_tree()
        legacy_text = "model_cpu.cpp eval_batch import torch\n"
        # (c) root dataset dir: excluded even with legacy patterns inside
        write(self.root, "data/meta.json", legacy_text)
        write(self.root, "data/shard-0.txt", legacy_text)
        # (a) citation URLs in the real files' shapes -> zero findings
        write(self.root, "docs/data/pipeline-v2-design.md",
              "7 attributes (https://www.tensorflow.org/datasets/catalog/civil_comments ;\n"
              "https://github.com/tensorflow/datasets/blob/master/docs/catalog/civil_comments.md ;\n"
              "mirror at https://github.com/torch/torch.github.io\n")
        write(self.root, "docs/evals/harness-design.md",
              "| Civil Comments | https://huggingface.co/datasets/google/civil_comments"
              " · https://www.tensorflow.org/datasets/catalog/civil_comments |\n")
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        # docs/data/ really is scanned now (not silently pruned): list-files
        proc = run_scan(self.root, "--all-files", "--list-files")
        listed = proc.stdout.split()
        self.assertIn("docs/data/pipeline-v2-design.md", listed)
        self.assertIn("docs/evals/harness-design.md", listed)
        self.assertNotIn("data/meta.json", listed)
        self.assertNotIn("data/shard-0.txt", listed)
        # (b) a real framework reference inside docs/data/ IS found
        write(self.root, "docs/data/real-ref.md",
              "import torch\nx = torch.nn.Module()\n")
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 1)
        findings = findings_of(proc)
        hits = [f for f in findings if f["rule"] == "dl-framework"]
        self.assertEqual({f["file"] for f in hits}, {"docs/data/real-ref.md"})
        self.assertEqual(len(hits), 2)
        # root data/ contributes no findings despite its legacy content
        self.assertNotIn("data/meta.json", {f["file"] for f in findings})
        self.assertNotIn("data/shard-0.txt", {f["file"] for f in findings})

    def test_dl_framework_url_contexts_ignored(self):
        """dl-framework ignores matches inside http(s):// and www. URL spans
        (citation links), while real framework references in prose/code —
        including on the same line as a URL — still fire, in both walk and
        tracked enumeration modes."""
        self.make_clean_tree()
        # (d) plain non-URL references still fire (all pattern alternatives)
        write(self.root, "notes.md",
              "old baseline used torch.nn.Module\n"
              "tf = tensorflow.constant(5)\n"
              "import jax\n"
              "jnp = jax.numpy\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        hits = [f for f in findings_of(proc) if f["rule"] == "dl-framework"]
        self.assertEqual(len(hits), 4)
        self.assertEqual({f["file"] for f in hits}, {"notes.md"})
        # URL-only line (https and bare www) -> ignored
        write(self.root, "notes.md",
              "catalog: https://www.tensorflow.org/datasets and www.torch.ch/docs\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        # real reference AFTER a URL on the same line still fires
        write(self.root, "notes.md",
              "see https://www.tensorflow.org/docs then use torch.nn.Module\n")
        proc = run_scan(self.root, "--json")
        hits = [f for f in findings_of(proc) if f["rule"] == "dl-framework"]
        self.assertEqual(len(hits), 1)
        self.assertIn("torch.", hits[0]["match"])
        # real reference BEFORE a URL still fires; the in-URL match is ignored
        write(self.root, "notes.md",
              "torch.nn.Module documented at https://example.com/torch.nn\n")
        proc = run_scan(self.root, "--json")
        hits = [f for f in findings_of(proc) if f["rule"] == "dl-framework"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["match"], "torch.")
        # same semantics in tracked mode (git ls-files enumeration)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        subprocess.run(["git", "add", "-A"], cwd=self.root, check=True)
        proc = run_scan(self.root, "--json")
        report = json.loads(proc.stdout)
        self.assertEqual(report["mode"], "tracked")
        hits = [f for f in report["findings"] if f["rule"] == "dl-framework"]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["match"], "torch.")

    def test_cache_dirs_excluded_cached_torch_ignored(self):
        """Manager disposition option (a): runtime download/cache directories
        named .cache are pruned from walk scans wherever nested. Cached
        third-party torch code is ignored, while the SAME real framework
        reference in evals/phase0 source OUTSIDE .cache still fires (PyTorch
        is not authorized in project source; evals/phase0 is not allowlisted
        as a whole)."""
        self.make_clean_tree()
        torch_code = "import torch\nx = torch.nn.Module()\n"
        sha = "0123456789abcdef0123456789abcdef01234567"
        # cached copies: root-level and nested hash-named download cache
        write(self.root, ".cache/downloaded/predict_letters.py", torch_code)
        write(self.root, f"evals/phase0/.cache/{sha}/predict_letters.py", torch_code)
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        proc = run_scan(self.root, "--all-files", "--list-files")
        listed = proc.stdout.split()
        self.assertNotIn(".cache/downloaded/predict_letters.py", listed)
        self.assertNotIn(f"evals/phase0/.cache/{sha}/predict_letters.py", listed)
        # the same real reference in phase0 source OUTSIDE .cache still fires
        write(self.root, "evals/phase0/predict_letters.py", torch_code)
        proc = run_scan(self.root, "--all-files", "--json")
        self.assertEqual(proc.returncode, 1)
        hits = [f for f in findings_of(proc) if f["rule"] == "dl-framework"]
        self.assertEqual({f["file"] for f in hits},
                         {"evals/phase0/predict_letters.py"})
        self.assertEqual(len(hits), 2)

    def test_merge_conflict_markers_fire(self):
        """All three conflict-marker types fire in project docs and source:
        line-start seven-< / seven-> (followed by a space) and an exact
        seven-= line. Marker strings are constructed dynamically so this test
        file never contains a literal marker (it is also machinery-exempt)."""
        self.make_clean_tree()
        LT, GT, EQ = "<" * 7, ">" * 7, "=" * 7
        write(self.root, "docs/conflicted.md",
              "# doc\n" + LT + " HEAD\nours\n" + EQ + "\ntheirs\n"
              + GT + " feature-x\n")
        write(self.root, "src/conflicted.c",
              "int a;\n" + LT + " HEAD\n" + EQ + "\n" + GT + " other\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 1)
        hits = [f for f in findings_of(proc)
                if f["rule"] == "merge-conflict-marker"]
        by_file = {}
        for h in hits:
            by_file.setdefault(h["file"], []).append(h["line"])
        self.assertEqual(by_file.get("docs/conflicted.md"), [2, 4, 6])
        self.assertEqual(by_file.get("src/conflicted.c"), [2, 3, 4])
        self.assertEqual(len(hits), 6)

    def test_merge_conflict_marker_clean_controls(self):
        """Clean documentation control: markers must be line-start (or an
        exact seven-= line) — mid-line mentions, shorter/longer equals runs,
        and equals runs with trailing text must NOT fire."""
        self.make_clean_tree()
        LT, GT, EQ = "<" * 7, ">" * 7, "=" * 7
        write(self.root, "docs/clean.md",
              "# Title\n"
              + "=" * 3 + "\n"          # short markdown underline
              + "=" * 6 + "\n"          # six equals: not the exact marker
              + "=" * 8 + "\n"          # eight equals: not exact either
              + "text with " + LT + " inline and " + GT + " inline\n"
              + "label: " + EQ + " trailing text\n"
              + "normal prose\n")
        proc = run_scan(self.root, "--json")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        hits = [f for f in findings_of(proc)
                if f["rule"] == "merge-conflict-marker"]
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
