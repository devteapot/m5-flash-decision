#!/usr/bin/env python3
"""Real-path attack tests for the stage2 init-from guard (seat pod-stage2-prep).

Lead ruling 2026-12-28 (lead-entry-denied-20261228.md, blockers D1-D4)
requires mutation/quarantine/forgery tests THROUGH THE REAL pool/runner path.
These tests drive the actual gate functions — pool/pool.py submit,
colab_run.py validate_args + RUNNER_TEMPLATE, modal_run.py
render_app_source/build_command, tools/nl1_fullcorpus_stage_run.py
_validate_args, tools/stage2_lineage.py gates — with attack inputs and
assert fail-closed rejection, plus positive controls.

No GPU, no provider contact, no real queue writes (pool state dirs are
monkeypatched to a temp dir), no OD rows. Forensic artifacts are generated
fresh in temp dirs and deleted; the reviewer's attack/ files are never read.

Run from the repo root: python3 tools/test_stage2_entry_guard.py
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO))

import stage2_init_guard as guard  # noqa: E402
import stage2_lineage as lin  # noqa: E402
import pool.pool as pool  # noqa: E402
import colab_run  # noqa: E402
import modal_run  # noqa: E402
import tools.nl1_fullcorpus_stage_run as stage_run  # noqa: E402

HEX64 = "a" * 64
QUAR = lin.QUARANTINED_PATH
VERIFIED_NL1 = lin.VERIFIED_STAGE1["nl1"]["checkpoint"]


def make_allowlist(root: Path, entries: list[dict], entry_go: bool = True,
                   denied: list[str] | None = None) -> None:
    (root / guard.ALLOWLIST_REL).write_text(json.dumps(
        {"schema": guard.ALLOWLIST_SCHEMA, "entry_go": entry_go,
         "entries": entries, "denied_sha256": denied or []}, indent=1))


def entry_for(path: Path, sha: str | None = None) -> dict:
    return {"path": str(path), "sha256": sha or guard.sha256_file(str(path)),
            "role": "test", "arm": "nl1"}


class TestGuardUnit(unittest.TestCase):
    def test_extract_none_when_absent(self):
        self.assertIsNone(guard.extract_init_from("--max-steps 100 --seed 1"))
        self.assertIsNone(guard.extract_init_from(""))

    def test_extract_nested_train_args(self):
        extra = ("--lm-full-corpus-stage /pack --train-args "
                 "'--lm-mode 1 --init-from /tmp/x.bin --init-from-sha256 " + HEX64 + "'")
        info = guard.extract_init_from(extra)
        self.assertEqual(info["path"], "/tmp/x.bin")
        self.assertEqual(info["sha_flag"], HEX64)

    def test_extract_duplicate_rejected(self):
        with self.assertRaises(guard.InitGuardError):
            guard.extract_init_from("--init-from /a --init-from /b")

    def test_rewrite_remote(self):
        out = guard.rewrite_init_args_for_remote(
            "--lm-mode 1 --init-from /private/x.bin", HEX64)
        tokens = shlex.split(out)
        self.assertIn("init.bin", tokens)
        self.assertNotIn("/private/x.bin", tokens)
        i = tokens.index("--init-from-sha256")
        self.assertEqual(tokens[i + 1], HEX64)
        # idempotent: existing sha flag preserved
        out2 = guard.rewrite_init_args_for_remote(out, HEX64)
        self.assertEqual(shlex.split(out2).count("--init-from-sha256"), 1)

    def test_allowlist_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(guard.InitGuardError):
                guard.load_allowlist(str(root))  # missing file
            (root / guard.ALLOWLIST_REL).write_text("{not json")
            with self.assertRaises(guard.InitGuardError):
                guard.load_allowlist(str(root))
            (root / guard.ALLOWLIST_REL).write_text(json.dumps({"schema": "wrong"}))
            with self.assertRaises(guard.InitGuardError):
                guard.load_allowlist(str(root))
            make_allowlist(root, [{"path": "/x", "sha256": "zz"}])
            with self.assertRaises(guard.InitGuardError):
                guard.load_allowlist(str(root))  # bad sha format

    def test_shipped_allowlist_denies_everything(self):
        """Shipped state (T1/T2/T3): per lead direction the allowlist keeps
        ZERO entries (empty allowlist / deny-all stays) — every --init-from
        submit is rejected at the pin-match step; quarantined/forensic files
        hit the always-on code-bound denylist first (T1/T2). Pins remain
        repo-tracked in code (lineage/guard/option_roles) for T5/T9."""
        doc = guard.load_allowlist(str(REPO))
        self.assertEqual(doc["entries"], [])
        self.assertFalse(doc.get("entry_go", False))
        self.assertIn(lin.QUARANTINED_SHA256, guard.DENIED_SHA256)
        # T1: quarantined init -> code-bound denylist rejection
        q_sha = guard.sha256_file(str(QUAR))
        with self.assertRaises(guard.InitGuardError) as cm:
            guard.check_init_submit(
                str(REPO), f"--init-from {QUAR} --init-from-sha256 {q_sha}")
        self.assertIn("denylisted", str(cm.exception))
        # T3 shipped semantics: verified pins rejected (empty allowlist =
        # deny-all); the mechanism-level positive control below proves no
        # false positives in pin matching.
        v_sha = guard.sha256_file(str(VERIFIED_NL1))
        with self.assertRaises(guard.InitGuardError) as cm:
            guard.check_init_submit(
                str(REPO),
                f"--init-from {VERIFIED_NL1} --init-from-sha256 {v_sha}")
        self.assertIn("not in allowlist", str(cm.exception))
        strip = lin.STRIPPED_INIT["nl1"]["path"]
        s_sha = guard.sha256_file(str(strip))
        with self.assertRaises(guard.InitGuardError) as cm:
            guard.check_init_submit(
                str(REPO), f"--init-from {strip} --init-from-sha256 {s_sha}")
        self.assertIn("not in allowlist", str(cm.exception))

    def test_t3_mechanism_verified_pins_pass_under_go(self):
        """T3 positive control at mechanism level: with entry_go=true (a
        future lead-GO state), the REAL verified source and stripped pins
        pass the guard — no false positives in pin matching."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            strip = lin.STRIPPED_INIT["nl1"]["path"]
            v_sha = guard.sha256_file(str(VERIFIED_NL1))
            s_sha = guard.sha256_file(str(strip))
            make_allowlist(root, [entry_for(VERIFIED_NL1), entry_for(strip)],
                           entry_go=True)
            e1 = guard.check_init_submit(
                str(root),
                f"--init-from {VERIFIED_NL1} --init-from-sha256 {v_sha}")
            self.assertEqual(e1["sha256"], v_sha)
            e2 = guard.check_init_submit(
                str(root), f"--init-from {strip} --init-from-sha256 {s_sha}")
            self.assertEqual(e2["sha256"], s_sha)

    def test_r1_clean_tree_check_blocks_tampered_allowlist(self):
        """R1 (reviewer residual): the allowlist is read from the submitting
        worktree; a modified-vs-HEAD or untracked allowlist is now REJECTED
        (tamper-blocked, not just visible in git status). Non-git fixture
        roots skip the check (isolated-fixture semantics preserved)."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            init = root / "init.bin"
            init.write_bytes(b"honest")
            os.chmod(init, 0o600)
            sha = guard.sha256_file(str(init))
            argv = f"--init-from {init} --init-from-sha256 {sha}"
            # non-git root: clean-tree check skipped, mechanism passes
            make_allowlist(root, [entry_for(init)], entry_go=True)
            self.assertEqual(guard.check_init_submit(str(root), argv)["sha256"], sha)
            # git-ify + commit -> still passes
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t",
                            "-c", "user.name=t", "commit", "-qm", "init"], check=True)
            self.assertEqual(guard.check_init_submit(str(root), argv)["sha256"], sha)
            # tamper: modify the allowlist without committing -> REJECTED
            with open(root / guard.ALLOWLIST_REL, "a") as f:
                f.write(" ")
            with self.assertRaises(guard.InitGuardError) as cm:
                guard.check_init_submit(str(root), argv)
            self.assertIn("modified vs HEAD", str(cm.exception))
        # untracked allowlist inside a git repo -> also rejected (fail closed)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            init = root / "init.bin"
            init.write_bytes(b"honest")
            os.chmod(init, 0o600)
            sha = guard.sha256_file(str(init))
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            make_allowlist(root, [entry_for(init)], entry_go=True)  # never committed
            with self.assertRaises(guard.InitGuardError) as cm:
                guard.check_init_submit(
                    str(root), f"--init-from {init} --init-from-sha256 {sha}")
            self.assertIn("modified vs HEAD", str(cm.exception))

    def test_denylist_belt_forged_allowlist_cannot_authorize(self):
        """A fully forged allowlist (entry_go=true, self-consistent entry for
        the quarantined path, empty denied field) still cannot authorize a
        denylisted file: the code-bound DENIED_SHA256 rejects it at the
        guard, and the decode choke point (src/option_roles.h) rejects it at
        load time — defense in depth at both layers."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q_sha = guard.sha256_file(str(QUAR))
            make_allowlist(root, [{"path": str(QUAR), "sha256": q_sha,
                                   "role": "forged", "arm": "nl1"}],
                           entry_go=True)
            with self.assertRaises(guard.InitGuardError) as cm:
                guard.check_init_submit(
                    str(root), f"--init-from {QUAR} --init-from-sha256 {q_sha}")
            self.assertIn("denylisted", str(cm.exception))

    def test_check_honest_and_attacks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            init = root / "init.bin"
            init.write_bytes(b"deterministic-test-bytes")
            os.chmod(init, 0o600)
            sha = guard.sha256_file(str(init))
            # no allowlist file -> rejected
            with self.assertRaises(guard.InitGuardError):
                guard.check_init_submit(str(root),
                                        f"--init-from {init} --init-from-sha256 {sha}")
            # empty allowlist -> rejected
            make_allowlist(root, [])
            with self.assertRaises(guard.InitGuardError):
                guard.check_init_submit(str(root),
                                        f"--init-from {init} --init-from-sha256 {sha}")
            # honest entry -> passes
            make_allowlist(root, [entry_for(init)])
            entry = guard.check_init_submit(
                str(root), f"--init-from {init} --init-from-sha256 {sha}")
            self.assertEqual(entry["sha256"], sha)
            # missing sha flag -> rejected
            with self.assertRaises(guard.InitGuardError):
                guard.check_init_submit(str(root), f"--init-from {init}")
            # wrong flag -> rejected
            with self.assertRaises(guard.InitGuardError):
                guard.check_init_submit(
                    str(root), f"--init-from {init} --init-from-sha256 {HEX64}")
            # mutated content under the allowlisted path -> rejected
            init.write_bytes(b"mutated")
            os.chmod(init, 0o600)
            with self.assertRaises(guard.InitGuardError):
                guard.check_init_submit(
                    str(root), f"--init-from {init} --init-from-sha256 {sha}")
            # wrong mode -> rejected
            init.write_bytes(b"deterministic-test-bytes")
            os.chmod(init, 0o644)
            with self.assertRaises(guard.InitGuardError):
                guard.check_init_submit(
                    str(root), f"--init-from {init} --init-from-sha256 {sha}")
            # quarantined path even with a forged self-consistent allowlist
            # entry (entry_go=true, no denied field) -> the code-bound
            # denylist rejects at the guard itself (previously the guard was
            # mechanism-only and accepted it, leaving only the lineage gates
            # as backstop); the lineage backstop still rejects independently:
            os.chmod(init, 0o600)
            q_sha = guard.sha256_file(str(QUAR))
            make_allowlist(root, [{"path": str(QUAR), "sha256": q_sha,
                                   "role": "forged", "arm": "nl1"}],
                           entry_go=True)
            with self.assertRaises(guard.InitGuardError) as cm:
                guard.check_init_submit(
                    str(root), f"--init-from {QUAR} --init-from-sha256 {q_sha}")
            self.assertIn("denylisted", str(cm.exception))
            with self.assertRaises(lin.LineageError):
                lin.gate_source_file(QUAR)  # lineage backstop still rejects


class TestPoolSubmitRealPath(unittest.TestCase):
    """Drive the REAL pool.submit with monkeypatched queue state."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # Patch only the queue state dirs; POOL_DIR stays real so the
        # submit-time guard import (POOL_DIR/../tools) still resolves.
        self.saved = {k: getattr(pool, k) for k in
                      ("QUEUE", "CLAIMED", "DONE", "LOGS")}
        pool.QUEUE = str(self.root / "poolstate" / "queue")
        pool.CLAIMED = str(self.root / "poolstate" / "claimed")
        pool.DONE = str(self.root / "poolstate" / "done")
        pool.LOGS = str(self.root / "poolstate" / "logs")
        self.wt = self.root / "wt"
        self.wt.mkdir()

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(pool, k, v)
        self.tmp.cleanup()

    def _args(self, extra: str):
        return types.SimpleNamespace(
            worktree=str(self.wt), provider="colab", gpu="T4",
            time_budget=100.0, extra=extra, desc="test")

    def test_default_submit_unchanged(self):
        pool.submit(self._args("--max-steps 50 --seed 1"))
        queued = list((self.root / "poolstate" / "queue").glob("*.json"))
        self.assertEqual(len(queued), 1)
        job = json.loads(queued[0].read_text())
        self.assertEqual(job["init_guard"], "no-init-from")

    def test_quarantined_init_rejected(self):
        q_sha = guard.sha256_file(str(QUAR))
        with self.assertRaises(SystemExit):
            pool.submit(self._args(
                f"--train-args '--init-from {QUAR} --init-from-sha256 {q_sha}'"))
        self.assertEqual(list((self.root / "poolstate" / "queue").glob("*.json")), [])

    def test_verified_source_without_allowlist_rejected(self):
        sha = guard.sha256_file(str(VERIFIED_NL1))
        with self.assertRaises(SystemExit):
            pool.submit(self._args(
                f"--train-args '--init-from {VERIFIED_NL1} "
                f"--init-from-sha256 {sha}'"))
        self.assertEqual(list((self.root / "poolstate" / "queue").glob("*.json")), [])

    def test_honest_allowlisted_submit_passes(self):
        init = self.root / "init.bin"
        init.write_bytes(b"honest-init")
        os.chmod(init, 0o600)
        sha = guard.sha256_file(str(init))
        make_allowlist(self.wt, [entry_for(init)])
        pool.submit(self._args(
            f"--train-args '--init-from {init} --init-from-sha256 {sha}'"))
        queued = list((self.root / "poolstate" / "queue").glob("*.json"))
        self.assertEqual(len(queued), 1)
        job = json.loads(queued[0].read_text())
        self.assertEqual(job["init_guard"], f"allowlisted:{sha}")

    def test_mutated_content_under_allowlisted_path_rejected(self):
        init = self.root / "init.bin"
        init.write_bytes(b"honest-init")
        os.chmod(init, 0o600)
        sha = guard.sha256_file(str(init))
        make_allowlist(self.wt, [entry_for(init)])
        init.write_bytes(b"mutated")
        os.chmod(init, 0o600)
        with self.assertRaises(SystemExit):
            pool.submit(self._args(
                f"--train-args '--init-from {init} --init-from-sha256 {sha}'"))
        self.assertEqual(list((self.root / "poolstate" / "queue").glob("*.json")), [])


    def test_shipped_state_real_worktree_rejected(self):
        """T1/T3 through the REAL pool.submit with the REAL submitting
        worktree (shipped allowlist, ZERO entries per lead direction):
        quarantined -> denylisted; verified source -> not in allowlist.
        Nothing is queued in either case."""
        q_sha = guard.sha256_file(str(QUAR))
        args = self._args(
            f"--train-args '--init-from {QUAR} --init-from-sha256 {q_sha}'")
        args.worktree = str(REPO)
        with self.assertRaises(SystemExit) as cm:
            pool.submit(args)
        self.assertIn("denylisted", str(cm.exception.code))
        v_sha = guard.sha256_file(str(VERIFIED_NL1))
        args = self._args(
            f"--train-args '--init-from {VERIFIED_NL1} "
            f"--init-from-sha256 {v_sha}'")
        args.worktree = str(REPO)
        with self.assertRaises(SystemExit) as cm:
            pool.submit(args)
        self.assertIn("not in allowlist", str(cm.exception.code))
        self.assertEqual(list((self.root / "poolstate" / "queue").glob("*.json")),
                         [])


class TestColabRunRealPath(unittest.TestCase):
    def _parse(self, argv):
        parser = colab_run.build_parser()
        return parser, parser.parse_args(argv)

    def test_default_args_pass(self):
        parser, args = self._parse(["--gpu", "T4", "--time-budget", "100"])
        colab_run.validate_args(parser, args)  # must not raise
        self.assertIsNone(getattr(args, "_init_entry", None))

    def test_quarantined_init_rejected(self):
        q_sha = guard.sha256_file(str(QUAR))
        parser, args = self._parse(
            ["--gpu", "T4", "--time-budget", "100", "--train-args",
             f"--init-from {QUAR} --init-from-sha256 {q_sha}"])
        with self.assertRaises(SystemExit):
            colab_run.validate_args(parser, args)

    def test_missing_sha_flag_rejected(self):
        parser, args = self._parse(
            ["--gpu", "T4", "--time-budget", "100", "--train-args",
             f"--init-from {VERIFIED_NL1}"])
        with self.assertRaises(SystemExit):
            colab_run.validate_args(parser, args)

    def test_honest_temp_root_passes_and_rewrites(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            init = root / "init.bin"
            init.write_bytes(b"honest")
            os.chmod(init, 0o600)
            sha = guard.sha256_file(str(init))
            make_allowlist(root, [entry_for(init)])
            saved = colab_run.REPO_ROOT
            colab_run.REPO_ROOT = str(root)
            try:
                parser, args = self._parse(
                    ["--gpu", "T4", "--time-budget", "100", "--train-args",
                     f"--init-from {init} --init-from-sha256 {sha}"])
                colab_run.validate_args(parser, args)
                self.assertEqual(args._init_entry["sha256"], sha)
            finally:
                colab_run.REPO_ROOT = saved

    def test_runner_template_verifies_before_command(self):
        """Render the real RUNNER_TEMPLATE and functionally execute its
        init-verification block: correct sha passes, wrong sha exits 3
        BEFORE the training command runs, missing file exits 3."""
        src = colab_run.RUNNER_TEMPLATE.format(
            workdir="/tmp/w", tarball="/tmp/t.tar.gz", run_cmd="echo TRAIN")
        src = src.replace("__WANT_CHECKPOINT__", "False")
        src = src.replace("__INIT_EXPECT_SHA__", repr(HEX64))
        compile(src, "<runner>", "exec")  # rendered template is valid Python
        # The init block must appear before the command execution.
        self.assertLess(src.index("INIT_FROM_REMOTE_SHA256"),
                        src.index("running:"))
        # Functionally execute the init block in a controlled namespace.
        start = src.index("INIT_EXPECT_SHA =")
        end = src.index("# 2. Toolchain")
        block = src[start:end]
        for case, expect_rc, expect_marker in (
                ("match", None, "INIT_FROM_REMOTE_VERIFIED=1"),
                ("mismatch", 3, "INIT_FROM_REMOTE_ERROR=sha256 mismatch"),
                ("missing", 3, "INIT_FROM_REMOTE_ERROR=init.bin missing")):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as td:
                workdir = Path(td)
                if case != "missing":
                    (workdir / "init.bin").write_bytes(
                        b"x" if case == "mismatch" else b"")
                    # craft content whose sha is HEX64 only for 'match'
                    if case == "match":
                        # find content hashing to HEX64 is infeasible; instead
                        # set INIT_EXPECT_SHA to the real sha for this case
                        pass
                ns = {"os": os, "sys": sys, "hashlib": __import__("hashlib"),
                      "WORKDIR": str(workdir)}
                if case == "match":
                    content = b"remote-init-bytes"
                    (workdir / "init.bin").write_bytes(content)
                    import hashlib as hl
                    ns["INIT_EXPECT_SHA"] = hl.sha256(content).hexdigest()
                    block_exec = block.replace("INIT_EXPECT_SHA = " + repr(HEX64),
                                               "INIT_EXPECT_SHA = " +
                                               repr(ns["INIT_EXPECT_SHA"]))
                else:
                    block_exec = block
                code = compile(block_exec, "<init-block>", "exec")
                import io
                from contextlib import redirect_stdout
                buf = io.StringIO()
                rc = None
                try:
                    with redirect_stdout(buf):
                        exec(code, ns)
                except SystemExit as e:
                    rc = e.code
                out = buf.getvalue()
                if expect_rc is None:
                    self.assertIsNone(rc, out)
                else:
                    self.assertEqual(rc, expect_rc, out)
                self.assertIn(expect_marker, out)


class TestModalRunRealPath(unittest.TestCase):
    def _args(self, train_args: str):
        parser = modal_run.build_parser()
        return parser.parse_args(["--gpu", "T4", "--time-budget", "100",
                                  "--train-args", train_args])

    def test_render_without_init(self):
        args = self._args("")
        args._init_entry = None
        args._init_local = None
        src = modal_run.render_app_source(args, "echo hi", "tag", False)
        compile(src, "<modal-app>", "exec")
        self.assertIn("INIT_EXPECT_SHA = None", src)
        self.assertIn("INIT_FILE = None", src)

    def test_render_with_init_carries_sha_and_file(self):
        with tempfile.TemporaryDirectory() as td:
            init = Path(td) / "init.bin"
            init.write_bytes(b"x")
            args = self._args(f"--init-from {init} --init-from-sha256 {HEX64}")
            args._init_entry = {"sha256": HEX64, "path": str(init)}
            args._init_local = str(init)
            src = modal_run.render_app_source(args, "echo hi", "tag", False)
            compile(src, "<modal-app>", "exec")
            self.assertIn(f"INIT_EXPECT_SHA = '{HEX64}'", src)
            self.assertIn(f"INIT_FILE = '{init}'", src)
            # remote verification block precedes the command execution
            self.assertLess(src.index("INIT_FROM_REMOTE_SHA256"),
                            src.index('subprocess.run(["bash", "-c", command]'))

    def test_build_command_default_unchanged(self):
        args = self._args("")
        cmd = modal_run.build_command(args)
        self.assertIn("./build/train --data data", cmd)
        self.assertNotIn("--init-from", cmd)

    def test_guard_wired_in_source(self):
        src = (REPO / "modal_run.py").read_text()
        self.assertIn("stage2_init_guard.check_init_submit", src)
        self.assertIn("rewrite_init_args_for_remote", src)

    def test_t10_ruled_argv_parses_through_both_runners(self):
        """T10(a): the ruled decision-mode argv (build_decision_extra with the
        manifest-bound stripped dec-context init) parses through BOTH real
        runners' parsers — colab_run AND modal_run (modal previously rejected
        --checkpoint-out)."""
        arm = "nl1"
        pin = lin.STRIPPED_INIT[arm]
        manifest = lin.transfer_manifest(arm, pin["sha256"], pin["path"])
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td) / "pack"
            pack.mkdir()
            (pack / "meta.json").write_text(json.dumps({"lm_mode_required": 0}))
            (pack / "vocab.json").write_text("{}")
            out = Path(td) / "out.bin"
            extra = lin.build_decision_extra(
                arm, pack, out, seed=7, max_steps=100,
                init_from=pin["path"], manifest=manifest)
            tokens = shlex.split(extra)
            self.assertIn("--checkpoint-out", tokens)
            # colab_run parser
            colab_args = colab_run.build_parser().parse_args(tokens)
            self.assertEqual(colab_args.checkpoint_out, str(out))
            self.assertIn("--init-from", colab_args.train_args)
            self.assertIn("--init-from-sha256", colab_args.train_args)
            # modal_run parser (previously rejected --checkpoint-out)
            modal_args = modal_run.build_parser().parse_args(tokens)
            self.assertEqual(modal_args.checkpoint_out, str(out))
            self.assertIn("--init-from", modal_args.train_args)
            self.assertIn("--init-from-sha256", modal_args.train_args)

    def test_checkpoint_out_validation_and_render(self):
        """--checkpoint-out wiring: requires volume save and a training run;
        render carries WANT_CHECKPOINT=True so the remote saves the artifact."""
        parser = modal_run.build_parser()
        args = parser.parse_args(["--gpu", "T4", "--time-budget", "100",
                                  "--checkpoint-out", "/tmp/out.bin",
                                  "--no-volume-save"])
        with self.assertRaises(SystemExit):
            modal_run.validate_args(parser, args)
        args = parser.parse_args(["--gpu", "T4", "--time-budget", "100",
                                  "--checkpoint-out", "/tmp/out.bin",
                                  "--infer"])
        with self.assertRaises(SystemExit):
            modal_run.validate_args(parser, args)
        args = parser.parse_args(["--gpu", "T4", "--time-budget", "100",
                                  "--checkpoint-out", "/tmp/out.bin"])
        modal_run.validate_args(parser, args)  # must not raise
        args._init_entry = None
        args._init_local = None
        src = modal_run.render_app_source(args, "echo hi", "tag", True)
        compile(src, "<modal-app>", "exec")
        self.assertIn("WANT_CHECKPOINT = True", src)


class TestStageDelegateRealPath(unittest.TestCase):
    def _args(self, train_args: str):
        return types.SimpleNamespace(
            lm_full_corpus_stage="/pack", lm_device_probe=False,
            causal_attn_probe=False, stage_manifest_only=None,
            checkpoint_out="/tmp/out.bin", max_steps=10,
            train_args=train_args, infer=False, build_only=False,
            eval_only=False, role_row_fallback=False, a1_pool=False,
            strict_seq_len=False, probe_out=None, time_budget=100.0)

    def test_default_passes(self):
        self.assertIsNone(stage_run._validate_args(self._args("")))

    def test_init_from_rejected_under_denied_allowlist(self):
        # The real repo allowlist has zero entries (entry GO denied), so any
        # --init-from through the delegate is rejected fail-closed.
        err = stage_run._validate_args(
            self._args(f"--init-from {VERIFIED_NL1} --init-from-sha256 {HEX64}"))
        self.assertIsNotNone(err)
        self.assertIn("stage2_init_guard", err)

    def test_quarantined_rejected(self):
        q_sha = guard.sha256_file(str(QUAR))
        err = stage_run._validate_args(
            self._args(f"--init-from {QUAR} --init-from-sha256 {q_sha}"))
        self.assertIsNotNone(err)

    def test_o1_allowlisted_init_delivered_in_staging_mode(self):
        """O1 delivery (reviewer residual; hold-permitted iteration): when the
        guard PASSES an init-from (allowlisted entry), the staging delegate now
        DELIVERS it — stashes the entry, rewrites --init-from to the shipped
        init.bin name with the sha flag (main() ships the file in the repo
        tarball and the VM runner verifies the SHA before any build/train
        step). Previously the delegate neither shipped nor rewrote (remote
        fail-closed on a missing file; honest path broken)."""
        saved = guard.check_init_submit
        guard.check_init_submit = lambda root, argv: {"sha256": HEX64,
                                                      "path": "/x"}
        try:
            args = self._args(f"--init-from /x --init-from-sha256 {HEX64}")
            err = stage_run._validate_args(args)
        finally:
            guard.check_init_submit = saved
        self.assertIsNone(err)
        self.assertEqual(args._init_entry["sha256"], HEX64)
        self.assertEqual(args._init_local, "/x")
        tokens = shlex.split(args.train_args)
        self.assertIn("init.bin", tokens)
        self.assertNotIn("/x", tokens)
        i = tokens.index("--init-from-sha256")
        self.assertEqual(tokens[i + 1], HEX64)

    def test_o1_vm_runner_template_verifies_init_before_cmd(self):
        """O1 delivery remote side: the VM runner template verifies the shipped
        init.bin SHA256 BEFORE the build/train command runs (match passes;
        mismatch/missing exit 3), and the rendered template compiles."""
        src = stage_run.VM_RUNNER_TEMPLATE.format(
            workdir="/tmp/w", repo_tarball="/tmp/t.tar.gz",
            stage_dir="/tmp/stage", manifest_rel="manifest.json",
            stage_src="/tmp/w/.stage_src", data_dir="/tmp/w/data",
            run_cmd="echo TRAIN", want_checkpoint=False,
            init_expect_sha=HEX64)
        compile(src, "<vm-runner>", "exec")
        self.assertLess(src.index("INIT_FROM_REMOTE_SHA256"),
                        src.index('print("running:"'))
        start = src.index("INIT_EXPECT_SHA =")
        end = src.index('sys.path.insert(0, os.path.join(WORKDIR')
        block = src[start:end]
        import io
        from contextlib import redirect_stdout
        for case, expect_rc, expect_marker in (
                ("match", None, "INIT_FROM_REMOTE_VERIFIED=1"),
                ("mismatch", 3, "INIT_FROM_REMOTE_ERROR=sha256 mismatch"),
                ("missing", 3, "INIT_FROM_REMOTE_ERROR=init.bin missing")):
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as td:
                    workdir = Path(td)
                    ns = {"os": os, "sys": sys,
                          "hashlib": __import__("hashlib"),
                          "WORKDIR": str(workdir)}
                    block_exec = block
                    if case != "missing":
                        content = b"remote-init-bytes"
                        (workdir / "init.bin").write_bytes(content)
                        if case == "match":
                            import hashlib as hl
                            ns["INIT_EXPECT_SHA"] = hl.sha256(content).hexdigest()
                            block_exec = block.replace(
                                "INIT_EXPECT_SHA = " + repr(HEX64),
                                "INIT_EXPECT_SHA = " + repr(ns["INIT_EXPECT_SHA"]))
                    buf = io.StringIO()
                    rc = None
                    try:
                        with redirect_stdout(buf):
                            exec(compile(block_exec, "<init-block>", "exec"), ns)
                    except SystemExit as e:
                        rc = e.code
                    out = buf.getvalue()
                    if expect_rc is None:
                        self.assertIsNone(rc, out)
                    else:
                        self.assertEqual(rc, expect_rc, out)
                    self.assertIn(expect_marker, out)


class TestLineageDerivationBoundG4(unittest.TestCase):
    def test_pins_bound_in_code(self):
        self.assertEqual(lin.STRIPPED_INIT["nl1"]["sha256"],
                         "8510a46a61d62b6498c7b1ccdf2a48b00b21ce5b6cf8b81617deb8b8299fae22")
        self.assertEqual(lin.STRIPPED_INIT["incumbent"]["sha256"],
                         "82c1301cebdbc80ce03121d7f357acfc806b2cefbeefdf48f9460ac6a8478a4b")

    def test_transfer_manifest_binds_tooling_commit(self):
        pin = lin.STRIPPED_INIT["nl1"]
        m = lin.transfer_manifest("nl1", pin["sha256"], pin["path"])
        live = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        # T12: head pins the actual entry-tree commit (live), not the base
        self.assertEqual(m["head"], live)
        self.assertEqual(m["tooling_commit"], live)
        self.assertEqual(m["src_base"], lin.HEAD)
        self.assertNotEqual(m["head"], lin.HEAD)  # head != base (T12)

    def test_transfer_manifest_refuses_unpinned(self):
        with self.assertRaises(lin.LineageError):
            lin.transfer_manifest("nl1", HEX64, Path("/tmp/other.bin"))

    def test_decision_template_requires_decision_pack(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # LM pack meta -> rejected
            (root / "meta.json").write_text(json.dumps({"lm_mode_required": 1}))
            (root / "vocab.json").write_text("{}")
            with self.assertRaises(lin.LineageError):
                lin.build_decision_extra("nl1", root, Path("/tmp/out.bin"),
                                         seed=1, max_steps=10)
            # decision meta without a1_pool_required -> template emits
            (root / "meta.json").write_text(json.dumps({"lm_mode_required": 0}))
            extra = lin.build_decision_extra("nl1", root, Path("/tmp/out.bin"),
                                             seed=7, max_steps=100)
            self.assertIn("--seed 7", extra)
            self.assertIn("--max-steps 100", extra)
            self.assertNotIn("--lm-full-corpus-stage", extra)  # D3: no LM pack
            self.assertNotIn("--init-from", extra)  # default-off preserved
            # a1_pool_required without the flag -> rejected
            (root / "meta.json").write_text(json.dumps(
                {"lm_mode_required": 0, "a1_pool_required": 1}))
            with self.assertRaises(lin.LineageError):
                lin.build_decision_extra("nl1", root, Path("/tmp/out.bin"),
                                         seed=7, max_steps=100)
            extra = lin.build_decision_extra("nl1", root, Path("/tmp/out.bin"),
                                             seed=7, max_steps=100, a1_pool=True)
            self.assertIn("--a1-pool", extra)

    def test_train_cpp_source_anchors(self):
        src = (REPO / "src" / "train.cpp").read_text()
        self.assertIn('"--init-from-sha256"', src)
        self.assertIn("init_from_sha256_verified: 1", src)
        # R3: pin-required loading — no unverified load path remains
        self.assertIn("init-from requires --init-from-sha256", src)
        self.assertIn("pin-required", src)
        self.assertNotIn("INIT_FROM_SHA256_UNVERIFIED", src)
        self.assertIn("init-from sha256 mismatch", src)
        # verify happens inside load_init_from before model->load
        body = src.split("bool load_init_from", 1)[1]
        self.assertLess(body.index("init_from_sha256_actual"),
                        body.index("model->load(args.init_from)"))
        # R3: the missing-pin rejection also precedes model->load
        self.assertLess(body.index("pin-required"),
                        body.index("model->load(args.init_from)"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
