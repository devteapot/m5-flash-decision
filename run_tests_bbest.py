#!/usr/bin/env python3
"""Run every required CPU regression at one clean committed HEAD."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

EVIDENCE = Path("/home/carlid/dev/m5-rig/private/pod-oov-stage1-bbest-earlystop-20261224")
WORKTREE = Path("/home/carlid/dev/m5-rig/wt/pod-oov-stage1-bbest-earlystop-20261224")
BASE_HEAD = "99d0a738caf7c4cf70d85008b7ba7bbf781f7caf"
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKTREE))
import rawlm_evidence as evidence  # noqa: E402


def main():
    os.umask(0o077)
    head = evidence.git_output(WORKTREE, "rev-parse", "HEAD")
    if head == BASE_HEAD:
        raise RuntimeError("tests require the new committed HEAD")
    evidence.verify_clean_head(WORKTREE, head)
    build = Path(tempfile.mkdtemp(prefix="cpu-tests-", dir=EVIDENCE))
    records = []

    def run(name, argv, log_name, *, cwd=WORKTREE):
        result = subprocess.run([str(item) for item in argv], cwd=cwd,
                                capture_output=True, text=True)
        payload = (json.dumps([str(item) for item in argv]) + "\n"
                   + result.stdout + result.stderr).encode()
        log_path = EVIDENCE / log_name
        evidence.write_exclusive(log_path, payload)
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        record = {
            "name": name,
            "argv": [str(item) for item in argv],
            "returncode": result.returncode,
            "log": {"path": str(log_path), "sha256": evidence.sha_bytes(payload)},
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
        records.append(record)
        if result.returncode != 0:
            raise RuntimeError(f"{name} failed with {result.returncode}; see {log_path}")
        return record

    def unittest_count(record, expected):
        text = record["stdout"] + record["stderr"]
        match = re.search(r"Ran (\d+) tests?", text)
        if not match or not re.search(r"\bOK\b", text):
            raise RuntimeError(f"unittest PASS/count missing for {record['name']}")
        count = int(match.group(1))
        skip = re.search(r"skipped=(\d+)", text)
        skips = int(skip.group(1)) if skip else 0
        if count != expected or skips != 0:
            raise RuntimeError(f"unexpected test count/skips for {record['name']}: {count}/{skips}")
        record["count"] = count
        record["skips"] = skips
        record["status"] = "PASS"

    try:
        configure = run("cmake_configure", [
            "cmake", "-S", WORKTREE / "rawlm", "-B", build,
            "-DRAWLM_CPU_ONLY=ON", "-DCMAKE_BUILD_TYPE=Release",
        ], "cpu-configure.log")
        configure["status"] = "PASS"
        build_record = run("cmake_build", [
            "cmake", "--build", build, "-j2",
        ], "cpu-build.log")
        build_record["status"] = "PASS"
        ctest = run("rawlm_ctest", [
            "ctest", "--test-dir", build, "--output-on-failure",
        ], "cpu-ctest.log")
        ctest_text = ctest["stdout"] + ctest["stderr"]
        match = re.search(r"100% tests passed, 0 tests failed out of (\d+)", ctest_text)
        if not match or int(match.group(1)) != 3:
            raise RuntimeError("all three Raw-LM CTest targets must pass")
        ctest.update({"status": "PASS", "count": 3, "skips": 0})

        colab = run("rawlm_colab_python", [
            sys.executable, "-B", WORKTREE / "tools" / "test_rawlm_colab_run.py",
        ], "colab-tests.log")
        unittest_count(colab, 36)
        modal = run("rawlm_modal_volume_python", [
            sys.executable, "-B", WORKTREE / "tools" / "test_rawlm_modal_volume.py",
        ], "modal-tests.log")
        unittest_count(modal, 16)
        early = run("rawlm_early_stop_python", [
            sys.executable, "-B", WORKTREE / "tools" / "test_rawlm_early_stop.py", "-v",
        ], "early-stop-tests.log")
        unittest_count(early, 10)
        early_text = early["stdout"] + early["stderr"]
        if not re.search(r"test_real_bbest_header_hash_mode_and_step_identity[^\n]*\.\.\. ok",
                         early_text):
            raise RuntimeError("real B-best header test did not report ok")
        permissions = run("checkpoint_permissions_python", [
            sys.executable, "-B", WORKTREE / "tools" / "test_checkpoint_permissions.py",
        ], "checkpoint-permissions-tests.log")
        unittest_count(permissions, 3)
        evidence.verify_clean_head(WORKTREE, head)
    finally:
        shutil.rmtree(build)
        if build.exists():
            raise RuntimeError(f"CPU build cleanup failed: {build}")

    tests = [record for record in records if record["name"] in {
        "rawlm_ctest", "rawlm_colab_python", "rawlm_modal_volume_python",
        "rawlm_early_stop_python", "checkpoint_permissions_python",
    }]
    report = {
        "schema": "pod-oov-stage1-bbest-earlystop-tests-v1",
        "status": "PASS",
        "head": head,
        "base_head": BASE_HEAD,
        "worktree": str(WORKTREE),
        "clean_head_verified": True,
        "all_tests_pass": True,
        "skip_count": sum(record["skips"] for record in tests),
        "real_bbest_header_test": "PASS",
        "total_test_count": sum(record["count"] for record in tests),
        "tests": tests,
        "auxiliary_commands": [record for record in records if record not in tests],
        "cpu_build_cleanup_verified": True,
        "cpu_only": True,
        "network_uploads": 0,
        "gpu_or_modal_used": False,
        "test_runner_script": {
            "path": str(Path(__file__).resolve()),
            "sha256": evidence.sha_file(__file__)[1],
        },
    }
    if report["skip_count"] != 0 or report["total_test_count"] != 68:
        raise RuntimeError("unexpected aggregate test count or skips")
    report_path = EVIDENCE / "test-report.json"
    payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    evidence.write_exclusive(report_path, payload)
    summary = (f"BBEST_TESTS_PASS head={head} tests={report['total_test_count']} "
               f"skips=0 real_bbest_header=PASS report={report_path} "
               f"sha256={evidence.sha_bytes(payload)}\n").encode()
    evidence.write_exclusive(EVIDENCE / "test-report.log", summary)
    sys.stdout.write(summary.decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
