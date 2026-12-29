#!/usr/bin/env python3
"""Actual-size V16645 manifest-bound LM->decision STRIP CPU fixture.

Builds the new tools with g++/clang++ plain and clang++ ASan+UBSan when
available. Every build generates fresh synthetic checkpoints through the
production host init/encode path, runs the real manifest-bound strip, checks
the exact prefix/tail/default-off bytes, and proves the fail-closed matrix
leaves no output. No GPU, Modal, provider, real checkpoint, dataset, or OD.

Optional evidence mode (paths must be fresh):
  LM_STRIP_FIXTURE_REPORT=/fresh/report.json \
  LM_STRIP_FIXTURE_KEEP=/fresh/artifacts \
    python3 tools/test_lm_strip_manifest.py -v
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parent.parent
GEN_SRC = REPO / "tools" / "lm_strip_fixture_gen.cpp"
CLI_SRC = REPO / "tools" / "lm_strip_manifest.cpp"
MANIFEST_HEADER = REPO / "tools" / "lm_transfer_manifest.h"
DRAFT = REPO / "tools" / "lm_strip_fixture_transfer_manifest.draft.json"
TEST_SRC = Path(__file__).resolve()
BRIEF = Path("/home/carlid/dev/m5-rig/private/lead-parallel-prep-20261229/WARMSTART-BRIEF.md")
LAYOUT_PROOF = Path("/home/carlid/dev/m5-rig/private/lead-parallel-prep-20261229/LAYOUT-PROOF.txt")

TRAINING_HEAD = "e014d34718342ab80d9ba71e82a93713464ffb7c"
ARM = "line3"
SOURCE_JOB = "cpu-o4-synthetic"
REAL_JOB = "927bd63f"
SEED = 42
VOCAB = 16645
LM_PARAMS = 31540736
DEC_PARAMS = 23018496
TAIL_FLOATS = 8522240
ROLE = "87aad0be8a3be488e8333f13ec080a2eaf4350ae6e4a7d21dd7c823c91571b57"
VOCAB_SHA = "2bdb3d883edcf047974ef3081678ca983a14327c6a3a5770ff80c5703698679c"
IDENTITY = hashlib.sha256(
    ("m5-checkpoint-identity-v1\n" + ROLE + "\n" + VOCAB_SHA).encode()
).hexdigest()
ARCH = {
    "d_model": 512, "n_heads": 16, "n_layers": 4, "d_ff": 2048,
    "k_max": 8, "max_seq_len": 1024, "vocab_size": VOCAB,
}
CHECKPOINT_HEADER = 92
PRODUCTION_PINS = {
    "src/lm_bridge.h": "d64773e8fca1e1bc0c75726ce6515236c9b5b3ef74304bba5e303c61d77ee87b",
    "src/param_init.h": "229cbef929eac3777e05f6b9dcff5868010b4daeebd24a04a1c5e24ed870aeb8",
}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def write_oexcl(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    os.chmod(path, 0o600)


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=1, sort_keys=True) + "\n").encode()


def write_json_oexcl(path: Path, value: dict) -> None:
    write_oexcl(path, json_bytes(value))


def identity(role: str, vocab: str) -> str:
    return hashlib.sha256(
        ("m5-checkpoint-identity-v1\n" + role + "\n" + vocab).encode()
    ).hexdigest()


def run_command(command: list[str], env: dict | None = None,
                timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True,
                          timeout=timeout, env=env)


def markers(stdout: str) -> dict[str, str]:
    out = {}
    for line in io.StringIO(stdout):
        for key, value in re.findall(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)", line):
            out[key] = value
    return out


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


def base_manifest(source_sha: str, source_path: Path) -> dict:
    return {
        "schema": "nl1-transfer-manifest-v2",
        "arm": ARM,
        "source_job": SOURCE_JOB,
        "source_step": 0,
        "training_head": TRAINING_HEAD,
        "seed": SEED,
        "lm_mode": 1,
        "architecture": dict(ARCH),
        "lm_num_params": LM_PARAMS,
        "dec_num_params": DEC_PARAMS,
        "off_lm_head": DEC_PARAMS,
        "lm_head_tail_floats": TAIL_FLOATS,
        "role_image_sha256": ROLE,
        "vocab_sha256": VOCAB_SHA,
        "source_identity_sha256": IDENTITY,
        "source_checkpoint": str(source_path),
        "source_checkpoint_sha256": source_sha,
        "stripped_checkpoint": "PENDING_STRIP",
        "stripped_checkpoint_sha256": "PENDING_STRIP",
        "entry": "fresh-process --init-from at optimizer step 0 (lead ruling R3)",
        "optimizer_state": "fresh_optimizer",
        "optimizer_state_carried": False,
        "optimizer_m_v_zero_at_init": True,
        "init_from_policy": "fresh_process_only_optimizer_step0",
        "stepped_load_resume_forbidden": True,
        "fixture_only": True,
        "review_status": "CPU_FIXTURE_ONLY",
    }


def cli_argv(binary: Path, manifest: Path, manifest_sha: str,
             source: Path, output: Path, *, arm: str = ARM,
             job: str = SOURCE_JOB, head: str = TRAINING_HEAD,
             seed: int = SEED, fixture_only: bool = True) -> list[str]:
    argv = [str(binary), "--manifest", str(manifest),
            "--manifest-sha256", manifest_sha,
            "--source", str(source), "--output", str(output),
            "--expect-arm", arm, "--expect-source-job", job,
            "--expect-training-head", head, "--expect-seed", str(seed)]
    if fixture_only:
        argv.append("--fixture-only")
    return argv


def compile_binary(source: Path, output: Path, prefix: list[str]) -> dict:
    command = prefix + ["-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
                        "-I", str(REPO), str(source), "-o", str(output)]
    proc = run_command(command, timeout=300)
    if proc.returncode != 0:
        raise AssertionError("compile failed: " + proc.stdout[-1000:] +
                             proc.stderr[-2000:])
    return {"command": command, "binary_sha256": sha_file(output),
            "source_sha256": sha_file(source)}


def verify_positive_bytes(source: bytes, stripped: bytes, decision: bytes) -> None:
    assert len(source) == CHECKPOINT_HEADER + LM_PARAMS * 4
    assert len(stripped) == CHECKPOINT_HEADER + DEC_PARAMS * 4
    assert len(decision) == CHECKPOINT_HEADER + DEC_PARAMS * 4
    assert len(source) - len(stripped) == TAIL_FLOATS * 4
    assert stripped == decision  # fresh decision init == strip(LM init)
    src_view = memoryview(source)
    out_view = memoryview(stripped)
    assert out_view[CHECKPOINT_HEADER:] == src_view[
        CHECKPOINT_HEADER:CHECKPOINT_HEADER + DEC_PARAMS * 4]
    assert struct.unpack_from("<Q", source, 76)[0] == LM_PARAMS
    assert struct.unpack_from("<Q", stripped, 76)[0] == DEC_PARAMS
    assert struct.unpack_from("<Q", source, 84)[0] == LM_PARAMS * 4
    assert struct.unpack_from("<Q", stripped, 84)[0] == DEC_PARAMS * 4
    assert source[12:76] == IDENTITY.encode()
    assert stripped[12:76] == IDENTITY.encode()


def validate_draft(draft: dict) -> None:
    assert draft["schema"] == "nl1-transfer-manifest-v2"
    assert draft["arm"] == ARM and draft["source_job"] == REAL_JOB
    assert draft["training_head"] == TRAINING_HEAD
    assert draft["architecture"] == ARCH and draft["seed"] == SEED
    assert draft["lm_mode"] == 1
    assert draft["lm_num_params"] == LM_PARAMS
    assert draft["dec_num_params"] == DEC_PARAMS
    assert draft["off_lm_head"] == DEC_PARAMS
    assert draft["lm_head_tail_floats"] == TAIL_FLOATS
    assert draft["role_image_sha256"] == ROLE
    assert draft["vocab_sha256"] == VOCAB_SHA
    assert draft["source_identity_sha256"] == IDENTITY
    assert draft["source_checkpoint_sha256"] == "PENDING_JOB_COMPLETION"
    assert draft["stripped_checkpoint_sha256"] == "PENDING_STRIP"
    assert draft["optimizer_state"] == "fresh_optimizer"
    assert draft["optimizer_state_carried"] is False
    assert draft["optimizer_m_v_zero_at_init"] is True
    assert draft["init_from_policy"] == "fresh_process_only_optimizer_step0"
    assert draft["stepped_load_resume_forbidden"] is True
    assert draft["fixture_only"] is False
    assert draft["review_status"] == "DRAFT_PENDING_LEAD_REVIEW"


def run_suite(tag: str, prefix: list[str], sanitized: bool,
              keep_root: Path | None = None) -> dict:
    result = {"tag": tag, "sanitized": sanitized, "checks": {},
              "rejections": {}, "compiler_prefix": prefix}
    checks = result["checks"]

    def record(name: str, condition: bool, detail=None) -> None:
        checks[name] = {"pass": bool(condition)}
        if detail is not None:
            checks[name]["detail"] = detail
        if not condition:
            raise AssertionError(f"{tag}/{name} FAILED: {detail}")

    # The host /tmp tmpfs has a small per-user quota shared with GPU jobs.
    # Use the home filesystem beside (not inside) this worktree; the directory
    # is still automatically removed. LM_STRIP_FIXTURE_TMPDIR can override it.
    tmp_root = os.environ.get("LM_STRIP_FIXTURE_TMPDIR", str(REPO.parent))
    with tempfile.TemporaryDirectory(prefix="lm-strip-o4-", dir=tmp_root) as tmp_name:
        tmp = Path(tmp_name)
        gen_bin = tmp / "lm_strip_fixture_gen"
        cli_bin = tmp / "lm_strip_manifest"
        result["generator_build"] = compile_binary(GEN_SRC, gen_bin, prefix)
        result["cli_build"] = compile_binary(CLI_SRC, cli_bin, prefix)
        work = tmp / "work"
        work.mkdir(mode=0o700)
        env = dict(os.environ)
        if sanitized:
            env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
            env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"

        generated = run_command([str(gen_bin), "gen", str(work)], env=env)
        result["generator_stdout"] = generated.stdout
        result["generator_stderr"] = generated.stderr
        record("generator_exit_zero", generated.returncode == 0,
               generated.stderr[-500:])
        gen = markers(generated.stdout)
        record("generator_actual_counts",
               gen.get("lm_num_params") == str(LM_PARAMS) and
               gen.get("dec_num_params") == str(DEC_PARAMS) and
               gen.get("off_lm_head") == str(DEC_PARAMS) and
               gen.get("dropped_tail_floats") == str(TAIL_FLOATS))
        record("generator_production_init_and_attach",
               gen.get("production_fill_host_params") == "PASS" and
               gen.get("production_encode_decode") == "PASS" and
               gen.get("attach_direct_lm_byte_identity") == "PASS")
        record("generator_default_off_byte_identity",
               gen.get("default_off_field_vs_explicit_zero") == "PASS" and
               gen.get("default_off_checkpoint_byte_identity") == "PASS")

        source = work / "lm-source.bin"
        decision = work / "decision-reference.bin"
        source_sha = sha_file(source)
        decision_sha = sha_file(decision)
        record("generator_sha_markers",
               gen.get("source_sha256") == source_sha and
               gen.get("decision_reference_sha256") == decision_sha)
        record("input_modes_0600",
               stat.S_IMODE(source.stat().st_mode) == 0o600 and
               stat.S_IMODE(decision.stat().st_mode) == 0o600)

        manifest = base_manifest(source_sha, source)
        manifest_path = work / "fixture-manifest.json"
        write_json_oexcl(manifest_path, manifest)
        manifest_sha = sha_file(manifest_path)
        stripped = work / "stripped.bin"
        stripped_run = run_command(
            cli_argv(cli_bin, manifest_path, manifest_sha, source, stripped),
            env=env)
        result["strip_stdout"] = stripped_run.stdout
        result["strip_stderr"] = stripped_run.stderr
        record("manifest_bound_strip_exit_zero", stripped_run.returncode == 0,
               stripped_run.stderr[-500:])
        strip = markers(stripped_run.stdout)
        stripped_sha = sha_file(stripped)
        record("strip_actual_counts_and_shas",
               strip.get("lm_num_params") == str(LM_PARAMS) and
               strip.get("dec_num_params") == str(DEC_PARAMS) and
               strip.get("off_lm_head") == str(DEC_PARAMS) and
               strip.get("dropped_tail_floats") == str(TAIL_FLOATS) and
               strip.get("manifest_sha256") == manifest_sha and
               strip.get("source_sha256") == source_sha and
               strip.get("stripped_sha256") == stripped_sha)
        record("strip_cross_context_and_verbatim_markers",
               strip.get("prefix_verbatim") == "PASS" and
               strip.get("dropped_tail_exact") == "PASS" and
               strip.get("output_decision_decode") == "PASS" and
               strip.get("output_lm_reject") == "PASS" and
               strip.get("attach_path") == "NOT_INCLUDED" and
               strip.get("fixture_only") == "1")
        record("strip_output_mode_0600",
               stat.S_IMODE(stripped.stat().st_mode) == 0o600)

        source_bytes = source.read_bytes()
        stripped_bytes = stripped.read_bytes()
        decision_bytes = decision.read_bytes()
        try:
            verify_positive_bytes(source_bytes, stripped_bytes, decision_bytes)
            record("independent_prefix_tail_and_default_off_bytes", True)
        except AssertionError as error:
            record("independent_prefix_tail_and_default_off_bytes", False, str(error))
        del stripped_bytes, decision_bytes

        def reject(name: str, manifest_obj: dict, *, manifest_sha_override: str | None = None,
                   source_path: Path = source, arm: str = ARM,
                   job: str = SOURCE_JOB, head: str = TRAINING_HEAD,
                   seed: int = SEED, fixture_only: bool = True) -> None:
            bad_manifest = work / (name + ".json")
            write_json_oexcl(bad_manifest, manifest_obj)
            bound_sha = (sha_file(bad_manifest) if manifest_sha_override is None
                         else manifest_sha_override)
            bad_output = work / (name + ".out")
            proc = run_command(cli_argv(
                cli_bin, bad_manifest, bound_sha, source_path, bad_output,
                arm=arm, job=job, head=head, seed=seed,
                fixture_only=fixture_only), env=env, timeout=300)
            passed = proc.returncode != 0 and not bad_output.exists()
            detail = {"rc": proc.returncode,
                      "fixture_only": fixture_only,
                      "stderr_tail": proc.stderr.strip()[-240:],
                      "output_absent": not bad_output.exists()}
            result["rejections"][name] = {"pass": passed, **detail}
            record("reject_" + name, passed, detail)

        def mutated(name: str, change, **kwargs) -> None:
            candidate = copy.deepcopy(manifest)
            change(candidate)
            reject(name, candidate, **kwargs)

        def wrong_role(candidate: dict) -> None:
            candidate["role_image_sha256"] = "0" * 64
            candidate["source_identity_sha256"] = identity(
                candidate["role_image_sha256"], candidate["vocab_sha256"])

        def wrong_vocab(candidate: dict) -> None:
            candidate["vocab_sha256"] = "1" * 64
            candidate["source_identity_sha256"] = identity(
                candidate["role_image_sha256"], candidate["vocab_sha256"])

        mutated("wrong_role", wrong_role)
        mutated("wrong_vocab", wrong_vocab)
        mutated("wrong_arm", lambda m: m.__setitem__("arm", "wrong-arm"))
        mutated("wrong_source_job", lambda m: m.__setitem__("source_job", "wrong-job"))
        mutated("wrong_training_head", lambda m: m.__setitem__("training_head", "0" * 40))
        mutated("wrong_seed", lambda m: m.__setitem__("seed", SEED + 1))
        mutated("wrong_arch", lambda m: m["architecture"].__setitem__("d_model", 256))
        mutated("wrong_decision_num_params",
                lambda m: m.__setitem__("dec_num_params", DEC_PARAMS + 1))
        mutated("wrong_lm_num_params",
                lambda m: m.__setitem__("lm_num_params", LM_PARAMS + 1))
        mutated("not_at_tail_layout",
                lambda m: m.__setitem__("off_lm_head", DEC_PARAMS + 1))
        mutated("wrong_tail_count",
                lambda m: m.__setitem__("lm_head_tail_floats", TAIL_FLOATS + 1))
        mutated("manifest_mismatch", lambda m: m.__setitem__("source_step", 1),
                manifest_sha_override=manifest_sha)
        mutated("pending_source_sha",
                lambda m: m.__setitem__("source_checkpoint_sha256",
                                        "PENDING_JOB_COMPLETION"))

        draft = json.loads(DRAFT.read_bytes())
        validate_draft(draft)
        record("real_draft_exact_pending_pins", True,
               {"sha256": sha_file(DRAFT)})
        reject("real_draft_not_executable", draft, job=REAL_JOB)
        reject("production_mode_real_draft_rejected", draft, job=REAL_JOB,
               fixture_only=False)
        pending_production = copy.deepcopy(draft)
        pending_production["review_status"] = "LEAD_REVIEWED"
        reject("production_mode_pending_source_rejected", pending_production,
               job=REAL_JOB, fixture_only=False)

        def reject_source(name: str, data: bytes, *, update_manifest: bool = True,
                          header_lm_count: int | None = None) -> None:
            if header_lm_count is not None:
                mutable = bytearray(data)
                struct.pack_into("<Q", mutable, 76, header_lm_count)
                data = bytes(mutable)
            variant = work / (name + ".bin")
            write_oexcl(variant, data)
            candidate = copy.deepcopy(manifest)
            if update_manifest:
                candidate["source_checkpoint"] = str(variant)
                candidate["source_checkpoint_sha256"] = sha_bytes(data)
            reject(name, candidate, source_path=variant)

        reject_source("truncated_header", source_bytes[:20])
        reject_source("truncated_payload", source_bytes[:-4])
        reject_source("trailing_bytes", source_bytes + b"\x00")
        reject_source("legacy_raw_payload", source_bytes[CHECKPOINT_HEADER:])
        role_only = bytearray(source_bytes)
        role_only[12:76] = ROLE.encode()
        reject_source("legacy_role_only_payload", bytes(role_only))
        reject_source("source_sha_mismatch", source_bytes + b"\x00",
                      update_manifest=False)
        reject_source("wrong_header_lm_num_params", source_bytes,
                      header_lm_count=LM_PARAMS + 1)

        for relative, expected in PRODUCTION_PINS.items():
            record("production_pin_" + relative.replace("/", "_"),
                   sha_file(REPO / relative) == expected,
                   {"actual": sha_file(REPO / relative), "expected": expected})
        include_pattern = re.compile(
            r"^\s*#\s*include\s*[<\"].*lm_attach_fixture", re.MULTILINE)
        attach_includes = []
        for path in (REPO / "src").glob("*"):
            if path.is_file() and include_pattern.search(
                    path.read_text(errors="replace")):
                attach_includes.append(str(path.relative_to(REPO)))
        record("no_production_attach_include", not attach_includes,
               {"includes": attach_includes})

        result.update({
            "vocab_size": VOCAB, "lm_num_params": LM_PARAMS,
            "dec_num_params": DEC_PARAMS, "dropped_tail_floats": TAIL_FLOATS,
            "manifest_sha256": manifest_sha, "source_sha256": source_sha,
            "decision_reference_sha256": decision_sha,
            "stripped_sha256": stripped_sha,
            "check_count": len(checks),
            "rejection_count": len(result["rejections"]),
        })

        if keep_root is not None:
            keep = keep_root / tag
            keep.mkdir(mode=0o700)
            for artifact in (source, decision, stripped, manifest_path,
                             gen_bin, cli_bin):
                write_oexcl(keep / artifact.name, artifact.read_bytes())
            write_oexcl(keep / "generator.log",
                        (generated.stdout + generated.stderr).encode())
            write_oexcl(keep / "strip.log",
                        (stripped_run.stdout + stripped_run.stderr).encode())
            write_json_oexcl(keep / "suite.json", result)
            result["kept_artifacts"] = str(keep)
        return result


def git_output(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO)] + list(args),
                          check=True, capture_output=True, text=True).stdout.strip()


class TestLmStripManifest(unittest.TestCase):
    def test_cpp_cpu_controls(self):
        keep_env = os.environ.get("LM_STRIP_FIXTURE_KEEP")
        keep_root = Path(keep_env) if keep_env else None
        if keep_root is not None:
            self.assertTrue(keep_root.is_dir())
            self.assertEqual(stat.S_IMODE(keep_root.stat().st_mode), 0o700)
        results = []
        for index, (tag, prefix, sanitized) in enumerate(_builds()):
            # No subTest here: any failed variant must abort before an evidence
            # report can be written with a PASS verdict.
            result = run_suite(tag, prefix, sanitized,
                               keep_root if index == 0 else None)
            results.append(result)
            print(f"[{tag}] CPU_FIXTURE_PASS checks={result['check_count']} "
                  f"rejections={result['rejection_count']} "
                  f"stripped={result['stripped_sha256']}", flush=True)

        report_env = os.environ.get("LM_STRIP_FIXTURE_REPORT")
        if report_env:
            clean = git_output("status", "--porcelain") == ""
            self.assertTrue(clean, "evidence mode requires a clean committed HEAD")
            report = {
                "schema": "pod-vocab-scale-line3-o4-fixture-v1",
                "verdict": "CPU_FIXTURE_PASS",
                "actual_checkpoint_strip": "POST_CHECKPOINT_GATES_PENDING",
                "stage2_step0_load": "POST_CHECKPOINT_GATES_PENDING",
                "scope": "synthetic CPU host fixture only; no warm start/GPU/Modal/submit/promotion",
                "real_checkpoint_used": False,
                "production_mode_positive_run": False,
                "gpu_modal_or_pool_submit_used": False,
                "commit": git_output("rev-parse", "HEAD"),
                "worktree": str(REPO),
                "clean_worktree": clean,
                "brief_sha256": sha_file(BRIEF),
                "layout_proof_sha256": sha_file(LAYOUT_PROOF),
                "draft_manifest": str(DRAFT.relative_to(REPO)),
                "draft_manifest_sha256": sha_file(DRAFT),
                "production_source_sha256": {
                    relative: sha_file(REPO / relative) for relative in PRODUCTION_PINS
                },
                "new_source_sha256": {
                    str(path.relative_to(REPO)): sha_file(path)
                    for path in (MANIFEST_HEADER, CLI_SRC, GEN_SRC, DRAFT, TEST_SRC)
                },
                "identity": {
                    "arm": ARM, "vocab_size": VOCAB,
                    "role_image_sha256": ROLE, "vocab_sha256": VOCAB_SHA,
                    "checkpoint_identity_sha256": IDENTITY,
                    "lm_num_params": LM_PARAMS, "dec_num_params": DEC_PARAMS,
                    "off_lm_head": DEC_PARAMS, "dropped_tail_floats": TAIL_FLOATS,
                },
                "builds": results,
                "total_checks": sum(item["check_count"] for item in results),
                "total_rejections": sum(item["rejection_count"] for item in results),
                "remaining_gates": [
                    "collect and independently identify real job 927bd63f checkpoint",
                    "lead review of completed transfer manifest and actual strip output",
                    "independent real-checkpoint strip replay under a separate exact GO",
                    "fresh-process decision-context --init-from tiny step-0 GPU smoke under a separate exact GO",
                    "official evaluation/promotion gates remain separate",
                ],
            }
            report_path = Path(report_env)
            write_json_oexcl(report_path, report)
            print("O4_FIXTURE_REPORT=" + str(report_path), flush=True)
            print("O4_FIXTURE_REPORT_SHA256=" + sha_file(report_path), flush=True)


if __name__ == "__main__":
    unittest.main()
