#!/usr/bin/env python3
"""Full-size local B-best upload/assembly and early-stop dress; no network or GPU."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile

EVIDENCE = Path("/home/carlid/dev/m5-rig/private/pod-oov-stage1-bbest-earlystop-20261224")
WORKTREE = Path("/home/carlid/dev/m5-rig/wt/pod-oov-stage1-bbest-earlystop-20261224")
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKTREE))
import rawlm_colab_run as real  # noqa: E402
import rawlm_evidence as evidence  # noqa: E402
import rawlm_modal_volume as volume  # noqa: E402


def file_identity(path):
    return evidence.sha_file(path)


def member_identity(archive, member):
    digest = hashlib.sha256()
    size = 0
    extracted = archive.extractfile(member)
    if extracted is None:
        raise RuntimeError(f"missing tar member: {member.name}")
    with extracted:
        for block in iter(lambda: extracted.read(8 * 1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def remote_name(args, entry):
    local = os.path.abspath(entry["local"])
    if local == os.path.abspath(args.rawlm_vocab):
        return "rawlm_vocab.json"
    if real.is_continuation_profile(args) and local == os.path.abspath(args.init_from):
        return "init.bin"
    return f"rawlm_pack/{os.path.basename(local)}"


def dress(record, head):
    args = real.build_parser().parse_args(
        ["--gpu", "T4", "--time-budget", "3600"] + shlex.split(record["extra"]))
    real.validate_inputs(args)
    entries, _, _ = volume.build_input_manifest(args)
    if entries != record["input_manifest"]:
        raise RuntimeError("dress input manifest differs from frozen launch plan")
    max_positions = volume.expected_run_positions(args)
    if max_positions != (record["expected_max_train_positions"], record["expected_val_positions"]):
        raise RuntimeError("dress maximum position mismatch")
    actual_positions = {}
    for steps in range(args.eval_every, args.max_steps + 1, args.eval_every):
        actual_positions[str(steps)] = volume.expected_run_positions(args, steps)[0]
    if actual_positions != record["expected_actual_train_positions"]:
        raise RuntimeError("dress actual position table mismatch")
    command = real.build_run_command(args)
    if hashlib.sha256(command.encode()).hexdigest() != record["remote_command_sha256"]:
        raise RuntimeError("dress remote command hash mismatch")

    temp = Path(tempfile.mkdtemp(prefix="bbest-dress-", dir=EVIDENCE))
    try:
        original = temp / "original.tar.gz"
        count = real.make_tarball(original, args, entries)
        original_size, original_sha = file_identity(original)
        expected_manifest = {remote_name(args, entry): {
            "bytes": entry["bytes"], "sha256": entry["sha256"]} for entry in entries}
        expected_members = set(real.SOURCE_FILES) | set(expected_manifest) | {
            "rawlm_input_manifest.json"}
        source_identities = {}
        with tarfile.open(original, "r:gz") as archive:
            members = archive.getmembers()
            names = [member.name for member in members]
            if len(names) != len(set(names)) or len(names) != count \
                    or set(names) != expected_members:
                raise RuntimeError(f"tar member set mismatch: {set(names) ^ expected_members}")
            for member in members:
                if member.name == "rawlm_input_manifest.json":
                    payload = archive.extractfile(member).read()
                    if json.loads(payload) != expected_manifest:
                        raise RuntimeError("tar input manifest JSON mismatch")
                    continue
                size, digest = member_identity(archive, member)
                if member.name in expected_manifest:
                    expected = expected_manifest[member.name]
                    if (size, digest) != (expected["bytes"], expected["sha256"]):
                        raise RuntimeError(f"tar input identity mismatch: {member.name}")
                    if member.mode != 0o600:
                        raise RuntimeError(f"tar private input mode mismatch: {member.name}")
                elif member.name in real.SOURCE_FILES:
                    local_identity = file_identity(WORKTREE / member.name)
                    if (size, digest) != local_identity:
                        raise RuntimeError(f"tar source identity mismatch: {member.name}")
                    source_identities[member.name] = {
                        "bytes": size, "sha256": digest,
                    }
                else:
                    raise RuntimeError(f"unexpected tar member: {member.name}")
        if set(source_identities) != set(real.SOURCE_FILES):
            raise RuntimeError("not every source file was identity-checked")

        chunk_bytes = args.upload_chunk_mib * 1024 * 1024
        parts = []
        part_records = []
        local_markers = []
        digest = hashlib.sha256()
        total = 0
        with original.open("rb") as source:
            index = 0
            while True:
                payload = source.read(chunk_bytes)
                if not payload:
                    break
                part = temp / f"part{index:03d}.bin"
                with part.open("xb") as output:
                    output.write(payload)
                os.chmod(part, 0o600)
                part_sha = hashlib.sha256(payload).hexdigest()
                digest.update(payload)
                total += len(payload)
                remote = str(part)
                marker = (f"RAWLM_UPLOAD_PASS label=chunk-{index:03d} "
                          f"bytes={len(payload)} sha256={part_sha} remote={remote}")
                parts.append(remote)
                part_records.append({"remote": remote, "bytes": len(payload),
                                     "sha256": part_sha, "marker": marker})
                local_markers.append(marker)
                index += 1
        if (total, digest.hexdigest()) != (original_size, original_sha):
            raise RuntimeError("local chunk total identity mismatch")
        original.unlink()
        assembler = temp / "rawlm_assemble.py"
        shutil.copyfile(WORKTREE / "rawlm_assemble.py", assembler)
        os.chmod(assembler, 0o600)
        assembler_size, assembler_sha = file_identity(assembler)
        assembler_record = {
            "remote": str(assembler), "bytes": assembler_size, "sha256": assembler_sha,
            "marker": (f"RAWLM_UPLOAD_PASS label=assembler bytes={assembler_size} "
                       f"sha256={assembler_sha} remote={assembler}"),
        }
        local_markers.append(assembler_record["marker"])
        summary = (f"RAWLM_CHUNKED_UPLOAD_PASS chunks={len(parts)} bytes={total} "
                   f"sha256={original_sha} chunk_bytes={chunk_bytes}")
        local_markers.append(summary)
        upload = {"parts": parts, "part_records": part_records, "size": total,
                  "sha256": original_sha, "chunk_bytes": chunk_bytes,
                  "assembler": assembler_record, "local_markers": local_markers}
        assembled = temp / "assembled.tar.gz"
        runner_source = real.base.RUNNER_TEMPLATE.format(
            workdir=str(temp / "work"), tarball=str(assembled), run_cmd=command,
        ).replace("__WANT_CHECKPOINT__", repr(True))
        rendered = real.render_chunked_runner(runner_source, upload)
        prefix = rendered.split("# 1. Extract the repo", 1)[0]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(prefix, "<bbest-dress-assembly>", "exec"), {})
        rendered_log = output.getvalue()
        real.validate_chunked_upload_log(rendered_log.splitlines(), upload)
        if file_identity(assembled) != (original_size, original_sha):
            raise RuntimeError("assembled tarball identity mismatch")
        if assembler.exists() or any(os.path.lexists(part) for part in parts):
            raise RuntimeError("assembler/part cleanup mismatch")

        extracted = temp / "extracted"
        extracted.mkdir(mode=0o700)
        with tarfile.open(assembled, "r:gz") as archive:
            archive.extractall(extracted, filter="data")
        verify = subprocess.run(
            [sys.executable, "-B", "rawlm_verify_inputs.py", "--manifest",
             "rawlm_input_manifest.json"],
            cwd=extracted, text=True, capture_output=True,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=180)
        if verify.returncode != 0 \
                or f"REMOTE_INPUT_VERIFY_PASS files={len(entries)} bytes=787004116" \
                not in verify.stdout:
            raise RuntimeError(f"extracted input verify failed: {verify.stdout} {verify.stderr}")

        fixture_argv = [sys.executable, "-B", str(WORKTREE / "tools" /
                        "test_rawlm_early_stop.py"), "-v"]
        fixture = subprocess.run(fixture_argv, cwd=WORKTREE, text=True,
                                 capture_output=True, env=dict(
                                     os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=180)
        fixture_payload = (json.dumps(fixture_argv) + "\n"
                           + fixture.stdout + fixture.stderr).encode()
        fixture_text = fixture.stdout + fixture.stderr
        if fixture.returncode != 0 or "Ran 10 tests" not in fixture_text \
                or "test_real_bbest_header_hash_mode_and_step_identity" not in fixture_text \
                or "skipped=" in fixture_text:
            raise RuntimeError(f"early-stop log/collection fixtures failed: {fixture_text}")
        if os.path.lexists(record["artifact_parent"]):
            raise RuntimeError("artifact parent appeared during dress")
        chunks = len(parts)
        if original_size <= 400 * 1024 * 1024 or chunks < 14 \
                or chunks != (original_size + chunk_bytes - 1) // chunk_bytes:
            raise RuntimeError("full-size chunk bound was not exercised")
        return {
            "profile": record["profile"],
            "status": "PASS",
            "head": head,
            "tarball_files": count,
            "tarball_bytes": original_size,
            "tarball_sha256": original_sha,
            "source_identities": source_identities,
            "input_manifest_files": len(entries),
            "input_manifest_bytes": sum(entry["bytes"] for entry in entries),
            "chunk_bytes": chunk_bytes,
            "chunks": chunks,
            "chunk_sizes": [part["bytes"] for part in part_records],
            "assembled_bytes": original_size,
            "assembled_sha256": original_sha,
            "remote_command_sha256": record["remote_command_sha256"],
            "expected_max_train_positions": max_positions[0],
            "expected_val_positions": max_positions[1],
            "expected_actual_train_positions": actual_positions,
            "rendered_assembly_executed_locally": True,
            "assembly_log": rendered_log,
            "extracted_input_verify_stdout": verify.stdout,
            "extracted_input_verify_stderr": verify.stderr,
            "early_stop_log_collection_fixtures": "PASS",
            "early_stop_fixture": {
                "argv": fixture_argv,
                "returncode": fixture.returncode,
                "stdout": fixture.stdout,
                "stderr": fixture.stderr,
                "sha256": evidence.sha_bytes(fixture_payload),
            },
            "network_uploads": 0,
            "gpu_or_colab_session_used": False,
            "modal_used": False,
            "artifact_parent_absent": True,
            "full_size": True,
            "chunk_assembly_cleanup": True,
            "temp_cleanup_verified": False,
        }
    finally:
        shutil.rmtree(temp)
        if temp.exists():
            raise RuntimeError(f"dress temp cleanup failed: {temp}")


def main():
    os.umask(0o077)
    plan_path = EVIDENCE / "launch-plan.json"
    plan = evidence.load_json(plan_path)
    if len(plan["profiles"]) != 1:
        raise RuntimeError("exactly one B-best profile is required")
    record = plan["profiles"][0]
    head = evidence.git_output(WORKTREE, "rev-parse", "HEAD")
    if head != plan["head"]:
        raise RuntimeError("dress HEAD differs from launch plan")
    evidence.verify_clean_head(WORKTREE, head)
    report = dress(record, head)
    report["temp_cleanup_verified"] = True
    evidence.verify_clean_head(WORKTREE, head)
    payload = (json.dumps({
        "schema": "pod-oov-stage1-bbest-earlystop-dress-v1",
        "status": "PASS",
        "head": head,
        "worktree": str(WORKTREE),
        "launch_plan": {
            "path": str(plan_path), "sha256": evidence.sha_file(plan_path)[1],
        },
        "dress_script": {
            "path": str(Path(__file__).resolve()),
            "sha256": evidence.sha_file(__file__)[1],
        },
        "profiles": [report],
    }, indent=2, sort_keys=True) + "\n").encode()
    out = EVIDENCE / "dress-report.json"
    evidence.write_exclusive(out, payload)
    summary = (f"FULL_SIZE_DRESS_REHEARSAL_PASS profile={record['profile']} "
               f"files={report['tarball_files']} bytes={report['tarball_bytes']} "
               f"chunks={report['chunks']} sha256={report['tarball_sha256']}\n"
               f"DRESS_REPORT_PASS path={out} sha256={evidence.sha_bytes(payload)}\n"
               "DRESS_TEMP_CLEANUP_PASS\n").encode()
    evidence.write_exclusive(EVIDENCE / "dress.log", summary)
    sys.stdout.write(summary.decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
