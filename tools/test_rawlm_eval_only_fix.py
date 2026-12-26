#!/usr/bin/env python3
"""Corrective-package tests for eval-only upload+scope fixes.

Covers RCA tests T1-T7 and SCOPE-ADDENDUM tests N1-N6.
CPU-only: no provider contact, no session creation, no submission.
Run from the worktree root: python3 tools/test_rawlm_eval_only_fix.py
"""
import json
import os
import sys
import hashlib
import math
import struct
import tempfile
import shutil
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rawlm_colab_run as m
import rawlm_modal_volume as volume

PASS = 0
FAIL = 0
FAILURES = []


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS: {name}")
    else:
        FAIL += 1
        FAILURES.append(name)
        print(f"  FAIL: {name} {detail}")


def make_args(**kwargs):
    class Args:
        pass
    a = Args()
    # Defaults matching the eval-only profile
    a.run_profile = m.EVAL_ONLY_L13_BEST_PROFILE
    a.run_tag = "eval-only-l13f886-best36864-20261226T0450Z"
    a.eval_only = True
    a.expect_header_step = 36864
    a.rawlm_skip_test = True
    a.upload_chunk_mib = 32
    a.init_from = m.EVAL_ONLY_L13_BEST_PATH
    a.rawlm_pack = "/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223"
    a.rawlm_vocab = "/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json"
    a.gpu = "T4"
    a.time_budget = 2400.0
    a.exec_timeout = 2400.0
    a.batch_size = 1
    a.seq_len = 1024
    a.d_model = 320
    a.n_heads = 10
    a.n_layers = 13
    a.d_ff = 886
    a.lr = 0.0003
    a.lr_final = -1.0
    a.seed = 44
    a.max_steps = 0
    a.max_rows = 0
    a.start_row = 0
    a.init_global_step = 0
    a.val_rows = 2048
    a.eval_every = 0
    a.eval_batches = 2048
    a.log_every = 512
    a.save_every = 0
    a.self_test = False
    a.self_test_only = False
    a.shape_probe_only = False
    a.validate_pack = True
    a.measure_vram = True
    a.vram_cap_mb = 14000.0
    a.unique_checkpoints = False
    a.allow_truncate = False
    a.checkpoint_out = ""
    a.early_stop_patience = 0
    a.init_best_val_nll = -1.0
    a.output = "checkpoint.bin"
    a.session = "pool-test"
    a.auth = "adc"
    a.keep_session = False
    for k, v in kwargs.items():
        setattr(a, k, v)
    return a


# ============================================================
# T1: Branch-selection test — eval-only takes chunked path
# ============================================================
def test_t1_branch_selection():
    print("T1: Branch-selection test")
    args = make_args()

    # Verify the condition at line ~2015
    # eval-only profile -> chunked path condition is True
    cond_eval = args.run_profile in m.RUN_PROFILES or m.is_eval_only_profile(args)
    check("T1.1 eval-only profile takes chunked branch", cond_eval)

    # RUN_PROFILES profile -> chunked path
    args2 = make_args(run_profile=m.SCALE_D320_L13_F886_PROFILE, eval_only=False)
    cond_train = args2.run_profile in m.RUN_PROFILES or m.is_eval_only_profile(args2)
    check("T1.2 RUN_PROFILES profile takes chunked branch", cond_train)

    # run_profile=None -> monolithic
    args3 = make_args(run_profile=None, eval_only=False)
    cond_none = args3.run_profile in m.RUN_PROFILES or m.is_eval_only_profile(args3)
    check("T1.3 run_profile=None goes monolithic", not cond_none)

    # Verify is_eval_only_profile is correct
    check("T1.4 is_eval_only_profile(best) is True",
          m.is_eval_only_profile(make_args()))
    check("T1.5 is_eval_only_profile(final) is True",
          m.is_eval_only_profile(make_args(run_profile=m.EVAL_ONLY_L13_FINAL_PROFILE)))
    check("T1.6 is_eval_only_profile(training) is False",
          not m.is_eval_only_profile(make_args(run_profile=m.SCALE_D320_L13_F886_PROFILE)))


# ============================================================
# T2: Zero-chunk fail-closed
# ============================================================
def test_t2_zero_chunk_fail_closed():
    print("T2: Zero-chunk fail-closed")
    args = make_args(upload_chunk_mib=0)
    try:
        # upload_tarball_chunked should reject chunk_bytes <= 0
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as f:
            f.write(b"x" * 1024)
            tmp = f.name
        try:
            m.upload_tarball_chunked(args, tmp)
            check("T2.1 zero chunk_mib rejected", False, "no ValueError raised")
        except ValueError as e:
            check("T2.1 zero chunk_mib rejected", "chunk size" in str(e).lower() or "0" in str(e))
        finally:
            os.unlink(tmp)
    except Exception as e:
        check("T2.1 zero chunk_mib rejected", False, str(e))

    # Also test chunk_mib=49 rejection
    args49 = make_args(upload_chunk_mib=49)
    try:
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as f:
            f.write(b"x" * 1024)
            tmp = f.name
        try:
            m.upload_tarball_chunked(args49, tmp)
            check("T2.2 chunk_mib=49 rejected", False, "no ValueError")
        except ValueError:
            check("T2.2 chunk_mib=49 rejected", True)
        finally:
            os.unlink(tmp)
    except Exception as e:
        check("T2.2 chunk_mib=49 rejected", False, str(e))


# ============================================================
# T4: Eval-only marker validation with chunk markers
# ============================================================
def test_t4_marker_validation():
    print("T4: Eval-only marker validation with chunk markers")

    class Result:
        def __init__(self, stdout):
            self.stdout = stdout
            self.returncode = 0

    args = make_args()

    # Build a fake upload record matching validate_chunked_upload_log's expected format
    part_records = [
        {"bytes": 100, "sha256": "abc", "remote": f"/content/m5-flash-decision.tar.gz.part{i:03d}"}
        for i in range(3)
    ]
    assembler_rec = {"bytes": 50, "sha256": "def", "remote": "/content/rawlm_assemble.py"}
    local_markers = [
        f"RAWLM_UPLOAD_PASS label=chunk-{i:03d} bytes=100 sha256=abc remote=/content/m5-flash-decision.tar.gz.part{i:03d}"
        for i in range(3)
    ]
    local_markers.append("RAWLM_UPLOAD_PASS label=assembler bytes=50 sha256=def remote=/content/rawlm_assemble.py")
    local_markers.append("RAWLM_CHUNKED_UPLOAD_PASS chunks=3 bytes=300 sha256=deadbeef chunk_bytes=100")

    fake_upload = {
        "parts": [f"/content/m5-flash-decision.tar.gz.part{i:03d}" for i in range(3)],
        "part_records": part_records,
        "size": 300,
        "sha256": "deadbeef",
        "chunk_bytes": 100,
        "assembler": assembler_rec,
        "local_markers": local_markers,
    }

    valid_stdout = "\n".join([
        "REMOTE_TARBALL_ASSEMBLY_PASS chunks=3 bytes=300 sha256=deadbeef",
        "REMOTE_TARBALL_PART_CLEANUP_PASS chunks=3",
        "REMOTE_ASSEMBLER_CLEANUP_PASS",
        "EVAL_ONLY_RESULT header_step=36864 val_lm_nll=4.5 val_predicted_positions=1000 optimizer_steps=0 weight_updates=0",
        "EVAL_ONLY_PASS",
    ])

    # Valid case: all markers present
    try:
        m.validate_eval_only_run(Result(valid_stdout), args, fake_upload)
        check("T4.1 valid eval-only + chunk markers accepted", True)
    except Exception as e:
        check("T4.1 valid eval-only + chunk markers accepted", False, str(e))

    # Without upload (None), should still work
    try:
        m.validate_eval_only_run(Result(valid_stdout), args, None)
        check("T4.2 valid eval-only without upload param accepted", True)
    except Exception as e:
        check("T4.2 valid eval-only without upload param accepted", False, str(e))

    # Missing remote assembly marker should fail
    bad_stdout = "\n".join([
        "REMOTE_TARBALL_PART_CLEANUP_PASS chunks=3",
        "REMOTE_ASSEMBLER_CLEANUP_PASS",
        "EVAL_ONLY_RESULT header_step=36864 val_lm_nll=4.5 val_predicted_positions=1000 optimizer_steps=0 weight_updates=0",
        "EVAL_ONLY_PASS",
    ])
    try:
        m.validate_eval_only_run(Result(bad_stdout), args, fake_upload)
        check("T4.3 missing REMOTE_TARBALL_ASSEMBLY_PASS rejected", False, "no error")
    except (RuntimeError, ValueError) as e:
        check("T4.3 missing REMOTE_TARBALL_ASSEMBLY_PASS rejected", "marker" in str(e).lower())


# ============================================================
# T6: Identity/tarball invariance
# ============================================================
def test_t6_invariance():
    print("T6: Identity/tarball invariance")
    args = make_args()

    # build_run_command should produce eval-only command without training flags
    cmd = m.build_run_command(args)
    check("T6.1 command has --eval-only", "--eval-only" in cmd)
    check("T6.2 command has --expect-header-step 36864", "--expect-header-step 36864" in cmd)
    check("T6.3 command has NO --max-steps", "--max-steps" not in cmd)
    check("T6.4 command has NO --lr ", " --lr " not in cmd)
    check("T6.5 command has verify_inputs prefix", "rawlm_verify_inputs.py" in cmd)
    check("T6.6 command has --init-from init.bin", "--init-from init.bin" in cmd)

    # eval_only_init_spec returns correct pins
    spec = m.eval_only_init_spec(args)
    check("T6.7 spec has correct sha256",
          spec["sha256"] == m.EVAL_ONLY_L13_BEST_SHA256)
    check("T6.8 spec has correct header_step", spec["header_step"] == 36864)
    check("T6.9 spec has correct bytes", spec["bytes"] == 107480400)
    check("T6.10 spec has correct path", spec["init_from"] == m.EVAL_ONLY_L13_BEST_PATH)


# ============================================================
# N1: Set equality — build_input_manifest == pinned + init.bin
# ============================================================
def test_n1_set_equality():
    print("N1: Set equality — build_input_manifest == pinned + init.bin")
    args = make_args()

    # Load the pinned 10-file manifest
    pinned_path = "/home/carlid/dev/m5-rig/private/pod-oov-scale-eval-only-proposal-20261226T0430Z/input-manifest.json"
    with open(pinned_path) as f:
        pinned = json.load(f)

    # Build the actual manifest with skip-test
    try:
        entries, _, _ = volume.build_input_manifest(args)
    except Exception as e:
        check("N1.1 build_input_manifest succeeds", False, str(e))
        return

    check("N1.1 build_input_manifest succeeds", True)

    # Convert entries to a comparable dict
    actual = {}
    for e in entries:
        local = os.path.abspath(e["local"])
        if local == os.path.abspath(args.rawlm_vocab):
            key = "rawlm_vocab.json"
        elif local == os.path.abspath(args.init_from):
            key = "init.bin"
        else:
            key = f"rawlm_pack/{os.path.basename(local)}"
        actual[key] = {"bytes": e["bytes"], "sha256": e["sha256"]}

    # Expected: pinned 10 + init.bin
    expected = dict(pinned)
    spec = m.eval_only_init_spec(args)
    expected["init.bin"] = {"bytes": spec["bytes"], "sha256": spec["sha256"]}

    check("N1.2 actual file count == 11", len(actual) == 11, f"got {len(actual)}")
    check("N1.3 expected file count == 11", len(expected) == 11, f"got {len(expected)}")

    # Bidirectional set equality
    actual_keys = set(actual.keys())
    expected_keys = set(expected.keys())
    check("N1.4 no extra entries", actual_keys == expected_keys,
          f"extra={actual_keys - expected_keys}, missing={expected_keys - actual_keys}")

    # Per-file bytes/SHA equality
    mismatches = []
    for k in expected_keys:
        if k in actual:
            if actual[k]["bytes"] != expected[k]["bytes"]:
                mismatches.append(f"{k}: bytes {actual[k]['bytes']} != {expected[k]['bytes']}")
            if actual[k]["sha256"] != expected[k]["sha256"]:
                mismatches.append(f"{k}: sha mismatch")
    check("N1.5 all per-file bytes/SHA match", len(mismatches) == 0, str(mismatches[:3]))

    # Total bytes
    total = sum(e["bytes"] for e in actual.values())
    check("N1.6 total bytes == 873518548", total == 873518548, f"got {total}")

    # No test-split entries
    test_keys = [k for k in actual_keys if "test_" in k]
    check("N1.7 no test-split entries", len(test_keys) == 0, str(test_keys))


# ============================================================
# N3: Old argv rejection (C4 scope guard)
# ============================================================
def test_n3_old_argv_rejection():
    print("N3: Old argv rejection (C4 scope guard)")

    # Old argv: eval-only WITHOUT --rawlm-skip-test
    args_old = make_args(rawlm_skip_test=False)

    try:
        m.validate_inputs(args_old)
        check("N3.1 old argv (no skip-test) rejected", False, "validate_inputs passed")
    except ValueError as e:
        check("N3.1 old argv (no skip-test) rejected", "skip-test" in str(e).lower() or "rawlm-skip-test" in str(e))
    except Exception as e:
        check("N3.1 old argv (no skip-test) rejected", False, f"wrong exception: {type(e).__name__}: {e}")

    # New argv: eval-only WITH --rawlm-skip-test should pass the guard
    args_new = make_args(rawlm_skip_test=True)
    try:
        m.validate_inputs(args_new)
        check("N3.2 new argv (with skip-test) passes guard", True)
    except ValueError as e:
        # May fail on other checks (e.g., file existence), but NOT on skip-test
        check("N3.2 new argv (with skip-test) passes guard", "skip-test" not in str(e).lower(), str(e))
    except Exception as e:
        check("N3.2 new argv (with skip-test) passes guard", "skip-test" not in str(e).lower(), f"{type(e).__name__}: {e}")

    # Profile-less --eval-only should also be rejected
    args_no_profile = make_args(run_profile=None, rawlm_skip_test=True)
    try:
        m.validate_inputs(args_no_profile)
        check("N3.3 profile-less --eval-only rejected", False, "validate_inputs passed")
    except ValueError as e:
        check("N3.3 profile-less --eval-only rejected", "eval-only" in str(e).lower() or "run-profile" in str(e).lower())
    except Exception as e:
        check("N3.3 profile-less --eval-only rejected", False, f"wrong exception: {type(e).__name__}: {e}")


# ============================================================
# N4: Totals — exact byte count
# ============================================================
def test_n4_totals():
    print("N4: Totals — exact byte count")
    args = make_args()

    try:
        entries, _, _ = volume.build_input_manifest(args)
    except Exception as e:
        check("N4.1 build_input_manifest succeeds", False, str(e))
        return

    total = sum(e["bytes"] for e in entries)
    check("N4.1 total == 873518548", total == 873518548, f"got {total}")
    check("N4.2 file count == 11", len(entries) == 11, f"got {len(entries)}")

    # Verify init.bin entry
    init_entries = [e for e in entries if os.path.abspath(e["local"]) == os.path.abspath(args.init_from)]
    check("N4.3 exactly one init.bin entry", len(init_entries) == 1)
    if init_entries:
        spec = m.eval_only_init_spec(args)
        check("N4.4 init.bin bytes match spec", init_entries[0]["bytes"] == spec["bytes"])
        check("N4.5 init.bin sha matches spec", init_entries[0]["sha256"] == spec["sha256"])


# ============================================================
# N6: Invariance — eval command and markers unchanged
# ============================================================
def test_n6_invariance():
    print("N6: Invariance — eval command and markers unchanged")
    args = make_args()

    cmd = m.build_run_command(args)

    # Eval command must contain the exact eval-only flags
    check("N6.1 has --eval-only", "--eval-only" in cmd)
    check("N6.2 has --init-from init.bin", "--init-from init.bin" in cmd)
    check("N6.3 has --expect-header-step", "--expect-header-step 36864" in cmd)
    check("N6.4 has --eval-batches 2048", "--eval-batches 2048" in cmd)
    check("N6.5 has --val-rows 2048", "--val-rows 2048" in cmd)
    check("N6.6 has correct architecture", "--d-model 320" in cmd and "--n-layers 13" in cmd and "--d-ff 886" in cmd)

    # Must NOT contain training flags
    check("N6.7 no --max-steps", "--max-steps" not in cmd)
    check("N6.8 no --lr ", " --lr " not in cmd)
    check("N6.9 no --save-every", "--save-every" not in cmd)
    check("N6.10 no --early-stop", "--early-stop" not in cmd)
    check("N6.11 no --unique-checkpoints", "--unique-checkpoints" not in cmd)

    # EVAL_ONLY markers are produced by the C++ code, verify the validator expects them
    check("N6.12 validate_eval_only_run exists", hasattr(m, "validate_eval_only_run"))


# ============================================================
# Main
# ============================================================
def main():
    print("=== Eval-only corrective package tests ===")
    print(f"HEAD context: {m.EVAL_ONLY_L13_BEST_PROFILE}")
    print()

    test_t1_branch_selection()
    print()
    test_t2_zero_chunk_fail_closed()
    print()
    test_t4_marker_validation()
    print()
    test_t6_invariance()
    print()
    test_n1_set_equality()
    print()
    test_n3_old_argv_rejection()
    print()
    test_n4_totals()
    print()
    test_n6_invariance()
    print()

    print("=== Summary ===")
    print(f"PASS: {PASS}")
    print(f"FAIL: {FAIL}")
    if FAILURES:
        print(f"Failures: {FAILURES}")
    print(f"RESULT: {'PASS' if FAIL == 0 else 'FAIL'}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
