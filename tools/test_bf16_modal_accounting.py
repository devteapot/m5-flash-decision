#!/usr/bin/env python3
"""Hermetic tests for bf16_modal_accounting; no SDK, GPU, or provider calls."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bf16_modal_accounting as ac

SHA = "a" * 64
RULING = "b" * 64
POST = 0.01
HARDWARE_NAMES = (
    "gpu", "apps", "memory",
    "tools/nvcc-version", "tools/cmake-version", "tools/cuobjdump-version",
    "tools/nm-version", "tools/c++filt-version", "tools/ld-version",
    "tools/nvidia-smi-version", "tools/python-version", "uname",
)


def component(name, kind, seconds, argv=None):
    row = {"name": name, "class": kind, "seconds": seconds,
           "inclusive_seconds": seconds}
    if argv is not None:
        row["argv"] = argv
    return row


def sidecar(phase, components, residual=0.0, valid=True):
    accounted = ac.deterministic_sum(row["seconds"] for row in components)
    wall = accounted + residual
    return {
        "schema": ac.SIDECAR_SCHEMA, "accounting_ruling_sha256": ac.ACCOUNTING_RULING_SHA,
        "result_sha256": SHA, "bundle_sha256": SHA,
        "accounting": {"schema": ac.ACCOUNTING_SCHEMA, "phase": phase, "valid": valid,
                       "phase_wall_seconds": wall, "accounted_seconds": accounted,
                       "timer_residual_seconds": residual, "negative_exclusive": [],
                       "components": components},
    }


def refresh(sidecar):
    accounting = sidecar["accounting"]
    accounted = ac.deterministic_sum(row["seconds"] for row in accounting["components"])
    accounting["accounted_seconds"] = accounted
    accounting["phase_wall_seconds"] = accounted + accounting["timer_residual_seconds"]
    return sidecar


def exec_wall(sidecar, write_seconds, post_seconds=POST):
    """External Sandbox.exec wall for a sidecar plus finalization residual."""
    return (sidecar["accounting"]["phase_wall_seconds"] + write_seconds +
            post_seconds)


def pins(precision):
    build = f"/root/work/{precision}-build"
    source = f"/root/work/{precision}-src"
    command = ["/usr/bin/cmake", "--build", build, "--target", "train", "-j8"]
    files = {f"{precision}.cu": SHA}
    pin = {"build_command": command, "train_bin": build + "/train",
           "train_bin_sha256": SHA, "source_dir": source, "files": files}
    warm = {"argv": command, "build_dir": build, "source_dir": source,
            "source_files_sha256": ac.combined_sha(files), "binary_sha256": SHA,
            "state": "same build tree; no source/config change after initial build"}
    return pin, warm, command


def fixtures():
    components = []
    record = {"accounting_ruling_sha256": ac.ACCOUNTING_RULING_SHA,
              "B_components": {}, "warm_rebuild_pins": {}, "binaries": {},
              "go_sha256": SHA,
              "driver_data_verification": {
                  "passes": 1, "seconds": 1.7,
                  "method": "bf16_matched_driver.Driver.verify_data",
                  "driver_sha256": SHA, "go_sha256": SHA,
              }}
    go = {"ruling_sha256": RULING, "model_pins": {}}
    for precision in ("fp32", "bf16"):
        pin, warm, command = pins(precision)
        go["model_pins"][precision] = pin
        record["warm_rebuild_pins"][precision] = warm
        record["binaries"][precision] = {"sha256": SHA}
        for stage, seconds in (("configure", 1.0), ("build", 2.0), ("warm-rebuild", 2.0)):
            name = f"command:{precision}/{stage}"
            components.append(component(name, "B", seconds, command))
            record["B_components"][f"{precision}/{stage}"] = {
                "seconds": seconds - 0.001, "argv": command}
    for index in (1, 2, 3):
        components.append(component(f"data:outer:{index}", "D", 1.0 + index * 0.1))
    components.append(component("data:driver-preflight:1", "D", 1.7))
    o_values = {
        "preflight_orchestration": 0.01, "preflight:staging": 0.20,
        "preflight:identity_hardware": 0.10, "preflight:data_orchestration": 0.01,
        "preflight:build_sass": 0.10, "preflight:go_preparation": 0.05,
        "preflight:bundle": 0.01,
        "bundle:manifest_hash": 0.05, "bundle:result_write": 0.01,
        "bundle:tar_create": 0.05, "preflight:result_rehash": 0.01,
    }
    for name in HARDWARE_NAMES:
        o_values[f"command:hardware/{name}"] = 0.02
    for name, seconds in o_values.items():
        argv = ["tool"] if name.startswith("command:") else None
        components.append(component(name, "O", seconds, argv))
    for row in components:
        if row["name"] == "preflight:go_preparation":
            row["inclusive_seconds"] = row["seconds"] + 1.7
    evidence = {"ruling_sha256": RULING, "expected_checkpoint_bytes": 100,
                "driver_sha256": SHA}
    preflight = sidecar("preflight", components)
    return preflight, 0.01, record, go, evidence


def derive():
    preflight, write, record, go, evidence = fixtures()
    return ac.derive_bound(preflight, write, record, go, evidence, 1_000_000.0,
                            exec_wall(preflight, write))


def final_fixture(bound):
    components = []
    for precision in ("fp32", "bf16"):
        components.append(component(f"driver:execute:build:{precision}", "B", 0.1,
                                    go_command(precision)))
    for index in range(1, 12):
        components.append(component(f"driver:data:{index}", "D", 0.01))
    argv = [["train", "--max-steps", "200", "--repeat", str(index)] for index in range(4)]
    for index in range(4):
        components.append(component(f"driver:execute:train:{index}", "T", 10.0, argv[index]))
    for binding in bound["O_bindings"]:
        pattern = binding["pattern"]
        if pattern == "accounting:sidecar_write":
            continue  # phase_components adds the measured final write exactly once.
        if pattern == "command:train-hardware/*":
            names = [f"command:train-hardware/{name}" for name in HARDWARE_NAMES]
        elif pattern.endswith("*"):
            names = [pattern[:-1] + str(index) for index in range(binding["count"])]
        else:
            names = [pattern for _ in range(binding["count"])]
        require_names = len(names) == binding["count"]
        if not require_names:
            raise AssertionError((pattern, len(names), binding["count"]))
        for name in names:
            components.append(component(name, "O", 0.001))
    return sidecar("train", components), 0.01, argv


def go_command(precision):
    return ["/usr/bin/cmake", "--build", f"/root/work/{precision}-build",
            "--target", "train", "-j8"]


class AccountingTests(unittest.TestCase):
    def test_derive_covers_build_sets_driver_path_data_and_all_o(self):
        bound = derive()
        self.assertEqual(bound["schema"], ac.BOUND_SCHEMA)
        self.assertEqual(set(bound["warm_rebuild_bounds"]), {"fp32", "bf16"})
        self.assertAlmostEqual(bound["preflight_B_actual"], 10.0)
        self.assertAlmostEqual(bound["B_all"], 10.0 + 2 * 3.0)
        self.assertAlmostEqual(bound["outer_data_actual_seconds"], 3.6)
        self.assertAlmostEqual(bound["driver_preflight_data_actual_seconds"], 1.7)
        self.assertAlmostEqual(bound["D_all"],
                               3.6 + 1.7 + 11 * ac.conservative_bound(1.7))
        self.assertNotEqual(bound["driver_data_pass_bound"],
                            ac.conservative_bound(1.3))
        self.assertEqual(len(bound["O_bindings"]), 23)
        self.assertEqual(len(bound["expected_train_components"]["B"]), 2)
        self.assertEqual(len(bound["expected_train_components"]["D"]), 11)
        self.assertEqual(len(bound["expected_train_components"]["T"]), 4)
        self.assertEqual(len(bound["expected_train_components"]["O"]), 23)
        self.assertGreater(bound["O_all"], bound["preflight_O_actual"])
        self.assertGreaterEqual(bound["C_timer_residual_bound"], 0.05)

    def test_admission_total_uses_new_formula_and_c_floor(self):
        self.assertEqual(ac.FORMULA, "B_all + D_all + O_all + C <= 240 seconds")
        self.assertEqual(ac.ADMISSION_CEILING_SECONDS, 240)
        self.assertEqual(ac.c_reserve(0.0), (30, 0.0))
        self.assertEqual(ac.c_reserve(0.05), (31, 0.05))
        bound = derive()
        bound["B_all"], bound["D_all"], bound["O_all"] = 10.0, 20.0, 30.0
        self.assertEqual(ac.admission_total(bound, 30), 90.0)
        bound["B_all"], bound["D_all"], bound["O_all"] = 0.0, 0.0, 210.0
        self.assertEqual(ac.admission_total(bound, 30), 240.0)
        bound["O_all"] = math.nextafter(210.0, math.inf)
        above = bound["O_all"] + 30
        self.assertEqual(above, math.nextafter(240.0, math.inf))
        with self.assertRaises(ac.AccountingError) as caught:
            ac.admission_total(bound, 30)
        self.assertEqual(caught.exception.code, "ADMISSION_GATE_FAILED")
        self.assertIn(">240", caught.exception.message)
        bound["B_all"] = 46.469343589999994
        bound["D_all"] = 14.002358274999946
        bound["O_all"] = 98.14160111376117
        total = ac.admission_total(bound, 31)
        self.assertAlmostEqual(total, 189.6133029787611)
        self.assertGreater(total, 180.0)
        for value in (29, -1, float("nan"), float("inf"), float("-inf"), 30.0, True):
            with self.subTest(C=value), self.assertRaises(ac.AccountingError) as caught:
                ac.admission_total(bound, value)
            self.assertEqual(caught.exception.code, "ADMISSION_C_FLOOR")

    def test_actual_reconciliation_pass(self):
        bound = derive()
        final, write, argv = final_fixture(bound)
        actual = ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertTrue(actual["complete"])
        self.assertEqual(len(actual["O_groups"]), 23)
        self.assertAlmostEqual(actual["training_actual_seconds"], 40.0)
        self.assertAlmostEqual(actual["D_all_actual"],
                               bound["outer_data_actual_seconds"] +
                               bound["driver_preflight_data_actual_seconds"] + 0.11)

    def test_warm_state_mismatch_blocks(self):
        preflight, write, record, go, evidence = fixtures()
        record["warm_rebuild_pins"]["bf16"]["binary_sha256"] = "c" * 64
        with self.assertRaises(ac.AccountingError) as caught:
            ac.derive_bound(preflight, write, record, go, evidence, 1_000_000.0,
                            exec_wall(preflight, write))
        self.assertEqual(caught.exception.code, "WARM_BOUND_STATE")

    def test_warm_argv_mismatch_blocks(self):
        preflight, write, record, go, evidence = fixtures()
        go["model_pins"]["fp32"]["build_command"] = [
            "/usr/bin/cmake", "--build", "/root/work/fp32-build",
            "--target", "train", "-j9"]
        with self.assertRaises(ac.AccountingError) as caught:
            ac.derive_bound(preflight, write, record, go, evidence, 1_000_000.0,
                            exec_wall(preflight, write))
        self.assertEqual(caught.exception.code, "WARM_BOUND_ARGV")

    def test_missing_outer_pass_blocks(self):
        preflight, write, record, go, evidence = fixtures()
        rows = preflight["accounting"]["components"]
        rows[:] = [row for row in rows if row["name"] != "data:outer:2"]
        preflight["accounting"]["accounted_seconds"] = ac.deterministic_sum(row["seconds"] for row in rows)
        preflight["accounting"]["phase_wall_seconds"] = preflight["accounting"]["accounted_seconds"]
        with self.assertRaises(ac.AccountingError) as caught:
            ac.derive_bound(preflight, write, record, go, evidence, 1_000_000.0,
                            exec_wall(preflight, write))
        self.assertIn(caught.exception.code, {"ACCOUNTING_D_SET", "ACCOUNTING_COMPONENT_COUNT"})

    def test_unclassified_preflight_o_blocks(self):
        preflight, write, record, go, evidence = fixtures()
        rows = preflight["accounting"]["components"]
        rows.append(component("mystery:known_work", "O", 0.1))
        preflight["accounting"]["accounted_seconds"] = ac.deterministic_sum(row["seconds"] for row in rows)
        preflight["accounting"]["phase_wall_seconds"] = preflight["accounting"]["accounted_seconds"]
        with self.assertRaises(ac.AccountingError) as caught:
            ac.derive_bound(preflight, write, record, go, evidence, 1_000_000.0,
                            exec_wall(preflight, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_O_UNCLASSIFIED")

    def test_negative_residual_blocks(self):
        preflight, write, record, go, evidence = fixtures()
        preflight["accounting"]["timer_residual_seconds"] = -0.01
        preflight["accounting"]["phase_wall_seconds"] -= 0.01
        with self.assertRaises(ac.AccountingError) as caught:
            ac.derive_bound(preflight, write, record, go, evidence, 1_000_000.0,
                            exec_wall(preflight, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_RESIDUAL")

    def test_missing_driver_pass_blocks_actual(self):
        bound = derive()
        final, write, argv = final_fixture(bound)
        rows = final["accounting"]["components"]
        rows[:] = [row for row in rows if row["name"] != "driver:data:11"]
        final["accounting"]["accounted_seconds"] = ac.deterministic_sum(row["seconds"] for row in rows)
        final["accounting"]["phase_wall_seconds"] = final["accounting"]["accounted_seconds"]
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_COMPONENT_COUNT")

    def test_unclassified_train_o_blocks_actual(self):
        bound = derive()
        final, write, argv = final_fixture(bound)
        rows = final["accounting"]["components"]
        rows.append(component("driver:execute:other", "O", 0.1, ["unexpected"]))
        final["accounting"]["accounted_seconds"] = ac.deterministic_sum(row["seconds"] for row in rows)
        final["accounting"]["phase_wall_seconds"] = final["accounting"]["accounted_seconds"]
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_O_UNCLASSIFIED")

    def test_actual_over_warm_bound_blocks(self):
        bound = derive()
        final, write, argv = final_fixture(bound)
        for row in final["accounting"]["components"]:
            if row["name"] == "driver:execute:build:fp32":
                row["seconds"] = row["inclusive_seconds"] = 99.0
        rows = final["accounting"]["components"]
        final["accounting"]["accounted_seconds"] = ac.deterministic_sum(row["seconds"] for row in rows)
        final["accounting"]["phase_wall_seconds"] = final["accounting"]["accounted_seconds"]
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_B_OVER_BOUND")

    def test_training_argv_mismatch_blocks(self):
        bound = derive()
        final, write, argv = final_fixture(bound)
        argv[2] = ["train", "--max-steps", "201"]
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_T_ARGV")

    def test_sidecar_write_is_explicit_o_not_c(self):
        bound = derive()
        final, write, argv = final_fixture(bound)
        actual = ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        group = next(row for row in actual["O_groups"]
                     if row["pattern"] == "accounting:sidecar_write")
        self.assertAlmostEqual(group["actual_seconds"], write)
        self.assertGreater(group["bound_seconds"], 0.0)

    def test_go_setup_o_bases_exclude_nested_calibration(self):
        bound = derive()
        preflight, _, _, _, _ = fixtures()
        parent = next(row for row in preflight["accounting"]["components"]
                      if row["name"] == "preflight:go_preparation")
        self.assertGreater(parent["inclusive_seconds"], parent["seconds"])
        for pattern in ("driver:init", "driver:validate_go"):
            binding = next(row for row in bound["O_bindings"]
                           if row["pattern"] == pattern)
            self.assertEqual(binding["basis_field"], "seconds")
            self.assertAlmostEqual(binding["basis_seconds"], parent["seconds"])
            self.assertNotAlmostEqual(binding["basis_seconds"], parent["inclusive_seconds"])

    def test_hardware_bound_multiplies_one_full_pass_not_command_count(self):
        bound = derive()
        binding = next(row for row in bound["O_bindings"]
                       if row["pattern"] == "command:train-hardware/*")
        preflight, _, _, _, _ = fixtures()
        rows = [row for row in preflight["accounting"]["components"]
                if row["name"].startswith("command:hardware/")]
        full_pass = ac.deterministic_sum(row["inclusive_seconds"] for row in rows)
        self.assertEqual(len(rows), 12)
        self.assertEqual(binding["count"], len(rows))
        self.assertEqual(binding["bound_multiplier"], 1)
        self.assertAlmostEqual(binding["basis_seconds"], full_pass)
        self.assertAlmostEqual(binding["bound_seconds"], ac.conservative_bound(full_pass))
        self.assertLess(binding["bound_seconds"],
                        len(rows) * ac.conservative_bound(full_pass))

    def test_driver_calibration_identity_mismatch_blocks(self):
        preflight, write, record, go, evidence = fixtures()
        record["driver_data_verification"]["driver_sha256"] = "c" * 64
        with self.assertRaises(ac.AccountingError) as caught:
            ac.derive_bound(preflight, write, record, go, evidence, 1_000_000.0,
                            exec_wall(preflight, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_D_BINDING")

    def test_actual_over_driver_data_bound_blocks(self):
        bound = derive()
        final, write, argv = final_fixture(bound)
        for row in final["accounting"]["components"]:
            if row["name"] == "driver:data:1":
                row["seconds"] = row["inclusive_seconds"] = (
                    bound["driver_data_pass_bound"] + 0.01)
        refresh(final)
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_D_OVER_BOUND")

    def test_actual_over_o_bound_blocks(self):
        bound = derive()
        final, write, argv = final_fixture(bound)
        binding = next(row for row in bound["O_bindings"]
                       if row["pattern"] == "driver:parse_train:*")
        for row in final["accounting"]["components"]:
            if row["name"] == "driver:parse_train:0":
                row["seconds"] = row["inclusive_seconds"] = binding["bound_seconds"] + 0.01
        refresh(final)
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_O_OVER_BOUND")

    def test_training_process_cap_blocks(self):
        bound = derive()
        final, write, argv = final_fixture(bound)
        for row in final["accounting"]["components"]:
            if row["name"] == "driver:execute:train:0":
                row["seconds"] = row["inclusive_seconds"] = 91.0
        refresh(final)
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_T_CAP")

    def test_actual_over_admission_blocks(self):
        bound = derive()
        bound["B_all"] = 0.0
        final, write, argv = final_fixture(bound)
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_ACTUAL_OVER_ADMISSION")

    def test_residual_over_reserve_blocks(self):
        bound = derive()
        bound["C_timer_residual_bound"] = 0.0
        final, write, argv = final_fixture(bound)
        final["accounting"]["timer_residual_seconds"] = 0.01
        refresh(final)
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_RESIDUAL_OVER_RESERVE")

    def test_duplicate_and_nesting_validation_blocks(self):
        bound = derive()
        final, write, argv = final_fixture(bound)
        rows = final["accounting"]["components"]
        duplicate = copy.deepcopy(next(row for row in rows
                                       if row["name"] == "train_orchestration"))
        rows.append(duplicate)
        refresh(final)
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_DUPLICATE")

        final, write, argv = final_fixture(bound)
        for row in final["accounting"]["components"]:
            if row["name"] == "driver:data:1":
                row["seconds"] = 2.0
                row["inclusive_seconds"] = 1.0
        refresh(final)
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_COMPONENT_NESTING")

    def test_external_exec_wall_derives_same_path_post_bound(self):
        preflight, write, record, go, evidence = fixtures()
        preflight_exec = exec_wall(preflight, write)
        bound = ac.derive_bound(preflight, write, record, go, evidence,
                                1_000_000.0, preflight_exec)
        expected_bound = ac.conservative_bound(POST)
        self.assertAlmostEqual(bound["post_sidecar_bound"], expected_bound)
        self.assertEqual(bound["post_sidecar_accounting"], ac.EXTERNAL_POST_ACCOUNTING)
        self.assertEqual(bound["preflight_exec_seconds"], preflight_exec)
        self.assertAlmostEqual(bound["preflight_remote_inclusive_seconds"], preflight_exec)
        self.assertAlmostEqual(bound["preflight_post_sidecar_seconds"], POST)
        final, final_write, argv = final_fixture(bound)
        final_exec = exec_wall(final, final_write)
        actual = ac.reconcile_actual(bound, final, final_write, argv, final_exec)
        self.assertAlmostEqual(actual["post_sidecar_seconds"], POST)
        self.assertAlmostEqual(actual["post_sidecar_bound"], expected_bound)
        self.assertEqual(actual["post_sidecar_accounting"], ac.EXTERNAL_POST_ACCOUNTING)
        self.assertEqual(actual["final_exec_seconds"], final_exec)
        self.assertAlmostEqual(actual["train_remote_inclusive_seconds"], final_exec)
        base = ac.reconcile_actual(bound, final, final_write, argv,
                                   exec_wall(final, final_write, 0.0))
        self.assertAlmostEqual(actual["O_all_actual"] - base["O_all_actual"], POST)
        self.assertAlmostEqual(
            actual["train_remote_inclusive_seconds"] -
            base["train_remote_inclusive_seconds"], POST)
        with self.assertRaises(TypeError):
            ac.reconcile_actual(bound, final, final_write, argv)
        with self.assertRaises(TypeError):
            ac.derive_bound(preflight, write, record, go, evidence, 1_000_000.0)

    def test_external_exec_wall_observes_delay_and_rejects_short_or_over_bound(self):
        bound = derive()
        final, write, argv = final_fixture(bound)
        delayed_exec = exec_wall(final, write, POST + 0.25)
        delayed = ac.reconcile_actual(bound, final, write, argv, delayed_exec)
        self.assertAlmostEqual(delayed["post_sidecar_seconds"], POST + 0.25)
        self.assertAlmostEqual(delayed["train_remote_inclusive_seconds"], delayed_exec)
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv,
                                exec_wall(final, write,
                                          bound["post_sidecar_bound"] + 0.01))
        self.assertEqual(caught.exception.code, "ACCOUNTING_POST_SIDECAR_OVER_BOUND")
        short_exec = final["accounting"]["phase_wall_seconds"] + write - 0.01
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, short_exec)
        self.assertEqual(caught.exception.code, "EXTERNAL_EXEC_BINDING")
        # A raw residual cannot be passed off as the required external exec wall.
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, POST)
        self.assertEqual(caught.exception.code, "EXTERNAL_EXEC_BINDING")
    def test_sdk_wait_dominated_post_over_five_is_accepted_once_in_o(self):
        preflight, write, record, go, evidence = fixtures()
        preflight_post = 6.0  # SDK-wait-dominated tail; causes are not partitioned.
        bound = ac.derive_bound(preflight, write, record, go, evidence, 1_000_000.0,
                                exec_wall(preflight, write, preflight_post))
        self.assertEqual(bound["post_sidecar_bound"],
                         ac.conservative_bound(preflight_post))
        self.assertGreater(bound["post_sidecar_bound"],
                           ac.COMBINED_REMOTE_SAFETY_MARGIN_SECONDS)
        final, final_write, argv = final_fixture(bound)
        train_post = 6.25
        actual = ac.reconcile_actual(bound, final, final_write, argv,
                                     exec_wall(final, final_write, train_post))
        self.assertTrue(actual["complete"])
        self.assertAlmostEqual(actual["post_sidecar_seconds"], train_post)
        base = ac.reconcile_actual(bound, final, final_write, argv,
                                   exec_wall(final, final_write, 0.0))
        self.assertAlmostEqual(actual["O_all_actual"] - base["O_all_actual"], train_post)
        self.assertAlmostEqual(actual["train_remote_inclusive_seconds"] -
                               base["train_remote_inclusive_seconds"], train_post)
        c_seconds, _ = ac.c_reserve(bound["C_timer_residual_bound"])
        actual_bound = copy.deepcopy(bound)
        actual_bound.update({"B_all": actual["B_all_actual"],
                             "D_all": actual["D_all_actual"],
                             "O_all": actual["O_all_actual"]})
        self.assertEqual(ac.admission_total(actual_bound, c_seconds),
                         ac.deterministic_sum((actual["B_all_actual"], actual["D_all_actual"],
                                               actual["O_all_actual"], c_seconds)))
        self.assertEqual(c_seconds, 31)  # Unchanged C formula; no tail hidden in C.

    def test_post_bound_formula_tamper_blocks(self):
        bound = derive()
        bound["post_sidecar_bound"] += 0.01
        final, write, argv = final_fixture(bound)
        with self.assertRaises(ac.AccountingError) as caught:
            ac.reconcile_actual(bound, final, write, argv, exec_wall(final, write))
        self.assertEqual(caught.exception.code, "ACCOUNTING_BOUND_SCOPE")

    def test_combined_remaining_is_derived_and_cap_bound(self):
        bound = derive()
        caps = {"per_process_seconds": 90, "internal_seconds": 540,
                "function_seconds": 600, "local_seconds": 900}
        preflight = bound["preflight_exec_seconds"]
        remaining = ac.combined_remote_remaining(bound, 10.0, caps)
        self.assertAlmostEqual(remaining, 535.0 - preflight)
        self.assertLessEqual(preflight + remaining, 540.0)
        self.assertLessEqual(preflight + remaining, 600.0)
        self.assertLessEqual(10.0 + preflight + remaining, 900.0)
        with self.assertRaises(ac.AccountingError) as caught:
            ac.combined_remote_remaining(bound, 1000.0, caps)
        self.assertEqual(caught.exception.code, "LOCAL_COMBINED_CAP")
        exhausted = copy.deepcopy(bound)
        exhausted["preflight_exec_seconds"] = 540.0
        with self.assertRaises(ac.AccountingError) as caught:
            ac.combined_remote_remaining(exhausted, 0.0, caps)
        self.assertEqual(caught.exception.code, "TRAIN_BUDGET_INSUFFICIENT")

    def test_deterministic_sum_cancellation_and_components(self):
        self.assertEqual(ac.deterministic_sum([1e16, 1.0, -1e16]), 1.0)
        self.assertEqual(ac.deterministic_sum([]), 0.0)
        rows = [component("large", "O", 1e16), component("one", "O", 1.0),
                component("two", "O", 1.0)]
        self.assertEqual(ac._sum(rows), math.fsum([1e16, 1.0, 1.0]))
        self.assertEqual(ac._sum(rows, "inclusive_seconds"), math.fsum([1e16, 1.0, 1.0]))

    def test_bound_mismatch_diagnostics_are_aggregate_only(self):
        local = derive()
        remote = copy.deepcopy(local)
        remote["O_all"] = math.nextafter(remote["O_all"], math.inf)
        recorded = {"accounting_bound_sha256": "0" * 64,
                    "expected_train_components_sha256": "1" * 64}
        diagnostic = ac.bound_mismatch_diagnostics(
            local, 31, remote, 31, local_fallback=local, recorded=recorded)
        self.assertEqual(ac.validate_bound_mismatch_diagnostics(diagnostic), diagnostic)
        self.assertEqual(set(diagnostic), {"local", "remote", "recorded"})
        self.assertEqual(diagnostic["local"]["B_all"], local["B_all"])
        self.assertEqual(diagnostic["local"]["D_all"], local["D_all"])
        self.assertEqual(diagnostic["local"]["O_all"], local["O_all"])
        self.assertEqual(diagnostic["local"]["C_seconds"], 31)
        self.assertEqual(diagnostic["remote"]["O_all"], remote["O_all"])
        self.assertEqual(diagnostic["local"]["bound_sha256"], ac.combined_sha(local))
        self.assertEqual(diagnostic["remote"]["bound_sha256"], ac.combined_sha(remote))
        self.assertEqual(diagnostic["local"]["component_graph_sha256"],
                         ac.combined_sha(local["expected_train_components"]))
        self.assertEqual(diagnostic["recorded"], {
            "bound_sha256": "0" * 64, "component_graph_sha256": "1" * 64})
        bad_values = []
        extra = copy.deepcopy(diagnostic)
        extra["raw_rows"] = ["private"]
        bad_values.append(extra)
        nested = copy.deepcopy(diagnostic)
        nested["local"]["components"] = [{"seconds": 1.0}]
        bad_values.append(nested)
        nonfinite = copy.deepcopy(diagnostic)
        nonfinite["remote"]["O_all"] = float("nan")
        bad_values.append(nonfinite)
        bad_c = copy.deepcopy(diagnostic)
        bad_c["local"]["C_seconds"] = 30.0
        bad_values.append(bad_c)
        bad_sha = copy.deepcopy(diagnostic)
        bad_sha["recorded"]["bound_sha256"] = "not-a-sha"
        bad_values.append(bad_sha)
        for value in bad_values:
            with self.subTest(value=value), self.assertRaises(ac.AccountingError) as caught:
                ac.validate_bound_mismatch_diagnostics(value)
            self.assertEqual(caught.exception.code, "ADMISSION_DIAGNOSTICS_SCOPE")
        fallback = {"B_all": 1.0, "D_all": 2.0, "O_all": 3.0, "C_seconds": 31,
                    "accounting_bound_sha256": "2" * 64,
                    "expected_train_components_sha256": "3" * 64}
        self.assertEqual(ac.bound_side_diagnostics(None, None, fallback), {
            "B_all": 1.0, "D_all": 2.0, "O_all": 3.0, "C_seconds": 31,
            "bound_sha256": "2" * 64, "component_graph_sha256": "3" * 64})

    def test_preserved_cross_python_fsum_replay(self):
        root = Path(__file__).resolve().parent.parent
        repo = root.parent.parent
        run = repo / "logs/bf16-modal-69c2b2e8-20261223-115451"
        script = r'''
import json
import sys
import types
from pathlib import Path
root = Path(sys.argv[1])
run = Path(sys.argv[2])
sys.path.insert(0, str(root / "tools"))
import bf16_modal_accounting as ac
import test_bf16_modal_accounting as fixtures
import bf16_modal_remote as remote

def load(path, name):
    module = types.ModuleType(name)
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module

def derive(module):
    admission = json.loads((run / "stage-b-admission.json").read_text())
    record = json.loads((run / "verify-preflight/preflight-result.json").read_text())
    go = json.loads((run / "verify-preflight/go/go.json").read_text())
    evidence = json.loads((run / "package/go/evidence.json").read_text())
    sidecar = json.loads((run / "downloads/preflight-accounting.json").read_text())
    bound = module.derive_bound(
        sidecar, admission["preflight_accounting_write_seconds"], record, go, evidence,
        (run / "downloads/preflight.tar.gz").stat().st_size,
        admission["preflight_exec_seconds"])
    c_seconds, _ = module.c_reserve(bound["C_timer_residual_bound"])
    remaining = module.combined_remote_remaining(
        bound, admission["admission"]["modal_local_known_seconds"],
        {"per_process_seconds": 90, "internal_seconds": 540,
         "function_seconds": 600, "local_seconds": 900})
    return {"B_all": bound["B_all"], "D_all": bound["D_all"], "O_all": bound["O_all"],
            "C_seconds": c_seconds, "bound_sha256": module.combined_sha(bound),
            "component_graph_sha256": module.combined_sha(bound["expected_train_components"]),
            "admission_total_seconds": module.admission_total(bound, c_seconds),
            "remaining_seconds": remaining}

current = derive(ac)
original = derive(load(run / "package/tools/bf16_modal_accounting.py", "packaged_original"))
bound = fixtures.derive()
final, write, argv = fixtures.final_fixture(bound)
actual = ac.reconcile_actual(bound, final, write, argv, fixtures.exec_wall(final, write))
times = iter([0.0, 1.0, 2.0, 4.0, 7.0, 10.0])
remote.time.monotonic = lambda: next(times)
accounting = remote.Accounting("preflight", started=0.0)
with accounting.measure("parent", "O"):
    with accounting.measure("child", "B"):
        pass
summary = accounting.close()
print(json.dumps({"current": current, "original": original, "actual": actual,
                  "remote_accounting": summary,
                  "cancellation": ac.deterministic_sum([1e16, 1.0, -1e16]),
                  "builtin_cancellation": sum([1e16, 1.0, -1e16])},
                 sort_keys=True, allow_nan=False))
'''
        interpreters = [Path("/home/carlid/.local/bin/python3.11"),
                        Path("/home/carlid/.local/share/uv/tools/modal/bin/python")]
        outputs = []
        for interpreter in interpreters:
            self.assertTrue(interpreter.is_file(), str(interpreter))
            result = subprocess.run(
                [str(interpreter), "-B", "-c", script, str(root), str(run)],
                text=True, capture_output=True, timeout=60,
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            self.assertEqual(result.returncode, 0, result.stderr)
            outputs.append(json.loads(result.stdout))
        expected = {
            "B_all": 45.957641653999964, "D_all": 13.887724158999943,
            "O_all": 97.14956084060876, "C_seconds": 31,
            "bound_sha256": "382bafc661d027f25f0041419315c2858d4d3c09d5bb1e3439179bcc30ca1ddd",
            "component_graph_sha256": "706bec873bd7693c856cdd7f0d40d6ba951d4904d36768583cf8bac64e1bd8ba",
            "admission_total_seconds": 187.99492665360867,
            "remaining_seconds": 484.7427989169955,
        }
        for output in outputs:
            self.assertEqual(output["current"], expected)
            self.assertEqual(output["cancellation"], 1.0)
            self.assertTrue(output["actual"]["complete"])
            self.assertTrue(output["remote_accounting"]["valid"])
            self.assertEqual(output["remote_accounting"]["accounted_seconds"], 10.0)
            self.assertEqual(output["remote_accounting"]["phase_wall_seconds"], 10.0)
            self.assertEqual([row["seconds"] for row in output["remote_accounting"]["components"]],
                             [2.0, 4.0, 4.0])
        self.assertEqual(outputs[0]["current"], outputs[1]["current"])
        self.assertEqual(outputs[0]["actual"], outputs[1]["actual"])
        self.assertEqual(outputs[0]["remote_accounting"], outputs[1]["remote_accounting"])
        self.assertEqual(outputs[0]["original"]["bound_sha256"],
                         "9c78fc7ba2e67cce3ff606ffd143f5f178f7e040a7172ad8bfbf5757eec2d1a4")
        self.assertEqual(outputs[1]["original"]["bound_sha256"], expected["bound_sha256"])
        self.assertEqual(outputs[0]["original"]["O_all"], 97.14956084060877)
        self.assertEqual(outputs[1]["original"]["O_all"], 97.14956084060876)
        self.assertEqual(outputs[0]["builtin_cancellation"], 0.0)
        self.assertEqual(outputs[1]["builtin_cancellation"], 1.0)
        self.assertEqual(outputs[0]["original"]["component_graph_sha256"],
                         outputs[1]["original"]["component_graph_sha256"])
        sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(sha(run / "execution-result.json"),
                         "32a6c68bda372add0c508c25f5970a1d3aedae4bb9c4e0341f38ae200fdf3b32")
        stop = repo / "logs/pod-arch-bf16-release-69c2b2e8-stop-20261223-115915"
        self.assertEqual(sha(stop / "remote-result.json"),
                         "5d4334793022f1b130fba539b7fe63d2fca962306f1a39621435203b9ed9d946")
        self.assertEqual(sha(stop / "summary.json"),
                         "8605f3f1ff8f855ec199f6a66f7f6d3424cb2f2225f13678bf6676330716fc03")
        launch = json.loads((run / "launch.json").read_text())
        self.assertEqual(ac.combined_sha(launch["payload"]),
                         "3baff9e358526cea4264804d5c9057eda7b67200bd0492c1d57b1612948e62c9")


if __name__ == "__main__":
    unittest.main(verbosity=2)
