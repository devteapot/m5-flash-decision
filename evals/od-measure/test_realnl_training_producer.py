#!/usr/bin/env python3
"""Synthetic-only tests for realnl_training_producer.py.

Every fixture is minted in-process; no real OD or DecisionBank data is read,
and no GPU is used. External fixtures carry a "qzx" marker and OD reference
fixtures a "wvv" marker so the aggregate-only assertions can prove that no
raw ID, prose, or token string leaks into published manifests.

Each guard has a non-vacuous control: every exclusion reason is triggered by
a crafted row and paired with a valid twin that passes, and the blocking
gates (serialization proof, disjointness, split salt, cross-split leaks,
output audit, binary build) are each proven to fire.
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import struct
import tempfile
import unittest
import unittest.mock as mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT_ROOT = HERE.parents[1]

spec = importlib.util.spec_from_file_location(
    "realnl_producer", HERE / "realnl_training_producer.py")
prod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prod)

SRC = hashlib.sha256(b"synthetic-source-pin").hexdigest()
CLS_ID, SEP_ID, DECIDE_ID, PAD_ID = 2, 3, 4, 0


# ---------------------------------------------------------------------------
# Synthetic fixture minters. Every minted string contains its marker, so
# "marker absent from artifact text" proves the string is absent.
# ---------------------------------------------------------------------------
def _mint(marker, i):
    s = ""
    n = i + 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(ord("a") + r) + s
    return marker + s + marker


def qword(i):
    """External-content word: isalpha, unique, carries the qzx marker."""
    return _mint("qzx", i)


def wword(i):
    """OD-reference word: isalpha, unique, carries the wvv marker."""
    return _mint("wvv", i)


def make_ext_row(i, *, gid=None, state_words=20, instr_words=6, desc_words=4,
                 n_options=2, qtype="choice", label=0, targets=None,
                 target_origin="human", state=None, question=None,
                 options=None, state_is_json=False):
    """Synthetic DecisionBank-schema row with per-row distinct content."""
    if state is None:
        state = " ".join(qword(i * 1000000 + j) for j in range(state_words))
    if question is None:
        question = " ".join(qword(i * 1000000 + 400000 + j) for j in range(instr_words))
    if options is None:
        options = [
            {"id": "op%dx%d" % (i, k),
             "description": " ".join(qword(i * 1000000 + 500000 + k * 10000 + j)
                                     for j in range(desc_words))}
            for k in range(n_options)
        ]
    if targets is None:
        targets = (([0.75] + [0.25 / (n_options - 1)] * (n_options - 1))
                   if n_options > 1 else [1.0])
    return {
        "id": "rowqzx%04d" % i,
        "group_id": gid if gid is not None else "gqzx%04d" % i,
        "family": "syntheticqzx",
        "source_dataset": "synthetic/qzx",
        "source_license": "mit",
        "target_origin": target_origin,
        "state": state,
        "state_is_json": state_is_json,
        "question": question,
        "options": options,
        "qtype": qtype,
        "label": label,
        "target_distribution": targets,
        "source_ref": "{}",
    }


def make_od_row(i, *, criteria=None, state_words=14, instr_words=6):
    """Synthetic OD-schema reference row (valid per validate_od_item)."""
    state = " ".join(wword(i * 1000000 + j) for j in range(state_words))
    instr = " ".join(wword(i * 1000000 + 400000 + j) for j in range(instr_words))
    if criteria is None:
        criteria = {
            "odop%dx%d" % (i, k): " ".join(wword(i * 1000000 + 500000 + k * 10000 + j)
                                            for j in range(4))
            for k in range(2)
        }
    return {
        "id": "odwvv%04d" % i,
        "state": state,
        "question": {"type": "choice", "instructions": instr, "criteria": criteria},
        "group": "gwvv%04d" % i,
        "labels": list(criteria),
        "expected": next(iter(criteria)),
    }


def make_pass_dataset(n_components=20, rows_per_component=6, od_count=8):
    """120 rows in 20 group-id components; distinct lengths per row.

    20 components put every component at exactly 5% of n, so the frozen
    component_cap=0.05 (cap_rows = 0.05 * n_deduped; oversized means
    strictly greater) does not quarantine them. Empirically verified to
    satisfy the 80/10/10 +/-2pp split (salt found).
    """
    rows = []
    idx = 0
    for c in range(n_components):
        gid = "gqzxcomp%03d" % c
        for _ in range(rows_per_component):
            rows.append(make_ext_row(idx, gid=gid, state_words=20 + idx))
            idx += 1
    od_rows = [make_od_row(500 + k) for k in range(od_count)]
    return rows, od_rows


def make_small_dataset(od_count=8):
    """40 rows in 20 components of 2 (exactly 5% each, at the frozen cap
    boundary); empirically verified splittable."""
    return make_pass_dataset(n_components=20, rows_per_component=2, od_count=od_count)


def make_giant_dataset(n, g, od_count=8):
    """n rows; the first g share one group_id (a single giant component), the
    rest are singletons. Replicates the lead baseline split shape
    (biggest component = 27085 of ~59k estimated members, i.e. ~46%)."""
    rows = []
    for i in range(n):
        gid = "gqzxgiant" if i < g else None
        rows.append(make_ext_row(i, gid=gid, state_words=20 + i))
    return rows, [make_od_row(500 + k) for k in range(od_count)]


def pad_singletons(rows, min_n=20, start=900000):
    """Append disjoint singleton filler rows until len(rows) >= min_n so the
    frozen 0.05 cap (cap_rows = 0.05 * n_deduped >= 1 once n >= 20) does not
    quarantine singleton components on tiny hand-built synthetic sets.
    Fillers have unique ids/words/group_ids, the default feasible shape
    (K=2, T well under 1024), and stream alpha 34 >= the 24 supplementary
    threshold, so they never match OD rows, each other, or the guards.
    Returns a new list; od_rows are unchanged."""
    rows = list(rows)
    i = start
    while len(rows) < min_n:
        rows.append(make_ext_row(i))
        i += 1
    return rows


def make_short_od_row():
    """Short OD reference row (stream alpha 16) for the MED-10 regression."""
    state = " ".join(wword(7000000 + j) for j in range(6))
    instr = " ".join(wword(7000000 + 400000 + j) for j in range(2))
    criteria = {"odopa": " ".join(wword(7000000 + 500000 + j) for j in range(3)),
                "odopb": " ".join(wword(7000000 + 510000 + j) for j in range(3))}
    return {"id": "odwvv9000", "state": state,
            "question": {"type": "choice", "instructions": instr, "criteria": criteria},
            "group": "gwvv9000", "labels": list(criteria), "expected": "odopa"}


def make_word_edit_twin(od_row):
    """External row identical to od_row except ONE word in an option
    description — lead's MED-10 reproduction at 4f07d85 (stack audit PASS,
    all 12 channels 0, insufficient 0, quarantined 0, eligible 1)."""
    desc = od_row["question"]["criteria"]["odopa"].split()
    desc[1] = qword(8000000)
    return {"id": "rowqzx9000", "group_id": "gqzx9000", "family": "syntheticqzx",
            "source_dataset": "synthetic/qzx", "source_license": "mit",
            "target_origin": "human", "state": od_row["state"], "state_is_json": False,
            "question": od_row["question"]["instructions"],
            "options": [{"id": "odopa", "description": " ".join(desc)},
                        {"id": "odopb",
                         "description": od_row["question"]["criteria"]["odopb"]}],
            "qtype": "choice", "label": 0, "target_distribution": [0.5, 0.5],
            "source_ref": "{}"}


def read_bins(out_dir, split, max_seq_len=1024):
    out = Path(out_dir)
    n = (out / ("%s_len.bin" % split)).stat().st_size // 4
    tokens = struct.unpack("<%dH" % (n * max_seq_len),
                           (out / ("%s_tokens.bin" % split)).read_bytes())
    lens = struct.unpack("<%di" % n, (out / ("%s_len.bin" % split)).read_bytes())
    ks = struct.unpack("<%di" % n, (out / ("%s_k.bin" % split)).read_bytes())
    targets = struct.unpack("<%df" % (n * 8), (out / ("%s_target.bin" % split)).read_bytes())
    outcomes = struct.unpack("<%di" % n, (out / ("%s_outcome.bin" % split)).read_bytes())
    return n, tokens, lens, ks, targets, outcomes


class ProducerTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="realnl-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def out_dir(self, name="out"):
        return self.tmp / name

    def produce(self, rows, od_rows, **kw):
        kw.setdefault("source_sha256", SRC)
        kw.setdefault("require_ignored", False)
        kw.setdefault("out_dir", self.out_dir())
        return prod.produce_training_set(rows, od_rows, **kw)

    def plan(self, rows, od_rows, **kw):
        kw.setdefault("source_sha256", SRC)
        return prod.plan_training_set(rows, od_rows, **kw)


# ---------------------------------------------------------------------------
# Strict validation (brief item 1) with non-vacuous controls
# ---------------------------------------------------------------------------
class StrictValidationTests(ProducerTestCase):
    def assertInvalid(self, row, reason):
        ok, got = prod.strict_validate_row(row)
        self.assertFalse(ok)
        self.assertEqual(got, reason)

    def assertValid(self, row):
        ok, reason = prod.strict_validate_row(row)
        self.assertTrue(ok, reason)

    def test_valid_canonical_row_passes(self):
        self.assertValid(make_ext_row(1))

    def test_state_must_be_string(self):
        row = make_ext_row(1)
        row["state"] = {"a": 1}
        self.assertInvalid(row, "state_not_string")
        row["state"] = 5
        self.assertInvalid(row, "state_not_string")
        # control: string state passes
        self.assertValid(make_ext_row(1))

    def test_state_flag_must_be_bool(self):
        for bad in (1, 0, "true", None, 2.0):
            row = make_ext_row(1)
            if bad is None:
                del row["state_is_json"]
            else:
                row["state_is_json"] = bad
            self.assertInvalid(row, "state_flag_not_bool")
        self.assertValid(make_ext_row(1))  # control

    def test_valid_json_state_canonicalized(self):
        row = make_ext_row(1)
        row["state"] = json.dumps({"b": qword(7), "a": qword(8)})
        row["state_is_json"] = True
        entry, reason = prod.validate_and_convert(row, 0)
        self.assertIsNone(reason)
        expected = json.dumps({"a": qword(8), "b": qword(7)},
                              sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        self.assertEqual(entry["converted"]["state_text"], expected)
        self.assertEqual(entry["model_item"]["state"], expected)

    def test_invalid_json_state_rejected(self):
        row = make_ext_row(1)
        row["state"] = "{not valid json"
        row["state_is_json"] = True
        self.assertInvalid(row, "invalid_json_state")
        # control: same string with flag false is plain prose and passes
        row["state_is_json"] = False
        self.assertValid(row)

    def test_dict_state_flag_inconsistency(self):
        row = make_ext_row(1)
        row["state"] = json.dumps({"a": 1})
        row["state_is_json"] = False
        self.assertInvalid(row, "state_flag_inconsistent")
        row["state"] = "[1, 2]"
        self.assertInvalid(row, "state_flag_inconsistent")
        # controls: scalar JSON strings and prose are consistent with flag false
        row["state"] = "123"
        self.assertValid(row)
        row["state"] = "plain prose qzxstate"
        self.assertValid(row)
        # and flag true with parseable JSON passes
        row["state"] = json.dumps({"a": 1})
        row["state_is_json"] = True
        self.assertValid(row)

    def test_json_scalar_state_with_flag_true(self):
        row = make_ext_row(1)
        row["state"] = '"%s"' % qword(3)
        row["state_is_json"] = True
        entry, reason = prod.validate_and_convert(row, 0)
        self.assertIsNone(reason)
        self.assertEqual(entry["converted"]["state_text"], '"%s"' % qword(3))

    def test_instructions_must_be_string(self):
        row = make_ext_row(1)
        row["question"] = 5
        self.assertInvalid(row, "instructions_not_string")
        row["question"] = None
        self.assertInvalid(row, "instructions_not_string")
        self.assertValid(make_ext_row(1))  # control

    def test_missing_qtype_rejected(self):
        row = make_ext_row(1)
        del row["qtype"]
        self.assertInvalid(row, "missing_qtype")
        self.assertValid(make_ext_row(1))  # control

    def test_invalid_qtype_rejected(self):
        for bad in ("bogus", "Choice", 5, ["choice"]):
            row = make_ext_row(1)
            row["qtype"] = bad
            self.assertInvalid(row, "invalid_qtype")
        for good in ("choice", "noul", "score"):
            row = make_ext_row(1)
            row["qtype"] = good
            self.assertValid(row)

    def test_options_shape(self):
        row = make_ext_row(1)
        row["options"] = None
        self.assertInvalid(row, "invalid_options_not_list_or_empty")
        row["options"] = []
        self.assertInvalid(row, "invalid_options_not_list_or_empty")
        row["options"] = "abc"
        self.assertInvalid(row, "invalid_options_not_list_or_empty")
        row["options"] = [1, 2]
        self.assertInvalid(row, "invalid_option_not_dict")
        self.assertValid(make_ext_row(1))  # control

    def test_option_fields_no_str_coercion(self):
        row = make_ext_row(1)
        row["options"] = [{"id": 1, "description": "x"}]
        self.assertInvalid(row, "invalid_option_id")
        row["options"] = [{"id": "a", "description": 5}]
        self.assertInvalid(row, "invalid_option_description")
        row["options"] = [{"id": "", "description": "x"}]
        self.assertInvalid(row, "invalid_option_id")
        row["options"] = [{"id": "a", "description": ""}]
        self.assertInvalid(row, "invalid_option_description")
        row["options"] = [{"id": "a"}]
        self.assertInvalid(row, "invalid_option_description")
        self.assertValid(make_ext_row(1))  # control

    def test_duplicate_option_ids_rejected(self):
        row = make_ext_row(1)
        row["options"] = [{"id": "a", "description": "x"},
                          {"id": "a", "description": "y"}]
        self.assertInvalid(row, "duplicate_option_id")
        row["options"] = [{"id": "a", "description": "x"},
                          {"id": "b", "description": "y"}]
        self.assertValid(row)  # control

    def test_empty_payload_option_rejected(self):
        # These would break the to_model_item -> format.options round-trip
        # (format.options applies `text or key`), so they are malformed.
        row = make_ext_row(1)
        row["options"] = [{"id": "a", "description": "a: "}, {"id": "b", "description": "y"}]
        self.assertInvalid(row, "invalid_option_empty_payload")
        row["options"] = [{"id": "a", "description": "a:"}, {"id": "b", "description": "y"}]
        self.assertInvalid(row, "invalid_option_empty_payload")
        row["options"] = [{"id": "a", "description": "a: x"}, {"id": "b", "description": "y"}]
        self.assertValid(row)  # control

    def test_targets_validation(self):
        row = make_ext_row(1)
        del row["target_distribution"]
        self.assertInvalid(row, "missing_targets")
        row = make_ext_row(1)
        row["target_distribution"] = [0.5]
        self.assertInvalid(row, "invalid_targets_length")
        row["target_distribution"] = "0.5,0.5"
        self.assertInvalid(row, "invalid_targets_length")
        row["target_distribution"] = [0.5, "0.5"]
        self.assertInvalid(row, "invalid_targets_non_numeric")
        row["target_distribution"] = [True, False]
        self.assertInvalid(row, "invalid_targets_non_numeric")
        row["target_distribution"] = [float("nan"), 0.5]
        self.assertInvalid(row, "invalid_targets_not_finite")
        row["target_distribution"] = [float("inf"), 0.5]
        self.assertInvalid(row, "invalid_targets_not_finite")
        row["target_distribution"] = [-0.5, 1.5]
        self.assertInvalid(row, "invalid_targets_negative")
        row["target_distribution"] = [0.5, 0.4]
        self.assertInvalid(row, "invalid_targets_sum")
        # controls
        row["target_distribution"] = [0.5, 0.5]
        self.assertValid(row)
        row["target_distribution"] = [1, 0]
        self.assertValid(row)
        row["target_distribution"] = [0.3, 0.7]
        self.assertValid(row)

    def test_label_validation(self):
        row = make_ext_row(1)
        del row["label"]
        self.assertInvalid(row, "invalid_label_not_int")
        for bad in ("0", 0.5, True, None):
            row = make_ext_row(1)
            row["label"] = bad
            self.assertInvalid(row, "invalid_label_not_int")
        for bad in (-1, 2, 99):
            row = make_ext_row(1)
            row["label"] = bad
            self.assertInvalid(row, "invalid_label_out_of_range")
        for good in (0, 1):
            row = make_ext_row(1)
            row["label"] = good
            self.assertValid(row)

    def test_row_not_dict(self):
        self.assertInvalid([1, 2], "row_not_dict")
        self.assertInvalid("row", "row_not_dict")

    def test_med3_null_fields_rejected(self):
        row = make_ext_row(1)
        row["state"] = None
        self.assertInvalid(row, "state_not_string")
        row = make_ext_row(1)
        row["question"] = None
        self.assertInvalid(row, "instructions_not_string")
        row = make_ext_row(1)
        row["qtype"] = None
        ok, reason = prod.strict_validate_row(row)
        self.assertFalse(ok)
        self.assertIn(reason, ("missing_qtype", "invalid_qtype"))

    def test_med4_int_string_id_collision_rejected(self):
        # convert_row's str() coercion would collapse int 3 and string "3"
        # into one criteria key (reviewer-data MED-4a); the strict validator
        # rejects the non-string id before conversion.
        row = make_ext_row(1)
        row["options"] = [{"id": 3, "description": "x"},
                          {"id": "3", "description": "y"}]
        self.assertInvalid(row, "invalid_option_id")
        # non-vacuous control: the unguarded converter really does collapse them
        coerced = prod.db.convert_row(row)
        self.assertEqual(coerced["option_ids"], ["3", "3"])
        item = prod.db.to_model_item(coerced)
        self.assertEqual(len(item["question"]["criteria"]), 1)

    def test_invalid_rows_excluded_with_reason_counts(self):
        rows, od_rows = make_small_dataset()
        bad = make_ext_row(900)
        del bad["qtype"]
        rows.append(bad)
        plan = self.plan(rows, od_rows)
        self.assertEqual(plan["invalid_reasons"], {"missing_qtype": 1})
        self.assertEqual(len(plan["entries"]), len(rows) - 1)


# ---------------------------------------------------------------------------
# Canonical serialization proof (brief item 2)
# ---------------------------------------------------------------------------
class SerializationProofTests(ProducerTestCase):
    def convert(self, row):
        entry, reason = prod.validate_and_convert(row, 0)
        self.assertIsNone(reason)
        return entry

    def test_canonical_options_get_pinned_prefix(self):
        row = make_ext_row(1, options=[{"id": "aqzx", "description": "first qzxdesc"},
                                       {"id": "bqzx", "description": "second qzxdesc"}])
        entry = self.convert(row)
        self.assertEqual(entry["converted"]["option_lines"],
                         ["aqzx: first qzxdesc", "bqzx: second qzxdesc"])

    def test_already_prefixed_options_not_double_prefixed(self):
        row = make_ext_row(1, options=[{"id": "0", "description": "0: low qzxdesc"},
                                       {"id": "1", "description": "1: high qzxdesc"}])
        entry = self.convert(row)
        self.assertEqual(entry["converted"]["option_lines"],
                         ["0: low qzxdesc", "1: high qzxdesc"])

    def test_colon_without_space_normalized(self):
        row = make_ext_row(1, options=[{"id": "a", "description": "a:first qzxdesc"},
                                       {"id": "b", "description": "b: second qzxdesc"}])
        entry = self.convert(row)
        self.assertEqual(entry["converted"]["option_lines"],
                         ["a: first qzxdesc", "b: second qzxdesc"])

    def test_id_eq_desc_gets_pinned_prefix(self):
        row = make_ext_row(1, qtype="noul",
                           options=[{"id": "yesqzx", "description": "yesqzx"},
                                    {"id": "noqzx", "description": "noqzx"}])
        entry = self.convert(row)
        self.assertEqual(entry["converted"]["option_lines"],
                         ["yesqzx: yesqzx", "noqzx: noqzx"])

    def test_full_metadata_equality_and_external_qtype(self):
        for qtype in ("choice", "noul", "score"):
            row = make_ext_row(1, qtype=qtype)
            entry = self.convert(row)
            self.assertEqual(entry["external_qtype"], qtype)
            self.assertEqual(entry["model_item"]["external_qtype"], qtype)
            fmt_opts = prod.format_mod.options(entry["model_item"]["question"])
            self.assertEqual([o["id"] for o in fmt_opts], entry["converted"]["option_ids"])
            self.assertEqual([o["description"] for o in fmt_opts],
                             entry["converted"]["option_lines"])
            self.assertEqual(prod.measure.options(entry["model_item"]["question"]),
                             fmt_opts)
            self.assertEqual(
                prod.format_mod.state_text(entry["model_item"]["state"]),
                entry["converted"]["state_text"])
            # formatter mapping is choice-only; original qtype preserved as metadata
            self.assertEqual(entry["model_item"]["question"]["type"], "choice")

    def test_length_stacks_agree(self):
        entry = self.convert(make_ext_row(1, state_words=37))
        self.assertEqual(entry["seq_len"], prod._format_side_length(entry["model_item"]))
        self.assertEqual(entry["seq_len"], prod.db.sequence_length(entry["converted"]))

    def test_proof_mismatch_is_blocking(self):
        rows, od_rows = make_small_dataset()
        real_options = prod.format_mod.options

        def tampered(question):
            return [{"id": o["id"], "description": o["description"] + "x"}
                    for o in real_options(question)]

        with mock.patch.object(prod.format_mod, "options", side_effect=tampered):
            manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "BLOCKED")
        self.assertIn("serialization_proof_mismatch", manifest["blocking_reasons"])
        self.assertFalse(self.out_dir().exists())

    def test_convert_row_contract_holds_for_strict_valid_rows(self):
        # Non-vacuous control: the strict validator never accepts a row the
        # canonical converter would reject.
        for i in range(5):
            entry = self.convert(make_ext_row(i, qtype=("choice", "noul", "score")[i % 3]))
            self.assertTrue(entry["converted"]["valid"])


# ---------------------------------------------------------------------------
# Feasibility exclusions (K>8, over-T, role guard)
# ---------------------------------------------------------------------------
class FeasibilityTests(ProducerTestCase):
    def test_k_over_max_excluded_not_accepted(self):
        rows, od_rows = make_small_dataset()
        big = make_ext_row(900, n_options=9,
                           targets=[0.5] + [0.0625] * 8, label=8)
        rows.append(big)
        plan = self.plan(rows, od_rows)
        self.assertEqual(plan["feasibility_reasons"].get("k_over_max"), 1)
        big_entry = [e for e in plan["deduped"] if e["row"]["id"] == big["id"]][0]
        pos = plan["deduped"].index(big_entry)
        self.assertNotIn(pos, plan["members"])
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        self.assertEqual(manifest["exclusions"]["k_over_max"], 1)
        self.assertEqual(manifest["exclusions"]["final_members"], len(rows) - 1)

    def test_over_t_excluded(self):
        rows, od_rows = make_small_dataset()
        long_row = make_ext_row(901, state_words=2000)
        rows.append(long_row)
        plan = self.plan(rows, od_rows)
        self.assertEqual(plan["feasibility_reasons"].get("over_t"), 1)
        entry = [e for e in plan["deduped"] if e["row"]["id"] == long_row["id"]][0]
        self.assertGreater(entry["seq_len"], 1024)
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        self.assertEqual(manifest["exclusions"]["over_t"], 1)
        for s in ("train", "val", "test"):
            self.assertEqual(manifest["binaries"]["format_reports"][s]["rows_truncated"], 0)

    def test_role_guard_reject_excluded_and_guard_fires(self):
        rows, od_rows = make_small_dataset()
        guard_state = " ".join(
            [qword(910000 + j) for j in range(10)] + ["option", ":", "3"]
            + [qword(910100 + j) for j in range(10)])
        guard_row = make_ext_row(902, state=guard_state)
        rows.append(guard_row)
        # Non-vacuous control: the format-stack guard itself fires on this row.
        entry, reason = prod.validate_and_convert(guard_row, 0)
        self.assertIsNone(reason)
        with self.assertRaises(ValueError):
            prod.format_mod.validate_a1_state_for_option_roles(entry["model_item"])
        plan = self.plan(rows, od_rows)
        self.assertEqual(plan["feasibility_reasons"].get("role_guard_reject"), 1)
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        self.assertEqual(manifest["exclusions"]["role_guard_reject"], 1)
        self.assertEqual(manifest["exclusions"]["final_members"], len(rows) - 1)

    def test_feasible_twin_passes(self):
        rows, od_rows = make_small_dataset()
        plan = self.plan(rows, od_rows)
        self.assertEqual(plan["feasibility_reasons"], {})
        self.assertEqual(len(plan["members"]), len(rows))


# ---------------------------------------------------------------------------
# Dedup (brief item 3)
# ---------------------------------------------------------------------------
class DedupTests(ProducerTestCase):
    def test_normalized_duplicates_keep_first(self):
        rows, od_rows = make_pass_dataset()
        base = rows[0]
        # Punctuation-only variant: same exact_np, different primary exact key.
        variant = dict(base)
        variant["id"] = "rowqzx9999"
        variant["state"] = base["state"].replace(" ", ", ", 1) + "!"
        variant["question"] = base["question"] + "?"
        rows = rows + [variant]
        plan = self.plan(rows, od_rows)
        self.assertEqual(plan["duplicates_removed"], 1)
        kept = [e for e in plan["deduped"]
                if e["row"]["id"] in (base["id"], variant["id"])]
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["row"]["id"], base["id"])  # first in pinned order
        # The NP channel (not the primary channel) caught the duplicate.
        self.assertNotEqual(
            prod.db.decisionbank_key_fn(base)["exact"],
            prod.db.decisionbank_key_fn(variant)["exact"])
        self.assertEqual(
            prod.db.decisionbank_key_fn(base)["exact_np"],
            prod.db.decisionbank_key_fn(variant)["exact_np"])
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        self.assertEqual(manifest["dedup"]["duplicates_removed"], 1)
        self.assertEqual(manifest["exclusions"]["final_members"], 120)

    def test_exact_duplicates_removed(self):
        rows, od_rows = make_pass_dataset()
        rows = rows + [dict(rows[0])]
        plan = self.plan(rows, od_rows)
        self.assertEqual(plan["duplicates_removed"], 1)
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        self.assertEqual(manifest["dedup"]["duplicates_removed"], 1)

    def test_distinct_rows_not_deduped(self):
        rows, od_rows = make_small_dataset()
        plan = self.plan(rows, od_rows)
        self.assertEqual(plan["duplicates_removed"], 0)
        self.assertEqual(len(plan["deduped"]), len(rows))


# ---------------------------------------------------------------------------
# Disjointness audit and quarantine mask (brief item 3)
# ---------------------------------------------------------------------------
class AuditTests(ProducerTestCase):
    def test_exact_od_match_hard_blocks(self):
        rows, od_rows = make_small_dataset()
        od = od_rows[0]
        twin = make_ext_row(
            940, gid="gqzxtwin",
            state=od["state"],
            question=od["question"]["instructions"],
            options=[{"id": k, "description": v}
                     for k, v in od["question"]["criteria"].items()],
            targets=[0.5, 0.5])
        rows.append(twin)
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "BLOCKED")
        self.assertIn("od_disjointness_blocking", manifest["blocking_reasons"])
        self.assertGreater(manifest["blocking_details"]["blocking_match_rows"], 0)
        self.assertFalse(self.out_dir().exists())

    def test_disjoint_control_passes(self):
        rows, od_rows = make_small_dataset()
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        self.assertEqual(manifest["disjointness_audit"]["blocking_match_rows"], 0)

    def test_insufficient_evidence_quarantined_not_blocking(self):
        rows, od_rows = make_pass_dataset()
        short = make_ext_row(950, state_words=1, instr_words=1, desc_words=1)
        rows.append(short)
        plan = self.plan(rows, od_rows)
        self.assertEqual(plan["audit_report"]["insufficient_evidence_rows"], 1)
        self.assertEqual(plan["audit_report"]["blocking_match_rows"], 0)
        self.assertEqual(plan["audit_report"]["status"], "REVIEW_REQUIRED")
        short_pos = [i for i, e in enumerate(plan["deduped"])
                     if e["row"]["id"] == short["id"]][0]
        self.assertNotIn(short_pos, plan["members"])
        self.assertNotIn(short_pos, set(plan["details"]["eligible"]))
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "ISSUES")
        self.assertEqual(manifest["disjointness_audit"]["insufficient_evidence_rows"], 1)
        self.assertEqual(manifest["exclusions"]["quarantined_rows"], 1)
        self.assertEqual(manifest["exclusions"]["final_members"], len(rows) - 1)
        self.assertTrue(self.out_dir().exists())  # ISSUES still publishes, masked

    def test_sufficient_evidence_control_eligible(self):
        rows, od_rows = make_small_dataset()
        plan = self.plan(rows, od_rows)
        self.assertEqual(plan["audit_report"]["insufficient_evidence_rows"], 0)
        self.assertEqual(len(plan["details"]["eligible"]), len(rows))

    def test_generic_optionset_quarantine_is_nonblocking(self):
        # 101 OD rows sharing one option set across 101 distinct groups make
        # the option set generic (> GENERIC_MAX=100); an external row sharing
        # only that generic option set is quarantined but not blocking.
        shared = {"odopa": wword(900001), "odopb": wword(900002)}
        od_rows = [make_od_row(700 + k, criteria=shared) for k in range(101)]
        od_rows += [make_od_row(500 + k) for k in range(4)]
        rows, _ = make_pass_dataset(od_count=0)
        generic_row = make_ext_row(
            960, options=[{"id": "odopa", "description": wword(900001)},
                          {"id": "odopb", "description": wword(900002)}],
            targets=[0.5, 0.5])
        rows.append(generic_row)
        plan = self.plan(rows, od_rows)
        report = plan["audit_report"]
        self.assertEqual(report["blocking_match_rows"], 0)
        self.assertGreaterEqual(report["generic_optionset_match_rows"], 1)
        self.assertEqual(report["status"], "REVIEW_REQUIRED")
        generic_pos = [i for i, e in enumerate(plan["deduped"])
                       if e["row"]["id"] == generic_row["id"]][0]
        self.assertNotIn(generic_pos, set(plan["details"]["eligible"]))
        self.assertNotIn(generic_pos, plan["members"])
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "ISSUES")
        self.assertEqual(manifest["disjointness_audit"]["blocking_match_rows"], 0)
        self.assertGreaterEqual(
            manifest["disjointness_audit"]["generic_optionset_match_rows"], 1)
        self.assertEqual(manifest["exclusions"]["final_members"], len(rows) - 1)

    def test_component_cap_frozen_at_005_with_quarantine_records(self):
        rows, od_rows = make_small_dataset()
        manifest = self.produce(rows, od_rows)
        audit = manifest["disjointness_audit"]
        self.assertEqual(audit["component_cap"], 0.05)
        self.assertTrue(audit["component_cap_frozen"])
        self.assertIn("FROZEN", audit["component_cap_documentation"])
        capq = audit["component_cap_quarantine"]
        self.assertEqual(capq["frozen_cap"], 0.05)
        self.assertEqual(capq["cap_denominator_rows"], len(rows))
        self.assertEqual(capq["cap_rows"], 0.05 * len(rows))
        self.assertEqual(capq["oversized_roots"], 0)
        # any non-frozen cap value is refused (lead ruling 15:29:35)
        for bad in (1.0, 0, 1.5, 0.5, 0.05 + 1e-9):
            with self.assertRaises(ValueError):
                self.produce(rows, od_rows, component_cap=bad, out_dir=self.out_dir("bad"))

    def test_audit_called_via_details_not_report_only(self):
        rows, od_rows = make_small_dataset()
        manifest = self.produce(rows, od_rows)
        self.assertIn("_audit_details",
                      manifest["disjointness_audit"]["called_via"])


# ---------------------------------------------------------------------------
# Component-intact split and cross-split checks (brief item 4)
# ---------------------------------------------------------------------------
class SplitTests(ProducerTestCase):
    def test_component_intact_end_to_end(self):
        rows, od_rows = make_pass_dataset()
        plan = self.plan(rows, od_rows)
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        # Map emitted valid lengths back to rows (lengths are distinct).
        len_to_row = {}
        for pos, entry in enumerate(plan["deduped"]):
            self.assertNotIn(entry["seq_len"], len_to_row)
            len_to_row[entry["seq_len"]] = entry["index"]
        row_component = {}
        for pos, entry in enumerate(plan["deduped"]):
            row_component[entry["index"]] = entry["row"]["group_id"]
        component_splits = {}
        for s in ("train", "val", "test"):
            n, _, lens, _, _, _ = read_bins(self.out_dir(), s)
            self.assertEqual(n, manifest["split"]["split_rows"][s])
            for length in lens:
                comp = row_component[len_to_row[length]]
                component_splits.setdefault(comp, set()).add(s)
        for comp, splits in component_splits.items():
            self.assertEqual(len(splits), 1,
                             "component %s crossed splits: %s" % (comp, splits))
        self.assertEqual(len(component_splits), 20)

    def test_split_manifest_fields(self):
        rows, od_rows = make_pass_dataset()
        manifest = self.produce(rows, od_rows)
        split = manifest["split"]
        self.assertGreaterEqual(split["salt_used"], 0)
        self.assertLessEqual(split["salt_used"], 100)
        self.assertEqual(split["tolerance_pp"], 2.0)
        self.assertEqual(split["components"], 20)
        self.assertEqual(sum(split["split_rows"].values()), 120)
        for s, target in (("train", 80.0), ("val", 10.0), ("test", 10.0)):
            self.assertLessEqual(abs(split["split_row_ratios_pct"][s] - target), 2.0)
        self.assertTrue(all(v == 0 for v in split["leak_checks"].values()))
        self.assertFalse(split["group_id_only_report_split_used_for_training"])

    def test_no_salt_satisfying_tolerance_blocks_and_publishes_nothing(self):
        # 23 equal 6-row components (n=138, each 4.3% < the frozen 5% cap, so
        # nothing is cap-quarantined): the only count triple inside the train
        # and val bands is (18, 2, 3), which puts test at 18/138 = 13.04% >
        # 12% band edge — so NO whole-root salt can satisfy 80/10/10 +/-2pp.
        rows, od_rows = make_pass_dataset(n_components=23, rows_per_component=6)
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "BLOCKED")
        self.assertIn("no_split_salt_within_tolerance", manifest["blocking_reasons"])
        self.assertEqual(manifest["blocking_details"]["searched_salts"], 101)
        self.assertFalse(self.out_dir().exists())
        leftovers = [p for p in self.tmp.iterdir() if p.name.startswith(".realnl-staging-")]
        self.assertEqual(leftovers, [])

    def test_leak_check_fires_on_tampered_assignment(self):
        rows, od_rows = make_pass_dataset()
        plan = self.plan(rows, od_rows)
        # Tamper: move one member of a multi-row component to another split.
        union_find = plan["details"]["union_find"]
        by_root = {}
        for i in plan["members"]:
            by_root.setdefault(union_find.find(i), []).append(i)
        root, idxs = next((r, v) for r, v in by_root.items() if len(v) > 1)
        tampered = dict(plan["split_of"])
        current = tampered[idxs[1]]
        tampered[idxs[1]] = next(s for s in ("train", "val", "test") if s != current)
        leaks, _ = prod.verify_split_leaks(
            plan["details"], plan["members"], tampered,
            [e["row"] for e in plan["deduped"]])
        self.assertGreaterEqual(leaks["raw_group_id_cross_split"], 1)
        self.assertGreaterEqual(leaks["group_cross_split"], 1)

    def test_leak_blocks_publication_end_to_end(self):
        rows, od_rows = make_pass_dataset()
        real_assign = prod.assign_splits

        def leaking_assign(details, members, source_sha256, **kw):
            result = real_assign(details, members, source_sha256, **kw)
            union_find = details["union_find"]
            by_root = {}
            for i in members:
                by_root.setdefault(union_find.find(i), []).append(i)
            _, idxs = next((r, v) for r, v in by_root.items() if len(v) > 1)
            current = result["split_of"][idxs[1]]
            result["split_of"][idxs[1]] = next(
                s for s in ("train", "val", "test") if s != current)
            return result

        with mock.patch.object(prod, "assign_splits", side_effect=leaking_assign):
            manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "BLOCKED")
        self.assertIn("cross_split_leak", manifest["blocking_reasons"])
        self.assertFalse(self.out_dir().exists())

    def test_assign_splits_deterministic(self):
        rows, od_rows = make_pass_dataset()
        plan1 = self.plan(rows, od_rows)
        plan2 = self.plan(rows, od_rows)
        self.assertEqual(plan1["split_of"], plan2["split_of"])
        self.assertEqual(plan1["split"]["salt"], plan2["split"]["salt"])

    def test_stable_component_hash_order_independent(self):
        rows, od_rows = make_pass_dataset()
        plan = self.plan(rows, od_rows)
        details = plan["details"]
        root = plan["split"]["roots"][0]
        h1 = prod.stable_component_hash(details, root)
        # Rebuild an equivalent details view with reversed component members.
        shuffled = dict(details)
        shuffled["components"] = {
            r: list(reversed(m)) for r, m in details["components"].items()}
        h2 = prod.stable_component_hash(shuffled, root)
        self.assertEqual(h1, h2)


class SplitFeasibilityProofTests(ProducerTestCase):
    """Pre-binary salt feasibility proof on the actual component distribution
    (lead baseline: biggest component 27085, quarantined 2117, insufficient 54,
    blocking OD matches 0). Quarantined rows never enter the split math, so
    the split-critical shape is the member component size distribution."""

    def test_giant_component_cap_quarantined_not_blocked(self):
        # Giant = 46% of rows, replicating biggest=27085 of ~59k members.
        # Under the frozen 0.05 cap ruling (lead 15:29:35) an oversized root
        # is quarantined in full — NOT a hard block and NOT a salt failure:
        # it never enters the split math; the run publishes ISSUES with
        # aggregate quarantine counts while the remainder splits cleanly.
        rows, od_rows = make_giant_dataset(100, 46)
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "ISSUES")
        self.assertEqual(manifest["blocking_reasons"], [])
        capq = manifest["disjointness_audit"]["component_cap_quarantine"]
        self.assertEqual(capq["frozen_cap"], 0.05)
        self.assertEqual(capq["cap_denominator_rows"], 100)
        self.assertEqual(capq["cap_rows"], 5.0)
        self.assertEqual(capq["oversized_roots"], 1)
        self.assertEqual(capq["oversized_root_rows"], 46)
        self.assertEqual(capq["largest_oversized_root_rows"], 46)
        self.assertEqual(capq["eligible_rows_removed"], 46)
        self.assertEqual(manifest["exclusions"]["component_cap_quarantined_rows"], 46)
        stats = manifest["split"]["component_stats"]
        self.assertEqual(stats["members"], 54)
        self.assertEqual(stats["largest_component_rows"], 1)
        for s, target in (("train", 80.0), ("val", 10.0), ("test", 10.0)):
            self.assertLessEqual(
                abs(manifest["split"]["split_row_ratios_pct"][s] - target), 2.0)
        self.assertTrue(self.out_dir().exists())  # ISSUES still publishes, masked

    def test_moderate_giant_salt_proof_succeeds_before_binaries(self):
        # Giant = 3% of members (under the frozen 5% cap, so NOT quarantined):
        # E[train] = 80.6% inside the band, so the deterministic salt search
        # finds a feasible salt in the plan stage.
        rows, od_rows = make_giant_dataset(200, 6)
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        split = manifest["split"]
        proof = split["salt_feasibility_proof"]
        self.assertIn("before any binary", proof["stage"])
        self.assertEqual(proof["searched_salts"], 101)
        self.assertEqual(proof["salts_tried"], proof["salt_used"] + 1)
        self.assertTrue(proof["ratios_within_tolerance"])
        self.assertEqual(proof["salt_used"], split["salt_used"])
        self.assertGreaterEqual(proof["salt_used"], 0)
        self.assertLessEqual(proof["salt_used"], 100)
        stats = split["component_stats"]
        self.assertEqual(stats["members"], 200)
        self.assertEqual(stats["largest_component_rows"], 6)
        self.assertEqual(stats["largest_component_pct"], 3.0)
        self.assertLessEqual(stats["expected_train_pct_if_largest_to_train"],
                             stats["train_band_pct"][1])
        for s, target in (("train", 80.0), ("val", 10.0), ("test", 10.0)):
            self.assertLessEqual(abs(split["split_row_ratios_pct"][s] - target), 2.0)
        # Binaries exist only because the plan-stage proof succeeded.
        self.assertTrue((self.out_dir() / "train_tokens.bin").exists())

    def test_component_stats_reported_on_normal_run(self):
        rows, od_rows = make_pass_dataset()
        manifest = self.produce(rows, od_rows)
        stats = manifest["split"]["component_stats"]
        self.assertEqual(stats["members"], 120)
        self.assertEqual(stats["component_count"], 20)
        self.assertEqual(stats["largest_component_rows"], 6)
        self.assertEqual(stats["largest_component_pct"], 5.0)
        self.assertEqual(len(stats["top_component_sizes"]), 5)
        self.assertEqual(stats["component_size_sum_squares"], 20 * 36)
        self.assertIn("salt_feasibility_proof", manifest["split"])

    def test_eligible_mask_path_never_calls_plan_external_split(self):
        # plan_external_split refuses REVIEW_REQUIRED audits; the brief's
        # eligible-mask path (direct _audit_details) must be used instead.
        rows, od_rows = make_pass_dataset()
        short = make_ext_row(950, state_words=1, instr_words=1, desc_words=1)
        rows.append(short)  # insufficient evidence -> audit REVIEW_REQUIRED
        with mock.patch.object(prod.external, "plan_external_split",
                               side_effect=AssertionError("must not be called")):
            manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "ISSUES")
        self.assertEqual(manifest["disjointness_audit"]["status"], "REVIEW_REQUIRED")
        self.assertTrue(self.out_dir().exists())


# ---------------------------------------------------------------------------
# Train-only vocab (brief item 5)
# ---------------------------------------------------------------------------
class VocabTests(ProducerTestCase):
    def test_base_vocab_is_specials_plus_roles(self):
        vocab, roles, base = prod.build_train_vocab(
            [prod.validate_and_convert(make_ext_row(1), 0)[0]["model_item"]], 16384)
        self.assertEqual(base["[PAD]"], 0)
        self.assertEqual(base["[UNK]"], 1)
        self.assertEqual(base["[CLS]"], 2)
        self.assertEqual(base["[SEP]"], 3)
        self.assertEqual(base["[DECIDE]"], 4)
        for tok in ("option", ":", "-", ".", "1", "2", "3", "4", "5", "6", "7", "8"):
            self.assertIn(tok, base)
        self.assertEqual(len(base), 17)
        self.assertIn("role_image_sha256", roles)

    def test_val_only_token_absent_from_vocab(self):
        train_row = make_ext_row(1)
        val_row = make_ext_row(2)
        train_entry, _ = prod.validate_and_convert(train_row, 0)
        val_entry, _ = prod.validate_and_convert(val_row, 1)
        vocab, _, _ = prod.build_train_vocab([train_entry["model_item"]], 16384)
        val_only_word = val_row["state"].split()[0]
        train_word = train_row["state"].split()[0]
        self.assertNotIn(val_only_word, vocab)
        self.assertIn(train_word, vocab)

    def test_bad_vocab_target_is_caller_error(self):
        with self.assertRaises(ValueError):
            prod.build_train_vocab([], 5)
        rows, od_rows = make_small_dataset()
        with self.assertRaises(ValueError):
            self.produce(rows, od_rows, vocab_target=5)

    def test_end_to_end_train_only_vocab(self):
        rows, od_rows = make_pass_dataset()
        plan = self.plan(rows, od_rows)
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        vocab = prod.format_mod.load_vocab_json(self.out_dir() / "vocab.json")
        self.assertEqual(manifest["vocab"]["final_size"], len(vocab))
        self.assertEqual(manifest["vocab"]["source"].startswith("TRAIN items only"), True)
        self.assertFalse(manifest["vocab"]["od_derived_vocab_used"])
        self.assertFalse(manifest["vocab"]["val_test_text_used_for_vocab"])
        for pos in plan["members"]:
            entry = plan["deduped"][pos]
            word = entry["row"]["state"].split()[0]
            if plan["split_of"][pos] == "train":
                self.assertIn(word, vocab)
            else:
                self.assertNotIn(word, vocab)
        # No OD-reference token ever enters the training vocab.
        self.assertFalse(any("wvv" in tok for tok in vocab))
        coverage = manifest["vocab"]["coverage_no_token_strings"]
        self.assertEqual(coverage["train"]["oov_unique_tokens"], 0)
        self.assertGreater(coverage["val"]["oov_unique_tokens"], 0)
        self.assertGreater(coverage["test"]["oov_unique_tokens"], 0)

    def test_vocab_deterministic(self):
        rows, od_rows = make_small_dataset()
        m1 = self.produce(rows, od_rows, out_dir=self.out_dir("a"))
        m2 = self.produce(rows, od_rows, out_dir=self.out_dir("b"))
        self.assertEqual(m1["vocab"]["vocab_sha256"], m2["vocab"]["vocab_sha256"])
        self.assertEqual((self.out_dir("a") / "vocab.json").read_bytes(),
                         (self.out_dir("b") / "vocab.json").read_bytes())


# ---------------------------------------------------------------------------
# Strict binaries (brief item 5)
# ---------------------------------------------------------------------------
class BinaryTests(ProducerTestCase):
    def test_binary_shapes_targets_outcomes_order_exact(self):
        rows, od_rows = make_pass_dataset()
        plan = self.plan(rows, od_rows)
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        self.assertTrue(manifest["binaries"]["validate_k_bounds"])
        self.assertTrue(manifest["binaries"]["validate_verbatim"])
        self.assertFalse(manifest["binaries"]["p1_truncation"])
        for s in ("train", "val", "test"):
            idxs = [i for i in plan["members"] if plan["split_of"][i] == s]
            n, tokens, lens, ks, targets, outcomes = read_bins(self.out_dir(), s)
            self.assertEqual(n, len(idxs))
            self.assertEqual((self.out_dir() / ("%s_tokens.bin" % s)).stat().st_size,
                             n * 1024 * 2)
            self.assertEqual((self.out_dir() / ("%s_target.bin" % s)).stat().st_size,
                             n * 8 * 4)
            for pos, i in enumerate(idxs):
                entry = plan["deduped"][i]
                row = entry["row"]
                k = entry["converted"]["k"]
                exp_len = entry["seq_len"]
                self.assertEqual(lens[pos], exp_len)
                self.assertEqual(ks[pos], k)
                row_tokens = tokens[pos * 1024:(pos + 1) * 1024]
                self.assertEqual(row_tokens[0], CLS_ID)
                self.assertEqual(row_tokens[exp_len - 1], DECIDE_ID)
                self.assertTrue(all(t == PAD_ID for t in row_tokens[exp_len:]))
                exp_targets = list(row["target_distribution"]) + [0.0] * (8 - k)
                for got, exp in zip(targets[pos * 8:(pos + 1) * 8], exp_targets):
                    self.assertAlmostEqual(got, exp, places=6)
                self.assertEqual(outcomes[pos], row["label"])
                report = manifest["binaries"]["format_reports"][s]
                self.assertEqual(report["rows_truncated"], 0)
                self.assertEqual(report["verbatim_rows_validated"], n)

    def test_meta_and_vocab_validate(self):
        rows, od_rows = make_small_dataset()
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        vocab = prod.format_mod.load_vocab_json(self.out_dir() / "vocab.json")
        meta = json.loads((self.out_dir() / "meta.json").read_text())
        self.assertTrue(prod.format_mod.validate_metadata(meta, vocab))
        self.assertEqual(meta["max_seq_len"], 1024)
        self.assertEqual(meta["num_examples"], len(rows))
        self.assertEqual(meta["vocab_size"], len(vocab))

    def test_output_file_hashes_match(self):
        rows, od_rows = make_small_dataset()
        manifest = self.produce(rows, od_rows)
        for name, record in manifest["output_files"].items():
            data = (self.out_dir() / name).read_bytes()
            self.assertEqual(record["bytes"], len(data))
            self.assertEqual(record["sha256"], hashlib.sha256(data).hexdigest())


# ---------------------------------------------------------------------------
# Atomic publication and failure cleanup (brief items 5-6)
# ---------------------------------------------------------------------------
class AtomicityTests(ProducerTestCase):
    def assertCleanFailure(self, manifest, reason):
        self.assertEqual(manifest["status"], "BLOCKED")
        self.assertIn(reason, manifest["blocking_reasons"])
        self.assertFalse(self.out_dir().exists())
        leftovers = [p for p in self.tmp.iterdir() if p.name.startswith(".realnl-staging-")]
        self.assertEqual(leftovers, [])

    def test_blocking_audit_leaves_no_output(self):
        rows, od_rows = make_small_dataset()
        od = od_rows[0]
        twin = make_ext_row(970, state=od["state"],
                            question=od["question"]["instructions"],
                            options=[{"id": k, "description": v}
                                     for k, v in od["question"]["criteria"].items()],
                            targets=[0.5, 0.5])
        rows.append(twin)
        manifest = self.produce(rows, od_rows)
        self.assertCleanFailure(manifest, "od_disjointness_blocking")

    def test_output_audit_gate_fires(self):
        rows, od_rows = make_small_dataset()
        with mock.patch.object(prod.measure, "aggregate_output_audit",
                               return_value={"ok": False, "raw_jsonl_row_matches": 1}):
            manifest = self.produce(rows, od_rows)
        self.assertCleanFailure(manifest, "aggregate_output_audit_failed")

    def test_binary_build_failure_leaves_no_partial_output(self):
        rows, od_rows = make_small_dataset()
        with mock.patch.object(prod.format_mod, "build_split",
                               side_effect=ValueError("boom")):
            manifest = self.produce(rows, od_rows)
        self.assertCleanFailure(manifest, "binary_build_failed")

    def test_existing_output_dir_refused(self):
        rows, od_rows = make_small_dataset()
        out = self.out_dir()
        out.mkdir()
        sentinel = out / "sentinel.txt"
        sentinel.write_text("keep")
        with self.assertRaises(ValueError):
            self.produce(rows, od_rows)
        self.assertEqual(sentinel.read_text(), "keep")

    def test_non_ignored_output_dir_refused(self):
        rows, od_rows = make_small_dataset()
        with self.assertRaises(ValueError):
            self.produce(rows, od_rows, require_ignored=True)

    def test_ignored_output_dir_accepted(self):
        rows, od_rows = make_small_dataset()
        data_dir = WT_ROOT / "data"
        # Isolation guard: output goes only into the private data/ directory,
        # never through a symlink into shared storage.
        self.assertFalse(data_dir.is_symlink(),
                         "data/ must be a private directory, not a symlink")
        out = data_dir / ("test-realnl-%d" % os.getpid())
        self.addCleanup(shutil.rmtree, out, True)
        manifest = self.produce(rows, od_rows, out_dir=out, require_ignored=True)
        self.assertEqual(manifest["status"], "PASS")
        self.assertTrue((out / "manifest.json").exists())

    def test_caller_input_errors_raise(self):
        rows, od_rows = make_small_dataset()
        with self.assertRaises(ValueError):
            self.produce(rows, od_rows, source_sha256="not-hex")
        with self.assertRaises(ValueError):
            self.produce([], od_rows)
        with self.assertRaises(ValueError):
            self.produce(rows, [])
        with self.assertRaises(ValueError):
            self.produce(rows, od_rows, component_cap=0)
        with self.assertRaises(ValueError):
            self.produce(rows, od_rows, component_cap=1.5)
        with self.assertRaises(ValueError):
            self.produce(rows, od_rows, od_source_path="x")

    def test_all_invalid_rows_block(self):
        rows = []
        for i in range(3):
            row = make_ext_row(i)
            del row["qtype"]
            rows.append(row)
        od_rows = [make_od_row(500)]
        manifest = self.produce(rows, od_rows)
        self.assertCleanFailure(manifest, "no_strict_valid_rows")
        self.assertEqual(manifest["blocking_details"]["invalid_reasons"],
                         {"missing_qtype": 3})


# ---------------------------------------------------------------------------
# Aggregate-only artifacts and determinism (brief item 6)
# ---------------------------------------------------------------------------
class AggregateOnlyTests(ProducerTestCase):
    def test_manifest_contains_no_raw_content(self):
        rows, od_rows = make_pass_dataset()
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        for name in ("manifest.json", "manifest.audit.json"):
            text = (self.out_dir() / name).read_text()
            self.assertNotIn("qzx", text, name)
            self.assertNotIn("wvv", text, name)
            for row in rows:
                self.assertNotIn(row["id"], text)
                self.assertNotIn(str(row["group_id"]), text)
                self.assertNotIn(row["state"], text)
                self.assertNotIn(row["question"], text)
                for opt in row["options"]:
                    self.assertNotIn(opt["description"], text)
            for od in od_rows:
                self.assertNotIn(od["id"], text)
                self.assertNotIn(od["state"], text)
        self.assertFalse(manifest["training_authorized"])
        self.assertTrue(manifest["aggregate_only"])
        self.assertFalse(manifest["raw_text_or_ids_emitted"])

    def test_independent_output_audit_rerun_ok(self):
        rows, od_rows = make_small_dataset()
        self.produce(rows, od_rows)
        text = (self.out_dir() / "manifest.json").read_text()
        audit = prod.measure.aggregate_output_audit({"manifest.json": text}, rows=od_rows)
        self.assertTrue(audit["ok"])
        self.assertEqual(audit["raw_jsonl_row_matches"], 0)
        self.assertEqual(audit["raw_item_id_matches"], 0)
        self.assertEqual(audit["raw_group_id_matches"], 0)
        self.assertEqual(audit["raw_long_text_matches"], 0)
        self.assertEqual(audit["verbatim_token_shingle_matches"], 0)

    def test_manifest_records_required_aggregates(self):
        rows, od_rows = make_small_dataset()
        manifest = self.produce(rows, od_rows)
        for section in ("source", "code_hashes", "validation", "serialization_proof",
                        "feasibility", "dedup", "disjointness_audit", "exclusions",
                        "split", "targets", "vocab", "binaries", "output_files"):
            self.assertIn(section, manifest)
        self.assertEqual(manifest["source"]["decisionbank_pin"], prod.db.DECISIONBANK_PIN)
        self.assertEqual(manifest["source"]["od_pin"], prod.db.OD_PIN)
        self.assertEqual(len(manifest["code_hashes"]), 8)
        self.assertEqual(manifest["serialization_proof"]["proof_mismatches"], 0)
        self.assertTrue(manifest["serialization_proof"]["external_qtype_preserved"])
        self.assertIn("canonical_rows_sha256", manifest)

    def test_deterministic_publication(self):
        rows, od_rows = make_pass_dataset()
        m1 = self.produce(rows, od_rows, out_dir=self.out_dir("a"))
        m2 = self.produce(rows, od_rows, out_dir=self.out_dir("b"))
        self.assertEqual(m1["status"], "PASS")
        self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])
        for name in ("manifest.json", "vocab.json", "meta.json", "train_tokens.bin",
                     "val_target.bin", "test_outcome.bin"):
            self.assertEqual((self.out_dir("a") / name).read_bytes(),
                             (self.out_dir("b") / name).read_bytes(), name)


# ---------------------------------------------------------------------------
# Metadata aggregates (brief items 2 and 6)
# ---------------------------------------------------------------------------
class MetadataTests(ProducerTestCase):
    def test_external_qtype_counts_and_label_argmax_aggregates(self):
        rows, od_rows = make_pass_dataset()
        for i, row in enumerate(rows):
            row["qtype"] = ("noul", "score", "choice")[i % 3]
            row["target_origin"] = ("human", "model")[i % 2]
            if i % 2 == 0:
                row["label"] = 0            # agrees with argmax ([0.75, 0.25])
            else:
                row["label"] = 1            # disagrees
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        targets = manifest["targets"]
        self.assertEqual(targets["external_qtype_counts"],
                         {"choice": 40, "noul": 40, "score": 40})
        # reviewer-data MED-7: target_origin values are hashed + small-cell
        # suppressed, never emitted raw.
        self.assertEqual(targets["target_origin_counts_sha128"],
                         {prod.measure.h128("human"): 60,
                          prod.measure.h128("model"): 60})
        self.assertFalse(targets["target_origin_raw_values_emitted"])
        self.assertEqual(targets["target_origin_small_cell_suppressed"],
                         {"small_cell": 5, "suppressed_origins": 0, "suppressed_rows": 0})
        self.assertEqual(targets["label_eq_target_argmax"], 60)
        self.assertEqual(targets["label_ne_target_argmax"], 60)
        plan = self.plan(rows, od_rows)
        for pos in plan["members"]:
            entry = plan["deduped"][pos]
            self.assertEqual(entry["model_item"]["external_qtype"], entry["row"]["qtype"])

    def test_argmax_tie_rule_first_max_wins(self):
        self.assertEqual(prod._argmax_first([0.5, 0.5]), 0)
        self.assertEqual(prod._argmax_first([0.1, 0.9, 0.0]), 1)


class ReviewFindingsTests(ProducerTestCase):
    """Regression tests for the reviewer-data 4f07d85 findings applicable to
    this producer (seats/reviewer-data-4f07d85-review.md). Base-stack files
    owned by the lead line are out of this seat's scope; every finding that
    propagates into this producer's guarantees is closed here or disclosed
    with aggregate diagnostics in the manifest."""

    def test_med10_word_edit_near_duplicate_quarantined(self):
        od_row = make_short_od_row()
        twin = make_word_edit_twin(od_row)
        entry, reason = prod.validate_and_convert(twin, 0)
        self.assertIsNone(reason)
        alpha = prod._stream_alpha_count(entry["converted"])
        self.assertGreaterEqual(alpha, 12)          # stack does NOT flag it
        self.assertLess(alpha, prod.EXTENDED_INSUFFICIENT_ALPHA)  # evasion band
        self.assertFalse(entry["keys"]["insufficient_evidence"])
        # Non-vacuous control: the stack audit alone misses the twin exactly
        # as lead reproduced at 4f07d85 (PASS, all 12 channels 0, insufficient
        # 0, quarantined 0, eligible 1).
        report, details = prod.external._audit_details(
            [twin], [od_row], component_cap=1.0,
            external_key_fn=prod.db.decisionbank_key_fn)
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(all(v == 0 for v in report["direct_match_rows"].values()))
        self.assertEqual(report["blocking_match_rows"], 0)
        self.assertEqual(report["insufficient_evidence_rows"], 0)
        self.assertEqual(report["quarantined_rows"], 0)
        self.assertEqual(details["eligible"], [0])
        # The producer's supplementary guard catches it end to end.
        rows, od_rows = make_small_dataset()
        rows.append(twin)
        od_rows.append(od_row)
        plan = self.plan(rows, od_rows)
        twin_pos = [i for i, e in enumerate(plan["deduped"])
                    if e["row"]["id"] == twin["id"]][0]
        self.assertNotIn(twin_pos, plan["members"])
        self.assertEqual(plan["supplementary_guard"]["newly_quarantined_rows"], 1)
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "ISSUES")  # never a silent PASS
        guard = manifest["supplementary_guards"]["extended_insufficient_evidence"]
        self.assertEqual(guard["newly_quarantined_rows"], 1)
        self.assertEqual(guard["extended_short_rows"], 1)
        self.assertEqual(manifest["exclusions"]["supplementary_quarantined_rows"], 1)
        self.assertEqual(manifest["exclusions"]["final_members"], len(rows) - 1)
        self.assertTrue(self.out_dir().exists())

    def test_extended_threshold_boundary_and_stack_contract(self):
        e23, _ = prod.validate_and_convert(make_ext_row(301, state_words=9), 0)
        e24, _ = prod.validate_and_convert(make_ext_row(302, state_words=10), 0)
        e11, _ = prod.validate_and_convert(
            make_ext_row(303, state_words=8, instr_words=1, desc_words=1), 0)
        e12, _ = prod.validate_and_convert(
            make_ext_row(304, state_words=9, instr_words=1, desc_words=1), 0)
        self.assertEqual(prod._stream_alpha_count(e23["converted"]), 23)
        self.assertEqual(prod._stream_alpha_count(e24["converted"]), 24)
        self.assertEqual(prod._stream_alpha_count(e11["converted"]), 11)
        self.assertEqual(prod._stream_alpha_count(e12["converted"]), 12)
        # stack contract: insufficient_evidence == (alpha < 12)
        self.assertTrue(e11["keys"]["insufficient_evidence"])
        self.assertFalse(e12["keys"]["insufficient_evidence"])
        self.assertFalse(e23["keys"]["insufficient_evidence"])
        # the supplementary guard closes the 12..23 gap the stack leaves unvetted
        entries = [e11, e12, e23, e24]
        uf = prod.measure.UnionFind(len(entries))
        details = {"union_find": uf, "eligible": list(range(len(entries)))}
        extended_short, newly, roots = prod.supplementary_quarantine(entries, details)
        self.assertEqual(extended_short, {0, 1, 2})   # alpha 11, 12, 23 all < 24
        self.assertEqual(newly, {0, 1, 2})
        self.assertNotIn(3, extended_short)           # alpha 24 is vetted

    def test_med7_target_origin_hashed_and_small_cell_suppressed(self):
        rows, od_rows = make_small_dataset()
        for i, row in enumerate(rows):
            if i < 5:
                row["target_origin"] = "humanqzx"      # 5 rows: emitted as hash
            elif i < 7:
                row["target_origin"] = "modelqzx999"   # 2 rows: small-cell suppressed
            elif i == 7:
                row["target_origin"] = None             # -> "unknown", suppressed
            # rows 8..39 keep the default "human" (32 rows: emitted as hash)
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        text = (self.out_dir() / "manifest.json").read_text()
        self.assertNotIn("humanqzx", text)
        self.assertNotIn("modelqzx999", text)
        targets = manifest["targets"]
        self.assertFalse(targets["target_origin_raw_values_emitted"])
        self.assertEqual(targets["target_origin_counts_sha128"],
                         {prod.measure.h128("humanqzx"): 5,
                          prod.measure.h128("human"): 32})
        self.assertEqual(targets["target_origin_small_cell_suppressed"],
                         {"small_cell": 5, "suppressed_origins": 2, "suppressed_rows": 3})
        self.assertNotIn("human", json.dumps(targets))

    def test_med2_status_precedence_blocked_over_issues(self):
        rows, od_rows = make_small_dataset()
        bad = make_ext_row(901)
        del bad["qtype"]                       # exclusion counts (ISSUES-class)
        short = make_ext_row(902, state_words=1, instr_words=1, desc_words=1)
        od = od_rows[0]
        twin = make_ext_row(903, state=od["state"],
                            question=od["question"]["instructions"],
                            options=[{"id": k, "description": v}
                                     for k, v in od["question"]["criteria"].items()],
                            targets=[0.5, 0.5])  # blocking condition
        rows.extend([bad, short, twin])
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "BLOCKED")
        self.assertIn("od_disjointness_blocking", manifest["blocking_reasons"])
        self.assertFalse(self.out_dir().exists())

    def test_status_always_explicit_and_fail_closed(self):
        scenarios = []
        rows, od_rows = make_small_dataset()
        scenarios.append(self.produce(rows, od_rows, out_dir=self.out_dir("s1")))
        rows2, od2 = make_small_dataset()
        rows2.append(make_ext_row(910, state_words=1, instr_words=1, desc_words=1))
        scenarios.append(self.produce(rows2, od2, out_dir=self.out_dir("s2")))
        giant_rows, god = make_giant_dataset(100, 46)
        scenarios.append(self.produce(giant_rows, god, out_dir=self.out_dir("s3")))
        for m in scenarios:
            self.assertIn("status", m)
            self.assertIn(m["status"], ("PASS", "ISSUES", "BLOCKED"))

    def test_med6_cli_od_pin_enforced(self):
        rows, od_rows = make_small_dataset()
        rows_path = self.tmp / "rows.jsonl"
        rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        od_path = self.tmp / "od.jsonl"
        od_path.write_text("".join(json.dumps(r) + "\n" for r in od_rows))
        src = hashlib.sha256(rows_path.read_bytes()).hexdigest()
        base_args = ["--rows-jsonl", str(rows_path), "--od-jsonl", str(od_path),
                     "--source-sha256", src, "--out-dir", str(self.out_dir("pin")),
                     "--no-require-ignored"]
        # overriding the pinned OD sha is rejected
        with self.assertRaises(ValueError):
            prod.main(base_args + ["--od-sha256", "0" * 64])
        # without the explicit synthetic opt-in, a non-pinned OD file fails closed
        with self.assertRaises(ValueError):
            prod.main(base_args)
        # the explicit synthetic opt-in works
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = prod.main(base_args + ["--allow-synthetic-od"])
        self.assertEqual(rc, 0)

    def test_low4_cli_malformed_jsonl_line_clear_error(self):
        rows, od_rows = make_small_dataset()
        rows_path = self.tmp / "bad_rows.jsonl"
        rows_path.write_text(json.dumps(rows[0]) + "\n{not json\n")
        od_path = self.tmp / "od.jsonl"
        od_path.write_text("".join(json.dumps(r) + "\n" for r in od_rows))
        src = hashlib.sha256(rows_path.read_bytes()).hexdigest()
        with self.assertRaises(ValueError) as ctx:
            prod.main(["--rows-jsonl", str(rows_path), "--od-jsonl", str(od_path),
                       "--source-sha256", src, "--out-dir", str(self.out_dir("bad")),
                       "--no-require-ignored", "--allow-synthetic-od"])
        self.assertIn("line 2", str(ctx.exception))

    def test_low2_none_group_rows_not_collapsed(self):
        row_a = make_ext_row(920)
        row_a["group_id"] = None
        row_b = make_ext_row(921)
        row_b["group_id"] = None
        ka = prod.db.decisionbank_key_fn(row_a)
        kb = prod.db.decisionbank_key_fn(row_b)
        self.assertIsNone(ka["group"])
        self.assertIsNone(kb["group"])
        od_rows = [make_od_row(500 + k) for k in range(4)]
        _, details = prod.external._audit_details(
            [row_a, row_b], od_rows, component_cap=1.0,
            external_key_fn=prod.db.decisionbank_key_fn)
        uf = details["union_find"]
        self.assertNotEqual(uf.find(0), uf.find(1))  # not collapsed into one group
        # non-vacuous control: the stack's group_id-only split DOES collapse them
        split_report = prod.db.compute_group_disjoint_split([row_a, row_b])
        self.assertEqual(split_report["total_groups"], 1)

    def test_manifest_disclosures_cap_shingle_od_side(self):
        rows, od_rows = make_small_dataset()
        short_od = make_od_row(
            960, state_words=4, instr_words=2,
            criteria={"odopa": wword(9600001) + " " + wword(9600002),
                      "odopb": wword(9600003) + " " + wword(9600004)})
        od_rows = od_rows + [short_od]
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        audit = manifest["disjointness_audit"]
        self.assertEqual(audit["shingle_width"], 12)
        self.assertEqual(audit["shingle_token_filter"], "unicode-isalpha")
        counter = audit["component_cap_quarantine"]
        self.assertEqual(audit["component_cap"], 0.05)
        self.assertTrue(audit["component_cap_frozen"])
        self.assertEqual(counter["frozen_cap"], 0.05)
        self.assertEqual(counter["cap_denominator_rows"], len(rows))
        self.assertEqual(counter["cap_rows"], 0.05 * len(rows))
        self.assertEqual(counter["oversized_roots"], 0)
        self.assertIn("od_reference_canonical_sha256", manifest["source"])
        self.assertFalse(manifest["source"]["od_reference_pin_verified"])  # rows mode
        limits = manifest["supplementary_guards"]["known_limitations"]
        self.assertEqual(limits["od_reference_rows_below_extended_threshold"], 1)
        self.assertIn("residual_multi_edit_evasion", limits)


# ---------------------------------------------------------------------------
# End-to-end PASS run and CLI
# ---------------------------------------------------------------------------
class EndToEndTests(ProducerTestCase):
    def test_full_pass_run(self):
        rows, od_rows = make_pass_dataset()
        manifest = self.produce(rows, od_rows)
        self.assertEqual(manifest["status"], "PASS")
        self.assertEqual(manifest["blocking_reasons"], [])
        out = self.out_dir()
        expected = {"manifest.json", "manifest.audit.json", "meta.json", "vocab.json"}
        for s in ("train", "val", "test"):
            for suffix in ("tokens", "len", "k", "target", "outcome"):
                expected.add("%s_%s.bin" % (s, suffix))
        self.assertEqual({p.name for p in out.iterdir()}, expected)
        written = json.loads((out / "manifest.json").read_text())
        self.assertEqual(written["status"], "PASS")
        self.assertEqual(written["training_authorized"], False)
        self.assertEqual(manifest["aggregate_output_audit"]["ok"], True)
        audit_record = json.loads((out / "manifest.audit.json").read_text())
        self.assertEqual(audit_record["report_sha256"], manifest["manifest_sha256"])
        self.assertTrue(audit_record["audit"]["ok"])

    def test_cli_end_to_end(self):
        rows, od_rows = make_small_dataset()
        rows_path = self.tmp / "rows.jsonl"
        rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        od_path = self.tmp / "od.jsonl"
        od_path.write_text("".join(json.dumps(r) + "\n" for r in od_rows))
        src = hashlib.sha256(rows_path.read_bytes()).hexdigest()
        out = self.out_dir("cli-out")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = prod.main([
                "--rows-jsonl", str(rows_path),
                "--od-jsonl", str(od_path),
                "--source-sha256", src,
                "--out-dir", str(out),
                "--no-require-ignored",
                "--allow-synthetic-od",
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())["status"], "PASS")
        self.assertTrue((out / "manifest.json").exists())
        # Synthetic opt-in is recorded, not silent.
        written = json.loads((out / "manifest.json").read_text())
        self.assertFalse(written["source"]["od_reference_pin_verified"])

    def test_cli_rejects_mismatched_source_pin(self):
        rows, od_rows = make_small_dataset()
        rows_path = self.tmp / "rows.jsonl"
        rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        od_path = self.tmp / "od.jsonl"
        od_path.write_text("".join(json.dumps(r) + "\n" for r in od_rows))
        with self.assertRaises(ValueError):
            prod.main([
                "--rows-jsonl", str(rows_path),
                "--od-jsonl", str(od_path),
                "--source-sha256", "0" * 64,
                "--out-dir", str(self.out_dir("cli-out2")),
                "--no-require-ignored",
            ])


if __name__ == "__main__":
    unittest.main()
