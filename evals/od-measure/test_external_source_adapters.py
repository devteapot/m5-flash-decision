#!/usr/bin/env python3
"""Synthetic-only tests for external_source_adapters.py and the smoke path.

Every fixture is minted in-process with "qzx" (external) / "wvv" (OD
reference) markers so leak assertions can prove no raw string reaches a
published manifest. No real OD or external data is read; no GPU.

Non-vacuous controls: every adapter skip reason is triggered by a crafted
row; the fixed-template component-cap collapse is proven to fire on the
civil_comments primary framing and to be absent on the
content_in_instructions framing (audit-structure level) and on
per-row-varying serializations (full plan level).
"""

import hashlib
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapters = _load("test_ext_adapters", HERE / "external_source_adapters.py")
smoke = _load("test_ext_smoke", HERE / "external_source_smoke.py")
prod = _load("test_ext_prod", HERE / "realnl_training_producer.py")
external = prod.external
measure = prod.measure

SRC = hashlib.sha256(b"synthetic-source-pin").hexdigest()


def _mint(marker, i):
    s = ""
    n = i + 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(ord("a") + r) + s
    return marker + s + marker


def qword(i):
    return _mint("qzx", i)


def wword(i):
    return _mint("wvv", i)


def make_od_row(i):
    state = " ".join(wword(i * 1000000 + j) for j in range(14))
    instr = " ".join(wword(i * 1000000 + 400000 + j) for j in range(6))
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


def make_hellaswag_row(i, *, label="2", n_state_words=30):
    return {
        "ind": i,
        "activity_label": " ".join(qword(i * 1000000 + 900000 + j) for j in range(3)),
        "ctx": " ".join(qword(i * 1000000 + j) for j in range(n_state_words)),
        "ctx_a": "x", "ctx_b": "y",
        "endings": [" ".join(qword(i * 1000000 + 500000 + k * 10000 + j)
                              for j in range(5)) for k in range(4)],
        "source_id": "qzxsrc%d" % i,
        "split": "train",
        "split_type": "indomain",
        "label": label,
    }


def make_civil_row(i, *, n_words=30, fraction=0.25):
    row = {"text": " ".join(qword(i * 1000000 + j) for j in range(n_words))}
    for attr in adapters.CIVIL_COMMENTS_ATTRIBUTES:
        row[attr] = fraction
    return row


def make_goemo_row(i, *, labels=(0, 27), n_words=30):
    return {
        "text": " ".join(qword(i * 1000000 + j) for j in range(n_words)),
        "labels": list(labels),
        "id": "qzxid%04d" % i,
    }


def make_arena_row(i, *, winner="a", n_words=30):
    prompt = json.dumps([" ".join(qword(i * 1000000 + j) for j in range(n_words))])
    resp_a = json.dumps([" ".join(qword(i * 1000000 + 500000 + j) for j in range(10))])
    resp_b = json.dumps([" ".join(qword(i * 1000000 + 600000 + j) for j in range(10))])
    flags = {"winner_model_a": 0, "winner_model_b": 0, "winner_tie": 0}
    flags[{"a": "winner_model_a", "b": "winner_model_b", "tie": "winner_tie"}[winner]] = 1
    return {
        "id": i,
        "model_a": "qzxmoda%d" % i,
        "model_b": "qzxmodb%d" % i,
        "prompt": prompt,
        "response_a": resp_a,
        "response_b": resp_b,
        **flags,
    }


def make_siqa_row(i, *, label="2"):
    return {
        "context": " ".join(qword(i * 1000000 + j) for j in range(20)),
        "question": " ".join(qword(i * 1000000 + 400000 + j) for j in range(8)),
        "answerA": " ".join(qword(i * 1000000 + 500000 + j) for j in range(4)),
        "answerB": " ".join(qword(i * 1000000 + 510000 + j) for j in range(4)),
        "answerC": " ".join(qword(i * 1000000 + 520000 + j) for j in range(4)),
        "label": label,
    }


def make_csqa_row(i, *, label="C"):
    labels = list("ABCDE")
    return {
        "id": "qzxcsqa%04d" % i,
        "question_concept": " ".join(qword(i * 1000000 + 700000 + j)
                                     for j in range(4)),
        "question": " ".join(qword(i * 1000000 + 400000 + j) for j in range(8)),
        "choices": {
            "label": labels,
            "text": [" ".join(qword(i * 1000000 + 500000 + k * 10000 + j)
                              for j in range(5)) for k in range(5)],
        },
        "answerKey": label,
    }


def make_banking77_row(i, *, label=11, n_words=12):
    return {
        "text": " ".join(qword(i * 1000000 + j) for j in range(n_words)),
        "label": label,
    }


class AdapterRoutingTest(unittest.TestCase):
    """Each adapter routes fields verbatim and passes the strict validator
    plus the blocking serialization proof (validate_and_convert)."""

    def _check_adapted(self, adapted):
        ok, reason = prod.strict_validate_row(adapted)
        self.assertTrue(ok, "strict validation failed: %s" % reason)
        entry, reason = prod.validate_and_convert(adapted, 0)
        self.assertIsNotNone(entry, "serialization proof failed: %s" % reason)
        return entry

    def test_hellaswag_routing(self):
        row = make_hellaswag_row(1, label="3")
        adapted, reason = adapters.adapt_hellaswag(row)
        self.assertIsNone(reason)
        self.assertEqual(adapted["state"], row["ctx"])
        self.assertEqual(adapted["label"], 3)
        self.assertEqual(adapted["target_distribution"], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual([o["description"] for o in adapted["options"]], row["endings"])
        self.assertEqual(adapted["source_license"], "mit")
        self._check_adapted(adapted)

    def test_hellaswag_skip_controls(self):
        bad = make_hellaswag_row(2)
        bad["endings"] = bad["endings"][:3]
        adapted, reason = adapters.adapt_hellaswag(bad)
        self.assertIsNone(adapted)
        self.assertEqual(reason, "endings_not_4")
        bad = make_hellaswag_row(3)
        bad["label"] = "9"
        adapted, reason = adapters.adapt_hellaswag(bad)
        self.assertIsNone(adapted)
        self.assertEqual(reason, "label_out_of_range")
        bad = make_hellaswag_row(4)
        bad["ctx"] = ""
        adapted, reason = adapters.adapt_hellaswag(bad)
        self.assertIsNone(adapted)
        self.assertEqual(reason, "missing_ctx")

    def test_siqa_routing(self):
        row = make_siqa_row(5, label="1")
        adapted, reason = adapters.adapt_siqa(row)
        self.assertIsNone(reason)
        self.assertEqual(adapted["state"], row["context"])
        self.assertEqual(adapted["question"], row["question"])
        self.assertEqual(adapted["label"], 0)
        self.assertEqual(adapted["target_distribution"], [1.0, 0.0, 0.0])
        self.assertIsNone(adapted["group_id"])
        self.assertEqual(adapted["source_license"], "cc-by-4.0")
        self._check_adapted(adapted)

    def test_siqa_skip_controls(self):
        bad = make_siqa_row(6)
        bad["label"] = "4"
        adapted, reason = adapters.adapt_siqa(bad)
        self.assertIsNone(adapted)
        self.assertEqual(reason, "label_out_of_range")
        bad = make_siqa_row(7)
        bad["answerB"] = ""
        adapted, reason = adapters.adapt_siqa(bad)
        self.assertIsNone(adapted)
        self.assertEqual(reason, "bad_answers")

    def test_arena_routing_and_tie(self):
        row = make_arena_row(8, winner="b")
        adapted, reason = adapters.adapt_arena(row)
        self.assertIsNone(reason)
        self.assertTrue(adapted["state_is_json"])
        self.assertEqual(adapted["label"], 1)
        self.assertEqual(adapted["target_distribution"], [0.0, 1.0])
        self.assertEqual(adapted["source_license"], "apache-2.0")
        self.assertTrue(adapted["group_id"].startswith("arena-prompt:"))
        self._check_adapted(adapted)

        tie = make_arena_row(9, winner="tie")
        adapted, reason = adapters.adapt_arena(tie)
        self.assertIsNone(reason)
        self.assertEqual(adapted["target_distribution"], [0.5, 0.5])
        self.assertEqual(adapted["label"], 0)  # first-max argmax rule
        self.assertEqual(adapted["target_origin"], "tie_soft")
        self._check_adapted(adapted)

    def test_arena_skip_controls(self):
        bad = make_arena_row(10)
        bad["winner_model_a"] = 1
        bad["winner_model_b"] = 1  # not one-hot
        adapted, reason = adapters.adapt_arena(bad)
        self.assertIsNone(adapted)
        self.assertEqual(reason, "winner_flags_not_onehot")
        bad = make_arena_row(11)
        bad["prompt"] = "not json ["
        adapted, reason = adapters.adapt_arena(bad)
        self.assertIsNone(adapted)
        self.assertEqual(reason, "prompt_not_json")

    def test_civil_comments_primary_materialization(self):
        row = make_civil_row(12, fraction=0.75)
        rows, reason = adapters.adapt_civil_comments(row, variant="primary")
        self.assertIsNone(reason)
        self.assertEqual(len(rows), 7)
        for adapted, attr in zip(rows, adapters.CIVIL_COMMENTS_ATTRIBUTES):
            self.assertEqual(adapted["state"], row["text"])
            self.assertIn(attr, adapted["question"])
            self.assertEqual(adapted["target_distribution"], [0.25, 0.75])
            self.assertEqual(adapted["label"], 1)
            self.assertEqual(adapted["source_license"], "cc0-1.0")
            self.assertEqual(adapted["target_origin"], "annotator_fraction")
            self._check_adapted(adapted)
        # group-pure: all 7 attribute rows share one group id
        self.assertEqual(len({r["group_id"] for r in rows}), 1)

    def test_civil_comments_skip_controls(self):
        bad = make_civil_row(13)
        bad["toxicity"] = 1.5
        rows, reason = adapters.adapt_civil_comments(bad, variant="primary")
        self.assertIsNone(rows)
        self.assertEqual(reason, "bad_fraction:toxicity")
        bad = make_civil_row(14)
        bad["text"] = ""
        rows, reason = adapters.adapt_civil_comments(bad, variant="primary")
        self.assertIsNone(rows)
        self.assertEqual(reason, "missing_text")

    def test_goemotions_materialization(self):
        row = make_goemo_row(15, labels=(0, 27))
        rows, reason = adapters.adapt_goemotions(row)
        self.assertIsNone(reason)
        self.assertEqual(len(rows), 28)
        by_question = {r["question"]: r for r in rows}
        admiration = by_question["Does this text express admiration?"]
        neutral = by_question["Does this text express neutral?"]
        anger = by_question["Does this text express anger?"]
        self.assertEqual(admiration["label"], 1)
        self.assertEqual(admiration["target_distribution"], [0.0, 1.0])
        self.assertEqual(neutral["label"], 1)
        self.assertEqual(anger["label"], 0)
        self.assertEqual(anger["target_distribution"], [1.0, 0.0])
        self.assertEqual(len({r["group_id"] for r in rows}), 1)
        self.assertEqual(rows[0]["source_license"], "apache-2.0")
        for adapted in rows:
            self._check_adapted(adapted)

    def test_goemotions_skip_controls(self):
        bad = make_goemo_row(16)
        bad["labels"] = [99]
        rows, reason = adapters.adapt_goemotions(bad)
        self.assertIsNone(rows)
        self.assertEqual(reason, "label_id_out_of_range")
        bad = make_goemo_row(17)
        bad["id"] = ""
        rows, reason = adapters.adapt_goemotions(bad)
        self.assertIsNone(rows)
        self.assertEqual(reason, "missing_id")

    def test_csqa_routing_and_determinism(self):
        row = make_csqa_row(30, label="C")
        adapted, reason = adapters.adapt_commonsense_qa(row)
        self.assertIsNone(reason)
        self.assertEqual(adapted["state"], row["question_concept"])
        self.assertEqual(adapted["question"], row["question"])
        self.assertEqual([o["id"] for o in adapted["options"]], list("ABCDE"))
        self.assertEqual([o["description"] for o in adapted["options"]],
                         row["choices"]["text"])
        self.assertEqual(adapted["label"], 2)
        self.assertEqual(adapted["target_distribution"], [0.0, 0.0, 1.0, 0.0, 0.0])
        self.assertEqual(adapted["group_id"], "commonsenseqa:" + row["id"])
        self.assertEqual(adapted["source_license"], "mit")
        self.assertEqual(adapted["target_origin"], "hard_label")
        self._check_adapted(adapted)
        again, reason = adapters.adapt_commonsense_qa(row)
        self.assertIsNone(reason)
        self.assertEqual(again, adapted)

    def test_csqa_skip_controls(self):
        bad = make_csqa_row(31)
        bad["question_concept"] = ""
        self.assertEqual(adapters.adapt_commonsense_qa(bad), (None, "missing_question_concept"))
        bad = make_csqa_row(32)
        bad["question"] = ""
        self.assertEqual(adapters.adapt_commonsense_qa(bad), (None, "missing_question"))
        bad = make_csqa_row(33)
        bad["choices"] = None
        self.assertEqual(adapters.adapt_commonsense_qa(bad), (None, "bad_choices"))
        bad = make_csqa_row(34)
        bad["choices"]["label"] = bad["choices"]["label"][:4]
        self.assertEqual(adapters.adapt_commonsense_qa(bad), (None, "bad_choice_lists"))
        bad = make_csqa_row(35)
        bad["choices"]["text"][0] = ""
        self.assertEqual(adapters.adapt_commonsense_qa(bad), (None, "bad_choice_values"))
        bad = make_csqa_row(38)
        bad["answerKey"] = "Z"
        self.assertEqual(adapters.adapt_commonsense_qa(bad), (None, "bad_answer_key"))
        bad = make_csqa_row(39)
        bad["id"] = ""
        self.assertEqual(adapters.adapt_commonsense_qa(bad), (None, "missing_id"))
        bad = make_csqa_row(40)
        bad["id"] = True
        self.assertEqual(adapters.adapt_commonsense_qa(bad), (None, "missing_id"))

    def test_csqa_duplicate_options_follow_validator_contract(self):
        row = make_csqa_row(41)
        row["choices"]["label"][1] = row["choices"]["label"][0]
        adapted, reason = adapters.adapt_commonsense_qa(row)
        self.assertIsNone(reason)
        valid, validation_reason = prod.strict_validate_row(adapted)
        self.assertFalse(valid)
        self.assertEqual(validation_reason, "duplicate_option_id")

        row = make_csqa_row(42)
        row["choices"]["text"][1] = row["choices"]["text"][0]
        adapted, reason = adapters.adapt_commonsense_qa(row)
        self.assertIsNone(reason)
        self.assertEqual([o["description"] for o in adapted["options"]],
                         row["choices"]["text"])
        entry, reason = prod.validate_and_convert(adapted, 0)
        self.assertIsNotNone(entry, reason)

    def test_csqa_native_rows_plan_without_scaffold_collapse(self):
        rows = []
        for i in range(120):
            adapted, reason = adapters.adapt_commonsense_qa(
                make_csqa_row(1000 + i, label="ABCDE"[i % 5]))
            self.assertIsNone(reason)
            rows.append(adapted)
        od_rows = [make_od_row(900 + k) for k in range(8)]
        plan = prod.plan_training_set(rows, od_rows, source_sha256=SRC)
        self.assertEqual(len(plan["members"]), 120)
        self.assertEqual(plan["audit_report"]["blocking_match_rows"], 0)
        self.assertFalse(plan["audit_report"]["component_cap_exceeded"])
        self.assertEqual(plan["audit_report"]["biggest_component_rows"], 1)
        self.assertTrue(all(value == 0 for value in plan["leaks"].values()))

    def test_banking77_routing_and_determinism(self):
        row = make_banking77_row(20, label=11)
        adapted, reason = adapters.adapt_banking77(row)
        self.assertIsNone(reason)
        self.assertEqual(adapted["state"], row["text"])
        self.assertEqual(len(adapted["options"]), 8)
        self.assertEqual([o["id"] for o in adapted["options"]],
                         list("ABCDEFGH"))
        descriptions = [o["description"] for o in adapted["options"]]
        true_name = adapters.BANKING77_INTENTS[11]
        self.assertEqual(descriptions.count(true_name), 1)
        self.assertEqual(len(set(descriptions)), 8)
        # label points at the true intent's shuffled position; one-hot there
        self.assertEqual(descriptions[adapted["label"]], true_name)
        self.assertEqual(adapted["target_distribution"],
                         [1.0 if j == adapted["label"] else 0.0 for j in range(8)])
        self.assertEqual(adapted["source_license"], "cc-by-4.0")
        self._check_adapted(adapted)
        # determinism: identical input -> identical output
        again, reason = adapters.adapt_banking77(row)
        self.assertIsNone(reason)
        self.assertEqual(again, adapted)

    def test_banking77_true_position_varies(self):
        # No position bias: the true intent must not always sit at index 0.
        positions = set()
        for i in range(60):
            adapted, reason = adapters.adapt_banking77(
                make_banking77_row(700 + i, label=i % 77))
            self.assertIsNone(reason)
            positions.add(adapted["label"])
        self.assertGreater(len(positions), 1)

    def test_banking77_skip_controls(self):
        bad = make_banking77_row(21)
        bad["label"] = 77
        adapted, reason = adapters.adapt_banking77(bad)
        self.assertIsNone(adapted)
        self.assertEqual(reason, "label_out_of_range")
        bad = make_banking77_row(22)
        bad["label"] = True
        adapted, reason = adapters.adapt_banking77(bad)
        self.assertIsNone(adapted)
        self.assertEqual(reason, "label_out_of_range")
        bad = make_banking77_row(23)
        bad["text"] = ""
        adapted, reason = adapters.adapt_banking77(bad)
        self.assertIsNone(adapted)
        self.assertEqual(reason, "missing_text")

    def test_banking77_small_sample_within_cap(self):
        # Per-row-varying options keep small samples within the frozen cap
        # (labels cycled across intents, as in real data).
        rows = []
        for i in range(120):
            adapted, reason = adapters.adapt_banking77(
                make_banking77_row(800 + i, label=i % 77))
            self.assertIsNone(reason)
            rows.append(adapted)
        od_rows = [make_od_row(900 + k) for k in range(8)]
        report, details = external._audit_details(
            rows, od_rows, external_key_fn=prod.db.decisionbank_key_fn)
        self.assertEqual(report["blocking_match_rows"], 0)
        self.assertFalse(report["component_cap_exceeded"])

    def test_banking77_collapses_at_scale_under_stream_shingle(self):
        # Structural finding (measured): short structured option names plus
        # fixed question/id-letter scaffolding make concatenated-stream
        # shingle windows largely fixed content, so rows co-assign at scale
        # and exceed the frozen 0.05 cap — unlike long content-bearing
        # options (hellaswag/siqa/arena). No OD match is involved.
        rows = []
        for i in range(1000):
            adapted, reason = adapters.adapt_banking77(
                make_banking77_row(800 + i, label=i % 77))
            self.assertIsNone(reason)
            rows.append(adapted)
        od_rows = [make_od_row(900 + k) for k in range(8)]
        report, details = external._audit_details(
            rows, od_rows, external_key_fn=prod.db.decisionbank_key_fn)
        self.assertEqual(report["blocking_match_rows"], 0)
        self.assertTrue(report["component_cap_exceeded"])
        self.assertGreater(report["biggest_component_rows"],
                           report["component_cap_rows"])

    def test_license_evidence_registry(self):
        for key, evidence in adapters.LICENSE_EVIDENCE.items():
            self.assertIn(evidence["status"], ("verified-primary", "flagged"))
            self.assertTrue(evidence["evidence"], key)
        # HellaSwag must be flagged, never silently cleared.
        self.assertEqual(adapters.LICENSE_EVIDENCE["hellaswag"]["status"], "flagged")
        for key in ("civil_comments", "goemotions", "arena55k", "siqa"):
            self.assertEqual(adapters.LICENSE_EVIDENCE[key]["status"],
                             "verified-primary")


class ComponentCapCollapseTest(unittest.TestCase):
    """Structural finding: fixed-template K=2 framings (civil_comments
    primary, goemotions) co-assign into giant components under the frozen
    audit — via the template channel at any scale (no generic skip) and via
    the optionset channel whenever distinct groups <= GENERIC_MAX=100 — and
    are fully removed by the frozen 0.05 cap quarantine. Per-row-varying
    option serializations (hellaswag/siqa/arena style) are not."""

    def test_civil_primary_collapses_under_frozen_cap(self):
        comments = [make_civil_row(100 + i) for i in range(30)]
        rows = []
        for comment in comments:
            adapted, reason = adapters.adapt_civil_comments(comment, variant="primary")
            self.assertIsNone(reason)
            rows.extend(adapted)
        self.assertEqual(len(rows), 210)
        od_rows = [make_od_row(900 + k) for k in range(8)]
        with self.assertRaises(prod.ProducerBlocked) as ctx:
            prod.plan_training_set(rows, od_rows, source_sha256=SRC)
        blocked = ctx.exception
        self.assertEqual(blocked.reason, "no_feasible_eligible_rows")
        details = blocked.details
        # The collapse is the cap quarantine, NOT an OD match.
        self.assertEqual(details["blocking_match_rows"], 0)
        self.assertEqual(details["eligible_count"], 0)
        self.assertTrue(details["component_cap_exceeded"])
        self.assertEqual(details["biggest_component_rows"], 210)
        self.assertEqual(details["cap_quarantine"]["oversized_roots"], 1)
        self.assertEqual(details["cap_quarantine"]["oversized_root_rows"], 210)
        self.assertEqual(details["cap_quarantine"]["frozen_cap"], 0.05)

    def test_goemotions_collapses_under_frozen_cap(self):
        comments = [make_goemo_row(200 + i) for i in range(10)]
        rows = []
        for comment in comments:
            adapted, reason = adapters.adapt_goemotions(comment)
            self.assertIsNone(reason)
            rows.extend(adapted)
        self.assertEqual(len(rows), 280)
        od_rows = [make_od_row(900 + k) for k in range(8)]
        with self.assertRaises(prod.ProducerBlocked) as ctx:
            prod.plan_training_set(rows, od_rows, source_sha256=SRC)
        blocked = ctx.exception
        self.assertEqual(blocked.reason, "no_feasible_eligible_rows")
        self.assertEqual(blocked.details["blocking_match_rows"], 0)
        self.assertEqual(blocked.details["biggest_component_rows"], 280)

    def test_content_in_instructions_variant_avoids_collapse_above_generic_max(self):
        # 150 comments -> 150 distinct groups > GENERIC_MAX=100, so the
        # shared yes/no optionset is detected as generic and skipped in
        # co-assignment; the per-comment template (comment text in the
        # instructions slot) keeps components at 7 rows each.
        comments = [make_civil_row(300 + i) for i in range(150)]
        rows = []
        for comment in comments:
            adapted, reason = adapters.adapt_civil_comments(
                comment, variant="content_in_instructions")
            self.assertIsNone(reason)
            rows.extend(adapted)
        self.assertEqual(len(rows), 1050)
        od_rows = [make_od_row(900 + k) for k in range(8)]
        report, details = external._audit_details(
            rows, od_rows, external_key_fn=prod.db.decisionbank_key_fn)
        self.assertEqual(report["blocking_match_rows"], 0)
        self.assertEqual(report["components"], 150)
        self.assertEqual(report["biggest_component_rows"], 7)
        self.assertFalse(report["component_cap_exceeded"])
        self.assertGreaterEqual(report["generic_optionsets_external"], 1)

    def test_content_in_instructions_still_collapses_at_or_below_generic_max(self):
        # Boundary control: with only 30 distinct groups (<= GENERIC_MAX=100)
        # the shared yes/no optionset is NOT generic, so the optionset
        # channel alone merges all rows into one component even when the
        # template channel varies per row.
        comments = [make_civil_row(400 + i) for i in range(30)]
        rows = []
        for comment in comments:
            adapted, reason = adapters.adapt_civil_comments(
                comment, variant="content_in_instructions")
            self.assertIsNone(reason)
            rows.extend(adapted)
        od_rows = [make_od_row(900 + k) for k in range(8)]
        report, details = external._audit_details(
            rows, od_rows, external_key_fn=prod.db.decisionbank_key_fn)
        self.assertEqual(report["blocking_match_rows"], 0)
        self.assertEqual(report["components"], 1)
        self.assertEqual(report["biggest_component_rows"], 210)
        self.assertTrue(report["component_cap_exceeded"])

    def test_per_row_varying_serialization_passes_full_plan(self):
        # HellaSwag-style rows (per-row-varying options) with unique groups.
        rows = []
        for i in range(120):
            adapted, reason = adapters.adapt_hellaswag(make_hellaswag_row(400 + i))
            self.assertIsNone(reason)
            rows.append(adapted)
        od_rows = [make_od_row(900 + k) for k in range(8)]
        plan = prod.plan_training_set(rows, od_rows, source_sha256=SRC)
        self.assertEqual(len(plan["members"]), 120)
        self.assertEqual(plan["audit_report"]["blocking_match_rows"], 0)
        self.assertTrue(all(v == 0 for v in plan["leaks"].values()))


class RunnerNormalizationTest(unittest.TestCase):
    """Regression guard for the runner's adapter-result normalization: a
    list-returning adapter (goemotions/civil_comments) must flatten to row
    dicts, never nest lists (that bug once BLOCKED a run with row_not_dict)."""

    def test_normalize_single_dict(self):
        row = {"state": "x"}
        self.assertEqual(smoke._normalize_adapt_result(row), [row])

    def test_normalize_list_flattens(self):
        rows = [{"state": "a"}, {"state": "b"}]
        out = smoke._normalize_adapt_result(rows)
        self.assertEqual(out, rows)
        self.assertTrue(all(isinstance(r, dict) for r in out))

    def test_normalize_none_and_nested_none(self):
        self.assertEqual(smoke._normalize_adapt_result(None), [])
        self.assertEqual(smoke._normalize_adapt_result([{"a": 1}, None]), [{"a": 1}])

    def test_goemotions_loop_yields_28_dicts_per_comment(self):
        # Mimics the runner loop over list-returning adapters.
        adapted = []
        for i in range(3):
            result, reason = adapters.adapt_goemotions(make_goemo_row(600 + i))
            self.assertIsNone(reason)
            adapted.extend(smoke._normalize_adapt_result(result))
        self.assertEqual(len(adapted), 84)
        self.assertTrue(all(isinstance(r, dict) for r in adapted))
        for r in adapted:
            ok, reason = prod.strict_validate_row(r)
            self.assertTrue(ok, reason)


class SmokePathLeakTest(unittest.TestCase):
    """Full producer run on adapter-produced synthetic rows: manifest
    carries no marker strings (no raw external/OD text or IDs)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ext-smoke-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_produce_manifest_marker_free(self):
        rows = []
        for i in range(120):
            adapted, reason = adapters.adapt_hellaswag(make_hellaswag_row(500 + i))
            self.assertIsNone(reason)
            rows.append(adapted)
        od_rows = [make_od_row(900 + k) for k in range(8)]
        manifest = prod.produce_training_set(
            rows, od_rows, source_sha256=SRC, out_dir=self.tmp / "out",
            require_ignored=False)
        self.assertIn(manifest["status"], ("PASS", "ISSUES"))
        self.assertEqual(manifest["disjointness_audit"]["blocking_match_rows"], 0)
        self.assertTrue(all(v == 0 for v in manifest["split"]["leak_checks"].values()))
        self.assertEqual(manifest["serialization_proof"]["proof_mismatches"], 0)
        text = json.dumps(manifest, sort_keys=True)
        self.assertNotIn("qzx", text)
        self.assertNotIn("wvv", text)


if __name__ == "__main__":
    unittest.main()
