#!/usr/bin/env python3
import contextlib
import copy
import importlib.util
import io
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("external_under_test", HERE / "external_disjoint.py")
external = importlib.util.module_from_spec(spec)
spec.loader.exec_module(external)
measure = external.measure


def row(item_id, state, instructions, options, group=None):
    return {
        "id": item_id,
        "state": state,
        "question": {
            "type": "choice",
            "instructions": instructions,
            "criteria": options,
        },
        "group": group,
        "labels": list(options),
        "expected": next(iter(options)),
    }


def _words(prefix, count, seed):
    """Distinct purely-alphabetic tokens so fixtures clear the isalpha bar.

    Uses BLAKE2b-based generation to avoid modular-arithmetic periodicity
    that would cause cross-row key collisions at scale.
    """
    import hashlib
    words = []
    for i in range(count):
        digest = hashlib.blake2b(f"{prefix}:{seed}:{i}".encode(), digest_size=4).hexdigest()
        # Map hex chars to lowercase letters for purely-alphabetic tokens.
        suffix = "".join(chr(97 + (int(c, 16) % 26)) for c in digest[:6])
        words.append(f"{prefix}{suffix}")
    return words


def od_fixture():
    return [
        row("od-secret-id",
            " ".join(_words("odstate", 14, 0)),
            " ".join(_words("odinstr", 4, 1)),
            {"od-a": " ".join(_words("odopta", 3, 2)), "od-b": " ".join(_words("odoptb", 3, 3))},
            "od-group"),
        row("od-other-id",
            " ".join(_words("otherstate", 14, 10)),
            " ".join(_words("otherinstr", 4, 11)),
            {"x": " ".join(_words("otheropta", 3, 12)), "y": " ".join(_words("otheroptb", 3, 13))},
            "other-group"),
    ]


def clean_fixture(count=8):
    return [
        row(f"external-{index}",
            " ".join(_words("extstate", 12, index * 3 + 100)),
            " ".join(_words("extinstr", 4, index * 5 + 200)),
            {"ka": " ".join(_words("extopta", 3, index * 7 + 300)),
             "kb": " ".join(_words("extoptb", 3, index * 11 + 400))},
            f"external-group-{index}")
        for index in range(count)
    ]


def long_row(prefix, seed, group):
    words = _words(prefix, 34, seed)
    return row(f"{prefix}-id", " ".join(words[:16]), " ".join(words[16:22]),
               {"a": " ".join(words[22:28]), "b": " ".join(words[28:34])}, group)


def edited_variant(source, prefix, seed, mode="word"):
    """Edit every sixth content word so exact 12-grams cannot survive.

    Five-token windows do survive, making this a non-vacuous control for the
    secondary near-duplicate channel rather than the evidence-threshold gate.
    """
    variant = copy.deepcopy(source)
    variant["id"] = f"{prefix}-id"
    variant["group"] = f"{prefix}-group"
    fields = [variant["state"].split(), variant["question"]["instructions"].split()]
    fields.extend(text.split() for text in variant["question"]["criteria"].values())
    replacements = _words(prefix, sum(len(field) for field in fields), seed)
    flat_index = 0
    for field in fields:
        for word_index, old_word in enumerate(field):
            if flat_index % 6 == 5:
                if mode == "diacritic":
                    field[word_index] = old_word[0] + "\u0301" + old_word[1:]
                elif mode == "boundary" and flat_index == 5:
                    field[word_index] = "do not"
                else:
                    field[word_index] = replacements[flat_index]
            flat_index += 1
    variant["state"] = " ".join(fields[0])
    variant["question"]["instructions"] = " ".join(fields[1])
    for key, field in zip(variant["question"]["criteria"], fields[2:]):
        variant["question"]["criteria"][key] = " ".join(field)
    return variant


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.od = od_fixture()

    def test_clean_rows_pass_without_emitting_secrets(self):
        rows = clean_fixture()
        report = external.audit_external(rows, self.od, component_cap=1.0)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["quarantined_rows"], 0)
        self.assertEqual(report["unquarantined_rows_before_approval"], len(rows))
        self.assertFalse(report["training_authorized"])
        serialized = json.dumps(report, ensure_ascii=False)
        for secret in ("od-secret-id", "external-0", "odstate", "extstate", "od-group"):
            self.assertNotIn(secret, serialized)
        audit = measure.aggregate_output_audit({"report": serialized}, rows=self.od)
        self.assertTrue(audit["ok"], audit)

    def test_exact_overlap_blocks_even_when_id_and_outcome_change(self):
        candidate = copy.deepcopy(self.od[0])
        candidate["id"] = "different-id"
        candidate["expected"] = "different-outcome"
        report = external.audit_external([candidate], self.od, component_cap=1.0)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertGreaterEqual(report["direct_match_rows"]["exact"], 1)
        self.assertEqual(report["quarantined_rows"], 1)

    def test_group_template_optionset_and_shingle_overlap(self):
        group_candidate = row("g", " ".join(_words("newstate", 8, 500)),
                              " ".join(_words("newinstr", 4, 501)),
                              {"n": " ".join(_words("newopt", 3, 502))}, "od-group")
        self.assertGreaterEqual(external.audit_external([group_candidate], self.od, component_cap=1.0)
                                ["direct_match_rows"]["group"], 1)

        template_candidate = row("t", " ".join(_words("tstate", 8, 510)),
                                 self.od[0]["question"]["instructions"],
                                 self.od[0]["question"]["criteria"], "new-group")
        template_report = external.audit_external([template_candidate], self.od, component_cap=1.0)
        self.assertGreaterEqual(template_report["direct_match_rows"]["template"], 1)
        self.assertGreaterEqual(template_report["direct_match_rows"]["nongeneric_optionset"], 1)

        shingle_candidate = row("s", self.od[0]["state"] + " suffix extra words here",
                                " ".join(_words("sinstr", 4, 520)),
                                {"different": " ".join(_words("sopt", 3, 521))}, "different-group")
        shingle_report = external.audit_external([shingle_candidate], self.od, component_cap=1.0)
        self.assertGreaterEqual(shingle_report["direct_match_rows"]["shingle"], 1)
        self.assertEqual(shingle_report["direct_match_rows"]["exact"], 0)

    def test_related_component_is_quarantined_together(self):
        exact = copy.deepcopy(self.od[0])
        exact["id"] = "exact-external"
        exact["group"] = "shared-external-group"
        related = row("related-external", " ".join(_words("relstate", 8, 600)),
                      " ".join(_words("relinstr", 4, 601)),
                      {"u": " ".join(_words("relopt", 3, 602))}, "shared-external-group")
        report = external.audit_external([related, exact], self.od, component_cap=1.0)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertEqual(report["quarantined_rows"], 2)
        self.assertEqual(report["unquarantined_rows_before_approval"], 0)

    def test_generic_optionset_requires_review(self):
        generic_od = [
            row(f"generic-{index}", " ".join(_words("genstate", 16, 700 + index)),
                " ".join(_words("geninstr", 4, 710 + index)),
                {"a": "same", "b": "charlie"}, f"generic-group-{index}")
            for index in range(3)
        ]
        candidate = row("candidate", " ".join(_words("candstate", 16, 720)),
                        " ".join(_words("candinstr", 4, 721)),
                        {"a": "same", "b": "charlie"}, "candidate-group")
        report = external.audit_external([candidate], generic_od, generic_max=2, component_cap=1.0)
        self.assertEqual(report["status"], "REVIEW_REQUIRED")
        self.assertGreaterEqual(report["direct_match_rows"]["generic_optionset"], 1)
        self.assertFalse(report["training_authorized"])

    def test_component_cap_blocks_large_related_component(self):
        rows = clean_fixture(2)
        rows[1]["group"] = rows[0]["group"]
        report = external.audit_external(rows, self.od, component_cap=0.5)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertTrue(report["component_cap_exceeded"])
        self.assertEqual(external.audit_external(rows, self.od, component_cap=1.0)["status"], "PASS")

    def test_split_plan_is_deterministic_and_leakage_free(self):
        rows = clean_fixture(20)
        kwargs = dict(source_sha256="b" * 64, approval_ref="a" * 64,
                      tol_pp=2.0, component_cap=1.0)
        first = external.plan_external_split(rows, self.od, **kwargs)
        second = external.plan_external_split(rows, self.od, **kwargs)
        self.assertEqual(first, second)
        self.assertEqual(sum(first["split_rows"].values()), len(rows))
        self.assertFalse(any(first["leakage_metrics"].values()))
        self.assertFalse(first["training_authorized"])
        self.assertFalse(first["approval_ref_verified"])
        self.assertTrue(first["split_plan_only"])
        serialized = json.dumps(first, ensure_ascii=False)
        self.assertNotIn("external-0", serialized)
        self.assertNotIn("od-secret-id", serialized)

    def test_empty_reference_or_external_set_is_not_a_vacuous_pass(self):
        with self.assertRaises(ValueError):
            external.audit_external([], self.od)
        with self.assertRaises(ValueError):
            external.audit_external(clean_fixture(), [])

    def test_related_component_and_realistic_tolerance_split(self):
        rows = clean_fixture(100)
        rows[1]["group"] = rows[0]["group"]
        report = external.plan_external_split(
            rows, self.od, source_sha256="b" * 64, approval_ref="a" * 64,
        )
        self.assertGreaterEqual(report["largest_eligible_component_rows"], 2)
        self.assertGreaterEqual(report["multirow_eligible_components"], 1)
        self.assertEqual(sum(report["split_rows"].values()), 100)
        self.assertFalse(any(report["leakage_metrics"].values()))
        for split, target in (("train", 80.0), ("val", 10.0), ("test", 10.0)):
            self.assertLessEqual(abs(report["split_row_ratios_pct"][split] - target), 2.0)

    def test_split_plan_refuses_overlap_and_bad_approval(self):
        candidate = copy.deepcopy(self.od[0])
        with self.assertRaises(RuntimeError):
            external.plan_external_split([candidate], self.od, source_sha256="b" * 64,
                                         approval_ref="a" * 64, component_cap=1.0)
        with self.assertRaises(ValueError):
            external.plan_external_split(clean_fixture(), self.od, source_sha256="b" * 64,
                                         approval_ref="not-a-review", component_cap=1.0)


class Med1RegressionTests(unittest.TestCase):
    """MED1 fix verification: punctuation variants, stream shingles, fail-closed.

    Each test here fails on the unfixed (v1) code and passes on the fixed (v2)
    code, proving the fix is load-bearing.
    """

    def setUp(self):
        # Short OD row: each guard text has <12 isalpha tokens individually,
        # but the concatenated A1 content stream has >=12. This is the MED1
        # evasion shape: per-text shingles yield nothing, punctuation-retaining
        # keys miss punctuation variants.
        self.short_od = [
            row("od-short-id",
                "alpha bravo charlie delta",       # 4 alpha tokens
                "echo foxtrot golf",                # 3 alpha tokens
                {"a": "hotel india", "b": "juliet kilo"},  # "a: hotel india"=3, "b: juliet kilo"=3
                "od-short-group"),
        ]

    def test_punctuation_variant_short_row_blocked(self):
        """MED1 core regression: punctuation variant of a short OD row must BLOCK.

        On unfixed code this returned PASS with zero matches on every channel.
        """
        variant = row("external-punct-variant",
                      "alpha, bravo, charlie, delta.",       # punctuation added
                      "echo, foxtrot, golf!",                 # punctuation added
                      {"a": "hotel; india", "b": "juliet: kilo"},  # punctuation added
                      "different-group")
        report = external.audit_external([variant], self.short_od, component_cap=1.0)
        self.assertEqual(report["status"], "BLOCKED",
                         f"MED1 regression: punctuation variant evaded: {report}")
        self.assertGreaterEqual(report["quarantined_rows"], 1)
        # The punctuation-insensitive secondary key must be the catching channel.
        np_channels = ("exact_np", "template_np", "nongeneric_optionset_np", "stream_shingle")
        caught = any(report["direct_match_rows"].get(ch, 0) > 0 for ch in np_channels)
        self.assertTrue(caught, f"no MED1 channel caught the variant: {report['direct_match_rows']}")

    def test_punctuation_variant_with_default_cap_blocked(self):
        """Same regression at the default 0.05 component cap (not just cap=1.0)."""
        variants = []
        for i in range(25):
            v = row(f"external-pv-{i}",
                    " ".join(_words("pvstate", 14, 8000 + i)),
                    " ".join(_words("pvinstr", 4, 8100 + i)),
                    {"a": " ".join(_words("pvopta", 3, 8200 + i)),
                     "b": " ".join(_words("pvoptb", 3, 8300 + i))},
                    f"distinct-group-{i}")
            variants.append(v)
        # First variant is a punctuation variant of the OD row.
        variants[0] = row("external-pv-0",
                          "alpha, bravo, charlie, delta.",
                          "echo, foxtrot, golf!",
                          {"a": "hotel; india", "b": "juliet: kilo"},
                          "distinct-group-0")
        report = external.audit_external(variants, self.short_od)
        self.assertEqual(report["status"], "BLOCKED")

    def test_concatenated_stream_shingles_catch_cross_text_run(self):
        """A 12-alpha-token run spanning the state/instructions boundary.

        On unfixed code, per-text shingles yield nothing when each text is
        shorter than 12 alpha tokens. The concatenated A1 content stream
        (state + instructions + option_lines in serialization order) closes
        this gap.
        """
        # OD row: state has 6 alpha tokens, instructions has 6. Neither
        # produces a per-text shingle alone. But the content stream
        # "w1..w6\nw7..w12\n..." has a 12-gram spanning the boundary.
        od = [row("od-x",
                  "wone wtwo wthree wfour wfive wsix",        # 6 alpha
                  "wseven height wnine wten welseven wtwelve",  # 6 alpha
                  {"a": "wthirteen", "b": "wfourteen"},
                  "g1")]
        # External row: same 12 tokens all in state (12 >= 12, so its per-text
        # state shingle exists). OD has no per-text state shingle (6 < 12).
        # Only the stream shingle channel can catch this.
        ext = [row("ext-x",
                   "wone wtwo wthree wfour wfive wsix wseven height wnine wten welseven wtwelve",
                   "completely different instructions here",
                   {"a": "different option alpha", "b": "different option bravo"},
                   "g2")]
        report = external.audit_external(ext, od, component_cap=1.0)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertGreaterEqual(report["direct_match_rows"]["stream_shingle"], 1)
        # Verify per-text shingle channel alone would NOT have caught this.
        self.assertEqual(report["direct_match_rows"]["shingle"], 0)

    def test_fail_closed_insufficient_evidence_quarantined(self):
        """Rows too short to produce any content shingle must not silently PASS."""
        # Minimal row: state=1 alpha, instructions=1 alpha, one option line=2 alpha.
        # Total A1 content stream: 4 alpha tokens < 12 shingle width.
        tiny = [row("ext-tiny", "ab", "cd", {"e": "f"}, "g-tiny")]
        report = external.audit_external(tiny, od_fixture(), component_cap=1.0)
        self.assertEqual(report["status"], "REVIEW_REQUIRED")
        self.assertGreaterEqual(report["insufficient_evidence_rows"], 1)
        self.assertGreaterEqual(report["quarantined_rows"], 1)
        self.assertEqual(report["unquarantined_rows_before_approval"], 0)

    def test_exact_duplicate_control_still_blocked(self):
        """Control: exact duplicates must still BLOCK (fail-closed direction)."""
        candidate = copy.deepcopy(self.short_od[0])
        candidate["id"] = "different-id"
        report = external.audit_external([candidate], self.short_od, component_cap=1.0)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertGreaterEqual(report["direct_match_rows"]["exact"], 1)

    def test_shared_long_run_control_still_blocked(self):
        """Control: long-text variants sharing a >=12-alpha run still BLOCK."""
        long_od = [row("od-long",
                       " ".join(_words("longstate", 15, 900)),
                       " ".join(_words("longinstr", 5, 901)),
                       {"a": " ".join(_words("longopta", 4, 902)),
                        "b": " ".join(_words("longoptb", 4, 903))},
                       "long-group")]
        # Variant shares the full state (15 alpha tokens, >=12 run).
        variant = row("ext-long-variant",
                      long_od[0]["state"] + " trailing",  # shared 15-alpha run
                      " ".join(_words("diffinstr", 5, 910)),
                      {"a": " ".join(_words("diffopta", 4, 911)),
                       "b": " ".join(_words("diffoptb", 4, 912))},
                      "diff-group")
        report = external.audit_external([variant], long_od, component_cap=1.0)
        self.assertEqual(report["status"], "BLOCKED")
        shingle_caught = (report["direct_match_rows"]["shingle"] > 0
                          or report["direct_match_rows"]["stream_shingle"] > 0)
        self.assertTrue(shingle_caught)

    def test_punctuation_insensitive_group_key_coassigns(self):
        """Punctuation-variant group IDs must co-assign via group_np."""
        od = [row("od-g", " ".join(_words("gstate", 14, 950)),
                  " ".join(_words("ginstr", 4, 951)),
                  {"a": " ".join(_words("gopta", 3, 952))}, "my-group")]
        # External row with punctuation-variant group ID and no other overlap.
        ext = row("ext-g", " ".join(_words("xstate", 14, 960)),
                  " ".join(_words("xinstr", 4, 961)),
                  {"a": " ".join(_words("xopta", 3, 962))}, "my-group!")
        report = external.audit_external([ext], od, component_cap=1.0)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertGreaterEqual(report["direct_match_rows"]["group_np"], 1)


class NearDuplicateRegressionTests(unittest.TestCase):
    """Proven word-edit/diacritic/boundary evasions must fail closed."""

    LEGACY_CHANNELS = (
        "exact", "group", "template", "nongeneric_optionset", "shingle",
        "exact_np", "group_np", "template_np", "nongeneric_optionset_np",
        "stream_shingle",
    )

    def assert_short_channel_block(self, variant, od):
        report = external.audit_external([variant], [od], component_cap=1.0)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertGreaterEqual(report["direct_match_rows"]["short_shingle"], 1)
        self.assertEqual(report["insufficient_evidence_rows"], 0)
        self.assertEqual(report["od_insufficient_evidence_rows"], 0)
        for channel in self.LEGACY_CHANNELS:
            self.assertEqual(report["direct_match_rows"][channel], 0, channel)

    def test_spaced_word_edits_block_via_short_channel(self):
        od = long_row("wordbase", 12345, "wordbase-group")
        self.assert_short_channel_block(edited_variant(od, "wordedit", 54321), od)

    def test_diacritic_edits_block_via_short_channel(self):
        od = long_row("diacbase", 12345, "diacbase-group")
        self.assert_short_channel_block(
            edited_variant(od, "diacedit", 54321, mode="diacritic"), od)

    def test_word_boundary_expansion_blocks_via_short_channel(self):
        od = long_row("boundbase", 12345, "boundbase-group")
        state_words = od["state"].split()
        state_words[5] = "dont"
        od["state"] = " ".join(state_words)
        self.assert_short_channel_block(
            edited_variant(od, "boundedit", 54321, mode="boundary"), od)

    def test_short_channel_coassigns_quarantine(self):
        od = long_row("codbase", 12345, "shared-od-group")
        first = long_row("coexternala", 777, "shared-od-group")
        second = edited_variant(first, "coexternalb", 888)
        report, details = external._audit_details([first, second], [od], component_cap=1.0)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertEqual(report["quarantined_rows"], 2)
        self.assertEqual(details["direct_matches"][0], {"group", "group_np"})
        self.assertEqual(details["direct_matches"][1], set())
        self.assertEqual(sorted(len(members) for members in details["components"].values()), [2])

    def test_short_channel_component_stays_together_in_split(self):
        rows = clean_fixture(100)
        rows[1] = edited_variant(rows[0], "splitedit", 4242)
        report = external.plan_external_split(
            rows, od_fixture(), source_sha256="b" * 64, approval_ref="a" * 64)
        self.assertGreaterEqual(report["largest_eligible_component_rows"], 2)
        self.assertGreaterEqual(report["multirow_eligible_components"], 1)
        self.assertEqual(report["leakage_metrics"]["L11_external_short_shingle_cross_split"], 0)
        self.assertFalse(any(report["leakage_metrics"].values()))


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache"
        self.od_path = self.root / "od.jsonl"
        self.external_path = self.root / "external.jsonl"
        self.write_rows(self.od_path, od_fixture())
        self.write_rows(self.external_path, clean_fixture(20))

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def write_rows(path, rows):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                        encoding="utf-8")

    def argv(self, output, external_path=None):
        external_path = external_path or self.external_path
        return ["audit", "--external", str(external_path),
                "--external-sha256", external.expanded.sha256_file(external_path),
                "--od-jsonl", str(self.od_path),
                "--od-sha256", external.expanded.sha256_file(self.od_path),
                "--out", str(output)]

    def run_cli(self, argv):
        synthetic_pin = external.expanded.sha256_file(self.od_path)
        with mock.patch.object(external, "JSONL_SHA256", synthetic_pin):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                return external.main(argv, cache_root=self.cache)

    def test_clean_cli_writes_exact_audited_bytes(self):
        output = self.cache / "report.json"
        self.assertEqual(self.run_cli(self.argv(output)), 0)
        report_bytes = output.read_bytes()
        report = json.loads(report_bytes)
        detached_path = output.with_name(output.name + ".audit.json")
        detached = json.loads(detached_path.read_bytes())
        self.assertNotIn("aggregate_output_audit", report)
        self.assertEqual(detached["report_sha256"], external.expanded.sha256_bytes(report_bytes))
        self.assertTrue(detached["audit"]["ok"])
        self.assertEqual(detached["audit"]["raw_line_mode"], "original-source-lines")
        self.assertEqual(self.run_cli(self.argv(output)), 1)
        self.assertEqual(output.read_bytes(), report_bytes)

    def test_overlap_returns_two_and_preserves_aggregate_report(self):
        candidate = copy.deepcopy(od_fixture()[0])
        candidate["id"] = "different-external-id"
        self.write_rows(self.external_path, [candidate])
        output = self.cache / "blocked.json"
        self.assertEqual(self.run_cli(self.argv(output)), 2)
        self.assertEqual(json.loads(output.read_text())["status"], "BLOCKED")
        self.assertTrue(output.with_name(output.name + ".audit.json").exists())

    def test_od_hash_override_is_rejected(self):
        output = self.cache / "pin-override.json"
        argv = self.argv(output) + ["--od-sha256", "0" * 64]
        self.assertEqual(self.run_cli(argv), 1)
        self.assertFalse(output.exists())

    def test_hash_schema_and_cache_failures_return_one_without_output(self):
        output = self.cache / "bad.json"
        argv = self.argv(output)
        argv[argv.index("--external-sha256") + 1] = "0" * 64
        self.assertEqual(self.run_cli(argv), 1)
        self.assertFalse(output.exists())

        invalid = self.root / "invalid.jsonl"
        self.write_rows(invalid, [{"id": "missing-schema"}])
        self.assertEqual(self.run_cli(self.argv(output, invalid)), 1)
        self.assertFalse(output.exists())
        outside = self.root / "outside.json"
        self.assertEqual(self.run_cli(self.argv(outside)), 1)
        self.assertFalse(outside.exists())


if __name__ == "__main__":
    unittest.main()
