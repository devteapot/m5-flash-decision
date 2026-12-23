#!/usr/bin/env python3
"""Focused CPU tests for bf16_exact_mangled_matcher; no provider calls."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import bf16_exact_mangled_matcher as m  # noqa: E402

LOGS = Path("/home/carlid/dev/m5-rig/logs")
RAW_ROOT = LOGS / "bf16-stage-a-20261223-0540z-b8eb2431-raw"
PLAN_PATH = LOGS / "bf16-nvcc-sass-provider-plan-20261223.json"
REVIEW_SHA = "ab63c0c49852acfe3a9438393ee1ee3b96af731a3b73ed212d834f876f37378b"
RESULT_SHA = "6f3893962f0ca3b5b6db999155650f5b75b9f70e5091c38ad8b2667f52ab4155"
WARPSYNC = "__cuda_sm70_warpsync"
ALLOWED_FORWARD = "matmul_bf16_kernel<Bf16GemmKind::FORWARD>"
ALLOWED_MANGLED = "_Z18matmul_bf16_kernelIL12Bf16GemmKind0EEvPKfS2_Pfiii"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pinched_runner():
    path = TOOLS / "bf16_capped_modal_run.pinned-794a365c.py"
    spec = importlib.util.spec_from_file_location("bf16_pinned_runner_control", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    namespace = {}
    exec(module.REMOTE_PREAMBLE, namespace)
    return namespace


def synthetic_inventory():
    helpers = [{"logical_name": "helper"}]
    return {
        "kernels": [
            {"logical_name": "foo", "ffma_required_in_each_binary": True},
            {"logical_name": "bar", "ffma_required_in_each_binary": False},
        ],
        "allowed_bf16_instantiations": [{"logical_name": ALLOWED_FORWARD}],
        "optional_helpers": helpers,
        "declared_optional_helper_count": len(helpers),
    }


def sass(rows, arch="sm_89", flags="89", flagless_index=None):
    lines = [f"arch = {arch}", f"code for {arch}"]
    for index, (mangled, instruction) in enumerate(rows):
        lines.append(f"Function : {mangled}")
        if flags is not None and index != flagless_index:
            lines.append(f'.headerflags @"EF_CUDA_SM{flags}"')
        lines.append(f"/*0000*/ {instruction} ; /* 0x0 */")
    return "\n".join(lines) + "\n"


def symbols(rows):
    return "\n".join(f"STT_FUNC STB_WEAK STV_DEFAULT {mangled}" for mangled, _ in rows) + "\n"


def nm_pair(rows, demangled):
    """Make independent paired nm fixtures for synthetic identity tests."""
    if len(rows) != len(demangled):
        raise ValueError("nm fixture rows and demangled lines must have equal length")
    defined = []
    displays = []
    for index, ((mangled, _), display) in enumerate(zip(rows, demangled), 1):
        address = f"{index * 16:016x}"
        defined.append(f"{address} T {mangled}")
        displays.append(f"{address} T {display}")
    return "\n".join(defined) + "\n", "\n".join(displays) + "\n"


class MatcherSyntheticTests(unittest.TestCase):
    def setUp(self):
        self.inventory = synthetic_inventory()
        self.rows = [
            ("_Z1f", "FFMA R0,R1,R2,R3"),
            ("_Z1b", "FADD R0,R1,R2"),
            (ALLOWED_MANGLED, "HMMA.16816.F32.BF16 R0,R1,R2,R3"),
            ("_Z1u", "FADD R0,R1,R2"),
        ]
        self.demangled = [
            "foo()",
            "bar()",
            "void matmul_bf16_kernel<(Bf16GemmKind)0>(float const*, float const*, float*, int, int, int)",
            "helper()",
        ]

    def match(self, rows=None, demangled=None, precision="bf16", *, binding=None,
              inventory=None, arch="sm_89", flags="89", flagless_index=None, **kwargs):
        rows = self.rows if rows is None else rows
        demangled = self.demangled if demangled is None else demangled
        inventory = self.inventory if inventory is None else inventory
        # By default the fixture pairs the supplied rows and displays. A test
        # can supply an independent canonical pair to model a swapped cxxfilt.
        binding = (rows, demangled) if binding is None else binding
        if binding is False:
            nm_defined = nm_demangled = None
        else:
            nm_defined, nm_demangled = nm_pair(*binding)
        parsed = m.parse_sass(sass(rows, arch=arch, flags=flags, flagless_index=flagless_index))
        return m.match_census(precision, parsed, symbols(rows), demangled, inventory,
                              nm_defined_text=nm_defined, nm_demangled_text=nm_demangled,
                              **kwargs)

    def test_numeric_enum_cast_uses_exact_mangled_allowlist(self):
        report = self.match()
        self.assertTrue(report["pass"], report["issues"])
        self.assertEqual(report["hmma_allowlist_mangled"], [ALLOWED_MANGLED])
        allowed = next(s for s in report["sections"] if s["classification"] == "allowed")
        self.assertEqual(allowed["mangled"], ALLOWED_MANGLED)
        self.assertEqual(allowed["logical_name"], ALLOWED_FORWARD)
        self.assertIn("(Bf16GemmKind)0", allowed["demangled"])

    def test_non_z_identifier_requires_exact_boundaries(self):
        self.assertTrue(m.identifier_present(f"STT_FUNC STB_WEAK {WARPSYNC}", WARPSYNC))
        self.assertFalse(m.identifier_present(WARPSYNC + "_extra", WARPSYNC))
        self.assertFalse(m.identifier_present(WARPSYNC + ".extra", WARPSYNC))
        self.assertFalse(m.identifier_present("(" + WARPSYNC + ")", WARPSYNC))
        self.assertFalse(m.identifier_present("prefix" + WARPSYNC, WARPSYNC))

    def test_unknown_and_duplicate_sections_block(self):
        unknown = self.rows + [("_Z1x", "FADD R0,R1,R2")]
        report = self.match(unknown, self.demangled + ["mystery()"])
        self.assertFalse(report["pass"])
        self.assertTrue(any("SECTION_CLASSIFICATION:_Z1x" in issue for issue in report["issues"]))
        duplicate = self.rows + [("_Z1f", "FFMA R0,R1,R2,R3")]
        report = self.match(duplicate, self.demangled + ["foo()"])
        self.assertFalse(report["pass"])
        self.assertTrue(any("DUPLICATE_SECTION:_Z1f" in issue for issue in report["issues"]))
        self.assertTrue(any("ORIGINAL_SECTION_COUNT:foo:2" in issue for issue in report["issues"]))

    def test_loose_source_helper_prefix_blocks(self):
        rows = self.rows + [("_Z1x", "FADD R0,R1,R2")]
        report = self.match(rows, self.demangled + ["helper<garbage>"])
        self.assertFalse(report["pass"])
        self.assertTrue(any("SECTION_CLASSIFICATION:_Z1x:0" in issue for issue in report["issues"]))

    def test_source_helper_namespace_lookalikes_block(self):
        fragment = "nvcuda::wmma::fragment constructors/destructors"
        bf16_conversions = "__nv_bfloat16/__nv_bfloat16_raw constructors/conversions"
        fragment_base = "nvcuda::wmma::fragment<__nv_bfloat16,16,16,16>::load_matrix_sync"
        self.assertFalse(m.helper_match(fragment_base, fragment))
        self.assertFalse(m.helper_match("__nv_bfloat16::secret_op", bf16_conversions))
        inventory = synthetic_inventory()
        inventory["optional_helpers"] = [
            {"logical_name": fragment},
            {"logical_name": bf16_conversions},
            {"logical_name": "helper"},
        ]
        inventory["declared_optional_helper_count"] = 3
        rows = self.rows + [("_Z1x", "FADD R0,R1,R2"), ("_Z1y", "FADD R0,R1,R2")]
        demangled = self.demangled + [
            "void nvcuda::wmma::fragment<__nv_bfloat16,16,16,16>::load_matrix_sync(float const*)",
            "__nv_bfloat16::secret_op()",
        ]
        report = self.match(rows, demangled, inventory=inventory)
        self.assertFalse(report["pass"])
        self.assertTrue(any("SECTION_CLASSIFICATION:_Z1x:0" in issue for issue in report["issues"]))
        self.assertTrue(any("SECTION_CLASSIFICATION:_Z1y:0" in issue for issue in report["issues"]))

    def test_noncanonical_and_glued_target_opcodes_block(self):
        for instruction in (
            "XHMMA.16816.F32.BF16 R0,R1,R2,R3",
            "hmma.16816.f32.bf16 R0,R1,R2,R3",
            "HMMA.16816.F32.BF16extra R0,R1,R2,R3",
        ):
            with self.subTest(instruction=instruction):
                rows = list(self.rows)
                rows[1] = ("_Z1b", instruction)
                report = self.match(rows)
                self.assertFalse(report["pass"])
                self.assertTrue(any("UNPARSED" in issue for issue in report["issues"]), report["issues"])

    def test_architecture_and_excluded_target_gates(self):
        report = self.match(arch="sm_90")
        self.assertFalse(report["pass"])
        self.assertTrue(any("ARCH_MARKERS" in issue for issue in report["issues"]))
        rows = list(self.rows)
        rows[0] = ("_Z1f", "HMMA.16816.F32.BF16 R0,R1,R2,R3")
        report = self.match(rows)
        self.assertFalse(report["pass"])
        self.assertTrue(any("EXCLUDED_HMMA:_Z1f" in issue for issue in report["issues"]))
        self.assertTrue(any("MISSING_FFMA:_Z1f" in issue for issue in report["issues"]))
        rows[0] = ("_Z1f", "FADD R0,R1,R2")
        report = self.match(rows)
        self.assertFalse(report["pass"])
        self.assertTrue(any("MISSING_FFMA:_Z1f" in issue for issue in report["issues"]))

    def test_every_section_requires_sm89_headerflags(self):
        report = self.match(flagless_index=1)
        self.assertFalse(report["pass"])
        self.assertTrue(any("SECTION_ARCH:1" in issue for issue in report["issues"]), report["issues"])
        report = self.match(flags=None)
        self.assertFalse(report["pass"])
        self.assertTrue(any("SECTION_HEADERFLAGS" in issue for issue in report["issues"]))

    def test_demangled_swap_and_missing_binding_block(self):
        inventory = synthetic_inventory()
        inventory["kernels"][1]["ffma_required_in_each_binary"] = True
        rows = list(self.rows)
        rows[1] = ("_Z1b", "FFMA R0,R1,R2,R3")
        swapped = list(self.demangled)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        report = self.match(rows, swapped, inventory=inventory,
                            binding=(self.rows, self.demangled))
        self.assertFalse(report["pass"])
        self.assertTrue(any("DEMANGLE_BINDING_MISMATCH:_Z1f" in issue for issue in report["issues"]))
        self.assertTrue(any("DEMANGLE_BINDING_MISMATCH:_Z1b" in issue for issue in report["issues"]))
        report = self.match(binding=False)
        self.assertFalse(report["pass"])
        self.assertTrue(any("DEMANGLE_BINDING_MISSING" in issue for issue in report["issues"]))

    def test_symbol_section_set_is_bidirectional(self):
        rows = self.rows
        demangled = self.demangled
        nm_defined, nm_demangled = nm_pair(rows, demangled)
        parsed = m.parse_sass(sass(rows))
        symbol_text = symbols(rows) + "STT_FUNC STB_GLOBAL STV_DEFAULT _Z1extra\n"
        report = m.match_census("bf16", parsed, symbol_text, demangled, self.inventory,
                                nm_defined_text=nm_defined, nm_demangled_text=nm_demangled)
        self.assertFalse(report["pass"])
        self.assertTrue(any("SYMBOL_SECTION_SET_MISMATCH" in issue for issue in report["issues"]))

    def test_optional_helper_duplicates_and_declared_count_block(self):
        rows = self.rows + [
            ("_Z1h1", "FADD R0,R1,R2"),
            ("_Z1h2", "FADD R0,R1,R2"),
            ("_Z1h3", "FADD R0,R1,R2"),
        ]
        demangled = self.demangled + ["helper()", "helper()", "helper()"]
        report = self.match(rows, demangled)
        self.assertFalse(report["pass"])
        self.assertTrue(any("OPTIONAL_HELPER_SECTION_COUNT:helper:4" in issue
                            for issue in report["issues"]), report["issues"])
        inventory = synthetic_inventory()
        inventory["declared_optional_helper_count"] = 2
        report = self.match(inventory=inventory)
        self.assertFalse(report["pass"])
        self.assertTrue(any("DECLARED_HELPER_COUNT" in issue for issue in report["issues"]))

    def test_parser_offsets_predicates_and_comment_decoys(self):
        text = (
            "arch = sm_89 /* marker */\ncode for sm_89\n"
            "Function : _Z1f\n"
            '.headerflags @"EF_CUDA_SM89"\n'
            "/*000a*/ @P0 FFMA R0,R1,R2,R3; /* HMMA.16816.F32.BF16 */\n"
            "/*0010*/ WARPSYNC 0xffffffff;\n"
        )
        parsed = m.parse_sass(text)
        instructions = parsed["sections"][0]["instructions"]
        self.assertEqual([row["offset"] for row in instructions], [10, 16])
        self.assertEqual([row["predicated"] for row in instructions], [True, False])
        self.assertEqual(parsed["sections"][0]["target_counts"], {"FFMA": 1})
        self.assertEqual(parsed["issues"], [])

    def runtime_report(self, instruction="NOP", *, context_delta=None,
                       dispositions=True, flags="89", duplicate=False,
                       mutate_disposition=None, symbol_text=None):
        rows = self.rows + [(WARPSYNC, instruction)]
        demangled = self.demangled + [WARPSYNC]
        if duplicate:
            rows.append((WARPSYNC, "NOP"))
            demangled.append(WARPSYNC)
        text = sass(rows, flags=flags)
        context = {
            "lead_review_sha256": REVIEW_SHA,
            "original_result_sha256": RESULT_SHA,
            "raw_sass_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        disposition = m.make_runtime_helper_disposition(WARPSYNC, **context) if dispositions else {}
        if mutate_disposition is not None:
            disposition = mutate_disposition(disposition)
        if context_delta:
            context.update(context_delta)
        parsed = m.parse_sass(text)
        nm_defined, nm_demangled = nm_pair(rows, demangled)
        symbol_text = symbols(rows) if symbol_text is None else symbol_text
        return m.match_census("bf16", parsed, symbol_text, demangled, self.inventory,
                              artifact_context=context, helper_dispositions=disposition,
                              nm_defined_text=nm_defined, nm_demangled_text=nm_demangled)

    def test_runtime_helper_scope_and_opcode_gates(self):
        report = self.runtime_report()
        self.assertTrue(report["pass"], report["issues"])
        self.assertEqual(report["runtime_helper_dispositions_applied"], [WARPSYNC])
        helper = next(s for s in report["sections"] if s["classification"] == "runtime_helper")
        self.assertEqual(set(helper["opcode_counts"]), {"NOP"})
        self.assertEqual(helper["family_counts"], {"FFMA": 0, "HMMA": 0, "QMMA": 0})
        for instruction, needle in [
            ("FFMA R0,R1,R2,R3", "HELPER_FFMA"),
            ("HMMA.16816.F32.BF16 R0,R1,R2,R3", "HELPER_HMMA"),
            ("QMMA.16832.F32.E4M3.E4M3 R0,R1,R2,R3", "HELPER_QMMA"),
            ("FADD R0,R1,R2", "HELPER_OPCODE"),
        ]:
            with self.subTest(instruction=instruction):
                report = self.runtime_report(instruction)
                self.assertFalse(report["pass"])
                self.assertTrue(any(needle in issue for issue in report["issues"]), report["issues"])

    def test_runtime_helper_symbol_metadata_is_pinned(self):
        rows = self.rows + [(WARPSYNC, "NOP")]

        def make_symbols(binding, symbol_type="STT_FUNC", visibility="STV_DEFAULT"):
            lines = []
            for mangled, _ in rows:
                if mangled == WARPSYNC:
                    lines.append(f"{symbol_type} {binding} {visibility} {mangled}")
                else:
                    lines.append(f"STT_FUNC STB_WEAK STV_DEFAULT {mangled}")
            return "\n".join(lines) + "\n"

        report = self.runtime_report(symbol_text=make_symbols("STB_WEAK"))
        self.assertTrue(report["pass"], report["issues"])
        helper = next(s for s in report["sections"] if s["classification"] == "runtime_helper")
        self.assertEqual(helper["symbol_type"], "STT_FUNC")
        self.assertEqual(helper["symbol_binding"], "STB_WEAK")
        self.assertEqual(helper["symbol_visibility"], "STV_DEFAULT")
        for binding in ("STB_GLOBAL", "STB_LOCAL", "STB_GNU_UNIQUE"):
            with self.subTest(binding=binding):
                report = self.runtime_report(symbol_text=make_symbols(binding))
                self.assertFalse(report["pass"])
                self.assertTrue(any("HELPER_SYMBOL_BINDING" in issue for issue in report["issues"]))
                self.assertEqual(report["runtime_helper_dispositions_applied"], [])
        report = self.runtime_report(symbol_text=make_symbols("STB_WEAK", symbol_type="STT_NOTYPE"))
        self.assertFalse(report["pass"])
        self.assertTrue(any("HELPER_SYMBOL_BINDING" in issue for issue in report["issues"]))
        report = self.runtime_report(symbol_text=make_symbols("STB_WEAK", visibility="STV_HIDDEN"))
        self.assertFalse(report["pass"])
        self.assertTrue(any("UNSUPPORTED_CUOBJDUMP_VISIBILITY" in issue for issue in report["issues"]))

    def test_runtime_helper_opcode_disposition_is_lead_pinned(self):
        fixed = m.LEAD_RUNTIME_HELPER_OPCODES
        self.assertEqual(fixed, ("WARPSYNC", "RET.ABS.NODEC", "BRA", "NOP"))

        def mutate_opcodes(value):
            def apply(disposition):
                disposition[WARPSYNC]["allowed_opcodes"] = value
                return disposition
            return apply

        cases = [
            ("broadened", "FADD R0,R1,R2", fixed + ("FADD",),
             ("HELPER_DISPOSITION_OPCODES", "HELPER_OPCODE")),
            ("substituted", "NOP", ("WARPSYNC", "RET.ABS.NODEC", "BRA", "FADD"),
             ("HELPER_DISPOSITION_OPCODES",)),
            ("duplicate", "NOP", fixed + ("NOP",),
             ("HELPER_DISPOSITION_OPCODES",)),
            ("reordered", "NOP", tuple(reversed(fixed)),
             ("HELPER_DISPOSITION_OPCODES",)),
        ]
        for name, instruction, opcodes, needles in cases:
            with self.subTest(case=name):
                report = self.runtime_report(
                    instruction, mutate_disposition=mutate_opcodes(opcodes)
                )
                self.assertFalse(report["pass"])
                for needle in needles:
                    self.assertTrue(any(needle in issue for issue in report["issues"]), report["issues"])
                self.assertEqual(report["runtime_helper_dispositions_applied"], [])
        for opcodes in (fixed + ("FADD",), fixed + ("NOP",), tuple(reversed(fixed))):
            with self.subTest(construction=opcodes):
                with self.assertRaises(ValueError):
                    m.make_runtime_helper_disposition(
                        WARPSYNC,
                        lead_review_sha256=REVIEW_SHA,
                        original_result_sha256=RESULT_SHA,
                        raw_sass_sha256="0" * 64,
                        allowed_opcodes=opcodes,
                    )

    def test_runtime_helper_default_scope_duplicate_and_arch_blocks(self):
        report = self.runtime_report(dispositions=False)
        self.assertFalse(report["pass"])
        self.assertTrue(any(f"SECTION_CLASSIFICATION:{WARPSYNC}:0" in issue for issue in report["issues"]))
        report = self.runtime_report(context_delta={"raw_sass_sha256": "0" * 64})
        self.assertFalse(report["pass"])
        self.assertTrue(any("HELPER_SCOPE_RAW_SASS_SHA256" in issue for issue in report["issues"]))
        report = self.runtime_report(duplicate=True)
        self.assertFalse(report["pass"])
        self.assertTrue(any("DUPLICATE_RUNTIME_HELPER" in issue for issue in report["issues"]))
        report = self.runtime_report(flags="90")
        self.assertFalse(report["pass"])
        self.assertTrue(any("HELPER_ARCH" in issue for issue in report["issues"]))

    def test_malformed_dispositions_block(self):
        def mutate(field, value):
            def apply(disposition):
                if value is None:
                    disposition[WARPSYNC].pop(field, None)
                else:
                    disposition[WARPSYNC][field] = value
                return disposition
            return apply

        cases = [
            ("classification", None, "HELPER_DISPOSITION_CLASS"),
            ("allowed_opcodes", None, "HELPER_DISPOSITION_OPCODES"),
            ("required_header_arch_flags", (), "HELPER_DISPOSITION_ARCH"),
            ("forbidden_families", (), "HELPER_DISPOSITION_FAMILIES"),
            ("supplies_required_kernel_evidence", True, "HELPER_DISPOSITION_EVIDENCE"),
            ("lead_review_sha256", None, "HELPER_SCOPE_LEAD_REVIEW_SHA256"),
        ]
        for field, value, needle in cases:
            with self.subTest(field=field):
                report = self.runtime_report(mutate_disposition=mutate(field, value))
                self.assertFalse(report["pass"])
                self.assertTrue(any(needle in issue for issue in report["issues"]), report["issues"])
        report = self.runtime_report(
            context_delta={"raw_sass_sha256": None},
            mutate_disposition=mutate("raw_sass_sha256", None),
        )
        self.assertFalse(report["pass"])
        self.assertTrue(any("HELPER_SCOPE_RAW_SASS_SHA256" in issue for issue in report["issues"]))
        report = self.runtime_report(
            "FFMA R0,R1,R2,R3",
            mutate_disposition=mutate("forbidden_families", ()),
        )
        self.assertFalse(report["pass"])
        self.assertTrue(any("HELPER_DISPOSITION_FAMILIES" in issue for issue in report["issues"]))
        self.assertTrue(any("HELPER_FFMA" in issue for issue in report["issues"]))


@unittest.skipUnless(RAW_ROOT.is_dir() and PLAN_PATH.is_file(), "preserved raw artifacts not available")
class PreservedArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inventory = json.loads(PLAN_PATH.read_text())["function_inventory"]

    def replay(self, precision, with_disposition=True, context_delta=None):
        sass_path = RAW_ROOT / precision / "train.sass"
        text = sass_path.read_text()
        context = {
            "lead_review_sha256": REVIEW_SHA,
            "original_result_sha256": RESULT_SHA,
            "raw_sass_sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
        dispositions = m.make_runtime_helper_disposition(WARPSYNC, **context) if with_disposition else {}
        if context_delta:
            context.update(context_delta)
        parsed = m.parse_sass(text)
        demangled = (RAW_ROOT / precision / "cxxfilt.txt").read_text().splitlines()
        symbols_text = (RAW_ROOT / precision / "cuobjdump-symbols.txt").read_text()
        nm_defined = (RAW_ROOT / precision / "nm-defined.txt").read_text()
        nm_demangled = (RAW_ROOT / precision / "nm-demangled.txt").read_text()
        report = m.match_census(precision, parsed, symbols_text, demangled, self.inventory,
                                artifact_context=context, helper_dispositions=dispositions,
                                nm_defined_text=nm_defined, nm_demangled_text=nm_demangled)
        self.assertEqual(report["raw_sass_sha256"], sha256(sass_path))
        return report

    def test_fp32_raw_census_pass(self):
        report = self.replay("fp32", with_disposition=False)
        self.assertTrue(report["pass"], report["issues"])
        self.assertEqual(report["section_count"], 42)
        self.assertEqual(report["original_kernel_count"], 42)
        self.assertEqual(report["allowed_instantiation_count"], 0)
        self.assertEqual(report["hmma_allowlist_mangled"], [])

    def test_bf16_raw_census_pass_only_with_scoped_disposition(self):
        report = self.replay("bf16")
        self.assertTrue(report["pass"], report["issues"])
        self.assertEqual(report["section_count"], 46)
        self.assertEqual(report["original_kernel_count"], 42)
        self.assertEqual(report["allowed_instantiation_count"], 3)
        self.assertEqual(report["runtime_helper_dispositions_applied"], [WARPSYNC])
        self.assertEqual(len(report["hmma_allowlist_mangled"]), 3)
        for section in report["sections"]:
            if section["classification"] == "allowed":
                self.assertEqual(section["opcode_counts"].get("HMMA.16816.F32.BF16"), 2)
                self.assertEqual(section["family_counts"]["QMMA"], 0)
            if section["classification"] == "kernel":
                self.assertEqual(section["family_counts"]["HMMA"], 0)
                self.assertEqual(section["family_counts"]["QMMA"], 0)
                if section["ffma_required"]:
                    self.assertGreaterEqual(section["family_counts"]["FFMA"], 1)
        helper = next(s for s in report["sections"] if s["classification"] == "runtime_helper")
        self.assertEqual(set(helper["opcode_counts"]), {"WARPSYNC", "RET.ABS.NODEC", "BRA", "NOP"})
        self.assertEqual(helper["family_counts"], {"FFMA": 0, "HMMA": 0, "QMMA": 0})
        self.assertEqual(helper["symbol_type"], "STT_FUNC")
        self.assertEqual(helper["symbol_binding"], "STB_WEAK")
        self.assertEqual(helper["symbol_visibility"], "STV_DEFAULT")
        self.assertIn("89", helper["header_arch_flags"])
        without = self.replay("bf16", with_disposition=False)
        self.assertFalse(without["pass"])
        self.assertEqual(without["allowed_instantiation_count"], 3)
        self.assertTrue(any(f"SECTION_CLASSIFICATION:{WARPSYNC}:0" in issue for issue in without["issues"]))

    def test_raw_helper_scope_mismatch_blocks(self):
        for key in ("lead_review_sha256", "original_result_sha256", "raw_sass_sha256"):
            with self.subTest(key=key):
                report = self.replay("bf16", context_delta={key: "0" * 64})
                self.assertFalse(report["pass"])
                self.assertTrue(any("HELPER_SCOPE_" + key.upper() in issue for issue in report["issues"]))

    def test_pinned_runner_control_reproduces_original_defects(self):
        namespace = load_pinched_runner()
        parsed = namespace["parse_sass"]((RAW_ROOT / "bf16" / "train.sass").read_text())
        demangled = (RAW_ROOT / "bf16" / "cxxfilt.txt").read_text().splitlines()
        symbols_text = (RAW_ROOT / "bf16" / "cuobjdump-symbols.txt").read_text()
        plain_nm = (RAW_ROOT / "bf16" / "nm-defined.txt").read_text()
        report = namespace["classify_binary"]("bf16", parsed, symbols_text, plain_nm,
                                               demangled, self.inventory)
        self.assertFalse(report["pass"])
        self.assertTrue(any("ALLOWED_SECTION_COUNT:0!=3" in issue for issue in report["issues"]))
        self.assertTrue(any(f"NOT_IN_CUOBJDUMP_SYMBOLS:{WARPSYNC}" in issue for issue in report["issues"]))
        self.assertTrue(any(f"SECTION_CLASSIFICATION:{WARPSYNC}:0" in issue for issue in report["issues"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
