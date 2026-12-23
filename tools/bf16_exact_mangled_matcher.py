"""CPU-only exact-mangled SASS census matcher for the BF16 B1 proposal.

No Modal, provider, training, or admission logic lives here. The BF16 allowlist
uses exact mangled template identifiers from authoritative cuobjdump symbols;
demangled text is display/cross-check evidence for non-template kernels only.
Runtime-helper dispositions are exact-identifier and artifact/review bound.
"""
from __future__ import annotations

import hashlib
import re

TARGET_FAMILIES = ("FFMA", "HMMA", "QMMA")
LEAD_RUNTIME_HELPER_OPCODES = ("WARPSYNC", "RET.ABS.NODEC", "BRA", "NOP")
SUPPORTED_SYMBOL_BINDINGS = {"STB_WEAK", "STB_GLOBAL"}
SUPPORTED_SYMBOL_VISIBILITIES = {"STV_DEFAULT", "STO_ENTRY"}
DEFAULT_ENUM_MAPPING = {
    "0": "matmul_bf16_kernel<Bf16GemmKind::FORWARD>",
    "1": "matmul_bf16_kernel<Bf16GemmKind::BACKWARD_A>",
    "2": "matmul_bf16_kernel<Bf16GemmKind::BACKWARD_B>",
}
ALLOWED_MANGLED = re.compile(
    r"^_Z18matmul_bf16_kernelIL12Bf16GemmKind([0-9]+)EEvPKfS2_Pfiii$"
)
FUNCTION_HEADER = re.compile(r"^[ \t]*Function[ \t]*:[ \t]*(\S+)[ \t]*$", re.MULTILINE)
ARCH_MARKER = re.compile(
    r"^[ \t]*(?:arch[ \t]*=[ \t]*|code[ \t]+for[ \t]+)(sm_[A-Za-z0-9_]+)[ \t]*$"
)
TARGET_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_])(?:FFMA|HMMA|QMMA)(?:\.[A-Za-z0-9_]+)*",
    re.IGNORECASE,
)
TARGET_SUBSTRING = re.compile(r"FFMA|HMMA|QMMA", re.IGNORECASE)
INSTRUCTION = re.compile(
    r"^[ \t]*(@!?[^\s]+[ \t]+)?([A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*)(?=[ \t;]|$)"
)
OFFSET = re.compile(r"^[ \t]*/\*([0-9a-fA-F]+)\*/")
HEADERFLAGS = re.compile(r"^[ \t]*\.headerflags\b(.*)$")


def opcode_family(opcode: str | None) -> str | None:
    if not opcode:
        return None
    for family in TARGET_FAMILIES:
        if opcode == family or opcode.startswith(family + "."):
            return family
    return None


def identifier_present(symbols_text: str, identifier: str) -> bool:
    """Exact whitespace-delimited symbol-token membership, including non-_Z names."""
    return any(
        field == identifier
        for line in symbols_text.splitlines()
        for field in line.split()
    )


def authoritative_symbols(symbols_text: str) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Parse well-formed cuobjdump STT_FUNC rows and retain their metadata."""
    symbols = {}
    issues = []
    for line_number, line in enumerate(symbols_text.splitlines(), 1):
        fields = line.split()
        if not fields or fields[0] != "STT_FUNC":
            continue
        if len(fields) != 4:
            issues.append(f"MALFORMED_CUOBJDUMP_SYMBOL:{line_number}")
            continue
        identifier = fields[3]
        if fields[1] not in SUPPORTED_SYMBOL_BINDINGS:
            issues.append(f"UNSUPPORTED_CUOBJDUMP_BINDING:{line_number}:{fields[1]}")
        if fields[2] not in SUPPORTED_SYMBOL_VISIBILITIES:
            issues.append(f"UNSUPPORTED_CUOBJDUMP_VISIBILITY:{line_number}:{fields[2]}")
        if identifier in symbols:
            issues.append(f"DUPLICATE_CUOBJDUMP_SYMBOL:{identifier}")
        symbols[identifier] = {
            "type": fields[0],
            "binding": fields[1],
            "visibility": fields[2],
        }
    return symbols, issues


def valid_sha256(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def parse_nm_binding(
    defined_text: str | None,
    demangled_text: str | None,
) -> tuple[dict[str, str], list[str]]:
    """Build an independent exact mangled->display map from paired nm outputs.

    Address and type columns must agree line-by-line. Repeated host symbols are
    accepted only when their display strings agree; conflicts fail closed.
    """
    if not isinstance(defined_text, str) or not isinstance(demangled_text, str):
        return {}, ["DEMANGLE_BINDING_MISSING"]
    defined_lines = defined_text.splitlines()
    demangled_lines = demangled_text.splitlines()
    issues = []
    if not defined_lines or not demangled_lines:
        issues.append("DEMANGLE_BINDING_EMPTY")
    if len(defined_lines) != len(demangled_lines):
        issues.append(f"NM_BINDING_COUNT:{len(defined_lines)}!={len(demangled_lines)}")
    binding = {}
    for line_number, (defined, demangled) in enumerate(
        zip(defined_lines, demangled_lines), 1
    ):
        defined_parts = defined.split(None, 2)
        demangled_parts = demangled.split(None, 2)
        if (
            len(defined_parts) != 3
            or len(demangled_parts) != 3
            or re.fullmatch(r"[0-9a-fA-F]+", defined_parts[0]) is None
            or re.fullmatch(r"[0-9a-fA-F]+", demangled_parts[0]) is None
        ):
            issues.append(f"NM_BINDING_MALFORMED:{line_number}")
            continue
        if defined_parts[:2] != demangled_parts[:2]:
            issues.append(f"NM_BINDING_PREFIX:{line_number}")
            continue
        mangled = defined_parts[2].strip()
        display = demangled_parts[2].strip()
        if not mangled or not display:
            issues.append(f"NM_BINDING_MALFORMED:{line_number}")
            continue
        previous = binding.get(mangled)
        if previous is not None and previous != display:
            issues.append(f"NM_BINDING_CONFLICT:{mangled}")
        else:
            binding[mangled] = display
    return binding, issues


def parse_sass(text: str) -> dict:
    markers = []
    issues = []
    for line in text.splitlines():
        cleaned = re.sub(r"/\*.*?\*/", "", line).split("//", 1)[0]
        match = ARCH_MARKER.match(cleaned)
        if match:
            markers.append(match.group(1))
        elif re.match(r"^[ \t]*(?:arch[ \t]*=|code[ \t]+for\b)", cleaned):
            issues.append("UNPARSED_ARCH_MARKER")
    if not markers or any(marker != "sm_89" for marker in markers):
        issues.append("ARCH_MARKERS:" + ",".join(markers))
    headers = list(FUNCTION_HEADER.finditer(text))
    if not headers:
        issues.append("NO_FUNCTION_SECTIONS")
    for line in text.splitlines():
        if re.match(r"^[ \t]*Function\b", line) and not FUNCTION_HEADER.match(line):
            issues.append("UNPARSED_FUNCTION_HEADER")
    sections = []
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        body = text[header.start():end]
        headerflag_lines = []
        header_flags = []
        instructions = []
        opcode_counts = {}
        target_counts = {}
        offsets = []
        for line in body.splitlines()[1:]:
            cleaned = re.sub(r"/\*.*?\*/", "", line).split("//", 1)[0]
            headerflags = HEADERFLAGS.match(line)
            if headerflags:
                headerflag_lines.append(line)
                flag_text = re.sub(r"/\*.*?\*/", "", headerflags.group(1)).split("//", 1)[0]
                header_flags.extend(re.findall(r"EF_CUDA_SM([0-9]+)", flag_text))
                if TARGET_SUBSTRING.search(cleaned):
                    issues.append(f"UNPARSED_TARGET_TOKEN:{index}")
                continue
            if not cleaned.strip():
                continue
            if re.fullmatch(r"[ \t]*\.+[ \t]*", cleaned):
                continue
            offset_match = OFFSET.match(line)
            if not offset_match:
                issues.append(f"UNPARSED_SECTION_LINE:{index}")
                if TARGET_SUBSTRING.search(cleaned):
                    issues.append(f"UNPARSED_TARGET_TOKEN:{index}")
                continue
            offset = int(offset_match.group(1), 16)
            offsets.append(offset)
            match = INSTRUCTION.match(cleaned)
            if not match:
                issues.append(f"UNPARSED_INSTRUCTION:{index}")
                if TARGET_SUBSTRING.search(cleaned):
                    issues.append(f"UNPARSED_TARGET_TOKEN:{index}")
                continue
            predicate, opcode = match.groups()
            family = opcode_family(opcode)
            tokens = TARGET_TOKEN.findall(cleaned)
            target_substrings = TARGET_SUBSTRING.findall(cleaned)
            if family:
                if len(tokens) != 1 or tokens[0] != opcode or len(target_substrings) != 1:
                    issues.append(f"UNPARSED_TARGET_TOKEN:{index}")
            elif tokens or target_substrings:
                # Includes glued prefixes/suffixes and lowercase lookalikes.
                issues.append(f"UNPARSED_TARGET_TOKEN:{index}")
            instructions.append({
                "offset": offset,
                "opcode": opcode,
                "predicated": predicate is not None,
            })
            opcode_counts[opcode] = opcode_counts.get(opcode, 0) + 1
            if family:
                target_counts[opcode] = target_counts.get(opcode, 0) + 1
        if len(headerflag_lines) != 1:
            issues.append(f"SECTION_HEADERFLAGS:{index}")
        if not header_flags or "89" not in header_flags or any(
            flag != "89" for flag in header_flags
        ):
            issues.append(f"SECTION_ARCH:{index}")
        if not instructions:
            issues.append(f"EMPTY_SECTION:{index}")
        if len(offsets) != len(set(offsets)) or any(
            later <= earlier for earlier, later in zip(offsets, offsets[1:])
        ):
            issues.append(f"SECTION_OFFSETS:{index}")
        sections.append({
            "index": index,
            "mangled": header.group(1),
            "body": body,
            "header_arch_flags": header_flags,
            "instructions": instructions,
            "opcode_counts": opcode_counts,
            "target_counts": target_counts,
        })
    return {
        "arch_markers": markers,
        "sections": sections,
        "issues": issues,
        "raw_sass_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def demangled_base(demangled: str) -> str:
    base = demangled.split("(", 1)[0].strip()
    if base.startswith("void "):
        base = base[5:].strip()
    return base


def helper_match(base: str, logical: str) -> bool:
    """Accept only exact display-base equality; namespace prefixes are not patterns."""
    return base == logical


def allowed_logical_from_mangled(mangled: str, enum_mapping: dict[str, str]) -> str | None:
    """Map only the pinned exact mangled template signature, never demangled equality."""
    match = ALLOWED_MANGLED.fullmatch(mangled)
    return enum_mapping.get(match.group(1)) if match else None


def family_counts(section: dict) -> dict[str, int]:
    return {
        family: sum(count for opcode, count in section["target_counts"].items()
                    if opcode_family(opcode) == family)
        for family in TARGET_FAMILIES
    }


def make_runtime_helper_disposition(
    identifier: str,
    *,
    lead_review_sha256: str,
    original_result_sha256: str,
    raw_sass_sha256: str,
    allowed_opcodes: tuple[str, ...] | None = None,
) -> dict:
    """Build the lead-pinned artifact/review-bound helper disposition."""
    if allowed_opcodes is None:
        allowed_opcodes = LEAD_RUNTIME_HELPER_OPCODES
    elif tuple(allowed_opcodes) != LEAD_RUNTIME_HELPER_OPCODES:
        raise ValueError("LEAD_RUNTIME_HELPER_OPCODES_PIN")
    return {
        identifier: {
            "classification": "OPTIONAL_EXCLUDED_COMPILER_RUNTIME_HELPER",
            "lead_review_sha256": lead_review_sha256,
            "original_result_sha256": original_result_sha256,
            "raw_sass_sha256": raw_sass_sha256,
            "required_header_arch_flags": ("89",),
            "allowed_opcodes": LEAD_RUNTIME_HELPER_OPCODES,
            "forbidden_families": TARGET_FAMILIES,
            "supplies_required_kernel_evidence": False,
        }
    }


def match_census(
    precision: str,
    parsed: dict,
    cuobjdump_symbols: str,
    demangled_lines: list[str],
    inventory: dict,
    *,
    artifact_context: dict | None = None,
    helper_dispositions: dict | None = None,
    enum_mapping: dict[str, str] | None = None,
    nm_defined_text: str | None = None,
    nm_demangled_text: str | None = None,
) -> dict:
    """Classify every section and evaluate the accepted B1 hardware gates.

    helper_dispositions is empty by default. A disposition applies only when its
    exact identifier and all artifact/review SHA fields match artifact_context.
    Exact nm pairing is required as an identity cross-check; it does not replace
    authoritative cuobjdump device-symbol membership or the mangled allowlist.
    """
    issues = list(parsed["issues"])
    sections = parsed["sections"]
    helper_dispositions = helper_dispositions or {}
    artifact_context = artifact_context or {}
    enum_mapping = DEFAULT_ENUM_MAPPING if enum_mapping is None else enum_mapping
    if precision not in ("fp32", "bf16"):
        issues.append(f"PRECISION:{precision}")
    authoritative, symbol_issues = authoritative_symbols(cuobjdump_symbols)
    issues.extend(symbol_issues)
    binding, binding_issues = parse_nm_binding(nm_defined_text, nm_demangled_text)
    issues.extend(binding_issues)
    if {section["mangled"] for section in sections} != set(authoritative):
        issues.append("SYMBOL_SECTION_SET_MISMATCH")
    kernels = inventory["kernels"]
    allowed = inventory["allowed_bf16_instantiations"]
    helpers = inventory["optional_helpers"]
    for label, rows in (("KERNEL", kernels), ("ALLOWED", allowed), ("HELPER", helpers)):
        names = [row["logical_name"] for row in rows]
        if len(set(names)) != len(names):
            issues.append(f"DUPLICATE_INVENTORY_{label}")
    declared_helper_count = inventory.get("declared_optional_helper_count")
    if (
        not isinstance(declared_helper_count, int)
        or isinstance(declared_helper_count, bool)
        or declared_helper_count != len(helpers)
    ):
        issues.append(f"DECLARED_HELPER_COUNT:{declared_helper_count}!={len(helpers)}")
    kernel_by_name = {row["logical_name"]: row for row in kernels}
    allowed_by_name = {row["logical_name"]: row for row in allowed}
    allowed_names = set(allowed_by_name)
    if len(demangled_lines) != len(sections):
        issues.append(f"DEMANGLE_COUNT:{len(demangled_lines)}!={len(sections)}")
    matches = {row["logical_name"]: [] for row in kernels}
    allowed_matches = {row["logical_name"]: [] for row in allowed}
    helper_matches = {row["logical_name"]: [] for row in helpers}
    runtime_matches = {identifier: [] for identifier in helper_dispositions}
    public_sections = []
    seen_mangled = set()
    for position, section in enumerate(sections):
        mangled = section["mangled"]
        demangled = demangled_lines[position].strip() if position < len(demangled_lines) else ""
        display_available = bool(demangled) and not demangled.startswith("_Z")
        binding_valid = display_available
        if not display_available:
            issues.append(f"DEMANGLE_FAILED:{mangled}")
        bound_display = binding.get(mangled)
        if mangled.startswith("_Z"):
            if bound_display is None:
                issues.append(f"DEMANGLE_BINDING_MISSING:{mangled}")
                binding_valid = False
            elif bound_display != demangled:
                issues.append(f"DEMANGLE_BINDING_MISMATCH:{mangled}")
                binding_valid = False
        else:
            # Device runtime identifiers are accepted only as exact identity;
            # host nm need not contain compiler-generated device helpers.
            if demangled != mangled:
                issues.append(f"NON_Z_DEMANGLE_MISMATCH:{mangled}")
                binding_valid = False
            if bound_display is not None and bound_display != demangled:
                issues.append(f"DEMANGLE_BINDING_MISMATCH:{mangled}")
                binding_valid = False
        if mangled in seen_mangled:
            issues.append(f"DUPLICATE_SECTION:{mangled}")
        seen_mangled.add(mangled)
        symbol_present = mangled in authoritative
        symbol_metadata = authoritative.get(mangled)
        if not symbol_present:
            issues.append(f"NOT_IN_CUOBJDUMP_SYMBOLS:{mangled}")
        if not binding_valid:
            continue
        candidates = []
        allowed_logical = allowed_logical_from_mangled(mangled, enum_mapping)
        if allowed_logical in allowed_names:
            candidates.append(("allowed", allowed_logical, allowed_by_name[allowed_logical]))
        if mangled in helper_dispositions:
            candidates.append(("runtime_helper", mangled, helper_dispositions[mangled]))
        base = demangled_base(demangled)
        if base in kernel_by_name:
            candidates.append(("kernel", base, kernel_by_name[base]))
        for row in helpers:
            if helper_match(base, row["logical_name"]):
                candidates.append(("source_helper", row["logical_name"], row))
        if len(candidates) != 1:
            issues.append(f"SECTION_CLASSIFICATION:{mangled}:{len(candidates)}")
            continue
        kind, logical, row = candidates[0]
        expected_mangled = row.get("actual_mangled_symbol") if isinstance(row, dict) else None
        if expected_mangled is not None and expected_mangled != mangled:
            issues.append(f"INVENTORY_MANGLED_MISMATCH:{mangled}")
        if kind == "kernel":
            matches[logical].append(mangled)
        elif kind == "allowed":
            allowed_matches[logical].append(mangled)
        elif kind == "source_helper":
            helper_matches[logical].append(mangled)
        else:
            runtime_matches[logical].append(mangled)
        counts = dict(sorted(section["opcode_counts"].items()))
        families = family_counts(section)
        scope_valid = True
        if kind == "runtime_helper":
            if (
                symbol_metadata is None
                or symbol_metadata.get("type") != "STT_FUNC"
                or symbol_metadata.get("binding") != "STB_WEAK"
            ):
                scope_valid = False
                issues.append(f"HELPER_SYMBOL_BINDING:{mangled}")
            if row.get("classification") != "OPTIONAL_EXCLUDED_COMPILER_RUNTIME_HELPER":
                scope_valid = False
                issues.append(f"HELPER_DISPOSITION_CLASS:{mangled}")
            for key in ("lead_review_sha256", "original_result_sha256", "raw_sass_sha256"):
                expected = row.get(key)
                actual = artifact_context.get(key)
                scope_match = valid_sha256(expected) and valid_sha256(actual) and expected == actual
                if key == "raw_sass_sha256":
                    parsed_hash = parsed.get("raw_sass_sha256")
                    scope_match = (
                        scope_match
                        and valid_sha256(parsed_hash)
                        and actual == parsed_hash
                    )
                if not scope_match:
                    scope_valid = False
                    issues.append(f"HELPER_SCOPE_{key.upper()}:{mangled}")
            raw_disposition_flags = row.get("required_header_arch_flags")
            disposition_flags = (
                tuple(raw_disposition_flags)
                if isinstance(raw_disposition_flags, (tuple, list))
                else ()
            )
            if disposition_flags != ("89",):
                scope_valid = False
                issues.append(f"HELPER_DISPOSITION_ARCH:{mangled}")
            actual_flags = set(section["header_arch_flags"])
            if actual_flags != {"89"}:
                scope_valid = False
                issues.append(f"HELPER_ARCH:{mangled}")
            allowed_opcodes = row.get("allowed_opcodes")
            if not isinstance(allowed_opcodes, (tuple, list)) or not all(
                isinstance(opcode, str) for opcode in allowed_opcodes
            ):
                scope_valid = False
                issues.append(f"HELPER_DISPOSITION_OPCODES:{mangled}")
            elif tuple(allowed_opcodes) != LEAD_RUNTIME_HELPER_OPCODES:
                # The lead-fixed tuple cannot be broadened, substituted,
                # duplicated, or reordered by a caller.
                scope_valid = False
                issues.append(f"HELPER_DISPOSITION_OPCODES:{mangled}")
            unexpected_opcodes = sorted(
                {instruction["opcode"] for instruction in section["instructions"]}
                - set(LEAD_RUNTIME_HELPER_OPCODES)
            )
            if unexpected_opcodes:
                scope_valid = False
                issues.append(f"HELPER_OPCODE:{mangled}:{','.join(unexpected_opcodes)}")
            if tuple(row.get("forbidden_families", ())) != TARGET_FAMILIES:
                scope_valid = False
                issues.append(f"HELPER_DISPOSITION_FAMILIES:{mangled}")
            if row.get("supplies_required_kernel_evidence") is not False:
                scope_valid = False
                issues.append(f"HELPER_DISPOSITION_EVIDENCE:{mangled}")
            # Target-family prohibitions cannot be relaxed by a disposition.
            for family in TARGET_FAMILIES:
                if families[family]:
                    scope_valid = False
                    issues.append(f"HELPER_{family}:{mangled}")
        public_sections.append({
            "index": section["index"],
            "mangled": mangled,
            "demangled": demangled,
            "display_available": display_available,
            "classification": kind,
            "logical_name": logical,
            "authoritative_symbol_present": symbol_present,
            "symbol_type": symbol_metadata.get("type") if symbol_metadata else None,
            "symbol_binding": symbol_metadata.get("binding") if symbol_metadata else None,
            "symbol_visibility": symbol_metadata.get("visibility") if symbol_metadata else None,
            "header_arch_flags": section["header_arch_flags"],
            "instruction_count": len(section["instructions"]),
            "opcode_counts": counts,
            "family_counts": families,
            "scope_valid": scope_valid,
        })
    for row in kernels:
        logical = row["logical_name"]
        if len(matches[logical]) != 1:
            issues.append(f"ORIGINAL_SECTION_COUNT:{logical}:{len(matches[logical])}")
    expected_allowed = len(allowed) if precision == "bf16" else 0
    actual_allowed = sum(len(value) for value in allowed_matches.values())
    if actual_allowed != expected_allowed:
        issues.append(f"ALLOWED_SECTION_COUNT:{actual_allowed}!={expected_allowed}")
    for row in allowed:
        logical = row["logical_name"]
        expected = 1 if precision == "bf16" else 0
        if len(allowed_matches[logical]) != expected:
            issues.append(f"ALLOWED_INSTANTIATION_COUNT:{logical}:{len(allowed_matches[logical])}!={expected}")
    for row in helpers:
        logical = row["logical_name"]
        count = len(helper_matches[logical])
        if count > 1:
            issues.append(f"OPTIONAL_HELPER_SECTION_COUNT:{logical}:{count}")
    optional_helper_count = sum(len(value) for value in helper_matches.values())
    if isinstance(declared_helper_count, int) and optional_helper_count > declared_helper_count:
        issues.append(f"OPTIONAL_HELPER_TOTAL_COUNT:{optional_helper_count}!={declared_helper_count}")
    for identifier, values in runtime_matches.items():
        if len(values) > 1:
            issues.append(f"DUPLICATE_RUNTIME_HELPER:{identifier}:{len(values)}")
    allowed_mangled = {mangled for values in allowed_matches.values() for mangled in values}
    for section in public_sections:
        counts = section["family_counts"]
        allowlisted = (section["classification"] == "allowed" and precision == "bf16"
                       and section["mangled"] in allowed_mangled)
        section["hmma_allowlisted"] = allowlisted
        if counts["QMMA"]:
            issues.append(f"QMMA:{section['mangled']}")
        if allowlisted:
            exact = section["opcode_counts"].get("HMMA.16816.F32.BF16", 0)
            if exact < 1 or counts["HMMA"] != exact:
                issues.append(f"ALLOWED_HMMA:{section['mangled']}")
        elif section["classification"] != "runtime_helper" and counts["HMMA"]:
            issues.append(f"EXCLUDED_HMMA:{section['mangled']}")
        elif section["classification"] == "runtime_helper" and counts["HMMA"]:
            # The disposition normally reports this above; retain a global gate
            # even if a malformed disposition omitted forbidden_families.
            issues.append(f"EXCLUDED_HMMA:{section['mangled']}")
        row = kernel_by_name.get(section["logical_name"])
        required = bool(row and row["ffma_required_in_each_binary"])
        section["ffma_required"] = required
        if required and counts["FFMA"] < 1:
            issues.append(f"MISSING_FFMA:{section['mangled']}")
    if precision == "fp32" and any(section["family_counts"]["HMMA"] for section in public_sections):
        issues.append("FP32_GLOBAL_HMMA")
    return {
        "pass": not issues,
        "complete_accepted_census_pass": not issues,
        "issues": issues,
        "arch_markers": parsed["arch_markers"],
        "raw_sass_sha256": parsed.get("raw_sass_sha256"),
        "section_count": len(sections),
        "sections": public_sections,
        "hmma_allowlist_mangled": sorted(allowed_mangled if precision == "bf16" else []),
        "original_kernel_count": sum(len(value) for value in matches.values()),
        "allowed_instantiation_count": actual_allowed,
        "optional_helper_section_count": optional_helper_count,
        "runtime_helper_sections": {key: value for key, value in runtime_matches.items() if value},
        "runtime_helper_dispositions_applied": sorted(
            section["mangled"] for section in public_sections
            if section["classification"] == "runtime_helper" and section["scope_valid"]
        ),
        "authoritative_symbol_count": len(authoritative),
        "demangled_binding_count": len(binding),
    }
