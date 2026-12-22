#!/usr/bin/env python3
"""Aggregate-only external real-NL disjointness audit and split planner.

External rows must use the reviewed OD-schema adapter (state/question); no
raw external source is bundled or downloaded here. Exact, group, template,
option-set, and Unicode-isalpha 12-token shingle overlaps with pinned OD are
computed in memory. Related external rows are co-assigned and any component
touching OD is quarantined. Reports contain counts and hashes, never row IDs,
source prose, token strings, shingles, or denial keys.

MED1 fixes (v2): punctuation-insensitive secondary keys catch punctuation-only
variants; concatenated guard-stream shingles let short texts collectively
produce shingles; a diacritic-insensitive 5-token channel catches word-edit
near-duplicates; rows below 24 alpha tokens and OD rows below that same
threshold are quarantined/blocking fail-closed instead of silently passing.

A synthetic PASS is a code test, not source/license approval or training GO.
Real external data requires an independently reviewed source adapter,
license/disjointness approval, and a separate training authorization. The
fractional component cap can block small sets at the default 0.05, and the
shingle channel intentionally covers Unicode-isalpha tokens only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


measure = _load("od_external_measure", HERE / "od_external_measure_compat.py")
expanded = _load("od_external_expanded", HERE / "od_external_compat.py")

PIN = measure.PIN
JSONL_SHA256 = measure.JSONL_SHA256
GENERIC_MAX = measure.GENERIC_MAX
COMPONENT_CAP = measure.COMPONENT_CAP
SPLIT_TOL_PP = measure.SPLIT_TOL_PP
MAX_SALTS = measure.MAX_SALTS
SHINGLE_WIDTH = measure.VERBATIM_SHINGLE_TOKENS
SHORT_SHINGLE_WIDTH = 5
MIN_EVIDENCE_ALPHA_TOKENS = 2 * SHINGLE_WIDTH


def _normalized_alpha_tokens(text: str) -> list[str]:
    """Casefold and strip diacritics for the secondary near-duplicate channel.

    This normalization is used only for disjointness evidence, never for model
    text, vocab IDs, or option spans.
    """
    decomposed = unicodedata.normalize("NFKD", str(text).casefold())
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    return [token for token in measure.tokenize(plain) if token.isalpha()]


def _width_shingles(tokens: list[str], width: int) -> frozenset:
    return frozenset(
        measure.h128(" ".join(tokens[start:start + width]))
        for start in range(len(tokens) - width + 1)
    )


def _norm_no_punct(s) -> str:
    """Punctuation-insensitive normalization (MED1 fix part 1).

    Strips all non-alphanumeric, non-whitespace characters before lowercasing
    and whitespace-collapsing, so punctuation-only variants produce identical
    secondary keys. Used only for disjointness matching, never for role text.
    """
    cleaned = re.sub(r"[^\w\s]", " ", str(s).lower())
    return " ".join(cleaned.split())


def _keys_from_parts(state, instructions, option_lines, qtype, group,
                     extra_guard_texts=()) -> dict:
    """Compute all disjointness keys from serialized content parts.

    Shared by OD-schema rows (via _row_keys) and external-schema adapters
    (via the DecisionBank pipeline). All MED1 fixes are applied here.
    """
    group_key = measure.h128(measure.norm(group)) if group is not None else None
    group_key_np = measure.h128(_norm_no_punct(group)) if group is not None else None
    identity = {
        "state_text": measure.norm(state),
        "instructions": measure.norm(instructions),
        "options": [measure.norm(line) for line in option_lines],
        "qtype": qtype,
    }
    exact = measure.h128(json.dumps(identity, sort_keys=True))
    template = measure.h128(
        measure.norm(instructions) + "|" + "|".join(measure.norm(line) for line in option_lines)
    )
    optionset = measure.h128("|".join(sorted(measure.norm(line) for line in option_lines)))
    # MED1 fix part 1: punctuation-insensitive secondary keys. These catch
    # punctuation-only variants that the primary (punctuation-retaining) keys miss.
    identity_np = {
        "state_text": _norm_no_punct(state),
        "instructions": _norm_no_punct(instructions),
        "options": [_norm_no_punct(line) for line in option_lines],
        "qtype": qtype,
    }
    exact_np = measure.h128(json.dumps(identity_np, sort_keys=True))
    template_np = measure.h128(
        _norm_no_punct(instructions) + "|" + "|".join(_norm_no_punct(line) for line in option_lines)
    )
    optionset_np = measure.h128("|".join(sorted(_norm_no_punct(line) for line in option_lines)))
    guard_texts = {state, instructions, *option_lines}
    guard_texts.update(extra_guard_texts)
    shingles = set()
    for text in guard_texts:
        shingles.update(measure._token_shingles(measure.tokenize(text)))
    # MED1 fix part 2: concatenated guard-stream shingles over A1 content parts
    # only (state, instructions, option_lines in serialization order). Individual
    # guard texts shorter than the shingle width yield zero per-text shingles;
    # the concatenated stream lets short content texts collectively produce
    # shingles. Schema metadata keys from _strings are deliberately excluded to
    # avoid constant-cross-row shingle pollution.
    content_stream = "\n".join([state, instructions, *option_lines])
    stream_tokens = measure.tokenize(content_stream)
    stream_shingles = frozenset(measure._token_shingles(stream_tokens))
    # A shorter, diacritic-insensitive channel covers word-edit near-duplicates
    # that can remove every exact 12-token window. It uses canonical A1 content
    # only, so source metadata cannot create artificial components.
    evidence_tokens = _normalized_alpha_tokens(content_stream)
    short_shingles = _width_shingles(evidence_tokens, SHORT_SHINGLE_WIDTH)
    # Fail closed below two original shingle widths. The pinned real OD reference
    # has at least 25 alpha tokens per row, so this threshold leaves every OD row
    # vetted while quarantining the proven 12..23-token external evasion band.
    alpha_count = len(evidence_tokens)
    insufficient_evidence = alpha_count < MIN_EVIDENCE_ALPHA_TOKENS
    return {
        "exact": exact,
        "group": group_key,
        "template": template,
        "optionset": optionset,
        "exact_np": exact_np,
        "group_np": group_key_np,
        "template_np": template_np,
        "optionset_np": optionset_np,
        "shingles": frozenset(shingles),
        "stream_shingles": stream_shingles,
        "short_shingles": short_shingles,
        "insufficient_evidence": insufficient_evidence,
    }


def _row_keys(row: dict) -> dict:
    expanded.validate_od_item(row)
    state, instructions, option_lines, _ = measure.row_parts(row)
    extra_guard = set()
    extra_guard.update(measure._strings(row.get("state")))
    extra_guard.update(measure._strings(row.get("question")))
    return _keys_from_parts(
        state, instructions, option_lines,
        row["question"]["type"], row.get("group"),
        extra_guard_texts=extra_guard,
    )


def _generic_optionsets(keys: list[dict], generic_max: int) -> set[str]:
    set_groups = defaultdict(set)
    for index, key in enumerate(keys):
        set_groups[key["optionset"]].add(key["group"] or f"row{index}")
    return {key for key, groups in set_groups.items() if len(groups) > generic_max}


def _generic_optionsets_np(keys: list[dict], generic_max: int) -> set[str]:
    """Generic option-set detection over punctuation-insensitive secondary keys."""
    set_groups = defaultdict(set)
    for index, key in enumerate(keys):
        set_groups[key["optionset_np"]].add(key["group_np"] or f"row{index}")
    return {key for key, groups in set_groups.items() if len(groups) > generic_max}


class _ODIndex:
    def __init__(self, rows: list[dict], generic_max: int, key_fn=None):
        key_fn = key_fn or _row_keys
        self.keys = [key_fn(row) for row in rows]
        self.exact = {key["exact"] for key in self.keys}
        self.group = {key["group"] for key in self.keys if key["group"] is not None}
        self.template = {key["template"] for key in self.keys}
        self.optionset = {key["optionset"] for key in self.keys}
        self.exact_np = {key["exact_np"] for key in self.keys}
        self.group_np = {key["group_np"] for key in self.keys if key["group_np"] is not None}
        self.template_np = {key["template_np"] for key in self.keys}
        self.optionset_np = {key["optionset_np"] for key in self.keys}
        self.generic_optionsets = _generic_optionsets(self.keys, generic_max)
        self.generic_optionsets_np = _generic_optionsets_np(self.keys, generic_max)
        self.shingles = set().union(*(key["shingles"] for key in self.keys)) if self.keys else set()
        self.stream_shingles = set().union(*(key["stream_shingles"] for key in self.keys)) if self.keys else set()
        self.short_shingles = set().union(*(key["short_shingles"] for key in self.keys)) if self.keys else set()
        self.od_insufficient_evidence_rows = sum(
            bool(key["insufficient_evidence"]) for key in self.keys)

    def matches(self, key: dict) -> set[str]:
        matches = set()
        if key["exact"] in self.exact:
            matches.add("exact")
        if key["group"] is not None and key["group"] in self.group:
            matches.add("group")
        if key["template"] in self.template:
            matches.add("template")
        if key["optionset"] in self.optionset:
            if key["optionset"] in self.generic_optionsets:
                matches.add("generic_optionset")
            else:
                matches.add("nongeneric_optionset")
        if key["shingles"] & self.shingles:
            matches.add("shingle")
        # MED1 channels: punctuation-insensitive secondary keys and
        # concatenated guard-stream shingles.
        if key["exact_np"] in self.exact_np:
            matches.add("exact_np")
        if key["group_np"] is not None and key["group_np"] in self.group_np:
            matches.add("group_np")
        if key["template_np"] in self.template_np:
            matches.add("template_np")
        if key["optionset_np"] in self.optionset_np:
            if key["optionset_np"] in self.generic_optionsets_np:
                matches.add("generic_optionset_np")
            else:
                matches.add("nongeneric_optionset_np")
        if key["stream_shingles"] & self.stream_shingles:
            matches.add("stream_shingle")
        if key["short_shingles"] & self.short_shingles:
            matches.add("short_shingle")
        return matches


def _audit_details(external_rows: list[dict], od_rows: list[dict], *,
                   generic_max: int = GENERIC_MAX,
                   component_cap: float = COMPONENT_CAP,
                   external_key_fn=None,
                   od_key_fn=None) -> tuple[dict, dict]:
    if not isinstance(generic_max, int) or isinstance(generic_max, bool) or generic_max < 0:
        raise ValueError("generic_max must be a non-negative integer")
    if not 0 < component_cap <= 1:
        raise ValueError("component_cap must be in (0, 1]")
    external_rows = list(external_rows)
    od_rows = list(od_rows)
    if not external_rows:
        raise ValueError("external audit requires at least one external row")
    if not od_rows:
        raise ValueError("external audit requires the pinned OD reference rows")
    n = len(external_rows)
    external_key_fn = external_key_fn or _row_keys
    keys = [external_key_fn(row) for row in external_rows]
    index = _ODIndex(od_rows, generic_max, key_fn=od_key_fn)
    direct_matches = [index.matches(key) for key in keys]
    external_generic = _generic_optionsets(keys, generic_max)
    external_generic_np = _generic_optionsets_np(keys, generic_max)
    generic_sets = external_generic | index.generic_optionsets
    generic_sets_np = external_generic_np | index.generic_optionsets_np

    union_find = measure.UnionFind(n)

    def merge_by(field: str, skip_generic: bool = False,
                 generic_reference: set | None = None) -> None:
        first = {}
        for index_, key in enumerate(keys):
            value = key[field]
            if value is None:
                continue
            if skip_generic and generic_reference is not None and value in generic_reference:
                continue
            if value in first:
                union_find.union(index_, first[value])
            else:
                first[value] = index_

    merge_by("group")
    merge_by("exact")
    merge_by("template")
    merge_by("optionset", skip_generic=True, generic_reference=generic_sets)
    # MED1: co-assign by punctuation-insensitive secondary keys too.
    merge_by("group_np")
    merge_by("exact_np")
    merge_by("template_np")
    merge_by("optionset_np", skip_generic=True, generic_reference=generic_sets_np)
    shingle_first = {}
    for index_, key in enumerate(keys):
        for shingle in sorted(key["shingles"]):
            if shingle in shingle_first:
                union_find.union(index_, shingle_first[shingle])
            else:
                shingle_first[shingle] = index_
    # MED1: co-assign by concatenated guard-stream shingles too.
    stream_shingle_first = {}
    for index_, key in enumerate(keys):
        for shingle in sorted(key["stream_shingles"]):
            if shingle in stream_shingle_first:
                union_find.union(index_, stream_shingle_first[shingle])
            else:
                stream_shingle_first[shingle] = index_
    # Near-duplicate channel is wired into both direct OD matching and
    # external-external co-assignment; otherwise related variants could split.
    short_shingle_first = {}
    for index_, key in enumerate(keys):
        for shingle in sorted(key["short_shingles"]):
            if shingle in short_shingle_first:
                union_find.union(index_, short_shingle_first[shingle])
            else:
                short_shingle_first[shingle] = index_

    components = defaultdict(list)
    for index_ in range(n):
        components[union_find.find(index_)].append(index_)
    component_matches = {}
    for root, members in components.items():
        component_matches[root] = set().union(*(direct_matches[index_] for index_ in members)) if members else set()
    quarantined_roots = {root for root, matches in component_matches.items() if matches}
    quarantined = {index_ for root in quarantined_roots for index_ in components[root]}
    # MED1 fix part 3: fail-closed quarantine for rows with insufficient
    # short-text evidence. These rows cannot be vetted by the shingle channel;
    # they are quarantined instead of silently passing.
    insufficient_indices = {i for i, key in enumerate(keys) if key["insufficient_evidence"]}
    insufficient_roots = {union_find.find(i) for i in insufficient_indices}
    for root in insufficient_roots:
        quarantined.update(components[root])
    quarantined_roots.update(insufficient_roots)
    eligible = [index_ for index_ in range(n) if index_ not in quarantined]
    biggest = max((len(members) for members in components.values()), default=0)
    cap_rows = component_cap * n
    cap_exceeded = bool(n) and biggest > cap_rows

    match_counts = Counter()
    for matches in direct_matches:
        match_counts.update(matches)
    blocking_categories = (
        "exact", "group", "template", "nongeneric_optionset", "shingle",
        "exact_np", "group_np", "template_np", "nongeneric_optionset_np",
        "stream_shingle", "short_shingle",
    )
    blocking_rows = sum(
        1 for matches in direct_matches if any(category in matches for category in blocking_categories)
    )
    generic_categories = ("generic_optionset", "generic_optionset_np")
    generic_rows = sum(
        1 for matches in direct_matches if any(category in matches for category in generic_categories)
    )
    insufficient_rows = len(insufficient_indices)
    if blocking_rows or cap_exceeded or index.od_insufficient_evidence_rows:
        status = "BLOCKED"
    elif generic_rows or insufficient_rows:
        status = "REVIEW_REQUIRED"
    else:
        status = "PASS"
    report = {
        "schema": "external-disjointness-audit-v2",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "denial_keys_emitted": False,
        "training_authorized": False,
        "source_approval_required": True,
        "external_rows": n,
        "od_rows": len(od_rows),
        "components": len(components),
        "biggest_component_rows": biggest,
        "component_cap_rows": cap_rows,
        "component_cap_exceeded": cap_exceeded,
        "small_sample_cap_caution": "fractional cap; one row can exceed 0.05*n when n<20",
        "direct_match_rows": {
            category: match_counts.get(category, 0)
            for category in (
                "exact", "group", "template", "nongeneric_optionset",
                "generic_optionset", "shingle",
                "exact_np", "group_np", "template_np",
                "nongeneric_optionset_np", "generic_optionset_np", "stream_shingle",
                "short_shingle",
            )
        },
        "blocking_match_rows": blocking_rows,
        "generic_optionset_match_rows": generic_rows,
        "insufficient_evidence_rows": insufficient_rows,
        "od_insufficient_evidence_rows": index.od_insufficient_evidence_rows,
        "quarantined_rows": len(quarantined),
        "unquarantined_rows_before_approval": len(eligible),
        "generic_optionsets_od": len(index.generic_optionsets),
        "generic_optionsets_external": len(external_generic),
        "generic_optionsets_od_np": len(index.generic_optionsets_np),
        "generic_optionsets_external_np": len(external_generic_np),
        "shingle_width": SHINGLE_WIDTH,
        "shingle_token_filter": "unicode-isalpha",
        "short_shingle_width": SHORT_SHINGLE_WIDTH,
        "short_shingle_normalization": "NFKD-casefold-diacritic-strip-unicode-isalpha",
        "min_evidence_alpha_tokens": MIN_EVIDENCE_ALPHA_TOKENS,
        "med1_fixes": {
            "punctuation_insensitive_secondary_keys": True,
            "concatenated_guard_stream_shingles": True,
            "fail_closed_insufficient_evidence": True,
            "word_edit_short_shingles_direct_and_coassignment": True,
            "od_side_fail_closed_evidence": True,
        },
        "status": status,
        "method": (
            "OD-schema exact/group/template/option-set keys (primary + "
            "punctuation-insensitive secondary), Unicode-isalpha 12-token "
            "shingles (per-text + concatenated guard-stream), and NFKD "
            "casefold/diacritic-stripped 5-token canonical-content shingles; "
            "external rows co-assigned by every shared key/shingle channel; "
            "any OD-touching or under-24-alpha-token component quarantined; "
            "OD rows below the same evidence threshold block the audit; counts only."
        ),
    }
    details = {
        "keys": keys,
        "union_find": union_find,
        "components": components,
        "eligible": eligible,
        "direct_matches": direct_matches,
        "generic_sets": generic_sets,
        "generic_sets_np": generic_sets_np,
    }
    return report, details


def audit_external(external_rows: list[dict], od_rows: list[dict], **kwargs) -> dict:
    """Return an aggregate report; never return row-level denial information."""
    report, _ = _audit_details(external_rows, od_rows, **kwargs)
    return report


def _validate_source_hash(source_sha256: str) -> None:
    if not isinstance(source_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", source_sha256) is None:
        raise ValueError("source_sha256 must be 64 lowercase hex characters")


def plan_external_split(external_rows: list[dict], od_rows: list[dict], *,
                        source_sha256: str, approval_ref: str,
                        tol_pp: float = SPLIT_TOL_PP, max_salts: int = MAX_SALTS,
                        generic_max: int = GENERIC_MAX,
                        component_cap: float = COMPONENT_CAP,
                        external_key_fn=None,
                        od_key_fn=None) -> dict:
    """Plan a deterministic 80/10/10 split after a clean aggregate audit.

    approval_ref is an advisory 64-hex reference supplied by the caller. This
    function does not verify a signature or review artifact. Independent source,
    license, and disjointness review remains required. The function emits a plan
    only and never authorizes training.
    """
    _validate_source_hash(source_sha256)
    _validate_source_hash(approval_ref)
    if not 0 <= tol_pp <= 100 or not isinstance(max_salts, int) or max_salts < 0:
        raise ValueError("invalid split tolerance or salt bound")
    audit, details = _audit_details(
        external_rows, od_rows, generic_max=generic_max, component_cap=component_cap,
        external_key_fn=external_key_fn, od_key_fn=od_key_fn,
    )
    if audit["status"] != "PASS":
        raise RuntimeError(f"external disjointness status is {audit['status']}; split plan refused")
    eligible = details["eligible"]
    n = len(eligible)
    if not n:
        raise RuntimeError("no eligible external rows; split plan refused")
    union_find = details["union_find"]
    roots = sorted({union_find.find(index_) for index_ in eligible})
    members_by_root = {
        root: [index_ for index_ in eligible if union_find.find(index_) == root]
        for root in roots
    }
    assignment = None
    salt_used = None
    for salt in range(max_salts + 1):
        candidate = {}
        for root in roots:
            representative = min(members_by_root[root])
            digest = hashlib.blake2b(
                f"{source_sha256}:{salt}:{representative}".encode("utf-8"),
                digest_size=32,
            ).hexdigest()
            value = int(digest, 16) % 10000
            candidate[root] = "train" if value < 8000 else ("val" if value < 9000 else "test")
        counts = Counter(candidate[union_find.find(index_)] for index_ in eligible)
        if all(abs(counts.get(split, 0) / n * 100 - target) <= tol_pp
               for split, target in (("train", 80.0), ("val", 10.0), ("test", 10.0))):
            assignment = candidate
            salt_used = salt
            break
    if assignment is None:
        raise RuntimeError(f"no split salt satisfies tolerance within {max_salts} tries")
    component_sizes = [len(members) for members in members_by_root.values()]
    split_of = {index_: assignment[union_find.find(index_)] for index_ in eligible}
    split_rows = Counter(split_of.values())
    split_components = Counter(assignment[root] for root in roots)

    def cross_split(field: str, skip_generic: bool = False,
                    generic_reference: set | None = None) -> int:
        seen = defaultdict(set)
        for index_ in eligible:
            value = details["keys"][index_][field]
            if value is None:
                continue
            if skip_generic and generic_reference is not None and value in generic_reference:
                continue
            seen[value].add(split_of[index_])
        return sum(1 for splits in seen.values() if len(splits) > 1)

    shingle_splits = defaultdict(set)
    for index_ in eligible:
        for shingle in details["keys"][index_]["shingles"]:
            shingle_splits[shingle].add(split_of[index_])
    shingle_cross = sum(1 for splits in shingle_splits.values() if len(splits) > 1)
    stream_shingle_splits = defaultdict(set)
    for index_ in eligible:
        for shingle in details["keys"][index_]["stream_shingles"]:
            stream_shingle_splits[shingle].add(split_of[index_])
    stream_shingle_cross = sum(1 for splits in stream_shingle_splits.values() if len(splits) > 1)
    short_shingle_splits = defaultdict(set)
    for index_ in eligible:
        for shingle in details["keys"][index_]["short_shingles"]:
            short_shingle_splits[shingle].add(split_of[index_])
    short_shingle_cross = sum(1 for splits in short_shingle_splits.values() if len(splits) > 1)
    report = {
        "schema": "external-disjoint-split-plan-v2",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "denial_keys_emitted": False,
        "split_plan_only": True,
        "training_authorized": False,
        "source_data_sha256": source_sha256,
        "advisory_approval_ref_sha256": approval_ref,
        "approval_ref_verified": False,
        "approval_ref_role": "advisory only; independent artifact verification is still required",
        "audit": audit,
        "eligible_rows": n,
        "components": len(roots),
        "largest_eligible_component_rows": max(component_sizes, default=0),
        "multirow_eligible_components": sum(size > 1 for size in component_sizes),
        "salt_used": salt_used,
        "split_rows": {split: split_rows.get(split, 0) for split in ("train", "val", "test")},
        "split_components": {split: split_components.get(split, 0) for split in ("train", "val", "test")},
        "split_row_ratios_pct": {
            split: round(split_rows.get(split, 0) / n * 100, 3)
            for split in ("train", "val", "test")
        },
        "leakage_metrics": {
            "L1_exact_key_cross_split": cross_split("exact"),
            "L2_group_key_cross_split": cross_split("group"),
            "L3_template_key_cross_split": cross_split("template"),
            "L4_optionset_cross_split_nongeneric": cross_split(
                "optionset", skip_generic=True, generic_reference=details["generic_sets"]
            ),
            "L5_external_shingle_cross_split": shingle_cross,
            "L6_exact_np_key_cross_split": cross_split("exact_np"),
            "L7_group_np_key_cross_split": cross_split("group_np"),
            "L8_template_np_key_cross_split": cross_split("template_np"),
            "L9_optionset_np_cross_split_nongeneric": cross_split(
                "optionset_np", skip_generic=True, generic_reference=details["generic_sets_np"]
            ),
            "L10_external_stream_shingle_cross_split": stream_shingle_cross,
            "L11_external_short_shingle_cross_split": short_shingle_cross,
        },
        "method": "Deterministic BLAKE2b source-pin/salt component assignment; aggregate plan only.",
    }
    if any(report["leakage_metrics"].values()):
        raise RuntimeError("internal split leakage check failed; plan refused")
    return report


def _load_rows(path: str | Path, expected_sha256: str) -> list[dict]:
    return expanded.load_jsonl(path, expected_sha256, require_od_schema=True)


def main(argv: list[str] | None = None, *,
         cache_root: str | Path = expanded.CACHE_ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "plan"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--external", required=True)
        sub.add_argument("--external-sha256", required=True)
        sub.add_argument("--od-jsonl", default=str(measure.JSONL))
        sub.add_argument("--od-sha256", default=JSONL_SHA256)
        sub.add_argument("--out", required=True, help="aggregate report inside ignored cache")
        if command == "plan":
            sub.add_argument("--approval-ref", required=True,
                             help="advisory 64-hex review reference; not verified by this tool")
    args = parser.parse_args(argv)
    try:
        if args.od_sha256 != JSONL_SHA256:
            raise ValueError("--od-sha256 must equal the pinned OpenDecisions SHA256")
        destination = expanded.require_new_path(
            expanded.ensure_cache_path(args.out, cache_root)
        )
        audit_destination = expanded.require_new_path(
            destination.with_name(destination.name + ".audit.json")
        )
        expanded.reject_input_aliases(
            [destination, audit_destination], [args.external, args.od_jsonl]
        )
        external_rows = _load_rows(args.external, args.external_sha256)
        od_rows = _load_rows(args.od_jsonl, args.od_sha256)
        source_sha256 = expanded.sha256_file(args.external)
        if args.command == "audit":
            report = audit_external(external_rows, od_rows)
            report["external_data_sha256"] = source_sha256
            report["od_data_sha256"] = expanded.sha256_file(args.od_jsonl)
        else:
            report = plan_external_split(
                external_rows, od_rows, source_sha256=source_sha256,
                approval_ref=args.approval_ref,
            )
            report["od_data_sha256"] = expanded.sha256_file(args.od_jsonl)
        report_bytes = expanded.canonical_json_bytes(report) + b"\n"
        audit = measure.aggregate_output_audit(
            {str(destination): report_bytes.decode("utf-8")},
            source_path=args.od_jsonl, source_sha256=args.od_sha256,
        )
        if not audit["ok"]:
            raise ValueError("aggregate output audit failed; report not written")
        audit_record = {
            "schema": "od-detached-aggregate-audit-v1",
            "aggregate_only": True,
            "raw_text_or_ids_emitted": False,
            "report_file": destination.name,
            "report_sha256": expanded.sha256_bytes(report_bytes),
            "audit": audit,
        }
        audit_bytes = expanded.canonical_json_bytes(audit_record) + b"\n"
        audit_check = measure.aggregate_output_audit(
            {str(audit_destination): audit_bytes.decode("utf-8")},
            source_path=args.od_jsonl, source_sha256=args.od_sha256,
        )
        if not audit_check["ok"]:
            raise ValueError("detached audit failed its own output audit")
        expanded.write_bytes_atomic(destination, report_bytes)
        expanded.write_bytes_atomic(audit_destination, audit_bytes)
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return 0 if report.get("status") == "PASS" else 2
    except (ValueError, KeyError, TypeError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"external disjointness failed: {type(exc).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
