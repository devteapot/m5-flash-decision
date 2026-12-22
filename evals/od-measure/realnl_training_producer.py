#!/usr/bin/env python3
"""realnl_training_producer.py — final real-NL training-set producer.

Implements seats/realnl-producer-brief.md exactly. The module is generic and
synthetic-testable; the real DecisionBank run is executed by lead only after
exact-SHA review. No GPU, no real-dataset execution in tests, and no
raw/converted data commits: code and aggregate manifests only.

Pipeline (all in memory until atomic publication):

1. Strict fail-closed validation (brief item 1). Raw state must be a string;
   state_is_json must be an actual bool consistent with the content (true
   requires parseable JSON, which is canonicalized by the converter; false
   rejects strings that parse as JSON objects/arrays). qtype must be an
   explicit string in {choice, noul, score}. options must be a nonempty list
   of dicts with unique nonempty string ids/descriptions — no str()
   coercion — and each description must carry a nonempty payload after the
   pinned "id: " prefix so the canonical round-trip proof cannot break.
   question (instructions) must be a string. target_distribution must be an
   exact-length list of finite nonnegative numbers summing to 1 (tol 1e-6);
   label must be an in-range integer (bools rejected). Invalid rows are
   excluded with aggregate reason counts. K>k_max and T>max_seq_len are
   feasibility exclusions, never silently accepted rows.

2. One canonical serialization (brief item 2). decisionbank_pipeline.
   convert_row / to_model_item sit behind the strict validator. Every
   accepted row must prove, or the whole run is BLOCKED: exact option ID
   order and description equality between format.options(model_item.question)
   (and measure.options) and the converted option_lines, exact state text
   equality on both the format and measure stacks, and A1 sequence-length
   equality between decisionbank_pipeline.sequence_length(converted) and the
   format-stack recomputation on the model item. The original qtype is
   preserved as external_qtype metadata on the model item and in aggregate
   reports; mapping to formatter "choice" is only an external serialization
   adapter, never permission for OD noul/score rewrites.

   Channel separation: raw state/question/source guard texts are consumed
   ONLY inside the disjointness-audit key channel (decisionbank_key_fn
   extra_guard_texts). Lengths, vocab counts, and binaries consume only the
   canonical converted parts (state_text, instructions, option_lines) via
   the model item.

3. Deterministic dedup and real quarantine mask (brief item 3). Dedup by the
   converted exact_np key, keeping the first row in pinned input order.
   external_disjoint._audit_details is called directly (audit_external
   discards the details this producer needs) with the frozen
   component_cap=measure.COMPONENT_CAP (0.05, lead ruling 15:29:35 — any
   other value is refused). Any blocking_match_rows>0 is
   BLOCKED with no output. An oversized root (size > 0.05*n) is NOT a hard
   block: every oversized root is quarantined in full as
   component_cap_quarantine with aggregate root/row counts, and the member
   mask is details["eligible"] minus oversized roots. Union-find
   co-assignment keeps whole components intact. On top of the stack mask, a
   supplementary fail-closed guard (reviewer-data MED-10, reproduced by
   lead) quarantines the whole component of any row whose concatenated A1
   stream has fewer than 2x the shingle width isalpha tokens — the band
   where a single word edit evades every fixed-width 12-gram window —
   counted separately and never silently passed. The root audit channel
   (including the req-3b near-duplicate candidate+verification channel) is
   owned by pod-data per the lead ownership ruling 15:39:01/15:39:59; this
   writer integrates only the exact reviewed root SHA lead selects.

4. Component-intact final splits (brief item 4). Only feasible eligible
   members are assigned, by whole details["union_find"] roots, using
   BLAKE2b(source_sha256:salt:stable_component_hash) mod 10000 with a
   content-stable component hash (BLAKE2b-128 over the sorted exact_np keys
   of every deduped member of the root), 80/10/10 target, 2pp tolerance,
   salts 0..100. The existing group_id-only report split is never used for
   training. Raw group IDs and every nongeneric exact/group/template/
   option-set key/shingle/stream-shingle channel must have zero cross-split
   values; generic option-set crossings are aggregate informational only.
   If no salt satisfies the tolerance, or any leak is found, the run is
   BLOCKED and nothing is published.

5. Train-only external vocab and strict binaries (brief item 5). Base vocab
   = fixed specials + option-role tokens; deterministic format.expand_vocab
   from TRAIN items only (default target 16,384). OD-derived vocabs (e.g.
   V34282) and val/test text are never consumed. Train/val/test occurrence
   and unique coverage are reported without token strings. T=1024
   train/val/test binaries are written with exact targets/outcomes via
   format.build_split(validate_k_bounds=True, validate_verbatim=True,
   p1_truncation=False) — no suffix truncation in the initial set.

6. Aggregate manifest and audits (brief item 6). The manifest records source
   pins, converter/code hashes, dedup/audit/exclusion counts, split
   salt/ratios/component counts/leak checks, target-origin and
   label-vs-target-argmax aggregates, vocab/role SHA and coverage, format
   reports, and output file SHA/bytes — never raw IDs, prose, token strings,
   shingles, or denial keys. The pinned OD aggregate_output_audit must
   return ok=true on the manifest (and on its detached audit record) before
   publication.

7. Atomic publication. Output is built in a staging directory and published
   by atomic rename into a NEW git-ignored output directory only after every
   row, proof, audit, and output check passes; any failure leaves no partial
   output.

training_authorized remains False; lead owns the direct-GO execution
decision. Status semantics: BLOCKED = a blocking condition fired, nothing
published; ISSUES = published with a non-blocking REVIEW_REQUIRED
disjointness audit (generic-optionset or insufficient-evidence rows were
masked out); PASS = clean audit and publication.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
FORMAT_PATH = HERE.parent / "od-adapter" / "format.py"
PHASE1_GEN_PATH = REPO_ROOT / "tasks" / "phase1" / "gen.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Single source of truth: the reviewed DecisionBank pipeline module and the
# exact module instances it loaded (external_disjoint, measure compat,
# expanded compat), plus the od-adapter format stack.
db = _load("realnl_producer_db", HERE / "decisionbank_pipeline.py")
external = db.external        # evals/od-measure/external_disjoint.py
measure = db.measure          # evals/od-measure/od_external_measure_compat.py
expanded = db.expanded        # evals/od-measure/od_external_compat.py
format_mod = _load("realnl_producer_format", FORMAT_PATH)

# Frozen pre-registered constants (measure.py); tests may pass explicit values.
GENERIC_MAX = external.GENERIC_MAX
SPLIT_TOL_PP = measure.SPLIT_TOL_PP
MAX_SALTS = measure.MAX_SALTS
DEFAULT_VOCAB_TARGET = 16384
DEFAULT_MAX_SEQ_LEN = 1024
DEFAULT_K_MAX = 8
TARGET_SUM_TOL = 1e-6
VALID_QTYPES = frozenset({"choice", "noul", "score"})
SPLITS = ("train", "val", "test")
SPLIT_TARGETS = (("train", 80.0), ("val", 10.0), ("test", 10.0))
HEX64_RE = re.compile(r"[0-9a-f]{64}")

COMPONENT_CAP_DOC = (
    "component_cap is FROZEN at measure.COMPONENT_CAP=0.05 (lead ruling "
    "15:29:35; brief req 3/4/6). Any other value is refused with ValueError. "
    "An oversized root (size > 0.05 * deduped audit rows) is quarantined in "
    "full as component_cap_quarantine with aggregate root/row counts — it is "
    "NOT a hard block; the member mask is details[\"eligible\"] minus "
    "oversized roots. OD blocking matches (blocking_match_rows>0) remain a "
    "hard BLOCK with no output. Union-find co-assignment keeps whole "
    "components intact across splits."
)

# Producer-side supplementary fail-closed guard (reviewer-data MED-10). The
# stack's insufficient-evidence threshold (< VERBATIM_SHINGLE_TOKENS stream
# isalpha tokens) leaves the 12..23-token band unvetted by the fixed-width
# 12-gram shingle channels: with L stream tokens there are L-11 windows and a
# single word edit sits inside up to 12 of them, so one edit evades every
# window exactly when L-11 <= 12 (L <= 23). Quarantine any row whose
# concatenated A1 stream has fewer than 2x the shingle width isalpha tokens
# (whole union-find component, mirroring the stack's insufficient-evidence
# semantics), counted separately in the manifest.
EXTENDED_INSUFFICIENT_ALPHA = 2 * measure.VERBATIM_SHINGLE_TOKENS

CHANNEL_SEPARATION_DOC = (
    "Raw state/question/source guard texts are consumed ONLY inside the "
    "disjointness-audit key channel (decisionbank_key_fn extra_guard_texts). "
    "Lengths, vocab counts, and binaries consume only the canonical converted "
    "parts (state_text, instructions, option_lines) via the model item."
)


class ProducerBlocked(RuntimeError):
    """A data-dependent blocking condition; no output may be published."""

    def __init__(self, reason, **details):
        super().__init__(reason)
        self.reason = reason
        self.details = details


# ---------------------------------------------------------------------------
# Stage 1: strict fail-closed validation
# ---------------------------------------------------------------------------
def strict_validate_row(row):
    """Brief item 1. Returns (ok, reason); first-wins reason strings."""
    if not isinstance(row, dict):
        return False, "row_not_dict"
    state = row.get("state")
    if not isinstance(state, str):
        return False, "state_not_string"
    flag = row.get("state_is_json")
    if not isinstance(flag, bool):
        return False, "state_flag_not_bool"
    if flag:
        try:
            json.loads(state)
        except ValueError:
            return False, "invalid_json_state"
    else:
        try:
            parsed = json.loads(state)
        except ValueError:
            parsed = None
        else:
            if isinstance(parsed, (dict, list)):
                return False, "state_flag_inconsistent"
    if not isinstance(row.get("question"), str):
        return False, "instructions_not_string"
    qtype = row.get("qtype")
    if qtype is None:
        return False, "missing_qtype"
    if not isinstance(qtype, str) or qtype not in VALID_QTYPES:
        return False, "invalid_qtype"
    options = row.get("options")
    if not isinstance(options, list) or len(options) == 0:
        return False, "invalid_options_not_list_or_empty"
    seen_ids = set()
    for opt in options:
        if not isinstance(opt, dict):
            return False, "invalid_option_not_dict"
        oid = opt.get("id")
        odesc = opt.get("description")
        if not isinstance(oid, str) or not oid:
            return False, "invalid_option_id"
        if not isinstance(odesc, str) or not odesc:
            return False, "invalid_option_description"
        if oid in seen_ids:
            return False, "duplicate_option_id"
        seen_ids.add(oid)
        # The pinned "id: " prefix must leave a nonempty payload, otherwise
        # the to_model_item -> format.options round-trip cannot reproduce the
        # canonical option line (format.options applies `text or key`).
        if odesc in (f"{oid}: ", f"{oid}:"):
            return False, "invalid_option_empty_payload"
    k = len(options)
    targets = row.get("target_distribution")
    if targets is None:
        return False, "missing_targets"
    if not isinstance(targets, list) or len(targets) != k:
        return False, "invalid_targets_length"
    total = 0.0
    for value in targets:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, "invalid_targets_non_numeric"
        if not math.isfinite(value):
            return False, "invalid_targets_not_finite"
        if value < 0:
            return False, "invalid_targets_negative"
        total += value
    if abs(total - 1.0) > TARGET_SUM_TOL:
        return False, "invalid_targets_sum"
    label = row.get("label")
    if isinstance(label, bool) or not isinstance(label, int):
        return False, "invalid_label_not_int"
    if not 0 <= label < k:
        return False, "invalid_label_out_of_range"
    return True, None


# ---------------------------------------------------------------------------
# Stage 2: canonical conversion + blocking serialization proof
# ---------------------------------------------------------------------------
def _format_side_length(item):
    """A1 length recomputed on the format stack from the canonical model item."""
    n = 1 + len(format_mod.tokenize(format_mod.state_text(item["state"]))) + 1
    n += len(format_mod.tokenize(str(item["question"]["instructions"]))) + 1
    for opt in format_mod.options(item["question"]):
        n += len(format_mod.tokenize(opt["description"])) + 1
    return n + 1


def _stream_alpha_count(converted):
    """Isalpha token count of the concatenated A1 content stream; mirrors
    external_disjoint._keys_from_parts exactly (same parts, same tokenizer)."""
    stream = "\n".join([converted["state_text"], converted["instructions"],
                        *converted["option_lines"]])
    return sum(1 for token in measure.tokenize(stream) if token.isalpha())


def _od_stream_alpha_count(row):
    """Same stream alpha count for an OD-schema reference row (row_parts)."""
    state, instructions, option_lines, _ = measure.row_parts(row)
    stream = "\n".join([state, instructions, *option_lines])
    return sum(1 for token in measure.tokenize(stream) if token.isalpha())


def supplementary_quarantine(deduped, details):
    """Producer-side MED-10 guard. Returns (extended_short, newly_quarantined,
    newly_quarantined_roots): rows below EXTENDED_INSUFFICIENT_ALPHA stream
    isalpha tokens, the stack-eligible rows removed by quarantining their
    whole union-find component, and those components."""
    union_find = details["union_find"]
    extended_short = {i for i, entry in enumerate(deduped)
                      if _stream_alpha_count(entry["converted"]) < EXTENDED_INSUFFICIENT_ALPHA}
    extended_roots = {union_find.find(i) for i in extended_short}
    stack_eligible = set(details["eligible"])
    newly = {i for i in stack_eligible if union_find.find(i) in extended_roots}
    newly_roots = {union_find.find(i) for i in newly}
    return extended_short, newly, newly_roots


def validate_and_convert(row, index):
    """Strict validation, then convert_row/to_model_item behind it, then the
    blocking per-row proof (brief item 2).

    Returns (entry, None) for accepted rows and (None, reason) for rows
    excluded by strict validation. Raises ProducerBlocked on any converter
    contract violation or proof mismatch.
    """
    ok, reason = strict_validate_row(row)
    if not ok:
        return None, reason
    converted = db.convert_row(row)
    if not converted["valid"]:
        raise ProducerBlocked(
            "converter_contract_violation",
            detail="strict-valid row rejected by convert_row",
            invalid_reason=converted["invalid_reason"])
    qtype = row["qtype"]
    model_item = db.to_model_item(converted)
    model_item["external_qtype"] = qtype

    fmt_opts = format_mod.options(model_item["question"])
    if [o["id"] for o in fmt_opts] != converted["option_ids"]:
        raise ProducerBlocked("serialization_proof_mismatch", channel="option_id_order")
    if [o["description"] for o in fmt_opts] != converted["option_lines"]:
        raise ProducerBlocked("serialization_proof_mismatch", channel="option_lines")
    meas_opts = measure.options(model_item["question"])
    if [o["description"] for o in meas_opts] != converted["option_lines"]:
        raise ProducerBlocked("serialization_proof_mismatch", channel="measure_option_lines")
    if format_mod.state_text(model_item["state"]) != converted["state_text"]:
        raise ProducerBlocked("serialization_proof_mismatch", channel="format_state_text")
    if measure.state_text(model_item["state"]) != converted["state_text"]:
        raise ProducerBlocked("serialization_proof_mismatch", channel="measure_state_text")
    seq_len = db.sequence_length(converted)
    fmt_len = _format_side_length(model_item)
    if fmt_len != seq_len:
        raise ProducerBlocked("serialization_proof_mismatch", channel="sequence_length",
                              seq_len=seq_len, format_len=fmt_len)
    keys = db.decisionbank_key_fn(row)
    if not keys["exact_np"]:
        raise ProducerBlocked("converter_contract_violation", detail="empty exact_np key")
    entry = {
        "index": index,
        "row": row,
        "converted": converted,
        "model_item": model_item,
        "keys": keys,
        "seq_len": seq_len,
        "external_qtype": qtype,
    }
    return entry, None


# ---------------------------------------------------------------------------
# Stage 3: feasibility exclusions
# ---------------------------------------------------------------------------
def feasibility_exclusion(entry, max_seq_len, k_max):
    """Return an exclusion reason or None. K>k_max and over-T are feasibility
    exclusions, never silently accepted rows; the role guard mirrors
    format.build_split(validate_k_bounds=True)."""
    if entry["converted"]["k"] > k_max:
        return "k_over_max"
    if entry["seq_len"] > max_seq_len:
        return "over_t"
    try:
        format_mod.validate_a1_state_for_option_roles(entry["model_item"], k_max=k_max)
    except ValueError:
        return "role_guard_reject"
    return None


# ---------------------------------------------------------------------------
# Stage 4: deterministic dedup
# ---------------------------------------------------------------------------
def dedup_entries(entries):
    """Dedup by converted exact_np, keeping the first row in pinned order."""
    seen = set()
    deduped = []
    duplicates = 0
    for entry in entries:
        np_key = entry["keys"]["exact_np"]
        if np_key in seen:
            duplicates += 1
            continue
        seen.add(np_key)
        deduped.append(entry)
    return deduped, duplicates


# ---------------------------------------------------------------------------
# Stage 5: component-intact split + leak verification
# ---------------------------------------------------------------------------
def stable_component_hash(details, root):
    """Content-stable component hash: BLAKE2b-128 over the sorted exact_np
    keys of every deduped member of the root (input-order independent)."""
    member_keys = sorted(details["keys"][i]["exact_np"]
                         for i in details["components"][root])
    return hashlib.blake2b(
        json.dumps(member_keys, separators=(",", ":")).encode("utf-8"),
        digest_size=16).hexdigest()


def assign_splits(details, members, source_sha256,
                  tol_pp=SPLIT_TOL_PP, max_salts=MAX_SALTS):
    """Brief item 4. Whole union_find roots are assigned by
    BLAKE2b(source_sha256:salt:stable_component_hash) mod 10000; salts
    0..max_salts; the first salt within tol_pp of the 80/10/10 row ratios
    wins. Raises ProducerBlocked when no salt satisfies the tolerance."""
    union_find = details["union_find"]
    roots = sorted({union_find.find(i) for i in members})
    if not roots:
        raise ProducerBlocked("no_feasible_eligible_rows")
    n = len(members)
    component_hashes = {root: stable_component_hash(details, root) for root in roots}
    for salt in range(max_salts + 1):
        assignment = {}
        for root in roots:
            digest = hashlib.blake2b(
                f"{source_sha256}:{salt}:{component_hashes[root]}".encode("utf-8"),
                digest_size=32).hexdigest()
            value = int(digest, 16) % 10000
            assignment[root] = ("train" if value < 8000
                                else ("val" if value < 9000 else "test"))
        counts = Counter(assignment[union_find.find(i)] for i in members)
        if all(abs(counts.get(split, 0) / n * 100.0 - target) <= tol_pp
               for split, target in SPLIT_TARGETS):
            split_of = {i: assignment[union_find.find(i)] for i in members}
            return {
                "assignment": assignment,
                "salt": salt,
                "split_of": split_of,
                "counts": {s: counts.get(s, 0) for s in SPLITS},
                "n": n,
                "roots": roots,
            }
    raise ProducerBlocked("no_split_salt_within_tolerance",
                          max_salts=max_salts, tol_pp=tol_pp, members=n)


NONGENERIC_KEY_CHANNELS = ("exact", "group", "template",
                           "exact_np", "group_np", "template_np")


def verify_split_leaks(details, members, split_of, rows):
    """Brief item 4 cross-split verification. Returns (leaks, informational).

    Raw group IDs and every nongeneric exact/group/template/option-set key,
    shingle, and stream-shingle channel must have zero cross-split values.
    Generic option-set crossings are aggregate informational only.
    """
    leaks = {}
    informational = {}
    group_splits = defaultdict(set)
    for i in members:
        gid = rows[i].get("group_id")
        if gid is not None:
            group_splits[str(gid)].add(split_of[i])
    leaks["raw_group_id_cross_split"] = sum(
        1 for s in group_splits.values() if len(s) > 1)
    keys = details["keys"]
    for channel in NONGENERIC_KEY_CHANNELS:
        seen = defaultdict(set)
        for i in members:
            value = keys[i][channel]
            if value is None:
                continue
            seen[value].add(split_of[i])
        leaks[f"{channel}_cross_split"] = sum(
            1 for s in seen.values() if len(s) > 1)
    for channel, generic_reference, info_key in (
            ("optionset", details["generic_sets"], "optionset_generic_cross_split"),
            ("optionset_np", details["generic_sets_np"],
             "optionset_np_generic_cross_split")):
        seen = defaultdict(set)
        generic_seen = defaultdict(set)
        for i in members:
            value = keys[i][channel]
            if value is None:
                continue
            target = generic_seen if value in generic_reference else seen
            target[value].add(split_of[i])
        leaks[f"{channel}_nongeneric_cross_split"] = sum(
            1 for s in seen.values() if len(s) > 1)
        informational[info_key] = sum(
            1 for s in generic_seen.values() if len(s) > 1)
    for channel in ("shingles", "stream_shingles"):
        seen = defaultdict(set)
        for i in members:
            for shingle in keys[i][channel]:
                seen[shingle].add(split_of[i])
        leaks[f"{channel}_cross_split"] = sum(
            1 for s in seen.values() if len(s) > 1)
    return leaks, informational


# ---------------------------------------------------------------------------
# Stage 6: planning (in memory only)
# ---------------------------------------------------------------------------
def plan_training_set(rows, od_rows, *, source_sha256,
                      max_seq_len=DEFAULT_MAX_SEQ_LEN, k_max=DEFAULT_K_MAX,
                      split_tol_pp=SPLIT_TOL_PP, max_salts=MAX_SALTS,
                      component_cap=measure.COMPONENT_CAP, generic_max=GENERIC_MAX):
    """Validation -> proofs -> feasibility -> dedup -> quarantine audit ->
    component-intact split -> leak verification. In memory only.

    Returns a plan dict. Raises ProducerBlocked on any blocking condition and
    ValueError on caller-input shape errors.
    """
    if not isinstance(source_sha256, str) or HEX64_RE.fullmatch(source_sha256) is None:
        raise ValueError("source_sha256 must be 64 lowercase hex characters")
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list of raw row dicts")
    if not isinstance(od_rows, list) or not od_rows:
        raise ValueError("od_rows must be a non-empty list of pinned OD reference rows")
    if component_cap != measure.COMPONENT_CAP:
        raise ValueError(
            "component_cap is frozen at measure.COMPONENT_CAP=%r (lead ruling "
            "15:29:35); got %r" % (measure.COMPONENT_CAP, component_cap))

    invalid_reasons = Counter()
    entries = []
    for index, row in enumerate(rows):
        entry, reason = validate_and_convert(row, index)
        if entry is None:
            invalid_reasons[reason] += 1
        else:
            entries.append(entry)
    if not entries:
        raise ProducerBlocked("no_strict_valid_rows",
                              invalid_reasons=dict(invalid_reasons))

    deduped, duplicates_removed = dedup_entries(entries)

    feasibility_reasons = Counter()
    feasible = set()
    for position, entry in enumerate(deduped):
        reason = feasibility_exclusion(entry, max_seq_len, k_max)
        if reason is None:
            feasible.add(position)
        else:
            feasibility_reasons[reason] += 1

    # Real quarantine mask: call _audit_details directly (audit_external
    # discards the details). component_cap is frozen at 0.05 (lead ruling
    # 15:29:35). Root-audit channel internals (req-3b similarity) are
    # pod-data-owned; this writer consumes only the report/details contract.
    audit_report, details = external._audit_details(
        [entry["row"] for entry in deduped], od_rows,
        generic_max=generic_max, component_cap=component_cap,
        external_key_fn=db.decisionbank_key_fn)
    for position, entry in enumerate(deduped):
        if details["keys"][position] != entry["keys"]:
            raise ProducerBlocked("audit_key_contract_violation", position=position)
    if audit_report["blocking_match_rows"] > 0:
        raise ProducerBlocked(
            "od_disjointness_blocking",
            blocking_match_rows=audit_report["blocking_match_rows"],
            direct_match_rows=audit_report["direct_match_rows"])

    # Cap ruling (lead 15:29:35): an oversized root is quarantined in full,
    # never a hard block. Aggregate counts only; the member mask subtracts
    # eligible rows whose union-find root is oversized.
    cap_rows = component_cap * len(deduped)
    components = details["components"]
    oversized_roots = {root for root, members in components.items()
                       if len(members) > cap_rows}
    oversized_rows = {i for root in oversized_roots for i in components[root]}
    cap_quarantine = {
        "frozen_cap": component_cap,
        "cap_denominator_rows": len(deduped),
        "cap_rows": cap_rows,
        "oversized_roots": len(oversized_roots),
        "oversized_root_rows": len(oversized_rows),
        "largest_oversized_root_rows": max(
            (len(components[root]) for root in oversized_roots), default=0),
    }

    # Producer-side supplementary fail-closed guard (reviewer-data MED-10,
    # reproduced by lead at 4f07d85): the stack audit alone returns PASS with
    # zero matches for a one-word-edit near-duplicate in a short row. Rows
    # below EXTENDED_INSUFFICIENT_ALPHA stream isalpha tokens cannot be fully
    # vetted by the fixed-width shingle channels; their whole component is
    # quarantined on top of the stack mask.
    stack_eligible = set(details["eligible"])
    extended_short, newly_quarantined, newly_roots = supplementary_quarantine(
        deduped, details)
    cap_removed = stack_eligible & oversized_rows
    cap_quarantine["eligible_rows_removed"] = len(cap_removed)
    eligible = stack_eligible - newly_quarantined - cap_removed
    supplementary_guard = {
        "extended_insufficient_alpha_threshold": EXTENDED_INSUFFICIENT_ALPHA,
        "extended_short_rows": len(extended_short),
        "newly_quarantined_rows": len(newly_quarantined),
        "newly_quarantined_components": len(newly_roots),
        "rationale": ("reviewer-data MED-10: a single word edit evades every "
                      "fixed-width 12-gram window exactly when the stream has "
                      "<= 23 isalpha tokens; fail-closed whole-component "
                      "quarantine below 2x the shingle width"),
    }
    members = [i for i in range(len(deduped)) if i in eligible and i in feasible]
    if not members:
        # Attach the aggregate audit/quarantine context so a BLOCKED manifest
        # still carries the evidence (counts only, never row-level data).
        raise ProducerBlocked(
            "no_feasible_eligible_rows",
            eligible_count=len(eligible),
            feasible_count=len(feasible),
            cap_quarantine=cap_quarantine,
            supplementary_guard=supplementary_guard,
            audit_status=audit_report["status"],
            blocking_match_rows=audit_report["blocking_match_rows"],
            direct_match_rows=audit_report["direct_match_rows"],
            biggest_component_rows=audit_report["biggest_component_rows"],
            component_cap_exceeded=audit_report["component_cap_exceeded"])

    # Feasible-component statistics over MEMBERS (the actual split units),
    # computed and recorded BEFORE any binary is written so the salt
    # feasibility proof is auditable on the real component distribution.
    # Expected percentages assume independent per-root hashing
    # (P(train)=0.8, P(val)=P(test)=0.1) with the largest root forced to
    # train: E[train] = 0.8n + 0.2g, E[val] = E[test] = 0.1(n - g).
    union_find = details["union_find"]
    root_member_counts = Counter(union_find.find(i) for i in members)
    member_sizes = sorted(root_member_counts.values(), reverse=True)
    n_members = len(members)
    largest_pct = member_sizes[0] / n_members * 100.0
    component_stats = {
        "members": n_members,
        "component_count": len(member_sizes),
        "largest_component_rows": member_sizes[0],
        "largest_component_pct": round(largest_pct, 3),
        "top_component_sizes": member_sizes[:5],
        "component_size_sum_squares": sum(s * s for s in member_sizes),
        "expected_train_pct_if_largest_to_train": round(80.0 + 0.2 * largest_pct, 3),
        "expected_val_pct_if_largest_to_train": round(10.0 - 0.1 * largest_pct, 3),
        "train_band_pct": [round(80.0 - split_tol_pp, 3), round(80.0 + split_tol_pp, 3)],
        "val_test_band_pct": [round(10.0 - split_tol_pp, 3), round(10.0 + split_tol_pp, 3)],
    }
    try:
        split = assign_splits(details, members, source_sha256,
                              tol_pp=split_tol_pp, max_salts=max_salts)
    except ProducerBlocked as blocked:
        if blocked.reason == "no_split_salt_within_tolerance":
            # The salt search over the ACTUAL member components is the
            # feasibility proof; on failure, publish the component
            # distribution that made it infeasible (aggregate counts only).
            raise ProducerBlocked(
                blocked.reason,
                **{**blocked.details,
                   "searched_salts": max_salts + 1,
                   "component_stats": component_stats})
        raise
    split_of = split["split_of"]
    deduped_rows = [entry["row"] for entry in deduped]
    leaks, informational = verify_split_leaks(details, members, split_of, deduped_rows)
    if any(leaks.values()):
        raise ProducerBlocked("cross_split_leak", leaks=leaks)

    return {
        "source_sha256": source_sha256,
        "rows": rows,
        "od_rows": od_rows,
        "entries": entries,
        "deduped": deduped,
        "details": details,
        "audit_report": audit_report,
        "members": members,
        "split_of": split_of,
        "split": split,
        "leaks": leaks,
        "informational": informational,
        "component_stats": component_stats,
        "supplementary_guard": supplementary_guard,
        "cap_quarantine": cap_quarantine,
        "invalid_reasons": dict(invalid_reasons),
        "duplicates_removed": duplicates_removed,
        "feasibility_reasons": dict(feasibility_reasons),
        "eligible_count": len(eligible),
        "feasible_count": len(feasible),
        "max_seq_len": max_seq_len,
        "k_max": k_max,
        "component_cap": component_cap,
        "generic_max": generic_max,
        "split_tol_pp": split_tol_pp,
        "max_salts": max_salts,
    }


# ---------------------------------------------------------------------------
# Stage 7: train-only vocab
# ---------------------------------------------------------------------------
def build_train_vocab(train_items, vocab_target=DEFAULT_VOCAB_TARGET,
                      k_max=DEFAULT_K_MAX):
    """Brief item 5. Base = fixed specials + option-role tokens; deterministic
    format.expand_vocab from TRAIN item counts only. OD-derived vocabs and
    val/test text are never consumed. Returns (vocab, roles, base_vocab)."""
    base_vocab = format_mod.build_vocab([], include_option_roles=True, k_max=k_max)
    if (isinstance(vocab_target, bool) or not isinstance(vocab_target, int)
            or vocab_target < len(base_vocab)):
        raise ValueError(
            f"vocab_target must be an int >= {len(base_vocab)}, got {vocab_target!r}")
    train_counts = format_mod._counts_from_items(train_items)
    if not train_counts:
        raise ProducerBlocked("empty_train_split")
    vocab = format_mod.expand_vocab(base_vocab, train_counts, vocab_target)
    vocab = format_mod.complete_option_roles_vocab(vocab, k_max=k_max)
    roles = format_mod.build_option_roles(vocab, k_max=k_max)
    return vocab, roles, base_vocab


# ---------------------------------------------------------------------------
# Stage 8: manifest helpers
# ---------------------------------------------------------------------------
def _code_hashes():
    paths = {
        "decisionbank_pipeline.py": HERE / "decisionbank_pipeline.py",
        "external_disjoint.py": HERE / "external_disjoint.py",
        "od_external_measure_compat.py": HERE / "od_external_measure_compat.py",
        "od_external_compat.py": HERE / "od_external_compat.py",
        "measure.py": HERE / "measure.py",
        "od-adapter/format.py": FORMAT_PATH,
        "tasks/phase1/gen.py": PHASE1_GEN_PATH,
        "realnl_training_producer.py": HERE / "realnl_training_producer.py",
    }
    return {name: expanded.sha256_file(path) for name, path in paths.items()}


def _canonical_rows_sha256(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(expanded.canonical_json_bytes(row))
        digest.update(b"\n")
    return digest.hexdigest()


def _base_manifest(source_sha256, n_rows, n_od_rows):
    return {
        "schema": "realnl-training-producer-v1",
        "aggregate_only": True,
        "raw_text_or_ids_emitted": False,
        "training_authorized": False,
        "status": "BLOCKED",
        "blocking_reasons": [],
        "source": {
            "source_sha256": source_sha256,
            "decisionbank_pin": db.DECISIONBANK_PIN,
            "od_pin": db.OD_PIN,
            "od_jsonl_sha256": db.OD_JSONL_SHA256,
            "input_rows": n_rows,
            "od_reference_rows": n_od_rows,
        },
        "code_hashes": _code_hashes(),
    }


def _require_git_ignored(path):
    result = subprocess.run(
        ["git", "check-ignore", "--", str(path)],
        cwd=str(REPO_ROOT), capture_output=True, text=True)
    if result.returncode != 0:
        raise ValueError(f"output directory must be git-ignored: {path}")


def _argmax_first(targets):
    """First-max argmax (ties resolve to the lowest index)."""
    best = 0
    for j in range(1, len(targets)):
        if targets[j] > targets[best]:
            best = j
    return best


# ---------------------------------------------------------------------------
# Stage 9: full producer
# ---------------------------------------------------------------------------
def produce_training_set(rows, od_rows, *, source_sha256, out_dir,
                         vocab_target=DEFAULT_VOCAB_TARGET,
                         max_seq_len=DEFAULT_MAX_SEQ_LEN, k_max=DEFAULT_K_MAX,
                         split_tol_pp=SPLIT_TOL_PP, max_salts=MAX_SALTS,
                         component_cap=measure.COMPONENT_CAP, generic_max=GENERIC_MAX,
                         require_ignored=True,
                         od_source_path=None, od_source_sha256=None):
    """Full producer (brief items 5-6): plan, train-only vocab, strict T=1024
    binaries, aggregate manifest, pinned OD output audit, atomic publication.

    Returns the aggregate manifest dict (status PASS/ISSUES/BLOCKED). On
    BLOCKED nothing is published. Raises ValueError for caller-input errors
    (bad pins, existing or non-ignored output directory, bad vocab target).
    """
    out_dir = Path(out_dir)
    if (od_source_path is None) != (od_source_sha256 is None):
        raise ValueError("pass both od_source_path and od_source_sha256, or neither")
    if not isinstance(rows, list) or not isinstance(od_rows, list):
        raise ValueError("rows and od_rows must be lists")
    manifest = _base_manifest(source_sha256, len(rows), len(od_rows))
    expanded.require_new_path(out_dir)
    if require_ignored:
        _require_git_ignored(out_dir)
    base_size = len(format_mod.build_vocab([], include_option_roles=True, k_max=k_max))
    if (isinstance(vocab_target, bool) or not isinstance(vocab_target, int)
            or vocab_target < base_size):
        raise ValueError(
            f"vocab_target must be an int >= {base_size}, got {vocab_target!r}")

    try:
        plan = plan_training_set(
            rows, od_rows, source_sha256=source_sha256,
            max_seq_len=max_seq_len, k_max=k_max, split_tol_pp=split_tol_pp,
            max_salts=max_salts, component_cap=component_cap,
            generic_max=generic_max)
    except ProducerBlocked as blocked:
        manifest["blocking_reasons"] = [blocked.reason]
        manifest["blocking_details"] = blocked.details
        return manifest

    deduped = plan["deduped"]
    members = plan["members"]
    split_of = plan["split_of"]
    audit_report = plan["audit_report"]
    details = plan["details"]

    # Status is fixed before the manifest bytes are hashed and audited, so the
    # published manifest carries the final verdict. Precedence is fail-closed:
    # BLOCKED (any blocking condition) > ISSUES (non-blocking review flags) >
    # PASS; no exclusion count can mask a blocking condition (reviewer-data
    # MED-2 analog — proven by test_status_precedence_blocked_over_issues).
    # Review flags: stack REVIEW_REQUIRED, any oversized-root cap
    # quarantine, any supplementary-guard quarantine. The stack's own
    # cap-driven BLOCKED status is NOT a producer hard block (cap ruling):
    # it surfaces here as ISSUES via the cap_quarantine flag.
    review_required = (audit_report["status"] == "REVIEW_REQUIRED"
                       or plan["cap_quarantine"]["oversized_roots"] > 0
                       or plan["supplementary_guard"]["newly_quarantined_rows"] > 0)
    manifest["status"] = "ISSUES" if review_required else "PASS"
    manifest["blocking_reasons"] = []

    manifest["canonical_rows_sha256"] = _canonical_rows_sha256(rows)
    manifest["source"]["od_reference_canonical_sha256"] = _canonical_rows_sha256(od_rows)
    manifest["source"]["od_reference_pin_verified"] = bool(
        od_source_path is not None and od_source_sha256 == db.OD_JSONL_SHA256)
    manifest["validation"] = {
        "contract": (
            "state string; state_is_json consistent bool (true: parseable JSON, "
            "canonicalized; false: rejects JSON object/array strings); explicit "
            "qtype in {choice,noul,score}; question string; nonempty options list "
            "of dicts with unique nonempty string ids/descriptions (no str() "
            "coercion) and nonempty post-prefix payload; exact-length finite "
            "nonnegative targets summing to 1 (tol 1e-6); in-range integer label"),
        "input_rows": len(rows),
        "strict_valid_rows": len(plan["entries"]),
        "invalid_rows_excluded": sum(plan["invalid_reasons"].values()),
        "invalid_reasons": plan["invalid_reasons"],
        "raw_on_parse_failure_prohibited": True,
    }
    manifest["serialization_proof"] = {
        "rows_proven": len(plan["entries"]),
        "proof_mismatches": 0,
        "blocking_on_mismatch": True,
        "channels": [
            "format.options id order == converted option_ids",
            "format.options descriptions == converted option_lines",
            "measure.options descriptions == converted option_lines",
            "format.state_text == converted state_text",
            "measure.state_text == converted state_text",
            "format-stack A1 length == decisionbank_pipeline.sequence_length",
        ],
        "external_qtype_preserved": True,
        "external_qtype_distribution_valid_rows": dict(Counter(
            entry["external_qtype"] for entry in plan["entries"])),
        "converter": "decisionbank_pipeline.convert_row/to_model_item behind the strict validator",
    }
    manifest["feasibility"] = {
        "k_max": k_max,
        "t_max": max_seq_len,
        "exclusion_reasons_over_deduped": plan["feasibility_reasons"],
        "feasible_rows": plan["feasible_count"],
        "note": "K>k_max and over-T are feasibility exclusions, not silently accepted rows",
    }
    manifest["dedup"] = {
        "key": "converted exact_np",
        "keep": "first in pinned input order",
        "input_rows": len(plan["entries"]),
        "unique_rows": len(deduped),
        "duplicates_removed": plan["duplicates_removed"],
    }
    manifest["disjointness_audit"] = {
        "called_via": "external_disjoint._audit_details (direct; audit_external discards details)",
        "status": audit_report["status"],
        "schema": audit_report["schema"],
        "component_cap": plan["component_cap"],
        "component_cap_documentation": COMPONENT_CAP_DOC,
        "generic_max": plan["generic_max"],
        "external_rows": audit_report["external_rows"],
        "od_rows": audit_report["od_rows"],
        "components": audit_report["components"],
        "biggest_component_rows": audit_report["biggest_component_rows"],
        "component_cap_exceeded": audit_report["component_cap_exceeded"],
        "direct_match_rows": audit_report["direct_match_rows"],
        "blocking_match_rows": audit_report["blocking_match_rows"],
        "generic_optionset_match_rows": audit_report["generic_optionset_match_rows"],
        "insufficient_evidence_rows": audit_report["insufficient_evidence_rows"],
        "quarantined_rows": audit_report["quarantined_rows"],
        "eligible_rows": plan["eligible_count"],
        "shingle_width": audit_report["shingle_width"],
        "shingle_token_filter": audit_report["shingle_token_filter"],
        "component_cap_frozen": True,
        "component_cap_quarantine": plan["cap_quarantine"],
        "stack_status_note": (
            "status is the stack audit verdict; with the frozen 0.05 cap the "
            "stack reports BLOCKED whenever the biggest component exceeds "
            "cap_rows, but per the lead cap ruling an oversized root is "
            "quarantined (component_cap_quarantine), not a producer hard "
            "block — only blocking_match_rows>0 hard-blocks this producer"),
    }
    manifest["exclusions"] = {
        "invalid_rows": sum(plan["invalid_reasons"].values()),
        "duplicate_rows": plan["duplicates_removed"],
        "quarantined_rows": len(deduped) - plan["eligible_count"],
        "supplementary_quarantined_rows": plan["supplementary_guard"]["newly_quarantined_rows"],
        "component_cap_quarantined_rows": plan["cap_quarantine"]["eligible_rows_removed"],
        "k_over_max": plan["feasibility_reasons"].get("k_over_max", 0),
        "over_t": plan["feasibility_reasons"].get("over_t", 0),
        "role_guard_reject": plan["feasibility_reasons"].get("role_guard_reject", 0),
        "final_members": len(members),
        "note": ("per-mask counts over the deduped strict-valid set; quarantine "
                 "(stack + supplementary), feasibility masks are independent, so "
                 "a row can appear in several counts; final members = eligible "
                 "intersect feasible (reviewer-data LOW-9 overlap disclosure)"),
    }
    manifest["channel_separation"] = CHANNEL_SEPARATION_DOC

    od_short_rows = sum(1 for row in od_rows
                        if _od_stream_alpha_count(row) < EXTENDED_INSUFFICIENT_ALPHA)
    manifest["supplementary_guards"] = {
        "extended_insufficient_evidence": plan["supplementary_guard"],
        "known_limitations": {
            "residual_multi_edit_evasion": (
                "rows with >= %d stream isalpha tokens can still evade the "
                "fixed-width %d-gram shingle channels when multiple edits are "
                "spaced so that every window contains an edit (inherent to "
                "fixed-width verbatim shingling; reviewer-data MED-10 "
                "addendum; lead long repro: 58 alpha, edits every 10 tokens, "
                "all channels 0, PASS). Single-word-edit evasion is closed "
                "at all lengths by this writer: streams < %d tokens are "
                "quarantined, and longer streams always retain an edit-free "
                "%d-window that matches an otherwise-identical OD row. "
                "Multi-edit/long-row near-duplicate coverage is the "
                "req-3b root-channel responsibility (pod-data-owned per "
                "lead ownership ruling 15:39:01/15:39:59); this writer "
                "integrates only the exact reviewed root SHA lead selects, "
                "so the long-repro residual remains OPEN until then" % (
                    EXTENDED_INSUFFICIENT_ALPHA, measure.VERBATIM_SHINGLE_TOKENS,
                    EXTENDED_INSUFFICIENT_ALPHA, measure.VERBATIM_SHINGLE_TOKENS)),
            "od_side_short_rows": (
                "the stack computes insufficient_evidence over external rows "
                "only; OD reference rows below the extended threshold leave "
                "both shingle channels vacuous on the OD side for those rows "
                "(reviewer-data LOW-13)"),
            "od_reference_rows_below_extended_threshold": od_short_rows,
            "shingle_token_filter": (
                "unicode-isalpha only; non-alpha verbatim overlap is invisible "
                "to shingle channels (reviewer-data LOW-12)"),
        },
    }

    split = plan["split"]
    roots = split["roots"]
    n = split["n"]
    manifest["split"] = {
        "method": ("whole union_find roots assigned by BLAKE2b(source_sha256:salt:"
                   "stable_component_hash) mod 10000; stable component hash = "
                   "BLAKE2b-128 over sorted exact_np of all deduped root members; "
                   "80/10/10 target; salts 0..max_salts; first salt within tolerance"),
        "group_id_only_report_split_used_for_training": False,
        "salt_used": split["salt"],
        "tolerance_pp": plan["split_tol_pp"],
        "max_salts": plan["max_salts"],
        "members": n,
        "components": len(roots),
        "largest_root_rows_including_excluded": max(
            len(details["components"][root]) for root in roots),
        "component_stats": plan["component_stats"],
        "salt_feasibility_proof": {
            "stage": "plan (before any binary is written)",
            "method": ("deterministic salt search 0..max_salts over the actual "
                       "member component distribution; first salt within "
                       "tolerance wins; none -> BLOCKED with component_stats"),
            "searched_salts": plan["max_salts"] + 1,
            "salts_tried": split["salt"] + 1,
            "salt_used": split["salt"],
            "ratios_within_tolerance": True,
        },
        "split_rows": split["counts"],
        "split_components": dict(Counter(split["assignment"][root] for root in roots)),
        "split_row_ratios_pct": {
            s: round(split["counts"][s] / n * 100.0, 3) for s in SPLITS},
        "leak_checks": plan["leaks"],
        "generic_optionset_cross_split_informational": plan["informational"],
    }

    member_entries = [deduped[i] for i in members]
    # reviewer-data MED-7: target_origin is free text; never emit raw values as
    # dict keys. Emit blake2b-128 hashes only, with small-cell suppression
    # (measure.SMALL_CELL convention) so low-count values are not emitted at all.
    origin_counts = Counter()
    for entry in member_entries:
        value = entry["row"].get("target_origin")
        origin_counts[value if isinstance(value, str) else "unknown"] += 1
    small_cell = measure.SMALL_CELL
    hashed_origins = {}
    for value, count in origin_counts.items():
        if count >= small_cell:
            key = measure.h128(value)
            hashed_origins[key] = hashed_origins.get(key, 0) + count
    label_eq = 0
    label_ne = 0
    for entry in member_entries:
        targets = entry["row"]["target_distribution"]
        if entry["row"]["label"] == _argmax_first(targets):
            label_eq += 1
        else:
            label_ne += 1
    manifest["targets"] = {
        "target_origin_counts_sha128": hashed_origins,
        "target_origin_raw_values_emitted": False,
        "target_origin_small_cell_suppressed": {
            "small_cell": small_cell,
            "suppressed_origins": sum(1 for c in origin_counts.values() if c < small_cell),
            "suppressed_rows": sum(c for c in origin_counts.values() if c < small_cell),
        },
        "label_eq_target_argmax": label_eq,
        "label_ne_target_argmax": label_ne,
        "argmax_tie_rule": "first max index wins",
        "external_qtype_counts": dict(Counter(
            entry["external_qtype"] for entry in member_entries)),
    }

    # --- Train-only vocab (brief item 5) ---
    split_member_idx = {
        s: [i for i in members if split_of[i] == s] for s in SPLITS}
    split_items = {
        s: [deduped[i]["model_item"] for i in split_member_idx[s]] for s in SPLITS}
    try:
        vocab, roles, base_vocab = build_train_vocab(
            split_items["train"], vocab_target, k_max=k_max)
    except ProducerBlocked as blocked:
        manifest["status"] = "BLOCKED"
        manifest["blocking_reasons"] = [blocked.reason]
        manifest["blocking_details"] = blocked.details
        return manifest
    except ValueError as exc:
        manifest["status"] = "BLOCKED"
        manifest["blocking_reasons"] = ["vocab_construction_failed"]
        manifest["blocking_details"] = {"error": str(exc)}
        return manifest
    vocab_bytes = json.dumps(vocab, ensure_ascii=False).encode("utf-8")
    coverage = {}
    for s in SPLITS:
        counts = format_mod._counts_from_items(split_items[s])
        coverage[s] = format_mod.vocab_coverage_report(counts, vocab)
    manifest["vocab"] = {
        "base": "fixed specials + option-role tokens (format.build_vocab([], include_option_roles=True))",
        "base_size": len(base_vocab),
        "source": "TRAIN items only (format._counts_from_items on train model items)",
        "od_derived_vocab_used": False,
        "val_test_text_used_for_vocab": False,
        "target_size": vocab_target,
        "final_size": len(vocab),
        "vocab_sha256": hashlib.sha256(vocab_bytes).hexdigest(),
        "role_image_sha256": roles["role_image_sha256"],
        "coverage_no_token_strings": coverage,
    }

    # --- Strict binaries in a staging directory (atomic publication) ---
    out_parent = out_dir.parent
    out_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".realnl-staging-", dir=str(out_parent)))
    published = False
    try:
        format_reports = {}
        split_metas = {}
        for s in SPLITS:
            idxs = split_member_idx[s]
            items = split_items[s]
            targets = [deduped[i]["row"]["target_distribution"] for i in idxs]
            outcomes = [deduped[i]["row"]["label"] for i in idxs]
            try:
                meta = format_mod.build_split(
                    items, vocab, max_seq_len, s, staging,
                    targets=targets, outcomes=outcomes,
                    validate_k_bounds=True, p1_truncation=False,
                    validate_verbatim=True, emit_format_report=True, k_max=k_max)
            except ValueError as exc:
                raise ProducerBlocked("binary_build_failed", split=s, error=str(exc))
            format_reports[s] = meta.pop("format_report")
            split_metas[s] = meta
        (staging / "vocab.json").write_bytes(vocab_bytes)
        nonempty_metas = [m for m in split_metas.values() if m["num_examples"]]
        agg_meta = {
            "split": "all",
            "num_examples": len(members),
            "max_seq_len": max_seq_len,
            "max_observed_len": max(m["max_observed_len"] for m in nonempty_metas),
            "min_observed_len": min(m["min_observed_len"] for m in nonempty_metas),
            "k_values": sorted({k for m in split_metas.values() for k in m["k_values"]}),
        }
        try:
            meta = format_mod.build_metadata(agg_meta, vocab, k_max=k_max, roles=roles)
        except ValueError as exc:
            raise ProducerBlocked("metadata_contract_failed", error=str(exc))
        (staging / "meta.json").write_bytes(
            json.dumps(meta, indent=2, ensure_ascii=False).encode("utf-8") + b"\n")

        output_files = {}
        for path in sorted(staging.iterdir()):
            data = path.read_bytes()
            output_files[path.name] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        manifest["binaries"] = {
            "max_seq_len": max_seq_len,
            "validate_k_bounds": True,
            "validate_verbatim": True,
            "p1_truncation": False,
            "suffix_truncation": "none in the initial set",
            "format_reports": format_reports,
            "split_meta": {
                s: {
                    "num_examples": split_metas[s]["num_examples"],
                    "max_observed_len": split_metas[s]["max_observed_len"],
                    "min_observed_len": split_metas[s]["min_observed_len"],
                    "k_values": split_metas[s]["k_values"],
                } for s in SPLITS
            },
        }
        manifest["output_files"] = output_files

        # --- Pinned OD aggregate output audit gate (brief item 6) ---
        manifest_bytes = expanded.canonical_json_bytes(manifest) + b"\n"
        audit_kwargs = ({"source_path": od_source_path,
                         "source_sha256": od_source_sha256}
                        if od_source_path is not None else {"rows": od_rows})
        audit = measure.aggregate_output_audit(
            {"manifest.json": manifest_bytes.decode("utf-8")}, **audit_kwargs)
        if not audit["ok"]:
            raise ProducerBlocked("aggregate_output_audit_failed", audit=audit)
        audit_record = {
            "schema": "realnl-producer-manifest-audit-v1",
            "aggregate_only": True,
            "raw_text_or_ids_emitted": False,
            "report_file": "manifest.json",
            "report_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "audit": audit,
        }
        audit_bytes = expanded.canonical_json_bytes(audit_record) + b"\n"
        audit_check = measure.aggregate_output_audit(
            {"manifest.audit.json": audit_bytes.decode("utf-8")}, **audit_kwargs)
        if not audit_check["ok"]:
            raise ProducerBlocked("aggregate_output_audit_failed", audit=audit_check)
        (staging / "manifest.json").write_bytes(manifest_bytes)
        (staging / "manifest.audit.json").write_bytes(audit_bytes)

        expanded.require_new_path(out_dir)
        os.rename(staging, out_dir)
        published = True
    except ProducerBlocked as blocked:
        manifest["status"] = "BLOCKED"
        manifest["blocking_reasons"] = [blocked.reason]
        manifest["blocking_details"] = blocked.details
        return manifest
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)

    manifest["status"] = "ISSUES" if review_required else "PASS"
    manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    manifest["aggregate_output_audit"] = audit
    manifest["output_dir"] = str(out_dir)
    return manifest


# ---------------------------------------------------------------------------
# CLI (lead-run only; never executed against real data in tests)
# ---------------------------------------------------------------------------
def _parse_jsonl_bytes(data, path_label):
    """Fail-closed JSONL parser over an already-read byte buffer: any
    malformed line refuses the whole input with a clear line-numbered error
    (reviewer-data LOW-4 analog)."""
    rows = []
    for line_number, raw in enumerate(data.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "malformed JSONL line %d in %s: %s" % (line_number, path_label, exc))
        if not isinstance(value, dict):
            raise ValueError(
                "JSONL line %d in %s is not an object" % (line_number, path_label))
        rows.append(value)
    return rows


def _read_jsonl_single_buffer(path):
    """Read the file exactly ONCE; return (rows, sha256 of those exact
    bytes). The hashed bytes are exactly the parsed bytes — no TOCTOU window
    between pin verification and parsing (reviewer-data iter_rows analog)."""
    data = Path(path).read_bytes()
    return _parse_jsonl_bytes(data, path), hashlib.sha256(data).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-jsonl", required=True,
                        help="raw external rows JSONL in pinned shard order (ignored storage)")
    parser.add_argument("--od-jsonl", required=True,
                        help="pinned OD reference JSONL (ignored storage)")
    parser.add_argument("--od-sha256", default=None,
                        help="OD jsonl SHA-256; must equal the pinned constant "
                             "(overrides rejected, reviewer-data MED-6 analog)")
    parser.add_argument("--allow-synthetic-od", action="store_true",
                        help="explicit opt-in to skip pinned OD verification "
                             "(synthetic tests only; recorded in the manifest)")
    parser.add_argument("--source-sha256", required=True,
                        help="64-hex pin; must equal the SHA-256 of --rows-jsonl")
    parser.add_argument("--out-dir", required=True,
                        help="NEW git-ignored output directory")
    parser.add_argument("--vocab-target", type=int, default=DEFAULT_VOCAB_TARGET)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--k-max", type=int, default=DEFAULT_K_MAX)
    parser.add_argument("--no-require-ignored", action="store_true")
    args = parser.parse_args(argv)

    rows_path = Path(args.rows_jsonl)
    rows, actual_rows_sha = _read_jsonl_single_buffer(rows_path)
    if actual_rows_sha != args.source_sha256:
        raise ValueError(
            f"--source-sha256 does not match --rows-jsonl: {actual_rows_sha}")
    od_rows, od_actual_sha = _read_jsonl_single_buffer(args.od_jsonl)
    if args.allow_synthetic_od:
        # Explicit synthetic opt-in: no pin verification, rows-mode audit.
        od_source_path = None
        od_source_sha256 = None
    else:
        # reviewer-data MED-6 analog: the OD reference is pinned to the
        # in-code constant; CLI overrides are rejected, and the file is always
        # verified against the pin before use (single-buffer: the verified
        # bytes are exactly the parsed bytes).
        if args.od_sha256 is not None and args.od_sha256 != db.OD_JSONL_SHA256:
            raise ValueError(
                "OD reference is pinned: --od-sha256 must equal %s (or pass "
                "--allow-synthetic-od for synthetic tests)" % db.OD_JSONL_SHA256)
        if od_actual_sha != db.OD_JSONL_SHA256:
            raise ValueError(
                "OD jsonl sha256 mismatch: got %s, pinned %s"
                % (od_actual_sha, db.OD_JSONL_SHA256))
        od_source_path = args.od_jsonl
        od_source_sha256 = db.OD_JSONL_SHA256
    manifest = produce_training_set(
        rows, od_rows, source_sha256=args.source_sha256, out_dir=args.out_dir,
        vocab_target=args.vocab_target, max_seq_len=args.max_seq_len,
        k_max=args.k_max, require_ignored=not args.no_require_ignored,
        od_source_path=od_source_path, od_source_sha256=od_source_sha256)
    print(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if manifest.get("status") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
