#!/usr/bin/env python3
"""Plain synthetic-row, dedup, and eval-only OD-screening primitives.

No approval records, authority pins, manifests, or frozen roots are used. The
OD reference is read locally only to compute overlap indexes; reports contain
counts and synthetic error codes, never OD text, IDs, tokens, or shingles.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from datetime import datetime, timezone
from pathlib import Path

DOMAINS = (
    "planning", "purchase", "schedule", "social", "travel", "home",
    "health", "finance", "education", "work", "technology", "community",
)
REASONING_TYPES = (
    "tradeoff", "causal", "constraint", "probabilistic", "social", "temporal",
    "spatial", "ethical", "diagnostic", "negotiation", "risk", "optimization",
)
STRUCTURES = (
    "multi_constraint_choice", "causal_consequence", "commonsense_selection",
    "pairwise_preference", "intent_classification", "calibrated_attribute",
    "numeric_tradeoff",
)
DIFFICULTIES = ("easy", "medium", "hard")
CALIBRATION_TARGETS = ("confident", "uncertain", "tie")
RAW_FIELDS = {
    "row_id", "domain", "reasoning_type", "structure", "question_stem",
    "options", "soft_labels", "difficulty",
}
CHANNELS = (
    "exact_field", "exact_field_np", "exact_stream", "exact_stream_np",
    "shingle", "stream_shingle",
)
TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")
WORD_RE = re.compile(r"[A-Za-z0-9']+")
FORBIDDEN_RE = re.compile(
    r"\b(opendecisions|dataset|benchmark|commonsenseqa|social_i_qa|siqa|"
    r"banking77|goemotions|civil comments|hellaswag|arena-human|https?|www\.)\b",
    re.IGNORECASE,
)
SHINGLE_WIDTH = 12
INSUFFICIENT_ALPHA = 24


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


def words(text: str) -> int:
    return len(WORD_RE.findall(str(text)))


def norm(text) -> str:
    return " ".join(str(text).lower().split())


def norm_no_punct(text) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", str(text).lower())
    return " ".join(cleaned.split())


def h128(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def token_shingles(tokens: list[str], width: int = SHINGLE_WIDTH) -> set[str]:
    alpha = [token for token in tokens if token.isalpha()]
    return {
        h128(" ".join(alpha[start:start + width]))
        for start in range(len(alpha) - width + 1)
    }


def text_values(value):
    """Yield string values, not object keys, from nested JSON."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from text_values(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from text_values(child)


def state_text(state) -> str:
    if isinstance(state, dict):
        return json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return str(state)


def question_options(question: dict) -> list[dict]:
    qtype, criteria = question["type"], question["criteria"]
    if qtype == "noul":
        opts = [(key, criteria.get(key, f"The proposition is {key}."))
                for key in ("true", "false")]
    elif qtype == "choice" and isinstance(criteria, dict):
        opts = [(key, text or key) for key, text in criteria.items()]
    elif qtype == "choice":
        opts = [(str(key), str(key)) for key in criteria]
    else:
        opts = [(str(i), text) for i, text in enumerate(criteria)]
    return [{"id": key, "description": f"{key}: {text}"} for key, text in opts]


def od_row_fields(row: dict) -> tuple[list[str], list[str], list[str]]:
    """Return A1 base fields, recursive guard fields, and answer guard fields."""
    state = state_text(row["state"])
    instructions = str(row["question"]["instructions"])
    option_lines = [opt["description"] for opt in question_options(row["question"])]
    base = [state, instructions, *option_lines]
    extra = [*text_values(row.get("state")), *text_values(row.get("question"))]
    targets = [*text_values({key: row.get(key) for key in
                            ("expected", "labels", "trap_answer")})]
    return base, extra, targets


class ODIndex:
    """In-memory eval-only reference index; never serializes reference content."""

    def __init__(self, rows: list[dict]):
        if not rows:
            raise ValueError("OD screen requires reference rows")
        self.exact_fields: set[str] = set()
        self.exact_fields_np: set[str] = set()
        self.exact_streams: set[str] = set()
        self.exact_streams_np: set[str] = set()
        self.text_shingles: set[str] = set()
        self.stream_shingles: set[str] = set()
        for row in rows:
            base, extra, targets = od_row_fields(row)
            for text in [*base, *extra, *targets]:
                if not text:
                    continue
                self.exact_fields.add(h128(norm(text)))
                self.exact_fields_np.add(h128(norm_no_punct(text)))
                self.text_shingles.update(token_shingles(tokenize(text)))
            for parts in (base, [*base, *targets]):
                stream = "\n".join(parts)
                self.stream_shingles.update(token_shingles(tokenize(stream)))
            stream = "\n".join([*base, *targets])
            self.exact_streams.add(h128(norm(stream)))
            self.exact_streams_np.add(h128(norm_no_punct(stream)))

    def match(self, fields: list[str]) -> tuple[set[str], int]:
        fields = [field for field in fields if field]
        matches: set[str] = set()
        for text in fields:
            if h128(norm(text)) in self.exact_fields:
                matches.add("exact_field")
            if h128(norm_no_punct(text)) in self.exact_fields_np:
                matches.add("exact_field_np")
        stream = "\n".join(fields)
        if h128(norm(stream)) in self.exact_streams:
            matches.add("exact_stream")
        if h128(norm_no_punct(stream)) in self.exact_streams_np:
            matches.add("exact_stream_np")
        shingles: set[str] = set()
        for text in fields:
            shingles.update(token_shingles(tokenize(text)))
        if shingles & self.text_shingles:
            matches.add("shingle")
        stream_tokens = tokenize(stream)
        if token_shingles(stream_tokens) & self.stream_shingles:
            matches.add("stream_shingle")
        alpha = sum(token.isalpha() for token in stream_tokens)
        return matches, alpha

    def positive_control(self, rows: list[dict]) -> bool:
        """Prove every channel fires on known reference content, without emitting it."""
        for row in rows:
            base, _, targets = od_row_fields(row)
            matches, _ = self.match([*base, *targets])
            if set(CHANNELS).issubset(matches):
                return True
        return False

    def aggregate(self) -> dict:
        return {
            "exact_field_hashes": len(self.exact_fields),
            "exact_fields_np_hashes": len(self.exact_fields_np),
            "exact_stream_hashes": len(self.exact_streams),
            "text_shingles": len(self.text_shingles),
            "stream_shingles": len(self.stream_shingles),
        }


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"non-object row in {path}")
                rows.append(row)
    return rows


def row_fields(row: dict) -> list[str]:
    return [str(row.get("question_stem") or ""), *[str(x) for x in row.get("options", [])]]


class DedupIndex:
    """Exact and 12-token near-duplicate index for owned synthetic rows only."""

    def __init__(self, rows: list[dict] | None = None):
        self.stems: set[str] = set()
        self.option_sets: set[str] = set()
        self.stem_shingles: set[str] = set()
        for row in rows or []:
            self.add(row)

    def match(self, row: dict) -> set[str]:
        stem = str(row.get("question_stem") or "")
        options = [str(x) for x in row.get("options", [])]
        matches = set()
        if h128(norm_no_punct(stem)) in self.stems:
            matches.add("exact_stem")
        option_key = h128("|".join(sorted(norm_no_punct(x) for x in options)))
        if option_key in self.option_sets:
            matches.add("exact_option_set")
        if token_shingles(tokenize(stem)) & self.stem_shingles:
            matches.add("stem_shingle")
        return matches

    def add(self, row: dict) -> None:
        stem = str(row.get("question_stem") or "")
        options = [str(x) for x in row.get("options", [])]
        self.stems.add(h128(norm_no_punct(stem)))
        self.option_sets.add(h128("|".join(sorted(norm_no_punct(x) for x in options))))
        self.stem_shingles.update(token_shingles(tokenize(stem)))


def _balanced(values: tuple[str, ...], total: int, seed: int) -> list[str]:
    out: list[str] = []
    cycle = 0
    while len(out) < total:
        order = list(values)
        random.Random(f"{seed}:{cycle}").shuffle(order)
        out.extend(order)
        cycle += 1
    return out[:total]


def _option_count(structure: str, index: int) -> int:
    choices = {
        "multi_constraint_choice": (3, 4, 4, 5, 6),
        "causal_consequence": (3, 3, 4),
        "commonsense_selection": (4, 5, 5, 6),
        "pairwise_preference": (2, 2, 2, 3),
        "intent_classification": (5, 6, 7, 8, 8),
        "calibrated_attribute": (2,),
        "numeric_tradeoff": (4, 5, 6),
    }[structure]
    return choices[(index * 7 + len(structure)) % len(choices)]


def make_plan(total: int, seed: int = 20261224) -> list[dict]:
    """Balanced global plan; every batch inherits diverse assignments."""
    if total < 0:
        raise ValueError("total must be non-negative")
    domains = _balanced(DOMAINS, total, seed + 11)
    reasoning = _balanced(REASONING_TYPES, total, seed + 23)
    structures = _balanced(STRUCTURES, total, seed + 37)
    difficulty_cycle = ("easy", "easy", "easy", "medium", "medium",
                        "medium", "medium", "medium", "hard", "hard")
    calibration_cycle = ("uncertain", "confident", "confident", "uncertain",
                         "confident", "confident", "uncertain", "confident",
                         "confident", "tie")
    difficulties = _balanced(difficulty_cycle, total, seed + 41)
    calibrations = _balanced(calibration_cycle, total, seed + 43)
    plan = []
    for index in range(total):
        structure = structures[index]
        plan.append({
            "row_id": f"scale03-{index + 1:06d}",
            "domain": domains[index],
            "reasoning_type": reasoning[index],
            "structure": structure,
            "difficulty": difficulties[index],
            "option_count": _option_count(structure, index),
            "calibration": calibrations[index],
        })
    return plan


def normalize_labels(values: list[float]) -> list[float]:
    if not values or any(isinstance(x, bool) or not isinstance(x, (int, float))
                         or not math.isfinite(x) or x < 0 for x in values):
        raise ValueError("soft labels must be finite non-negative numbers")
    total = float(sum(values))
    if total <= 0:
        raise ValueError("soft labels must have positive mass")
    normalized = [round(float(x) / total, 6) for x in values]
    pivot = max(range(len(values)), key=lambda i: (values[i], -i))
    normalized[pivot] = round(normalized[pivot] + (1.0 - sum(normalized)), 6)
    if normalized[pivot] < 0 or abs(sum(normalized) - 1.0) > 1e-6:
        raise ValueError("could not normalize soft labels")
    return normalized


def validate_row(row: dict, plan: dict | None = None, *, final: bool = False) -> list[str]:
    errors: list[str] = []
    expected = set(RAW_FIELDS) | ({"provenance"} if final else set())
    if not isinstance(row, dict):
        return ["not_an_object"]
    if set(row) != expected:
        errors.append("field_set_mismatch")
    if final and not isinstance(row.get("provenance"), dict):
        errors.append("bad_provenance")
    for field in ("domain", "reasoning_type", "structure", "difficulty"):
        if field in row and plan is not None and row.get(field) != plan.get(field):
            errors.append(f"plan_mismatch_{field}")
    if row.get("domain") not in DOMAINS:
        errors.append("bad_domain")
    if row.get("reasoning_type") not in REASONING_TYPES:
        errors.append("bad_reasoning_type")
    if row.get("structure") not in STRUCTURES:
        errors.append("bad_structure")
    if row.get("difficulty") not in DIFFICULTIES:
        errors.append("bad_difficulty")
    if plan is not None and row.get("row_id") != plan.get("row_id"):
        errors.append("plan_mismatch_row_id")
    stem = row.get("question_stem")
    if not isinstance(stem, str) or not 18 <= words(stem) <= 90:
        errors.append("bad_question_stem_length")
    options = row.get("options")
    if not isinstance(options, list) or not 2 <= len(options) <= 8:
        errors.append("bad_option_count")
        options = []
    if plan is not None and len(options) != plan.get("option_count"):
        errors.append("plan_mismatch_option_count")
    if any(not isinstance(option, str) or not 3 <= words(option) <= 24 for option in options):
        errors.append("bad_option_length")
    if len({norm_no_punct(option) for option in options}) != len(options):
        errors.append("duplicate_options")
    if isinstance(stem, str) and FORBIDDEN_RE.search(stem):
        errors.append("forbidden_reference_in_stem")
    if any(isinstance(option, str) and FORBIDDEN_RE.search(option) for option in options):
        errors.append("forbidden_reference_in_option")
    if isinstance(stem, str) and sum(words(x) for x in [stem, *options]) > 400:
        errors.append("row_too_long")
    labels = row.get("soft_labels")
    normalized = None
    if not isinstance(labels, list) or len(labels) != len(options):
        errors.append("bad_soft_labels_length")
    else:
        try:
            if abs(sum(labels) - 1.0) > 0.02:
                errors.append("soft_labels_sum")
            normalized = normalize_labels(labels)
        except (ValueError, TypeError):
            errors.append("soft_labels_invalid")
    if normalized is not None and plan is not None:
        target = plan.get("calibration")
        ordered = sorted(normalized, reverse=True)
        if target == "uncertain" and ordered[0] > 0.70:
            errors.append("calibration_not_uncertain")
        elif target == "tie" and ordered[0] - ordered[1] > 0.02:
            errors.append("calibration_not_tied")
        elif target == "confident" and ordered[0] < 0.40:
            errors.append("calibration_not_confident")
        elif target not in CALIBRATION_TARGETS:
            errors.append("bad_calibration_target")
    return errors


def finalize_row(row: dict, plan: dict, *, call_id: str, model: str,
                 total_tokens: int) -> dict:
    errors = validate_row(row, plan)
    if errors:
        raise ValueError("invalid row: " + ",".join(errors))
    final = dict(row)
    final["soft_labels"] = normalize_labels(row["soft_labels"])
    final["provenance"] = {
        "call_id": call_id,
        "generator_backend": "vibe-headless-standard-auth",
        "generator_model": model,
        "generated_utc": utc_now(),
        "structural_reference": "high-level-pattern-only-no-source-text",
        "call_total_tokens": int(total_tokens),
    }
    errors = validate_row(final, plan, final=True)
    if errors:
        raise ValueError("invalid final row: " + ",".join(errors))
    return final


def extract_array(text: str):
    """Extract one JSON array, ignoring arrays nested in prose or fences."""
    decoder = json.JSONDecoder()

    def parse(value):
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            for child in value.values():
                found = parse(child)
                if found is not None:
                    return found
        if isinstance(value, str):
            return extract_array(value)
        return None

    stripped = text.strip()
    try:
        found = parse(json.loads(stripped))
        if found is not None:
            return found
    except (ValueError, TypeError, RecursionError):
        pass
    fence = re.search(r"```(?:json)?\s*(.*?)```", stripped, re.S | re.I)
    candidates = [fence.group(1)] if fence else []
    candidates.append(stripped)
    for candidate in candidates:
        for match in re.finditer(r"\[", candidate):
            try:
                value, _ = decoder.raw_decode(candidate[match.start():])
            except ValueError:
                continue
            if isinstance(value, list):
                return value
    return None


def _assistant_texts(value):
    if isinstance(value, dict):
        role = value.get("role")
        if role == "assistant":
            yield from text_values(value.get("content"))
        for key, child in value.items():
            if role == "assistant" and key == "content":
                continue
            yield from _assistant_texts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _assistant_texts(child)


def extract_answer(stdout: bytes) -> list[dict]:
    """Require one distinct assistant JSON array in headless JSON output."""
    try:
        payload = json.loads(stdout)
    except (ValueError, UnicodeDecodeError):
        payload = None
    texts = list(_assistant_texts(payload)) if payload is not None else [stdout.decode("utf-8", "replace")]
    candidates: dict[str, list] = {}
    for text in texts:
        if "question_stem" not in text:
            continue
        array = extract_array(text)
        if array is not None:
            key = json.dumps(array, sort_keys=True, ensure_ascii=False)
            candidates[key] = array
    if len(candidates) != 1:
        raise ValueError(f"expected one distinct assistant answer, found {len(candidates)}")
    rows = next(iter(candidates.values()))
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("answer array contains a non-object row")
    return rows


def normalize_usage(usage: dict) -> dict:
    """Validate and normalize actual input+output usage from a headless export."""
    if not isinstance(usage, dict):
        raise ValueError("headless export has invalid token usage")
    normalized = dict(usage)
    for key in ("input_tokens", "output_tokens", "total_tokens"):
        value = usage.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"headless export has invalid {key}")
        normalized[key] = value
    if normalized["total_tokens"] != normalized["input_tokens"] + normalized["output_tokens"]:
        raise ValueError("headless export token usage does not equal input plus output")
    return normalized


def read_export_accounting(path: str | Path) -> dict:
    """Read usage and exit metadata even when the headless call failed."""
    try:
        export = json.loads(Path(path).read_bytes())
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"could not read headless export accounting: {exc}") from exc
    if not isinstance(export, dict):
        raise ValueError("headless export is not an object")
    exit_code = export.get("exit_code")
    outcome = export.get("outcome")
    steps = export.get("steps")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int) or exit_code < 0:
        raise ValueError("headless export has invalid exit_code")
    if not isinstance(outcome, str) or not outcome:
        raise ValueError("headless export has invalid outcome")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError("headless export has invalid steps")
    return {
        "usage": normalize_usage(export.get("usage")),
        "exit_code": exit_code, "outcome": outcome, "steps": steps,
    }


def read_export_usage(path: str | Path) -> dict:
    """Read usage even when the headless call failed or hit a turn limit."""
    return read_export_accounting(path)["usage"]


def read_export(path: str | Path) -> dict:
    raw = Path(path).read_bytes()
    export = json.loads(raw)
    if export.get("exit_code") != 0 or export.get("outcome") != "finished" or export.get("steps") != 1:
        raise ValueError("headless export did not finish cleanly in one step")
    if b"tool_call" in raw:
        raise ValueError("headless export contains tool-call evidence")
    usage = normalize_usage(export.get("usage"))
    config = export.get("config") or {}
    return {
        "usage": usage,
        "model": str(config.get("active_model") or "unknown"),
        "vibe_version": str(export.get("vibe_version") or "unknown"),
        "stop_reason": export.get("stop_reason"),
    }
