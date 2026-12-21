#!/usr/bin/env python3
"""Build aggregate-only Phase 0 RESULTS/REPORT from verified cache artifacts."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

PHASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(PHASE_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE_DIR))

import phase0  # noqa: E402

RESULTS_PATH = PHASE_DIR / "results.json"
REPORT_PATH = PHASE_DIR / "REPORT.md"

FILES_CHANGED = [
    ".gitignore",
    "evals/phase0/phase0.py",
    "evals/phase0/run_tests.py",
    "evals/phase0/report.py",
    "evals/phase0/test_phase0.py",
    "evals/phase0/fixtures/README.md",
    "evals/phase0/fixtures/tiny.jsonl",
    "evals/phase0/fixtures/vocab.json",
    "evals/phase0/source-manifest.json",
    "evals/phase0/results.json",
    "evals/phase0/REPORT.md",
]


def load_cache(name: str) -> dict[str, Any]:
    return json.loads((phase0.CACHE_DIR / name).read_text(encoding="utf-8"))


def serialize(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def fmt(value: Any, digits: int = 7) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(count: int, total: int) -> str:
    return f"{100.0 * count / total:.2f}%" if total else "n/a"


def table(headers: list[str], rows: Iterable[Iterable[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def run_git_check() -> dict[str, Any]:
    completed = subprocess.run(["git", "diff", "--check"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    return {
        "command": "git diff --check",
        "cwd": str(REPO_ROOT),
        "checked_at": phase0.utc_now(),
        "returncode": completed.returncode,
        "ok": completed.returncode == 0,
        "stderr_sha256": hashlib.sha256(completed.stderr.encode("utf-8")).hexdigest(),
        "scope": "tracked working-tree diff; final post-report rerun is also required",
    }


def source_whitespace_check(paths: list[str]) -> dict[str, Any]:
    problems: list[str] = []
    for name in paths:
        path = REPO_ROOT / name
        if not path.exists():
            problems.append(name + ":missing")
            continue
        if path.suffix not in {".py", ".md", ".json", ".jsonl", ".gitignore"} and path.name != ".gitignore":
            continue
        text = path.read_text(encoding="utf-8")
        for line_number, line in enumerate(text.splitlines(), 1):
            if line != line.rstrip():
                problems.append(f"{name}:{line_number}:trailing-whitespace")
    return {"ok": not problems, "problems": problems, "files_checked": len(paths)}


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)


def aggregate_audit(results_text: str, report_text: str) -> dict[str, Any]:
    """Scan final deliverables but return counts only, never matching content."""
    combined = results_text + "\n" + report_text
    raw_lines: list[str] = []
    rows: list[dict[str, Any]] = []
    with phase0.DATA_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                raw_lines.append(line.strip())
                rows.append(json.loads(line))
    raw_line_matches = sum(line in combined for line in raw_lines)
    item_id_matches = sum(str(row["id"]) in combined for row in rows)
    long_text_matches = 0
    for row in rows:
        for field in ("state", "question"):
            for text in _strings(row.get(field)):
                if len(text) >= 20 and text in combined:
                    long_text_matches += 1
    return {
        "ok": raw_line_matches == 0 and item_id_matches == 0 and long_text_matches == 0,
        "raw_jsonl_row_matches": raw_line_matches,
        "raw_item_id_matches": item_id_matches,
        "raw_long_text_matches": long_text_matches,
        "long_text_min_characters": 20,
        "raw_rows_included": False,
        "example_text_included": False,
        "method": "Final RESULTS/REPORT text scanned against pinned raw JSONL lines, item IDs, and state/question strings; only aggregate match counts are recorded.",
    }


def build_results() -> dict[str, Any]:
    manifest = phase0.load_manifest()
    fetch = load_cache("fetch.json")
    verification = load_cache("verification.json")
    prediction = load_cache("prediction-validation.json")
    measurement = load_cache("measurements.json")
    scorer = load_cache("scorer-run.json")
    tests = load_cache("test-results.json")
    for name, artifact in (("fetch", fetch), ("verification", verification), ("prediction", prediction), ("measurement", measurement), ("scorer", scorer), ("tests", tests)):
        if not artifact.get("ok"):
            raise RuntimeError(f"required artifact is not OK: {name}")
    if scorer.get("returncode") != 0 or tests.get("tests_run") is None:
        raise RuntimeError("scorer/test evidence is incomplete")
    git_check = run_git_check()
    if not git_check["ok"]:
        raise RuntimeError("git diff --check failed; fix it before generating the report")

    m = measurement["measurements"]
    current = measurement["current_repo"]
    primary = m["text_measurement"]
    curve = primary["length_threshold_curve"]
    raw_thresholds = curve["raw_prepare_regex"]
    overhead_thresholds = curve["raw_plus_existing_layout_special_token_ids"]
    aggregate = scorer["aggregate"]
    commands = [
        {"step": "compile", "command": "python3 -m py_compile evals/phase0/phase0.py evals/phase0/run_tests.py evals/phase0/report.py evals/phase0/test_phase0.py"},
        {"step": "fetch", "command": "python3 evals/phase0/phase0.py fetch"},
        {"step": "verify", "command": "python3 evals/phase0/phase0.py verify --online"},
        {"step": "predict", "command": "python3 evals/phase0/phase0.py predict"},
        {"step": "measure", "command": "python3 evals/phase0/phase0.py measure"},
        {"step": "score", "command": "python3 evals/phase0/phase0.py score", "executed_command": scorer["shell_command"]},
        {"step": "tests", "command": "python3 evals/phase0/run_tests.py", "executed_command": tests["shell_command"]},
        {"step": "report", "command": "python3 evals/phase0/report.py"},
        {"step": "git-check", "command": "git diff --check"},
    ]
    implications = {
        "k_max_measured": m["k_max"],
        "current_k_max": current["k_max"],
        "k_fits_current_k_max": m["k_max"] <= current["k_max"],
        "current_max_seq_len": current["max_seq_len"],
        "raw_threshold_counts": raw_thresholds,
        "overhead_adjusted_threshold_counts": overhead_thresholds,
        "T_256_full_coverage": raw_thresholds["256"] == 0,
        "T_512_full_coverage": raw_thresholds["512"] == 0,
        "T_1024_full_coverage": raw_thresholds["1024"] == 0,
        "T_2048_full_coverage": raw_thresholds["2048"] == 0,
        "earlier_150_600_length_assumption_invalidated": primary["lengths"]["state_plus_question"]["prepare_regex"]["p95"] > 600,
        "structured_state_rows": m["state_container_counts"].get("dict", 0),
        "score_expected_integer_rows": m["expected_type_counts_by_question_type"].get("score", {}).get("int", 0),
        "target_rows_with_omitted_keys": m["target_probs"]["rows_with_omitted_label_keys"],
        "occurrence_oov_state_plus_question": m["oov"]["by_scope"]["state_plus_question"]["oov_rate"],
        "unique_oov_state_plus_question": m["oov"]["by_scope"]["state_plus_question"]["unique_oov_rate"],
        "converted_dataset_publication_blocked_pending_per_item_license_review": True,
        "no_new_T_or_vocab_chosen": True,
        "assessment": "The official scorer and K_MAX=8 smoke-path assumptions remain valid. The unmodified current-T/string-only conversion and earlier 150–600-token full-coverage assumptions are invalidated by measured structured states and length/OOV results; Gate B must choose V/T/truncation and license handling. No later phase is authorized.",
    }
    return {
        "schema_version": 1,
        "phase": "OpenDecisions Phase 0 only",
        "status": "complete_pipeline_sanity_check_not_a_model_result",
        "generated_at": phase0.utc_now(),
        "dataset": phase0.DATASET,
        "pin": phase0.PIN,
        "eval_only_notice": phase0.EVAL_ONLY_NOTICE,
        "aggregate_only": {
            "raw_rows_included": False,
            "example_text_included": False,
            "cache_directory": "evals/phase0/.cache/",
            "cache_gitignored": True,
            "converted_dataset_publication": "BLOCKED pending per-item license review",
        },
        "source": {
            "manifest": manifest,
            "manifest_sha256": phase0.sha256_file(phase0.MANIFEST_PATH),
            "fetch": fetch,
            "verification": verification,
        },
        "commands": commands,
        "prediction_validation": prediction,
        "official_scorer": {
            "role": "pipeline sanity check only; uniform baseline, not a model result",
            "cli_inspection": {
                "usage": "python score.py predictions.jsonl [--data path/to/opendecisions.jsonl] [--json]",
                "prediction_format": "one JSON object per item with id and a probs object keyed by the item's labels",
                "question_types": ["choice", "noul", "score"],
                "probability_rule": "finite, non-negative probabilities over item labels; sum within 0.01 of 1; noul may omit no and normalized() synthesizes it as 1-P(yes)",
                "id_rule": "unknown and duplicate prediction IDs raise ValueError; missing predictions count as wrong in the official scorer, while Phase 0 requires complete coverage",
                "data_default": "opendecisions.jsonl next to score.py unless --data is supplied",
            },
            "command": scorer["shell_command"],
            "returncode": scorer["returncode"],
            "started_at": scorer["started_at"],
            "finished_at": scorer["finished_at"],
            "scorer_sha256": scorer["scorer_sha256"],
            "data_sha256": scorer["data_sha256"],
            "predictions_sha256": scorer["predictions_sha256"],
            "aggregate": aggregate,
            "interpretation": "Uniform noul P(yes)=0.5 is thresholded as yes by score.py (>=0.5); observed yes/no accuracy above 50% therefore gives positive noul competence and nonzero Intelligence. High Calibration is a property of these uniform forecasts and the scorer's ECE/nRPS/clipping calculations, not evidence of a trained or calibrated model.",
        },
        "measurements": measurement,
        "tests": tests,
        "test_count": tests["tests_run"],
        "wave_plan_implications": implications,
        "limitations": [
            "Aggregate outputs only; raw dataset rows, raw example text, and generated predictions are confined to the ignored cache.",
            "Primary length scope is state + instructions + option descriptions constructed like predict_letters.py. Structured state uses canonical JSON; this is a measurement convention, not a claim about a model tokenizer.",
            "Raw whitespace and prepare-regex lengths exclude special tokens and truncation. The K+4 existing-layout special-token-ID overhead is reported separately and is not a chosen sequence length.",
            "Percentiles use linear interpolation at (n-1)*p. The 200-row OOV sample is the first 200 source-order rows, not a random sample; full-dataset measurements are primary.",
            "OOV uses the local data/vocab.json and the copied prepare.py regex convention; no new vocab was constructed. The local vocab/meta hashes are recorded because data/ is ignored in this checkout.",
            "exact_posterior is source-documented semantics for the 129 programmatic calibration targets (README line 142 and manager-cited arXiv:2610.17205), not independently re-derived here. Six rows omit label keys; score.py handles them with target.get(lab, 0.0).",
            "Dataset-card license is cc-by-sa-4.0, but per-item provenance licenses are mixed. Converted-dataset publication is blocked pending per-item license review; OpenDecisions remains eval-only and must not be used for training.",
            "The uniform scorer row validates plumbing only. No model, GPU, training, DecisionBank download/scan, or binary conversion was performed; no commit or push was issued by this task. predict_letters.py was inspected but not run because it requires a model and is outside Phase 0.",
        ],
        "files_changed": FILES_CHANGED,
        "repository_scope_note": "Only .gitignore and evals/phase0 files were edited by this task. Concurrent external HEAD/status changes were left untouched; no commit or push was issued by this task.",
        "verification": {"git_diff_check": git_check},
    }


def render_report(results: dict[str, Any]) -> str:
    manifest = results["source"]["manifest"]
    fetch = results["source"]["fetch"]
    verification = results["source"]["verification"]
    measurement = results["measurements"]
    m = measurement["measurements"]
    current = measurement["current_repo"]
    scorer = results["official_scorer"]
    aggregate = scorer["aggregate"]
    prediction = results["prediction_validation"]["validation"]
    tests = results["tests"]
    implications = results["wave_plan_implications"]
    primary = m["text_measurement"]
    curve = primary["length_threshold_curve"]
    target = m["target_probs"]
    omitted = target["omitted_key_breakdown"]
    lines: list[str] = []
    add = lines.append
    add("# OpenDecisions Phase 0 — pinned fetch, uniform-scorer sanity check, and aggregate measurements")
    add("")
    add("**Scope:** manager-authorized Phase 0 only. **Status:** pipeline sanity check complete; this is not a model result. **No training, GPU, DecisionBank download/scan, or binary conversion was performed; no commit or push was issued by this task.**")
    add("")
    add(f"**Eval-only / license notice:** {results['eval_only_notice']} Dataset-card license: `{manifest['license']}`. Converted-dataset publication is **BLOCKED pending per-item license review**. RESULTS and this REPORT contain aggregate facts only; raw rows and example text are not included.")
    add("")
    add("## 1. Exact reproduction and verification commands")
    add("")
    add("Run from `/home/carlid/dev/m5-flash-decision` after the final source edit:")
    add("")
    add("```bash")
    for item in results["commands"]:
        add(item["command"])
    add("```")
    add("")
    add("The test runner records the underlying unittest command and count in `results.json`; the official scorer's absolute executed command is also recorded there. `predict_letters.py` was fetched and inspected but not executed (model/GPU phases are excluded).")
    add("")
    add("## 2. Pinned source, hashes, and access evidence")
    add("")
    add(f"- Dataset: `{manifest['dataset']}`")
    add(f"- API commit pin: `{manifest['pin']}` (`{manifest['pin_type']}`)")
    add(f"- First recorded access timestamp: `{manifest['accessed_at']}`")
    add(f"- Latest fetch timestamp: `{fetch['fetched_at']}`")
    add(f"- Online verification timestamp / mode: `{verification['verified_at']}` / `{verification['mode']}`")
    add(f"- Remote commit headers matched the pin for {len(fetch.get('remote_commit_headers', {}))} of 4 files on fetch and {len(verification.get('remote_commit_headers', {}))} of 4 on online verify.")
    add(f"- `opendecisions.jsonl` actual pinned size: **{manifest['files']['opendecisions.jsonl']['bytes']:,} bytes**. This measured value supersedes the earlier ~1.85 MB planning assumption.")
    add("")
    rows = []
    for name in phase0.FILES:
        entry = manifest["files"][name]
        rows.append([f"`{name}`", f"{entry['bytes']:,}", f"`{entry['sha256']}`", f"`{entry['url']}`"])
    add(table(["File", "Bytes", "SHA256", "Pinned source URL"], rows))
    add("")
    add(f"Source manifest SHA256: `{results['source']['manifest_sha256']}`. The manifest contains exactly the four authorized files; no API listing, DecisionBank file, or other dataset resource was fetched.")
    add("")
    add("## 3. Official uniform-baseline scorer — pipeline sanity check only")
    add("")
    add("Every item received `1/K` for each of its labels. The pinned scorer's own `normalized()` accepted all rows; the separate unmodified CLI run returned code 0.")
    add("")
    cli = scorer["cli_inspection"]
    add(f"Inspected CLI: `{cli['usage']}`. {cli['prediction_format']}. Probability rule: {cli['probability_rule']}. ID rule: {cli['id_rule']}. Data default: {cli['data_default']}.")
    add("")
    add(table(["Check", "Measured result"], [
        ["Task / prediction rows", f"{prediction['task_rows']} / {prediction['prediction_rows']}"],
        ["Unique IDs; missing / unknown / duplicate", f"{prediction['unique_prediction_ids']}; {prediction['missing_prediction_rows']} / {prediction['unknown_prediction_rows']} / {prediction['duplicate_prediction_rows']}"],
        ["Scorer-normalized rows", prediction["scorer_normalized_rows"]],
        ["Probability sum min / max", f"{fmt(prediction['probability_sum_min'])} / {fmt(prediction['probability_sum_max'])}"],
        ["Max absolute sum error / tolerance", f"{fmt(prediction['max_abs_probability_sum_error'])} / {prediction['scorer_sum_tolerance']}"],
        ["All rows cover labels", prediction["all_rows_cover_item_labels"]],
    ]))
    add("")
    add(table(["Official aggregate", "Value"], [
        ["Capability", fmt(aggregate["capability"], 7)],
        ["Intelligence", fmt(aggregate["intelligence"], 7)],
        ["Calibration", fmt(aggregate["calibration"], 7)],
        ["Calibration-items mean TVD", fmt(aggregate["calibration_items_tvd"], 7)],
        ["Predicted / items", f"{aggregate['predicted']} / {aggregate['items']}"],
        ["Calibration items", aggregate["calibration_items"]],
    ]))
    add("")
    add("Per-type scorer output (also aggregate-only):")
    add("")
    rows = []
    for qtype in ("choice", "noul", "score"):
        rows.append([
            qtype,
            fmt(aggregate["accuracy_per_type"].get(qtype), 7),
            fmt(aggregate["competence_per_type"].get(qtype), 7),
            fmt(aggregate["calibration_per_type"].get(qtype), 7),
        ])
    add(table(["Type", "Accuracy %", "Competence", "Calibration"], rows))
    add("")
    add(f"**Interpretation:** {scorer['interpretation']} The precise uniform yes/no accuracy is {fmt(aggregate['accuracy_per_type']['noul'], 7)}%; this explains why Intelligence is {fmt(aggregate['intelligence'], 7)} rather than exactly zero. No model was trained or evaluated.")
    add("")
    add("## 4. Aggregate schema facts")
    add("")
    add(table(["Fact", "Measured value"], [
        ["Rows / unique IDs / duplicate-ID rows", f"{m['row_count']} / {m['unique_id_count']} / {m['duplicate_id_rows']}"],
        ["Top-level schema fields", "`" + "`, `".join(m["top_level_field_names"]) + "`"],
        ["Question fields", "`" + "`, `".join(m["question_field_names"]) + "`"],
        ["Question types", json.dumps(m["question_type_counts"], sort_keys=True)],
        ["Tiers", json.dumps(m["tier_counts"], sort_keys=True)],
        ["Languages (distinct labels)", len(m["language_counts"])],
        ["Non-English/mixed rows", m["non_en_rows"]],
        ["State containers", json.dumps(m["state_container_counts"], sort_keys=True)],
        ["K min / max", f"{m['k_min']} / {m['k_max']}"],
        ["Rows above current K_MAX", m["k_rows_exceeding_current_k_max"]],
    ]))
    add("")
    add("Language counts (aggregate categories only):")
    add("")
    add(table(["Language", "Rows"], [[key, value] for key, value in sorted(m["language_counts"].items(), key=lambda item: (-item[1], item[0]))]))
    add("")
    add("K distribution and by-type distribution:")
    add("")
    add(table(["K", "Rows"], [[key, value] for key, value in m["k_distribution"].items()]))
    add("")
    add(table(["Question type", "K distribution"], [[key, json.dumps(value, sort_keys=True)] for key, value in m["k_by_question_type"].items()]))
    add("")
    add("Family counts:")
    add("")
    add(table(["Family", "Rows"], [[key, value] for key, value in m["family_counts"].items()]))
    add("")
    groups = m["groups"]
    add(table(["Group/pair fact", "Measured value"], [
        ["Non-null group rows / null rows", f"{groups['non_null_rows']} / {groups['null_rows']}"],
        ["Distinct non-null groups", groups["distinct_non_null_groups"]],
        ["Group size distribution", json.dumps(groups["group_size_distribution"], sort_keys=True)],
        ["Dedicated pair field present", groups["pair_field_present"]],
    ]))
    add("")
    add(table(["Family with groups", "Rows", "Groups", "Group sizes"], [
        [family, values["rows"], values["groups"], json.dumps(values["group_size_distribution"], sort_keys=True)]
        for family, values in groups["by_family"].items()
    ]))
    add("")
    add("### Target probabilities and omitted-key caveat")
    add("")
    add(table(["Target fact", "Measured value"], [
        ["Non-null / dict rows", f"{target['non_null_rows']} / {target['dict_rows']}"],
        ["Numerically exact rows under stated rule", target["exact_target_probs_rows"]],
        ["Exact label-key-set rows", target["exact_label_key_set_rows"]],
        ["Rows with omitted / extra keys", f"{target['rows_with_omitted_label_keys']} / {target['rows_with_extra_label_keys']}"],
        ["Sum over labels min / max", f"{fmt(target['sum_over_labels_min'])} / {fmt(target['sum_over_labels_max'])}"],
        ["Expected argmax matches", f"{target['expected_argmax_match_rows']} / {target['non_null_rows']}"],
        ["Programmatic calibration rows", target["programmatic_calibration_rows"]],
        ["Target label sources", json.dumps(target["label_source_counts"], sort_keys=True)],
        ["Target families", json.dumps(target["family_counts"], sort_keys=True)],
    ]))
    add("")
    add(f"Source evidence: README line {target['source_evidence']['readme_line']} documents exact probabilities for the 129 calibration items; `{target['source_evidence']['arxiv_id']}` is recorded from the manager authorization. The semantic tag is **`{target['source_evidence']['semantic_tag']}`** for the {target['programmatic_calibration_rows']} programmatic calibration targets. This is source-documented semantics, not an independent Phase 0 derivation; the arXiv was not fetched under the four-file allowlist.")
    add("")
    add(f"**Omitted-key caveat:** {target['omitted_key_caveat']} The aggregate breakdown is question types `{json.dumps(omitted['question_type_counts'], sort_keys=True)}`, families `{json.dumps(omitted['family_counts'], sort_keys=True)}`, omitted-label key types `{json.dumps(omitted['omitted_label_key_type_counts'], sort_keys=True)}`, target-object key types `{json.dumps(omitted['target_object_key_type_counts'], sort_keys=True)}`, and omitted-labels-per-row `{json.dumps(omitted['omitted_labels_per_row_distribution'], sort_keys=True)}`. No raw keys, rows, or text are published.")
    add("")
    add("Other schema facts relevant to a future adapter: all label elements are strings; score `expected` values are integers while score labels are stringified ranges; yes/no rows use the `no`/`yes` label set. These are measured type facts, not proposed data repairs.")
    add("")
    add("## 5. Length, threshold, and current-vocab OOV measurements")
    add("")
    add(f"Primary scope: `{primary['primary_scope']}`. {primary['scope_definition']}. Raw word means `{primary['raw_word_definition']}`. Regex means `{primary['regex_definition']}`. {primary['percentile_definition']}. Special tokens included: `{primary['special_tokens_included']}`; truncation applied: `{primary['truncation_applied']}`.")
    add("")
    rows = []
    for scope, tokenizers in primary["lengths"].items():
        for tokenizer, stats in tokenizers.items():
            rows.append([scope, tokenizer, stats["min"], fmt(stats["p50"], 2), fmt(stats["p95"], 2), stats["max"], fmt(stats["mean"], 2)])
    add(table(["Scope", "Tokenizer", "Min", "P50", "P95", "Max", "Mean"], rows))
    add("")
    add("Strict threshold counts for primary prepare-regex length (raw and separately labeled overhead-adjusted):")
    add("")
    rows = []
    for threshold in curve["thresholds"]:
        key = str(threshold)
        raw_count = curve["raw_prepare_regex"][key]
        adjusted_count = curve["raw_plus_existing_layout_special_token_ids"][key]
        rows.append([f">{threshold}", f"{raw_count} ({pct(raw_count, m['row_count'])})", f"{adjusted_count} ({pct(adjusted_count, m['row_count'])})"])
    add(table(["Threshold", "Raw prepare-regex rows", "Raw + K+4 special-token-ID rows"], rows))
    add("")
    overhead = curve["special_token_overhead"]
    add(f"Overhead is **separate and illustrative**: `{overhead['formula']}`. It uses one token ID per non-PAD special token, is not included in raw lengths, and does not choose a new T. Overhead min/P50/P95/max: {overhead['distribution']['min']} / {fmt(overhead['distribution']['p50'], 2)} / {fmt(overhead['distribution']['p95'], 2)} / {overhead['distribution']['max']}; adjusted length max: {overhead['adjusted_lengths']['max']}.")
    add("")
    add(f"Current repo reference: vocab size `{current['vocab_size']}`, vocab SHA256 `{current['vocab_sha256']}`, `max_seq_len={current['max_seq_len']}`, `k_max={current['k_max']}`, prepare.py SHA256 `{current['prepare_py_sha256']}`. No new vocab was built.")
    add("")
    rows = []
    for scope, values in m["oov"]["by_scope"].items():
        rows.append([scope, values["total_regex_tokens"], values["oov_regex_tokens"], fmt(values["oov_rate"], 10), values["unique_regex_tokens"], values["unique_oov_regex_tokens"], fmt(values["unique_oov_rate"], 10)])
    add(table(["Scope", "Regex tokens", "OOV occurrences", "Occurrence OOV", "Unique tokens", "Unique OOV", "Unique OOV rate"], rows))
    add("")
    sample = m["oov"]["first_200_sample"]
    add(f"Deterministic 200-row check: {sample['definition']}; rows={sample['rows']}, occurrence OOV={fmt(sample['oov_rate'], 10)} ({sample['oov_regex_tokens']}/{sample['total_regex_tokens']}). Full-dataset state+question occurrence OOV is **{fmt(m['oov']['by_scope']['state_plus_question']['oov_rate'], 10)}** (manager-rounded **{fmt(m['oov']['by_scope']['state_plus_question']['oov_rate'], 7)}**) and unique OOV is **{fmt(m['oov']['by_scope']['state_plus_question']['unique_oov_rate'], 10)}** (manager-rounded **{fmt(m['oov']['by_scope']['state_plus_question']['unique_oov_rate'], 7)}**).")
    add("")
    add("## 6. License facts and publication restriction")
    add("")
    add(table(["Per-item `provenance.license`", "Rows"], [[key, value] for key, value in m["provenance_license_counts"].items()]))
    add("")
    add("These per-item counts are measured from the pinned rows and are distinct from the dataset-card `cc-by-sa-4.0` label. **Converted-dataset publication is blocked pending per-item license review.** OpenDecisions must not be used for training; no converted dataset is published here.")
    add("")
    add("## 7. Wave-plan implications and limitations")
    add("")
    add(f"**Schema/plan assessment:** {implications['assessment']}")
    add("")
    add(table(["Gate-B fact", "Measured implication"], [
        ["K", f"max {implications['k_max_measured']} vs current K_MAX {implications['current_k_max']}; fits={implications['k_fits_current_k_max']}"],
        ["T=256 full coverage", implications["T_256_full_coverage"]],
        ["T=512 full coverage", implications["T_512_full_coverage"]],
        ["T=1024 full coverage", implications["T_1024_full_coverage"]],
        ["T=2048 full coverage", implications["T_2048_full_coverage"]],
        ["Earlier 150–600 assumption invalidated", implications["earlier_150_600_length_assumption_invalidated"]],
        ["Structured state rows", implications["structured_state_rows"]],
        ["Score integer-expected rows", implications["score_expected_integer_rows"]],
        ["Target rows with omitted keys", implications["target_rows_with_omitted_keys"]],
        ["New T or vocab chosen", not implications["no_new_T_or_vocab_chosen"]],
    ]))
    add("")
    for limitation in results["limitations"]:
        add(f"- {limitation}")
    add("")
    add("## 8. Test and repository verification evidence")
    add("")
    add(table(["Check", "Result"], [
        ["Fixture test file", f"`evals/phase0/test_phase0.py` ({tests['tests_run']} tests, including official-scorer fixture integration)"],
        ["Tests run / failures / errors / skipped", f"{tests['tests_run']} / {tests['failures']} / {tests['errors']} / {tests['skipped']}"],
        ["Test command", f"`{tests['shell_command']}`"],
        ["Online pinned verification", f"ok={verification['ok']}; mode={verification['mode']}; files={len(verification['online_files'])}"],
        ["Official scorer return code", scorer["returncode"]],
        ["git diff --check", f"returncode={results['verification']['git_diff_check']['returncode']}; ok={results['verification']['git_diff_check']['ok']} (final post-report rerun reported in session)"],
        ["Aggregate audit", json.dumps(results.get("aggregate_only_audit", {}), sort_keys=True)],
    ]))
    add("")
    add("Files changed by this authorized task (unrelated concurrent working-tree changes were not edited or reverted):")
    add("")
    for name in results["files_changed"]:
        add(f"- `{name}`")
    add("")
    add("Cached downloads, generated uniform predictions, scorer output, and test output remain under `evals/phase0/.cache/` and are gitignored. `__pycache__` and `*.pyc` are also ignored. No commit or push was issued by this task; concurrent external HEAD/status changes were left untouched.")
    add("")
    return "\n".join(lines)


def main() -> int:
    results = build_results()
    # Render and audit before writing anything.  The audit reads the authorized
    # local data only to compare strings; it emits counts, never matched text.
    report_text = render_report(results)
    audit = aggregate_audit(serialize(results), report_text)
    if not audit["ok"]:
        raise RuntimeError(f"aggregate-only audit failed: {audit}")
    results["aggregate_only_audit"] = audit
    report_text = render_report(results)
    results_text = serialize(results)
    final_audit = aggregate_audit(results_text, report_text)
    if not final_audit["ok"]:
        raise RuntimeError(f"final aggregate-only audit failed: {final_audit}")
    results["aggregate_only_audit"] = final_audit
    report_text = render_report(results)
    # RESULTS/REPORT may not exist on the first generation; check every
    # existing source now, then check the complete set after writing them.
    generated_outputs = {phase0.relative_path(RESULTS_PATH), phase0.relative_path(REPORT_PATH)}
    existing_files = [
        name for name in FILES_CHANGED
        if name not in generated_outputs and (REPO_ROOT / name).exists()
    ]
    whitespace = source_whitespace_check(existing_files)
    if not whitespace["ok"]:
        raise RuntimeError(f"source whitespace check failed: {whitespace}")
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    RESULTS_PATH.write_text(serialize(results), encoding="utf-8")
    final_whitespace = source_whitespace_check(FILES_CHANGED)
    if not final_whitespace["ok"]:
        raise RuntimeError(f"final source whitespace check failed: {final_whitespace}")
    results["verification"]["source_whitespace_check"] = final_whitespace
    RESULTS_PATH.write_text(serialize(results), encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "results": phase0.relative_path(RESULTS_PATH),
        "report": phase0.relative_path(REPORT_PATH),
        "test_count": results["test_count"],
        "capability": results["official_scorer"]["aggregate"]["capability"],
        "aggregate_only_audit": results["aggregate_only_audit"],
    }, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
