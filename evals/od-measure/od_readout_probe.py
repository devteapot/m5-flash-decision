#!/usr/bin/env python3
"""od-readout aggregate-only probe (measure-before-build instrument).

Measures, with counts/ratios only — never token strings, item IDs, raw rows,
or vocab/count artifacts:

  oov    OD OOV by qtype and A1 component at a pinned vocab (P1), emitted for
         the full pinned file and for the feasible eval subset.
  pool   A1 option-readout preconditions (P2): K distribution vs k_max,
         option-line header shape, numeric-mask starvation of value spans.
  params Capacity parameter table (P3): exact replica of
         src/param_init.h compute_layout, asserted against the pinned
         baseline count before any candidate is emitted.
  cover  Vocab coverability curve (P4): OD OOV per qtype at simulated
         vocab-target sizes, truncating a ranked (id-ordered) vocab produced
         by the reviewed producer from external train counts only.

All inputs are SHA-pinned and verified fail-closed. Output passes an
aggregate-only validator before emission. Feasible-subset replication is
cross-checked against the published prep report aggregates when given.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

OD_JSONL_SHA256 = "78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6"
TRAIN_VOCAB_SHA256 = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac"
ROLE_IMAGE_SHA256 = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a"
BASELINE_NUM_PARAMS = 3017856  # V=16384 d=128 L=4 ff=512 k_max=8 (job 9b98aa8b)
K_MAX = 8
POOL_MAX_K = 16
EVAL_T = 1024
SMALL_CELL = 5
SSM_R = 32

_HERE = Path(__file__).resolve()
_WT = _HERE.parents[2]
_FORMAT_PATH = _HERE.parents[1] / "od-adapter" / "format.py"
_DEFAULT_OD_JSONL = Path(
    "/home/carlid/dev/m5-flash-decision/evals/phase0/.cache/"
    "ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe/opendecisions.jsonl")
_DEFAULT_TRAIN_VOCAB = Path(
    "/home/carlid/dev/m5-rig/wt/lead-realnl-run/data/vocab.json")

_QTYPES = ("choice", "noul", "score")
_COMPONENTS = ("state", "instructions", "options")
_LABELS = set(_QTYPES) | set(_COMPONENTS) | {
    "all", "full", "feasible", "oov", "pool", "params", "cover", "probe",
    "od_readout_probe", "baseline", "C1-wide", "C2-deep", "C3-wide-deep",
    "C4-ff", "0", "1", "2", "3+", "true", "false", "PASS",
    "target_exceeds_ranked_vocab", "ascii_digits_or_dash_or_dot",
    "full_attention_iff_layer_mod_3_eq_2",
    "max_seq_len does not change param count (activations only)",
    "producer expand_vocab id order (external train counts only)",
    "k_out_of_range", "over_t1024", "role_guard",
}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX_GIT = re.compile(r"^[0-9a-f]{40}$")  # git commit SHA-1
_DYNAMIC_KEY_RE = re.compile(r"^[0-9]+$|^3\+$")  # K distribution / id buckets

# Fixed schema keys emitted by this probe. Any key outside this set (and outside
# the numeric dynamic-key pattern) fails closed, so a token string can never be
# emitted as a key. Value-level guard below catches token strings as values.
_SCHEMA_KEYS = {
    "probe", "od_jsonl_sha256", "vocab_sha256", "vocab_size",
    "eval_max_seq_len", "k_max", "pool_max_k", "numeric_mask_rule",
    "full", "feasible", "exclusions", "rows", "components", "occurrences",
    "oov_occurrences", "occurrence_oov", "unique_tokens", "oov_unique_tokens",
    "unique_oov", "prep_report_cross_check", "aggregate_only",
    "raw_rows_ids_or_token_strings_in_report", "code_commit",
    "baseline_num_params_pinned", "baseline_replica_check", "ssm_r",
    "layer_window_rule", "note", "configs", "config", "d_ff", "d_model",
    "init_valid", "n_heads", "n_layers", "num_params",
    "param_ratio_vs_baseline", "tok_emb_params", "tok_emb_share",
    "non_embedding_params", "ranked_vocab_sha256", "ranked_vocab_size",
    "ranking", "curve", "V_target", "V_effective", "actual_vocab_cross_check",
    "actual_vocab_sha256", "rows_K_gt_k_max", "rows_K_gt_pool_max",
    "K_distribution", "option_lines", "id_part_len_buckets",
    "id_single_token_lines", "id_single_in_option_number_tokens",
    "multi_colon_lines", "spans_empty", "spans_zero_numeric",
    "spans_zero_numeric_fraction", "rows_all_spans_zero_numeric",
    "state", "instructions", "options", "choice", "noul", "score", "all",
    "k_out_of_range", "over_t1024", "role_guard", "baseline", "C1-wide",
    "C2-deep", "C3-wide-deep", "C4-ff",
}
_ASCII_DIGITS = re.compile(r"^[0-9]+$")


def _load_format():
    spec = importlib.util.spec_from_file_location("od_readout_probe_format", _FORMAT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(_FORMAT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fmt = _load_format()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verified_bytes(path: Path, expected_sha: str, what: str) -> bytes:
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha:
        raise ValueError(f"{what} sha256 mismatch: got {actual}, pinned {expected_sha}")
    return data


def iter_od_rows(path: Path):
    """Stream pinned OD rows; fail closed on pin mismatch. Never emits rows."""
    _verified_bytes(path, OD_JSONL_SHA256, "od jsonl")
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_vocab_verified(path: Path, expected_sha: str) -> dict:
    _verified_bytes(path, expected_sha, "vocab")
    return fmt.load_vocab_json(path)


def numeric_spelling(token: str) -> bool:
    """Mirror of src/option_roles.h numeric_spelling (ASCII digits, '-', '.')."""
    if token in ("-", "."):
        return True
    return bool(token) and bool(_ASCII_DIGITS.match(token))


def a1_original_len(item: dict) -> int:
    """Vocab-independent A1 original length (mirrors _format_a1_tokens)."""
    state_tokens = fmt.tokenize(fmt.state_text(item["state"]))
    instr_tokens = fmt.tokenize(str(item["question"]["instructions"]))
    opt_lens = [len(fmt.tokenize(o["description"]))
                for o in fmt.options(item["question"])]
    return (1 + len(state_tokens) + 1 + len(instr_tokens) + 1
            + sum(n + 1 for n in opt_lens) + 1)


def row_components(item: dict) -> dict:
    """A1 text parts tokenized, by component. In-memory only."""
    return {
        "state": fmt.tokenize(fmt.state_text(item["state"])),
        "instructions": fmt.tokenize(str(item["question"]["instructions"])),
        "options": [fmt.tokenize(o["description"])
                    for o in fmt.options(item["question"])],
    }


def feasible_subset(item: dict) -> tuple[bool, str | None]:
    """Replicate the published eval feasible filter (vocab-independent parts).

    Returns (feasible, exclusion_reason). Reason strings are categories only;
    guard exception messages (which embed item ids) are never propagated.
    """
    k = len(fmt.options(item["question"]))
    if not 1 <= k <= K_MAX:
        return False, "k_out_of_range"
    if a1_original_len(item) > EVAL_T:
        return False, "over_t1024"
    try:
        fmt.validate_a1_state_for_option_roles(item)
    except ValueError:
        return False, "role_guard"
    return True, None


def small_cell(count: int):
    """measure.py convention: suppress cells < SMALL_CELL unless exactly 0."""
    return count if (count >= SMALL_CELL or count == 0) else None


def _ratio(num, den):
    if num is None or den is None or not den:
        return None
    return num / den


def assert_aggregate_only(obj, path: str = "$"):
    """Fail closed unless keys are schema/numeric and values are labels/hex/numbers.

    Token strings can appear neither as keys (schema allowlist) nor as values
    (label/hex allowlist), so no input token, item ID, or raw row can leak.
    """
    if isinstance(obj, dict):
        for key, value in obj.items():
            if (not isinstance(key, str) or len(key) > 64
                    or (key not in _SCHEMA_KEYS and not _DYNAMIC_KEY_RE.match(key))):
                raise ValueError(f"non-schema key at {path}: {key!r}")
            assert_aggregate_only(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            assert_aggregate_only(value, f"{path}[{i}]")
    elif isinstance(obj, str):
        if (obj not in _LABELS and not _HEX64.match(obj)
                and not _HEX_GIT.match(obj)):
            raise ValueError(f"non-aggregate string value at {path}")
    elif obj is None or isinstance(obj, (bool, int, float)):
        return
    else:
        raise ValueError(f"non-aggregate type at {path}: {type(obj).__name__}")


def _code_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(_WT),
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def _emit(result: dict, out_path: str | None):
    result["aggregate_only"] = True
    result["raw_rows_ids_or_token_strings_in_report"] = False
    result["code_commit"] = _code_sha()
    assert_aggregate_only(result)
    text = json.dumps(result, indent=1, sort_keys=True)
    if out_path:
        Path(out_path).write_text(text + "\n", encoding="utf-8")
    print(text)


# ---------------------------------------------------------------------------
# P1: OD OOV by qtype and component at a pinned vocab
# ---------------------------------------------------------------------------
def cmd_oov(args) -> int:
    vocab = load_vocab_verified(Path(args.vocab), args.vocab_sha256)
    vocab_tokens = set(vocab)
    occ = defaultdict(Counter)      # (view, qtype) -> component -> [total, covered]
    uniq_all = defaultdict(set)     # (view, qtype) -> set of tokens
    uniq_cov = defaultdict(set)
    rows = Counter()                # (view, qtype) -> rows
    exclusions = Counter()          # (view, reason) -> rows

    for item in iter_od_rows(Path(args.od_jsonl)):
        qtype = item["question"]["type"]
        if qtype not in _QTYPES:
            raise ValueError("unexpected qtype category")
        ok, reason = feasible_subset(item)
        views = ["full"] + (["feasible"] if ok else [])
        if not ok:
            exclusions[("full", reason)] += 1
        comps = row_components(item)
        for view in views:
            rows[(view, qtype)] += 1
            rows[(view, "all")] += 1
            for comp in _COMPONENTS:
                tokens = comps[comp] if comp != "options" else [
                    t for line in comps["options"] for t in line]
                for tok in tokens:
                    occ[(view, qtype)][comp + "_total"] += 1
                    occ[(view, "all")][comp + "_total"] += 1
                    uniq_all[(view, qtype)].add(tok)
                    uniq_all[(view, "all")].add(tok)
                    if tok in vocab_tokens:
                        occ[(view, qtype)][comp + "_covered"] += 1
                        occ[(view, "all")][comp + "_covered"] += 1
                        uniq_cov[(view, qtype)].add(tok)
                        uniq_cov[(view, "all")].add(tok)

    def view_block(view: str) -> dict:
        block = {"rows": {}}
        for qtype in list(_QTYPES) + ["all"]:
            n = rows[(view, qtype)]
            if not n:
                continue
            per_comp = {}
            tot_all = cov_all = 0
            for comp in _COMPONENTS:
                total = occ[(view, qtype)][comp + "_total"]
                covered = occ[(view, qtype)][comp + "_covered"]
                tot_all += total
                cov_all += covered
                per_comp[comp] = {
                    "occurrences": small_cell(total),
                    "oov_occurrences": small_cell(total - covered),
                    "occurrence_oov": _ratio(small_cell(total - covered),
                                             small_cell(total)),
                }
            u_all = len(uniq_all[(view, qtype)])
            u_cov = len(uniq_cov[(view, qtype)])
            block["rows"][qtype] = {
                "rows": n,
                "components": per_comp,
                "occurrences": small_cell(tot_all),
                "oov_occurrences": small_cell(tot_all - cov_all),
                "occurrence_oov": _ratio(small_cell(tot_all - cov_all),
                                         small_cell(tot_all)),
                "unique_tokens": small_cell(u_all),
                "oov_unique_tokens": small_cell(u_all - u_cov),
                "unique_oov": _ratio(small_cell(u_all - u_cov), small_cell(u_all)),
            }
        block["exclusions"] = {
            reason: small_cell(c) for (v, reason), c in sorted(exclusions.items())
            if v == view and c}
        return block

    result = {
        "probe": "oov",
        "od_jsonl_sha256": OD_JSONL_SHA256,
        "vocab_sha256": args.vocab_sha256,
        "vocab_size": len(vocab),
        "eval_max_seq_len": EVAL_T,
        "k_max": K_MAX,
        "full": view_block("full"),
        "feasible": view_block("feasible"),
    }
    if args.prep_report:
        prep = json.loads(Path(args.prep_report).read_text())
        my_exclusions = Counter()
        for (v, reason), c in exclusions.items():
            if v == "full":
                my_exclusions[reason] += c
        check = {
            "excluded_rows": sum(my_exclusions.values()),
            "feasible_rows": rows[("feasible", "all")],
        }
        for key, expected in (("excluded_rows", prep.get("excluded_rows")),
                              ("feasible_rows", prep.get("feasible_rows"))):
            if expected is not None and check[key] != expected:
                raise ValueError(
                    f"feasible-filter cross-check failed: {key}={check[key]} "
                    f"!= prep report {expected}")
        for reason, expected in (prep.get("exclusions") or {}).items():
            if my_exclusions.get(reason, 0) != expected:
                raise ValueError(
                    f"feasible-filter cross-check failed: exclusion {reason}="
                    f"{my_exclusions.get(reason, 0)} != prep report {expected}")
        for qtype, expected in (prep.get("feasible_by_type") or {}).items():
            if rows[("feasible", qtype)] != expected:
                raise ValueError(
                    f"feasible-filter cross-check failed: feasible {qtype}="
                    f"{rows[('feasible', qtype)]} != prep report {expected}")
        result["prep_report_cross_check"] = "PASS"
    _emit(result, args.out)
    return 0


# ---------------------------------------------------------------------------
# P2: A1 option-readout preconditions
# ---------------------------------------------------------------------------
def cmd_pool(args) -> int:
    k_counts = defaultdict(Counter)          # (view, qtype) -> K -> rows
    id_len = defaultdict(Counter)            # (view, qtype) -> bucket -> lines
    id_single_number = Counter()             # (view, qtype) -> lines
    id_single_total = Counter()
    multi_colon = Counter()
    spans = Counter()                        # (view, qtype) -> lines
    span_empty = Counter()
    span_zero_numeric = Counter()
    rows_all_zero_numeric = Counter()
    rows = Counter()

    for item in iter_od_rows(Path(args.od_jsonl)):
        qtype = item["question"]["type"]
        if qtype not in _QTYPES:
            raise ValueError("unexpected qtype category")
        ok, _ = feasible_subset(item)
        views = ["full"] + (["feasible"] if ok else [])
        opts = fmt.options(item["question"])
        k = len(opts)
        row_zero = True
        any_span = False
        for view in views:
            rows[(view, qtype)] += 1
            rows[(view, "all")] += 1
            k_counts[(view, qtype)][k] += 1
            k_counts[(view, "all")][k] += 1
        for opt in opts:
            tokens = fmt.tokenize(opt["description"])
            colons = [i for i, t in enumerate(tokens) if t == ":"]
            if not colons:
                raise ValueError("option line without colon token")
            first = colons[0]
            id_part = tokens[:first]
            span = tokens[first + 1:]
            if len(colons) > 1:
                for view in views:
                    multi_colon[(view, qtype)] += 1
                    multi_colon[(view, "all")] += 1
            bucket = str(len(id_part)) if len(id_part) <= 2 else "3+"
            has_numeric = any(numeric_spelling(t) for t in span)
            if not span:
                row_zero = row_zero and True
            else:
                any_span = True
                if not has_numeric:
                    row_zero = row_zero and True
                else:
                    row_zero = False
            for view in views:
                id_len[(view, qtype)][bucket] += 1
                id_len[(view, "all")][bucket] += 1
                spans[(view, qtype)] += 1
                spans[(view, "all")] += 1
                if len(id_part) == 1:
                    id_single_total[(view, qtype)] += 1
                    id_single_total[(view, "all")] += 1
                    if id_part[0] in fmt.OPTION_NUMBER_TOKENS:
                        id_single_number[(view, qtype)] += 1
                        id_single_number[(view, "all")] += 1
                if not span:
                    span_empty[(view, qtype)] += 1
                    span_empty[(view, "all")] += 1
                elif not has_numeric:
                    span_zero_numeric[(view, qtype)] += 1
                    span_zero_numeric[(view, "all")] += 1
        if any_span and row_zero:
            for view in views:
                rows_all_zero_numeric[(view, qtype)] += 1
                rows_all_zero_numeric[(view, "all")] += 1

    def view_block(view: str) -> dict:
        block = {"rows": {}}
        for qtype in list(_QTYPES) + ["all"]:
            n = rows[(view, qtype)]
            if not n:
                continue
            kd = {str(k): small_cell(c) for k, c in sorted(k_counts[(view, qtype)].items())}
            block["rows"][qtype] = {
                "rows": n,
                "K_distribution": {k: v for k, v in kd.items() if v is not None},
                "rows_K_gt_k_max": small_cell(
                    sum(c for k, c in k_counts[(view, qtype)].items() if k > K_MAX)),
                "rows_K_gt_pool_max": small_cell(
                    sum(c for k, c in k_counts[(view, qtype)].items() if k > POOL_MAX_K)),
                "option_lines": small_cell(spans[(view, qtype)]),
                "id_part_len_buckets": {
                    b: small_cell(c) for b, c in sorted(id_len[(view, qtype)].items())},
                "id_single_token_lines": small_cell(id_single_total[(view, qtype)]),
                "id_single_in_option_number_tokens": small_cell(
                    id_single_number[(view, qtype)]),
                "multi_colon_lines": small_cell(multi_colon[(view, qtype)]),
                "spans_empty": small_cell(span_empty[(view, qtype)]),
                "spans_zero_numeric": small_cell(span_zero_numeric[(view, qtype)]),
                "spans_zero_numeric_fraction": _ratio(
                    small_cell(span_zero_numeric[(view, qtype)]),
                    small_cell(spans[(view, qtype)] - span_empty[(view, qtype)])),
                "rows_all_spans_zero_numeric": small_cell(
                    rows_all_zero_numeric[(view, qtype)]),
            }
        return block

    result = {
        "probe": "pool",
        "od_jsonl_sha256": OD_JSONL_SHA256,
        "k_max": K_MAX,
        "pool_max_k": POOL_MAX_K,
        "eval_max_seq_len": EVAL_T,
        "numeric_mask_rule": "ascii_digits_or_dash_or_dot",
        "full": view_block("full"),
        "feasible": view_block("feasible"),
    }
    _emit(result, args.out)
    return 0


# ---------------------------------------------------------------------------
# P3: capacity parameter table (exact compute_layout replica)
# ---------------------------------------------------------------------------
def compute_num_params(vocab_size: int, d_model: int, n_layers: int,
                       d_ff: int, k_max: int, ssm_r: int = SSM_R) -> dict:
    """Exact replica of src/param_init.h compute_layout (Gem4 scan layers)."""
    d, ff, V, L = d_model, d_ff, vocab_size, n_layers

    def full_attention(layer: int) -> bool:
        return layer % 3 == 2  # layer_window(l) == -1

    tok_emb = V * d
    layers = 0
    for l in range(L):
        layers += d                       # ln1
        if full_attention(l):
            layers += 3 * d * d           # q, k, v
        layers += d * d                   # out
        layers += d                       # ln2
        layers += 2 * d * ff              # gate, up
        layers += ff * d                  # down
    ln_final = d
    head = d * k_max
    mu_tau = 2 * d
    ssm = d * ssm_r + 3 * ssm_r * d       # W_down, U_D/U_B/U_C
    for l in range(L):
        if not full_attention(l):
            ssm += 2 * d                  # A_l, D_l
    total = tok_emb + layers + ln_final + head + mu_tau + ssm
    return {
        "num_params": total,
        "tok_emb_params": tok_emb,
        "tok_emb_share": tok_emb / total if total else None,
        "non_embedding_params": total - tok_emb,
    }


def init_valid(d_model: int, n_heads: int, k_max: int, vocab_size: int) -> bool:
    """Mirror of CudaModel::init shape constraints (src/model.cu)."""
    if not (1 <= vocab_size <= 65536):
        return False
    if not (1 <= k_max <= POOL_MAX_K):
        return False
    if d_model > 4096 or d_model % n_heads != 0:
        return False
    head_dim = d_model // n_heads
    if head_dim % 2 != 0 or head_dim > 380:
        return False
    return True


CAPACITY_CONFIGS = [
    ("baseline", dict(vocab_size=16384, d_model=128, n_heads=4, n_layers=4,
                      d_ff=512, k_max=8)),
    ("C1-wide", dict(vocab_size=16384, d_model=256, n_heads=8, n_layers=4,
                     d_ff=1024, k_max=8)),
    ("C2-deep", dict(vocab_size=16384, d_model=128, n_heads=4, n_layers=8,
                     d_ff=512, k_max=8)),
    ("C3-wide-deep", dict(vocab_size=16384, d_model=256, n_heads=8, n_layers=8,
                          d_ff=1024, k_max=8)),
    ("C4-ff", dict(vocab_size=16384, d_model=128, n_heads=4, n_layers=4,
                   d_ff=2048, k_max=8)),
]


def cmd_params(args) -> int:
    baseline = compute_num_params(16384, 128, 4, 512, 8)
    if baseline["num_params"] != BASELINE_NUM_PARAMS:
        raise ValueError(
            f"compute_layout replica mismatch: {baseline['num_params']} != "
            f"pinned baseline {BASELINE_NUM_PARAMS}")
    table = []
    for name, cfg in CAPACITY_CONFIGS:
        entry = {"config": name, **cfg}
        entry.update(compute_num_params(
            cfg["vocab_size"], cfg["d_model"], cfg["n_layers"],
            cfg["d_ff"], cfg["k_max"]))
        entry["param_ratio_vs_baseline"] = (
            entry["num_params"] / BASELINE_NUM_PARAMS)
        entry["init_valid"] = init_valid(
            cfg["d_model"], cfg["n_heads"], cfg["k_max"], cfg["vocab_size"])
        table.append(entry)
    result = {
        "probe": "params",
        "baseline_num_params_pinned": BASELINE_NUM_PARAMS,
        "baseline_replica_check": "PASS",
        "ssm_r": SSM_R,
        "layer_window_rule": "full_attention_iff_layer_mod_3_eq_2",
        "note": "max_seq_len does not change param count (activations only)",
        "configs": table,
    }
    _emit(result, args.out)
    return 0


# ---------------------------------------------------------------------------
# P4: vocab coverability curve from a ranked (id-ordered) producer vocab
# ---------------------------------------------------------------------------
def cmd_cover(args) -> int:
    ranked = load_vocab_verified(Path(args.ranked_vocab), args.ranked_vocab_sha256)
    id_to_token = {i: t for t, i in ranked.items()}
    if len(id_to_token) != len(ranked):
        raise ValueError("ranked vocab has duplicate ids")
    grid = [int(x) for x in args.grid.split(",") if x]
    if not grid or any(g < 1 for g in grid):
        raise ValueError("invalid grid")

    counts = defaultdict(Counter)   # (view, qtype) -> token -> occurrences
    rows = Counter()
    for item in iter_od_rows(Path(args.od_jsonl)):
        qtype = item["question"]["type"]
        if qtype not in _QTYPES:
            raise ValueError("unexpected qtype category")
        ok, _ = feasible_subset(item)
        views = ["full"] + (["feasible"] if ok else [])
        comps = row_components(item)
        tokens = (comps["state"] + comps["instructions"]
                  + [t for line in comps["options"] for t in line])
        for view in views:
            rows[(view, qtype)] += 1
            rows[(view, "all")] += 1
            for tok in tokens:
                counts[(view, qtype)][tok] += 1
                counts[(view, "all")][tok] += 1

    def coverage_at(vocab_set: set, view: str, qtype: str) -> dict:
        c = counts[(view, qtype)]
        total = sum(c.values())
        covered = sum(n for t, n in c.items() if t in vocab_set)
        uniq = len(c)
        uniq_cov = sum(1 for t in c if t in vocab_set)
        return {
            "occurrences": small_cell(total),
            "oov_occurrences": small_cell(total - covered),
            "occurrence_oov": _ratio(small_cell(total - covered), small_cell(total)),
            "unique_tokens": small_cell(uniq),
            "oov_unique_tokens": small_cell(uniq - uniq_cov),
            "unique_oov": _ratio(small_cell(uniq - uniq_cov), small_cell(uniq)),
        }

    curve = []
    for target in grid:
        effective = min(target, len(ranked))
        vocab_set = {t for i, t in id_to_token.items() if i < effective}
        entry = {"V_target": target, "V_effective": effective,
                 "note": ("target_exceeds_ranked_vocab" if target > len(ranked)
                          else None)}
        for view in ("full", "feasible"):
            entry[view] = {q: coverage_at(vocab_set, view, q)
                           for q in list(_QTYPES) + ["all"] if rows[(view, q)]}
        curve.append(entry)

    result = {
        "probe": "cover",
        "od_jsonl_sha256": OD_JSONL_SHA256,
        "ranked_vocab_sha256": args.ranked_vocab_sha256,
        "ranked_vocab_size": len(ranked),
        "ranking": "producer expand_vocab id order (external train counts only)",
        "curve": curve,
    }
    if args.actual_vocab:
        actual = load_vocab_verified(Path(args.actual_vocab), args.actual_vocab_sha256)
        actual_set = set(actual)
        simulated_set = {t for i, t in id_to_token.items() if i < len(actual)}
        if simulated_set != actual_set:
            raise ValueError(
                "ranked-vocab truncation at actual size does not reproduce the "
                "pinned training vocab; coverability curve is invalid")
        for view in ("full", "feasible"):
            for q in list(_QTYPES) + ["all"]:
                if not rows[(view, q)]:
                    continue
                a = coverage_at(actual_set, view, q)
                s = coverage_at(simulated_set, view, q)
                if a != s:
                    raise ValueError("actual-vs-simulated coverage mismatch")
        result["actual_vocab_cross_check"] = "PASS"
        result["actual_vocab_sha256"] = args.actual_vocab_sha256
    _emit(result, args.out)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--od-jsonl", default=str(_DEFAULT_OD_JSONL))
        p.add_argument("--out", default=None)

    p = sub.add_parser("oov")
    common(p)
    p.add_argument("--vocab", default=str(_DEFAULT_TRAIN_VOCAB))
    p.add_argument("--vocab-sha256", default=TRAIN_VOCAB_SHA256)
    p.add_argument("--prep-report", default=None)
    p.set_defaults(func=cmd_oov)

    p = sub.add_parser("pool")
    common(p)
    p.set_defaults(func=cmd_pool)

    p = sub.add_parser("params")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_params)

    p = sub.add_parser("cover")
    common(p)
    p.add_argument("--ranked-vocab", required=True)
    p.add_argument("--ranked-vocab-sha256", required=True)
    p.add_argument("--grid", default="16384,24576,32768,49152,65536")
    p.add_argument("--actual-vocab", default=None)
    p.add_argument("--actual-vocab-sha256", default=None)
    p.set_defaults(func=cmd_cover)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
