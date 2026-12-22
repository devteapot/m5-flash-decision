#!/usr/bin/env python3
"""Arm 2 (pod-oov representation race): external-train-only subword tokenization.

Hypothesis (base e5970d2, CPU-first): word-vocab size proved flat — the ranked
external-train word vocab saturates at V=37880 (logs/od-readout-cover-v37880.json:
V_target=65536 -> V_effective=37880, "target_exceeds_ranked_vocab") yet OD eval
still shows ~25% occurrence / ~73-80% unique OOV (logs/od-readout-probe-oov.json
at V=16384: full occurrence_oov=0.2489, unique_oov=0.7963). A subword tokenizer
trained ONLY on the published external train split should decompose OD OOV words
into in-vocab units and cut occurrence OOV at matched vocab budget.

Hard rules:
  - Tokenizer training consumes external TRAIN items only (the exact published
    real-NL v2 train split, reproduced and cross-checked fail-closed against
    logs/realnl-training-v2-manifest.json). OD text is eval-only and never
    touches tokenizer training; external val/test text is never used for
    training either.
  - Aggregate-only records: no raw tokens, rows, item IDs, token strings, or
    free text — schema/label/hex allowlists enforced fail-closed.
  - Special IDs 0..4 fixed; role-required spellings guaranteed in-vocab;
    role_image/vocab identity recomputed; old-V checkpoints fail closed
    (evals/od-repr/arm_identity_cpu_test.cpp, built with ASan/UBSan).

Tokenizer rule (deterministic, vocab-self-contained):
  1. Base pretokenization is the pinned prepare.py/format.py regex
     (TOKEN_RE = [a-z0-9]+|[^\\sa-z0-9], lowercase) — unchanged.
  2. Training: deterministic character-level BPE over base-token strings with
     an end-of-token sentinel, weighted by external-train token counts; pair
     selection by (-count, pair spelling), a total order.
  3. Vocab: specials 0..4, then BPE symbols in learn order (the bare sentinel
     symbol is excluded — it is never emitted), then any missing role-required
     spellings appended in fixed order. Contiguous uint16 IDs.
  4. Apply per base token: (a) role-required spellings map atomically to
     their vocab ID; (b) single-char tokens map to their own vocab entry
     (else sentinel variant, else UNK); (c) otherwise greedy longest-match
     over the real characters, where sentinel-containing candidates must
     consume through the token end; the trailing sentinel position itself
     needs no consumption, so UNK fires only when a real character position
     has no matching candidate (one UNK per base token, keeping UNK rates
     comparable to the word-vocab baseline).

Subcommands:
  extract — reproduce the published external train/val/test split from the
            pinned DecisionBank shards (license-allowlist stream), cross-check
            fail-closed against the v2 manifest (canonical rows, members, salt,
            split rows, vocab rebuild SHA, role image, per-split token
            aggregates, code hashes), write split item JSONL to git-ignored
            storage, emit an aggregate-only extraction record.
  train   — train the BPE on the extracted TRAIN items only, assemble the
            arm-2 vocab at a matched budget, emit an aggregate-only record.
  probe   — measure OD eval aggregate UNK/OOV deltas, sequence-length growth,
            and strict-T feasibility vs the pinned word-vocab baseline
            (baseline control recomputed in-probe and cross-checked against
            the published oov probe values), plus external val/test sanity.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import armcommon as ac  # noqa: E402

SENTINEL = "\x01"  # end-of-token marker; fail closed if a corpus token contains it
K_MAX = ac.K_MAX
ROLE_REQUIRED = ["option", ":"] + [str(k) for k in range(1, K_MAX + 1)]
FORCE_ATOMIC = frozenset(ROLE_REQUIRED)
SPLITS = ("train", "val", "test")
SPECIAL_SPELLINGS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]")

# Published baseline cross-check pins (logs/od-readout-probe-oov.json, V=16384).
OOV_PROBE_PINS = {
    ("full", "all"): dict(rows=2352, occurrences=709181, oov_occurrences=176506,
                          occurrence_oov=0.24888709652401855, unique_tokens=34268,
                          oov_unique_tokens=27287, unique_oov=0.7962822458270106),
    ("feasible", "all"): dict(rows=2311, occurrences=653852, oov_occurrences=138219,
                              occurrence_oov=0.21139187461382697, unique_tokens=33872,
                              oov_unique_tokens=26923, unique_oov=0.7948452999527633),
    ("full", "choice"): dict(occurrence_oov=0.2616715440063236, unique_oov=0.7657945893406771),
    ("full", "noul"): dict(occurrence_oov=0.23289008851665144, unique_oov=0.6656810201441508),
    ("full", "score"): dict(occurrence_oov=0.2313845331730207, unique_oov=0.6744725738396624),
    ("feasible", "choice"): dict(occurrence_oov=0.22176752992088714, unique_oov=0.7635257358987009),
    ("feasible", "noul"): dict(occurrence_oov=0.20815470293938915, unique_oov=0.6657358279810109),
    ("feasible", "score"): dict(occurrence_oov=0.1903719512195122, unique_oov=0.6738697753767415),
}
OVER_T1024_FULL_PIN = 39  # oov probe full-view exclusions.over_t1024

PROBE_SCHEMA_KEYS = {
    "probe", "arm", "stage", "tokenizer_rule", "sentinel_bound",
    "external_train_only", "od_eval_only", "deterministic",
    "od_jsonl_sha256", "vocab_sha256", "vocab_size", "role_image_sha256",
    "baseline_vocab_sha256", "baseline_vocab_size",
    "baseline_role_image_sha256", "eval_max_seq_len", "k_max", "views",
    "full", "feasible", "rows", "occurrences", "unk_occurrences",
    "occurrence_unk", "unique_tokens", "unk_unique_tokens", "unique_unk",
    "baseline_oov_occurrences", "baseline_occurrence_oov",
    "baseline_oov_unique_tokens", "baseline_unique_oov",
    "mean_units_per_covered_token", "mean_units_per_occurrence",
    "mean_seq_len_baseline", "mean_seq_len_arm", "max_seq_len_baseline",
    "max_seq_len_arm", "over_t_baseline", "over_t_arm",
    "seq_len_growth_ratio", "arm_native_feasible_rows",
    "published_feasible_rows", "exclusions", "over_t1024", "k_out_of_range",
    "role_guard", "cross_checks", "baseline_control_cross_check",
    "oov_probe_cross_check", "identity", "fail_closed", "old_v_rejected",
    "external_val_test", "val", "test", "occurrence_unk_external",
    "unique_unk_external", "train_report_sha256", "extraction_report_sha256",
    "vocab_file_sha256", "choice", "noul", "score", "all", "state",
    "instructions", "options", "aggregate_only", "code_commit", "code_dirty",
    "raw_rows_ids_or_token_strings_in_report", "baseline",
}
PROBE_LABELS = {"arm2", "subword", "probe", "greedy_longest_match",
                "sentinel_aware", "external_train_only", "od_eval_only",
                "word_level_baseline", "published_feasible_subset",
                "arm_native_feasible", "strict_T", "seq_len_growth",
                "baseline_control_cross_check", "oov_probe_cross_check",
                "identity", "fail_closed", "old_v_rejected", "PASS", "FAIL"}

EXTRACT_SCHEMA_KEYS = {
    "probe", "arm", "stage", "shards_verified", "input_rows",
    "license_filtered_rows", "canonical_rows_sha256",
    "od_reference_canonical_sha256", "source_sha256", "members", "salt_used",
    "split_rows", "train", "val", "test", "vocab_rebuild_sha256",
    "role_image_rebuild_sha256", "coverage_aggregates", "token_occurrences",
    "unique_tokens", "cross_checks", "shard_hash_cross_check",
    "canonical_rows_cross_check", "od_reference_cross_check",
    "members_cross_check", "salt_cross_check", "split_cross_check",
    "vocab_rebuild_cross_check", "role_image_cross_check",
    "coverage_aggregate_cross_check", "code_hash_cross_check",
    "all_checks_pass", "output_files", "train_items", "val_items",
    "test_items", "sha256", "bytes", "v2_manifest_sha256",
    "external_train_only", "od_eval_only", "aggregate_only", "code_commit",
    "code_dirty", "raw_rows_ids_or_token_strings_in_report",
}
EXTRACT_LABELS = {"arm2", "subword", "extract", "external_train_only",
                  "od_eval_only", "PASS", "FAIL"}

TRAIN_SCHEMA_KEYS = {
    "probe", "arm", "stage", "train_items_sha256", "corpus_token_occurrences",
    "corpus_unique_tokens", "corpus_cross_check", "symbol_budget",
    "initial_symbols", "merges_learned", "merge_sequence_sha256",
    "symbols_total", "vocab_size", "vocab_sha256", "role_image_sha256",
    "role_appended_count", "vocab_target", "sentinel_bound",
    "external_train_only", "deterministic", "vocab_file_sha256",
    "aggregate_only", "code_commit", "code_dirty",
    "raw_rows_ids_or_token_strings_in_report",
}
TRAIN_LABELS = {"arm2", "subword", "train", "external_train_only",
                "deterministic", "PASS", "FAIL"}


# ---------------------------------------------------------------------------
# Deterministic character-level BPE (external-train counts only)
# ---------------------------------------------------------------------------
def train_bpe(token_counts: dict, symbol_budget: int,
              sentinel: str = SENTINEL):
    """Deterministic incremental BPE over base-token strings.

    Pair selection: max weighted count, ties broken by pair spelling (total
    order via heap keys (-count, pair)). Iteration over sorted token strings.
    Returns (symbols_in_learn_order, merges) where merges is a list of
    (left, right, merged) in learn order. Fail closed on sentinel collision.
    """
    if not isinstance(symbol_budget, int) or symbol_budget < 1:
        raise ValueError("symbol_budget must be a positive int")
    for tok in token_counts:
        if not isinstance(tok, str) or not tok:
            raise ValueError("corpus token must be a non-empty string")
        if sentinel in tok:
            raise ValueError("corpus token contains the sentinel byte")

    word_syms = {}
    pair_counts = Counter()
    pair_to_words = defaultdict(set)
    for tok in sorted(token_counts):
        syms = list(tok) + [sentinel]
        word_syms[tok] = syms
        w = token_counts[tok]
        for i in range(len(syms) - 1):
            pair = (syms[i], syms[i + 1])
            pair_counts[pair] += w
            pair_to_words[pair].add(tok)

    initial = sorted({s for syms in word_syms.values() for s in syms})
    symbols = list(initial)
    merges = []
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    while heap and len(symbols) < symbol_budget:
        negc, pair = heapq.heappop(heap)
        count = -negc
        if count <= 0 or pair_counts.get(pair, 0) != count:
            continue  # stale heap entry (lazy deletion)
        left, right = pair
        merged = left + right
        for tok in sorted(pair_to_words.get(pair, ())):
            syms = word_syms[tok]
            if not any(syms[i] == left and syms[i + 1] == right
                       for i in range(len(syms) - 1)):
                pair_to_words[pair].discard(tok)
                continue
            w = token_counts[tok]
            new_syms = []
            i = 0
            while i < len(syms):
                if i < len(syms) - 1 and syms[i] == left and syms[i + 1] == right:
                    new_syms.append(merged)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            for j in range(len(syms) - 1):
                p = (syms[j], syms[j + 1])
                pair_counts[p] -= w
                if pair_counts[p] <= 0:
                    del pair_counts[p]
            for j in range(len(new_syms) - 1):
                p = (new_syms[j], new_syms[j + 1])
                pair_counts[p] += w
                pair_to_words[p].add(tok)
                heapq.heappush(heap, (-pair_counts[p], p))
            word_syms[tok] = new_syms
        pair_counts.pop(pair, None)
        symbols.append(merged)
        merges.append((left, right, merged))
    return symbols, merges


def assemble_vocab(symbols, fmt, gen, vocab_target: int, k_max: int = K_MAX):
    """Specials 0..4 + BPE symbols in learn order + missing role spellings.

    Returns (vocab, roles, appended_role_spellings). Contiguous uint16 IDs;
    special IDs and spellings fixed; role-required spellings guaranteed.
    """
    if not isinstance(vocab_target, int) or not (1 <= vocab_target <= 65536):
        raise ValueError("vocab_target outside uint16 contract")
    vocab = {tok: i for i, tok in enumerate(fmt.SPECIAL_TOKENS)}
    for sym in symbols:
        if sym == SENTINEL:
            continue  # bare sentinel is never emitted by the apply rule
        if sym not in vocab:
            if len(vocab) >= vocab_target:
                break
            vocab[sym] = len(vocab)
    appended = []
    for tok in ROLE_REQUIRED[: 2 + k_max]:
        if tok not in vocab:
            if len(vocab) >= 65536:
                raise ValueError("uint16 vocab exhausted before role append")
            vocab[tok] = len(vocab)
            appended.append(tok)
    fmt._validate_od_vocab(vocab)
    roles = gen.build_option_roles(vocab, k_max)
    return vocab, roles, appended


# ---------------------------------------------------------------------------
# Vocab-self-contained deterministic apply (greedy longest match)
# ---------------------------------------------------------------------------
class SubwordTokenizer:
    """Greedy longest-match apply over token+SENTINEL (see module docstring)."""

    def __init__(self, vocab: dict, sentinel: str = SENTINEL,
                 force_atomic=frozenset(FORCE_ATOMIC)):
        self.vocab = vocab
        self.sentinel = sentinel
        self.unk_id = vocab["[UNK]"]
        self.force_atomic = frozenset(force_atomic)
        self._by_first = defaultdict(list)
        for tok in vocab:
            if tok in SPECIAL_SPELLINGS:
                continue
            self._by_first[tok[0]].append(tok)
        for first in self._by_first:
            self._by_first[first].sort(key=len, reverse=True)
        self._cache = {}

    def encode_token(self, tok: str):
        """Return list of token IDs, or None when the whole token is UNK."""
        if tok in self._cache:
            return self._cache[tok]
        result = self._encode_uncached(tok)
        self._cache[tok] = result
        return result

    def _encode_uncached(self, tok: str):
        vocab = self.vocab
        if tok in self.force_atomic and tok in vocab:
            return [vocab[tok]]
        if len(tok) == 1:
            if tok in vocab:
                return [vocab[tok]]
            variant = tok + self.sentinel
            if variant in vocab:
                return [vocab[variant]]
            return None
        extended = tok + self.sentinel
        n = len(extended)
        ids = []
        i = 0
        # Consume real characters only; the trailing sentinel position needs
        # no consumption (loop stops at n-1). Sentinel-containing candidates
        # must consume through the token end (i + L == n).
        while i < n - 1:
            matched = None
            for cand in self._by_first.get(extended[i], ()):
                L = len(cand)
                if i + L > n or extended[i:i + L] != cand:
                    continue
                if self.sentinel in cand and i + L != n:
                    continue
                matched = cand
                break
            if matched is None:
                return None
            ids.append(vocab[matched])
            i += len(matched)
        return ids

    def encode_text(self, text: str, fmt) -> list:
        """Base-tokenize then encode; one UNK id per unencodable base token."""
        out = []
        for tok in fmt.tokenize(text):
            ids = self.encode_token(tok)
            if ids is None:
                out.append(self.unk_id)
            else:
                out.extend(ids)
        return out


# ---------------------------------------------------------------------------
# extract: reproduce the published external split, fail-closed cross-checks
# ---------------------------------------------------------------------------
def cmd_extract(args) -> int:
    fmt = ac.load_format()
    producer = ac.load_producer()
    db = ac.load_decisionbank()
    validate = ac.make_validator(EXTRACT_SCHEMA_KEYS, EXTRACT_LABELS)

    shard_dir = Path(args.shard_dir)
    shard_report = db.verify_shard_hashes(shard_dir)
    if not shard_report["all_verified"]:
        raise ValueError("DecisionBank shard hash verification failed")

    stream, _license_counts, stats_fn = db.stream_filtered_rows(shard_dir)
    rows = list(stream)
    stats = stats_fn()
    if len(rows) != ac.V2_INPUT_ROWS:
        raise ValueError(f"filtered rows {len(rows)} != pinned {ac.V2_INPUT_ROWS}")

    canonical_rows = producer._canonical_rows_sha256(rows)
    if canonical_rows != ac.V2_CANONICAL_ROWS_SHA256:
        raise ValueError("canonical rows sha mismatch vs v2 manifest pin")

    od_rows = ac.load_pinned_od_rows()
    od_canonical = producer._canonical_rows_sha256(od_rows)
    if od_canonical != ac.V2_OD_REFERENCE_CANONICAL_SHA256:
        raise ValueError("OD reference canonical sha mismatch vs v2 manifest pin")

    v2_path = Path(args.v2_manifest)
    if args.v2_manifest_sha256:
        v2_bytes = ac.verified_bytes(v2_path, args.v2_manifest_sha256, "v2 manifest")
    else:
        v2_bytes = v2_path.read_bytes()
    v2 = json.loads(v2_bytes.decode("utf-8"))

    plan = producer.plan_training_set(rows, od_rows,
                                     source_sha256=ac.V2_SOURCE_SHA256)

    deduped = plan["deduped"]
    members = plan["members"]
    split_of = plan["split_of"]
    split = plan["split"]
    split_member_idx = {s: [i for i in members if split_of[i] == s]
                        for s in SPLITS}
    split_items = {s: [deduped[i]["model_item"] for i in split_member_idx[s]]
                   for s in SPLITS}

    vocab, roles, _base = producer.build_train_vocab(split_items["train"],
                                                     ac.TRAIN_VOCAB_SIZE)
    vocab_sha = ac.vocab_sha256_of(vocab)
    role_image_sha = roles["role_image_sha256"]

    coverage = {}
    for s in SPLITS:
        counts = fmt._counts_from_items(split_items[s])
        coverage[s] = (sum(counts.values()), len(counts))

    code_hashes = producer._code_hashes()
    checks = {
        "shard_hash_cross_check": bool(shard_report["all_verified"]),
        "canonical_rows_cross_check": bool(
            canonical_rows == ac.V2_CANONICAL_ROWS_SHA256
            == v2["canonical_rows_sha256"]),
        "od_reference_cross_check": bool(
            od_canonical == ac.V2_OD_REFERENCE_CANONICAL_SHA256
            == v2["source"]["od_reference_canonical_sha256"]),
        "members_cross_check": bool(
            len(members) == ac.V2_MEMBERS == v2["split"]["members"]),
        "salt_cross_check": bool(
            split["salt"] == ac.V2_SALT_USED == v2["split"]["salt_used"]),
        "split_cross_check": bool(
            dict(split["counts"]) == ac.V2_SPLIT_ROWS
            == v2["split"]["split_rows"]),
        "vocab_rebuild_cross_check": bool(
            vocab_sha == ac.TRAIN_VOCAB_SHA256
            == v2["vocab"]["vocab_sha256"]),
        "role_image_cross_check": bool(
            role_image_sha == ac.TRAIN_ROLE_IMAGE_SHA256
            == v2["vocab"]["role_image_sha256"]),
        "coverage_aggregate_cross_check": bool(
            all(coverage[s] == ac.V2_SPLIT_TOKEN_AGGREGATES[s]
                == (v2["vocab"]["coverage_no_token_strings"][s]["token_occurrences"],
                    v2["vocab"]["coverage_no_token_strings"][s]["unique_tokens"])
                for s in SPLITS)),
        "code_hash_cross_check": bool(code_hashes == v2["code_hashes"]),
    }
    if not all(checks.values()):
        raise ValueError("extraction cross-check failed: "
                         + json.dumps({k: v for k, v in checks.items() if not v}))

    out_dir = Path(args.out_dir)
    ignored = subprocess.run(["git", "check-ignore", "--", str(out_dir)],
                             cwd=str(ac.REPO), capture_output=True, text=True)
    if ignored.returncode != 0:
        raise ValueError(f"out_dir is not git-ignored: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    output_files = {}
    for s in SPLITS:
        path = out_dir / f"{s}_items.jsonl"
        with open(path, "w", encoding="utf-8") as handle:
            for item in split_items[s]:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        data = path.read_bytes()
        output_files[f"{s}_items"] = {
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    result = {
        "probe": "extract",
        "arm": "arm2",
        "stage": "extract",
        "external_train_only": True,
        "od_eval_only": True,
        "shards_verified": len(shard_report["shards"]),
        "input_rows": len(rows),
        "license_filtered_rows": stats["allowed_rows"],
        "canonical_rows_sha256": canonical_rows,
        "od_reference_canonical_sha256": od_canonical,
        "source_sha256": ac.V2_SOURCE_SHA256,
        "members": len(members),
        "salt_used": split["salt"],
        "split_rows": {s: len(split_member_idx[s]) for s in SPLITS},
        "vocab_rebuild_sha256": vocab_sha,
        "role_image_rebuild_sha256": role_image_sha,
        "coverage_aggregates": {
            s: {"token_occurrences": coverage[s][0], "unique_tokens": coverage[s][1]}
            for s in SPLITS},
        "cross_checks": checks,
        "all_checks_pass": True,
        "v2_manifest_sha256": hashlib.sha256(v2_bytes).hexdigest(),
        "output_files": output_files,
    }
    ac.emit_record(result, validate, Path(args.out) if args.out else None)
    print(json.dumps({"all_checks_pass": True, "members": len(members),
                      "split_rows": result["split_rows"],
                      "vocab_rebuild_sha256": vocab_sha,
                      "output_files": output_files}, indent=1))
    return 0


# ---------------------------------------------------------------------------
# train: BPE on extracted TRAIN items only
# ---------------------------------------------------------------------------
def cmd_train(args) -> int:
    fmt = ac.load_format()
    gen = ac.load_gen()
    validate = ac.make_validator(TRAIN_SCHEMA_KEYS, TRAIN_LABELS)

    extract_report = json.loads(Path(args.extract_report).read_text())
    if not extract_report.get("all_checks_pass"):
        raise ValueError("extraction report does not carry all_checks_pass")
    train_file = Path(args.train_items)
    train_sha = ac.sha256_file(train_file)
    pinned = extract_report["output_files"]["train_items"]["sha256"]
    if train_sha != pinned:
        raise ValueError("train items sha mismatch vs extraction report pin")

    items = []
    with open(train_file, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    counts = fmt._counts_from_items(items)
    occ, uniq = sum(counts.values()), len(counts)
    exp_occ, exp_uniq = ac.V2_SPLIT_TOKEN_AGGREGATES["train"]
    if (occ, uniq) != (exp_occ, exp_uniq):
        raise ValueError(f"train corpus aggregates {(occ, uniq)} != pinned "
                         f"{(exp_occ, exp_uniq)}")

    vocab_target = args.vocab_target
    symbol_budget = vocab_target - len(fmt.SPECIAL_TOKENS) - len(ROLE_REQUIRED)
    if symbol_budget < 1:
        raise ValueError("vocab_target too small for specials + role spellings")
    symbols, merges = train_bpe(counts, symbol_budget)
    vocab, roles, appended = assemble_vocab(symbols, fmt, gen, vocab_target)

    out_dir = Path(args.out_dir)
    ignored = subprocess.run(["git", "check-ignore", "--", str(out_dir)],
                             cwd=str(ac.REPO), capture_output=True, text=True)
    if ignored.returncode != 0:
        raise ValueError(f"out_dir is not git-ignored: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    vocab_bytes = ac.canonical_vocab_bytes(vocab)
    vocab_path = out_dir / "vocab.json"
    vocab_path.write_bytes(vocab_bytes)
    merge_seq_sha = hashlib.sha256(
        json.dumps(merges).encode("utf-8")).hexdigest()

    result = {
        "probe": "train",
        "arm": "arm2",
        "stage": "train",
        "external_train_only": True,
        "deterministic": True,
        "sentinel_bound": True,
        "train_items_sha256": train_sha,
        "corpus_token_occurrences": occ,
        "corpus_unique_tokens": uniq,
        "corpus_cross_check": "PASS",
        "vocab_target": vocab_target,
        "symbol_budget": symbol_budget,
        "initial_symbols": len(symbols) - len(merges),
        "merges_learned": len(merges),
        "merge_sequence_sha256": merge_seq_sha,
        "symbols_total": len(symbols),
        "vocab_size": len(vocab),
        "vocab_sha256": hashlib.sha256(vocab_bytes).hexdigest(),
        "role_image_sha256": roles["role_image_sha256"],
        "role_appended_count": len(appended),
        "vocab_file_sha256": ac.sha256_file(vocab_path),
    }
    ac.emit_record(result, validate, Path(args.out) if args.out else None)
    print(json.dumps({"vocab_size": len(vocab),
                      "vocab_sha256": result["vocab_sha256"],
                      "role_image_sha256": result["role_image_sha256"],
                      "merges_learned": len(merges),
                      "vocab_file_sha256": result["vocab_file_sha256"]},
                     indent=1))
    return 0


# ---------------------------------------------------------------------------
# probe: OD eval aggregate deltas vs pinned word-vocab baseline
# ---------------------------------------------------------------------------
def _row_components(fmt, item):
    return {
        "state": fmt.tokenize(fmt.state_text(item["state"])),
        "instructions": fmt.tokenize(str(item["question"]["instructions"])),
        "options": [fmt.tokenize(o["description"])
                    for o in fmt.options(item["question"])],
    }


def analyze_row(fmt, probe_mod, tok, baseline_vocab, item):
    """Per-row aggregate analysis shared by the probe CLI and unit tests.

    Returns a dict of counts/lengths only (no text leaves this function's
    callers' aggregate reductions; tests use synthetic items).
    """
    qtype = item["question"]["type"]
    if qtype not in ("choice", "noul", "score"):
        raise ValueError("unexpected qtype category")
    ok, reason = probe_mod.feasible_subset(item)
    comps = _row_components(fmt, item)
    flat = comps["state"] + comps["instructions"] + [
        t for line in comps["options"] for t in line]

    arm_ids = {}
    arm_unk_tokens = set()
    for t in set(flat):
        ids = tok.encode_token(t)
        arm_ids[t] = ids
        if ids is None:
            arm_unk_tokens.add(t)

    def units(tokens):
        n = 0
        for t in tokens:
            ids = arm_ids[t]
            n += 1 if ids is None else len(ids)
        return n

    base_len = probe_mod.a1_original_len(item)
    arm_len = (1 + units(comps["state"]) + 1 + units(comps["instructions"]) + 1
               + sum(units(line) + 1 for line in comps["options"]) + 1)

    k = len(fmt.options(item["question"]))
    role_guard_ok = True
    try:
        fmt.validate_a1_state_for_option_roles(item)
    except ValueError:
        role_guard_ok = False
    return {
        "qtype": qtype, "feasible": ok, "reason": reason, "flat": flat,
        "arm_ids": arm_ids, "arm_unk_tokens": arm_unk_tokens,
        "base_len": base_len, "arm_len": arm_len, "k": k,
        "role_guard_ok": role_guard_ok,
        "arm_native_feasible": bool(
            arm_len <= ac.EVAL_T and 1 <= k <= K_MAX and role_guard_ok),
    }


def cmd_probe(args) -> int:
    fmt = ac.load_format()
    gen = ac.load_gen()
    probe_mod = ac.load_probe()
    validate = ac.make_validator(PROBE_SCHEMA_KEYS, PROBE_LABELS)

    train_report = json.loads(Path(args.train_report).read_text())
    vocab_path = Path(args.vocab)
    vocab_file_sha = ac.sha256_file(vocab_path)
    if vocab_file_sha != train_report["vocab_file_sha256"]:
        raise ValueError("arm-2 vocab sha mismatch vs train report pin")
    vocab = fmt.load_vocab_json(vocab_path)
    if len(vocab) != train_report["vocab_size"]:
        raise ValueError("arm-2 vocab size mismatch vs train report pin")
    roles = gen.build_option_roles(vocab, K_MAX)
    if roles["role_image_sha256"] != train_report["role_image_sha256"]:
        raise ValueError("arm-2 role image mismatch vs train report pin")

    baseline_vocab = ac.load_pinned_train_vocab(fmt)
    ac.check_pinned_vocab_canonical_form(fmt, baseline_vocab)
    baseline_roles = gen.build_option_roles(baseline_vocab, K_MAX)
    if baseline_roles["role_image_sha256"] != ac.TRAIN_ROLE_IMAGE_SHA256:
        raise ValueError("baseline role image mismatch vs pin")

    tok = SubwordTokenizer(vocab)
    od_rows = ac.load_pinned_od_rows()

    acc = defaultdict(lambda: defaultdict(Counter))
    uniq_seen = defaultdict(lambda: defaultdict(set))
    uniq_unk = defaultdict(lambda: defaultdict(set))
    uniq_base_oov = defaultdict(lambda: defaultdict(set))
    # view -> qtype -> [n, sum_base_len, sum_arm_len, max_base_len, max_arm_len]
    len_sums = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0, 0]))
    over_t = defaultdict(lambda: defaultdict(Counter))
    exclusions = Counter()
    arm_native_feasible = 0
    published_feasible = 0

    for item in od_rows:
        analysis = analyze_row(fmt, probe_mod, tok, baseline_vocab, item)
        qtype = analysis["qtype"]
        ok = analysis["feasible"]
        views = ["full"] + (["feasible"] if ok else [])
        if not ok:
            exclusions[analysis["reason"]] += 1
        else:
            published_feasible += 1
        flat = analysis["flat"]
        arm_ids = analysis["arm_ids"]
        arm_unk_tokens = analysis["arm_unk_tokens"]
        base_len = analysis["base_len"]
        arm_len = analysis["arm_len"]
        if analysis["arm_native_feasible"]:
            arm_native_feasible += 1

        for view in views:
            for q in (qtype, "all"):
                a = acc[view][q]
                a["rows"] += 1
                for t in flat:
                    a["occurrences"] += 1
                    if t not in baseline_vocab:
                        a["baseline_oov_occurrences"] += 1
                        uniq_base_oov[view][q].add(t)
                    if t in arm_unk_tokens:
                        a["unk_occurrences"] += 1
                    else:
                        a["arm_units"] += len(arm_ids[t])
                uniq_seen[view][q].update(flat)
                uniq_unk[view][q].update(arm_unk_tokens)
                L = len_sums[view][q]
                L[0] += 1
                L[1] += base_len
                L[2] += arm_len
                L[3] = max(L[3], base_len)
                L[4] = max(L[4], arm_len)
                if base_len > ac.EVAL_T:
                    over_t[view][q]["baseline"] += 1
                if arm_len > ac.EVAL_T:
                    over_t[view][q]["arm"] += 1

    # baseline control cross-check against published oov probe pins
    cross = defaultdict(dict)
    for (view, q), pin in OOV_PROBE_PINS.items():
        a = acc[view][q]
        u_all = len(uniq_seen[view][q])
        u_oov = len(uniq_base_oov[view][q])
        got = {
            "rows": a["rows"],
            "occurrences": a["occurrences"],
            "oov_occurrences": a["baseline_oov_occurrences"],
            "occurrence_oov": a["baseline_oov_occurrences"] / a["occurrences"],
            "unique_tokens": u_all,
            "oov_unique_tokens": u_oov,
            "unique_oov": u_oov / u_all,
        }
        for key, expected in pin.items():
            if abs(got[key] - expected) > 1e-12:
                raise ValueError(f"baseline control mismatch {view}/{q}/{key}: "
                                 f"{got[key]} != published {expected}")
        cross[view][q] = "PASS"
    if over_t["full"]["all"]["baseline"] != OVER_T1024_FULL_PIN:
        raise ValueError("baseline over-T control mismatch vs oov probe pin")
    cross["full"]["over_t1024"] = "PASS"

    def view_block(view):
        """Emit with measure.py SMALL_CELL suppression (cells <5 unless 0);
        ratios computed from the suppressed cells exactly like the published
        od-readout probes; means/maxima are aggregates over all rows."""
        sc = ac.small_cell
        block = {"rows": {}}
        for q in ("choice", "noul", "score", "all"):
            a = acc[view][q]
            if not a["rows"]:
                continue
            u_all = sc(len(uniq_seen[view][q]))
            u_unk = sc(len(uniq_unk[view][q]))
            u_oov = sc(len(uniq_base_oov[view][q]))
            occ = sc(a["occurrences"])
            unk_occ = sc(a["unk_occurrences"])
            base_oov_occ = sc(a["baseline_oov_occurrences"])
            L = len_sums[view][q]
            n = L[0]
            block["rows"][q] = {
                "rows": sc(a["rows"]),
                "occurrences": occ,
                "unk_occurrences": unk_occ,
                "occurrence_unk": ac.ratio(unk_occ, occ),
                "unique_tokens": u_all,
                "unk_unique_tokens": u_unk,
                "unique_unk": ac.ratio(u_unk, u_all),
                "baseline_oov_occurrences": base_oov_occ,
                "baseline_occurrence_oov": ac.ratio(base_oov_occ, occ),
                "baseline_oov_unique_tokens": u_oov,
                "baseline_unique_oov": ac.ratio(u_oov, u_all),
                "mean_units_per_covered_token": ac.ratio(
                    a["arm_units"], a["occurrences"] - a["unk_occurrences"]),
                "mean_units_per_occurrence": ac.ratio(
                    a["arm_units"] + a["unk_occurrences"], a["occurrences"]),
                "mean_seq_len_baseline": ac.ratio(L[1], n),
                "mean_seq_len_arm": ac.ratio(L[2], n),
                "max_seq_len_baseline": L[3],
                "max_seq_len_arm": L[4],
                "over_t_baseline": sc(over_t[view][q]["baseline"]),
                "over_t_arm": sc(over_t[view][q]["arm"]),
                "seq_len_growth_ratio": ac.ratio(L[2], L[1]),
            }
        return block

    # external val/test sanity under the arm-2 tokenizer (aggregate only)
    extract_report = json.loads(Path(args.extract_report).read_text())
    external = {}
    for s in ("val", "test"):
        path = Path(args.extract_dir) / f"{s}_items.jsonl"
        if ac.sha256_file(path) != extract_report["output_files"][f"{s}_items"]["sha256"]:
            raise ValueError(f"{s} items sha mismatch vs extraction report pin")
        occ = unk = 0
        uniq = set()
        uniq_unk_ext = set()
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                comps = _row_components(fmt, item)
                flat = comps["state"] + comps["instructions"] + [
                    t for line in comps["options"] for t in line]
                for t in flat:
                    occ += 1
                    uniq.add(t)
                    if tok.encode_token(t) is None:
                        unk += 1
                        uniq_unk_ext.add(t)
        external[s] = {
            "occurrences": ac.small_cell(occ),
            "unk_occurrences": ac.small_cell(unk),
            "occurrence_unk_external": ac.ratio(ac.small_cell(unk),
                                                ac.small_cell(occ)),
            "unique_tokens": ac.small_cell(len(uniq)),
            "unk_unique_tokens": ac.small_cell(len(uniq_unk_ext)),
            "unique_unk_external": ac.ratio(ac.small_cell(len(uniq_unk_ext)),
                                            ac.small_cell(len(uniq))),
        }

    result = {
        "probe": "probe",
        "arm": "arm2",
        "stage": "probe",
        "tokenizer_rule": "greedy_longest_match",
        "sentinel_bound": True,
        "external_train_only": True,
        "od_eval_only": True,
        "od_jsonl_sha256": ac.OD_JSONL_SHA256,
        "vocab_sha256": train_report["vocab_sha256"],
        "vocab_size": len(vocab),
        "role_image_sha256": roles["role_image_sha256"],
        "baseline_vocab_sha256": ac.TRAIN_VOCAB_SHA256,
        "baseline_vocab_size": len(baseline_vocab),
        "baseline_role_image_sha256": ac.TRAIN_ROLE_IMAGE_SHA256,
        "eval_max_seq_len": ac.EVAL_T,
        "k_max": K_MAX,
        "train_report_sha256": ac.sha256_file(Path(args.train_report)),
        "extraction_report_sha256": ac.sha256_file(Path(args.extract_report)),
        "vocab_file_sha256": vocab_file_sha,
        "full": view_block("full"),
        "feasible": view_block("feasible"),
        "published_feasible_rows": published_feasible,
        "arm_native_feasible_rows": arm_native_feasible,
        "exclusions": {reason: ac.small_cell(c)
                       for reason, c in sorted(exclusions.items()) if c},
        "cross_checks": {v: dict(qs) for v, qs in cross.items()},
        "baseline_control_cross_check": "PASS",
        "oov_probe_cross_check": "PASS",
        "identity": {
            "baseline": "word_level_baseline",
            "fail_closed": "old_v_rejected",
        },
        "external_val_test": external,
    }
    ac.emit_record(result, validate, Path(args.out) if args.out else None)
    print(json.dumps({
        "full_all_occurrence_unk": result["full"]["rows"]["all"]["occurrence_unk"],
        "full_all_baseline_occurrence_oov":
            result["full"]["rows"]["all"]["baseline_occurrence_oov"],
        "full_all_unique_unk": result["full"]["rows"]["all"]["unique_unk"],
        "full_all_baseline_unique_oov":
            result["full"]["rows"]["all"]["baseline_unique_oov"],
        "seq_len_growth_ratio_full_all":
            result["full"]["rows"]["all"]["seq_len_growth_ratio"],
        "over_t_arm_full_all": result["full"]["rows"]["all"]["over_t_arm"],
        "arm_native_feasible_rows": arm_native_feasible,
    }, indent=1))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract")
    p.add_argument("--shard-dir", default=str(ac.DECISIONBANK_SHARD_DIR))
    p.add_argument("--v2-manifest", default=str(ac.V2_MANIFEST_PATH))
    p.add_argument("--v2-manifest-sha256", default=None)
    p.add_argument("--out-dir", required=True,
                   help="NEW git-ignored directory for split item JSONL")
    p.add_argument("--out", default=None, help="aggregate-only record path")
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser("train")
    p.add_argument("--extract-report", required=True)
    p.add_argument("--train-items", required=True)
    p.add_argument("--vocab-target", type=int, default=ac.TRAIN_VOCAB_SIZE)
    p.add_argument("--out-dir", required=True,
                   help="NEW git-ignored directory for arm-2 vocab.json")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("probe")
    p.add_argument("--train-report", required=True)
    p.add_argument("--extract-report", required=True)
    p.add_argument("--extract-dir", required=True)
    p.add_argument("--vocab", required=True)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_probe)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
