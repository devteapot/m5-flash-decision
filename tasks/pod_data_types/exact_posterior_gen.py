#!/usr/bin/env python3
"""Deterministic exact-posterior synthetic row generator (pod-data-types wave v1).

No network, no LLM, no external API: every row is produced locally from one
seeded numpy Generator with a fixed draw order, so generation is fully
deterministic given (seed, vocab, code).

Latent evidence model (per row), same contract as prepare.py:
  - M options; option k has latent quality z_k ~ U(0,1) (never shown).
  - A attributes per option; observed value x_{k,a} = round(z_k + N(0, sigma), 2)
    stored as integer cents. The quantized value is what appears in the text
    AND what the posterior conditions on (text and target exactly consistent).
  - sigma is printed in the state text.

Targets are exact Bayes posteriors (Simpson quadrature over the truncated
normal posterior of each z_k, reused from prepare.py):
  - choice rows: P(k has the highest z | evidence) over the K option lines,
    optionally restricted to eligible options under a printed deterministic
    exclusion rule ("any option with a value below T is excluded"); excluded
    options get target 0 and the row renormalizes over eligible options.
  - noul rows (K=2, true/false option lines): [P(proposition), 1-P(proposition)]
    where the proposition is "the <name> option has the highest hidden quality"
    or the causal frame "the <name> option causes the best outcome" (identical
    latent semantics: the highest-quality choice causes the best outcome).
  - score rows (K=5 level option lines): posterior mass of z_<name> in five
    printed quality buckets, i.e. truncated-normal CDF differences.

Question formats follow evals/od-adapter/format.py options() exactly:
choice (dict criteria), noul (true/false criteria), score (list criteria).

Fail-closed guards per row: every emitted token must exist in the pinned vocab
(zero OOV), the A1 sequence must fit T1024 without truncation, the pre-SEP
state must pass the option-role guard, K must be within [2, K_MAX], targets
must be finite with row sum 1, and full token-sequence duplicates are resampled.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "evals" / "od-adapter"),
           str(REPO_ROOT / "tasks" / "stage2_scale03")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prepare          # noqa: E402  (posterior math, fmt_cents, phi_cdf)
import format as fmt    # noqa: E402  (A1 layout + guards)

# ---------------------------------------------------------------------------
# Fixed generator constants (deterministic; recorded in the pack manifest)
# ---------------------------------------------------------------------------
SEED = 20261226
N_ROWS = 2272                      # new train rows; 1728 + 2272 = 4000 total
MAX_SEQ_LEN = 1024                 # T1024 (pinned)
K_MAX = 8                          # pinned
COMPONENT = "pod-data-types-exact1"
ROW_ID_PREFIX = "pdt-exact1"

ATTRIBUTES = ("speed", "cost", "durability", "safety", "comfort",
              "power", "efficiency", "rating", "stability", "capacity")
NAMES = ("first", "second", "third", "fourth",
         "fifth", "sixth", "seventh", "eighth")
DOMAINS = ("planning", "purchase", "schedule", "social", "travel", "home",
           "health", "finance", "education", "work", "technology", "community")
FORMATS = ("choice", "noul", "score")
STRUCTURES = {
    "choice": ("multi_factor_decision", "everyday_judgment_pick",
               "side_by_side_comparison", "cause_effect_scenario",
               "intent_classification", "hard_multi_evidence"),
    "noul": ("causal_consequence", "everyday_judgment_pick",
             "multi_factor_decision"),
    "score": ("hard_multi_evidence", "intent_classification",
              "multi_factor_decision"),
}
RULES_TEXT = ("the hidden quality of each option is between 0 and 1 . "
              "attributes equal hidden quality plus independent noise")
CHOICE_INSTR = ("which option has the highest hidden quality ?",
                "choose the option with the highest hidden quality .",
                "which option is the best choice ?")
CHOICE_INSTR_CONSTRAINED = ("which eligible option has the highest hidden quality ?",
                            "choose the eligible option with the highest hidden quality .")
CONSTRAINT_SENTENCE = "any option with a value below {thr} is excluded ."
CONSTRAINT_THRESHOLDS_CENTS = (20, 25, 30, 35, 40)
CONSTRAINT_PROB = 0.45
NOUL_INSTR = "decide whether the statement is true or false ."
SCORE_INSTR = "on a scale from 0 to 4 , rate the hidden quality of the {name} option ."
SCORE_LEVELS = ("below 0.20", "0.20 to 0.40", "0.40 to 0.60",
                "0.60 to 0.80", "0.80 or above")
SCORE_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

# difficulty -> (A range, sigma cents range, close-latent probability)
DIFFICULTY_KNOBS = {
    "easy":   ((2, 3), (5, 20), 0.0),
    "medium": ((3, 4), (15, 35), 0.25),
    "hard":   ((4, 5), (25, 50), 0.50),
}
DIFFICULTY_WEIGHTS = (("easy", 0.15), ("medium", 0.35), ("hard", 0.50))
MAX_ATTEMPTS = 100


def fmt_cents(c: int) -> str:
    """Integer cents -> decimal string (prepare.py contract)."""
    return prepare.fmt_cents(c)


def _draw_difficulty(rng: np.random.Generator) -> str:
    names = [n for n, _ in DIFFICULTY_WEIGHTS]
    probs = np.array([p for _, p in DIFFICULTY_WEIGHTS], dtype=np.float64)
    probs = probs / probs.sum()
    return names[int(rng.choice(len(names), p=probs))]


def _evidence_string(cents: np.ndarray, attrs: list[str]) -> str:
    """Pre-SEP evidence text for noul/score rows (guard-safe phrasing)."""
    parts = []
    for k in range(cents.shape[0]):
        values = " and ".join(f"{attr} {fmt_cents(int(cents[k, a]))}"
                              for a, attr in enumerate(attrs))
        parts.append(f"the {NAMES[k]} option has {values}")
    return " ; ".join(parts)


def _option_text(cents: np.ndarray, attrs: list[str]) -> str:
    return " ".join(f"{attr} {fmt_cents(int(c))}"
                    for attr, c in zip(attrs, cents))


def _noul_proposition(name: str, causal: bool) -> tuple[str, str]:
    if causal:
        return (f"the {name} option causes the best outcome",
                f"the {name} option does not cause the best outcome")
    return (f"the {name} option has the highest hidden quality",
            f"the {name} option does not have the highest hidden quality")


def _truncated_normal_cdf(x, mu, tau):
    """CDF of N(mu, tau^2) truncated to [0, 1] (prepare.py phi_cdf based)."""
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    mu = float(mu)
    tau = float(tau)
    a0 = np.atleast_1d((0.0 - mu) / tau)
    a1 = np.atleast_1d((1.0 - mu) / tau)
    z = prepare.phi_cdf(a1) - prepare.phi_cdf(a0)
    if not np.isfinite(z).all() or (z <= 0).any():
        raise ValueError("degenerate truncation in score posterior")
    return (prepare.phi_cdf((x - mu) / tau) - prepare.phi_cdf(a0)) / z


def _check_text_vocab(texts: list[str], vocab: dict[str, int]) -> None:
    """Fail closed unless every token of every text exists in the vocab."""
    for text in texts:
        for token in fmt.tokenize(text):
            if token not in vocab:
                raise ValueError(f"OOV token {token!r} in text {text!r}")


def generate_rows(n_rows: int, seed: int, vocab: dict[str, int]) -> dict:
    """Generate n_rows deterministic exact-posterior rows.

    Returns a dict with items (A1 item dicts), targets (per-row list of K
    floats), outcomes (per-row int in [0, K)), and aggregate stats.
    """
    rng = np.random.default_rng(seed)
    items: list[dict] = []
    targets: list[list[float]] = []
    outcomes: list[int] = []
    seen_token_seqs: set[tuple[int, ...]] = set()
    resamples = 0
    stats = {
        "formats": {f: 0 for f in FORMATS},
        "difficulties": {d: 0 for d in DIFFICULTY_KNOBS},
        "constrained_choice_rows": 0,
        "causal_noul_rows": 0,
        "k_values": set(),
        "max_len": 0,
        "min_len": MAX_SEQ_LEN,
    }

    # pass 1: draw latents + templates, collect posterior inputs
    pending = []
    for i in range(n_rows):
        fmt_name = FORMATS[i % len(FORMATS)]
        difficulty = _draw_difficulty(rng)
        domain = DOMAINS[i % len(DOMAINS)]
        structures = STRUCTURES[fmt_name]
        structure = structures[(i // len(FORMATS)) % len(structures)]
        (a_min, a_max), (s_min, s_max), close_p = DIFFICULTY_KNOBS[difficulty]

        row = None
        for _attempt in range(MAX_ATTEMPTS):
            m = int(rng.integers(2, 9)) if fmt_name == "choice" else int(rng.integers(2, 5))
            a = int(rng.integers(a_min, a_max + 1))
            sigma_cents = int(rng.integers(s_min, s_max + 1))
            sigma = sigma_cents / 100.0
            attr_idx = rng.choice(len(ATTRIBUTES), size=a, replace=False)
            attrs = [ATTRIBUTES[j] for j in sorted(attr_idx.tolist())]

            if close_p > 0.0 and rng.random() < close_p:
                base = rng.uniform(0.2, 0.8)
                z = np.clip(base + rng.uniform(-0.06, 0.06, size=m), 0.0, 1.0)
            else:
                z = rng.random(m)
            noise = rng.standard_normal((m, a))
            cents = np.rint((z[:, None] + noise * sigma) * 100.0).astype(np.int64)

            constrained = False
            threshold_cents = 0
            eligible = np.ones(m, dtype=bool)
            if fmt_name == "choice" and rng.random() < CONSTRAINT_PROB:
                constrained = True
                threshold_cents = int(rng.choice(CONSTRAINT_THRESHOLDS_CENTS))
                eligible = (cents >= threshold_cents).all(axis=1)
                if not eligible.any():
                    resamples += 1
                    continue  # resample: every option excluded

            mu = cents.sum(axis=1) / (100.0 * a)
            tau = np.full(m, sigma / np.sqrt(a))
            row = {
                "index": i, "format": fmt_name, "difficulty": difficulty,
                "domain": domain, "structure": structure, "m": m, "a": a,
                "attrs": attrs, "sigma_cents": sigma_cents, "cents": cents,
                "mu": mu, "tau": tau, "constrained": constrained,
                "threshold_cents": threshold_cents, "eligible": eligible,
            }
            break
        if row is None:
            raise RuntimeError(f"row {i}: could not draw a feasible row "
                               f"in {MAX_ATTEMPTS} attempts")
        pending.append(row)

    # pass 2: exact posteriors (batched quadrature for choice/noul rows)
    quad_rows = [r for r in pending if r["format"] in ("choice", "noul")]
    if quad_rows:
        n = len(quad_rows)
        mu_arr = np.full((n, K_MAX), 0.5)
        tau_arr = np.ones((n, K_MAX))
        valid = np.zeros((n, K_MAX), dtype=bool)
        for j, r in enumerate(quad_rows):
            m = r["m"]
            mu_arr[j, :m] = r["mu"]
            tau_arr[j, :m] = r["tau"]
            if r["format"] == "choice" and r["constrained"]:
                valid[j, :m] = r["eligible"]
            else:
                valid[j, :m] = True
        quad_target, n_fallback = prepare.compute_targets(mu_arr, tau_arr, valid)
        if n_fallback:
            raise RuntimeError(f"degenerate-truncation fallback fired {n_fallback} times")
        for j, r in enumerate(quad_rows):
            r["quad"] = quad_target[j]

    # pass 3: build items, targets, outcomes in fixed row order
    for r in pending:
        i = r["index"]
        fmt_name = r["format"]
        m, a = r["m"], r["a"]
        attrs, cents = r["attrs"], r["cents"]
        sigma_cents = r["sigma_cents"]
        for _attempt in range(MAX_ATTEMPTS):
            state = {
                "difficulty": r["difficulty"],
                "domain": r["domain"],
                "noise": fmt_cents(sigma_cents),
                "rules": RULES_TEXT,
                "structure": r["structure"],
            }
            if fmt_name == "choice":
                k = m
                if r["constrained"]:
                    thr = fmt_cents(r["threshold_cents"])
                    instr = (CHOICE_INSTR_CONSTRAINED[i % len(CHOICE_INSTR_CONSTRAINED)]
                             + " " + CONSTRAINT_SENTENCE.format(thr=thr))
                else:
                    instr = CHOICE_INSTR[i % len(CHOICE_INSTR)]
                criteria = {str(kk + 1): _option_text(cents[kk], attrs)
                            for kk in range(m)}
                question = {"type": "choice", "instructions": instr,
                            "criteria": criteria}
                target = [float(x) for x in r["quad"][:m]]
            elif fmt_name == "noul":
                k = 2
                ref = int(rng.integers(0, m))
                causal = r["structure"] == "causal_consequence"
                prop_true, prop_false = _noul_proposition(NAMES[ref], causal)
                state["evidence"] = _evidence_string(cents, attrs)
                question = {"type": "noul", "instructions": NOUL_INSTR,
                            "criteria": {"true": prop_true, "false": prop_false}}
                p = float(r["quad"][ref])
                target = [p, 1.0 - p]
            else:  # score
                k = len(SCORE_LEVELS)
                ref = int(rng.integers(0, m))
                state["evidence"] = _evidence_string(cents, attrs)
                instr = SCORE_INSTR.format(name=NAMES[ref])
                question = {"type": "score", "instructions": instr,
                            "criteria": list(SCORE_LEVELS)}
                mu_r, tau_r = float(r["mu"][ref]), float(r["tau"][ref])
                try:
                    cdf = _truncated_normal_cdf(np.array(SCORE_EDGES), mu_r, tau_r)
                except ValueError:
                    resamples += 1
                    continue  # resample degenerate truncation
                mass = np.diff(cdf)
                if not np.isfinite(mass).all() or (mass < 0).any() or mass.sum() <= 0:
                    resamples += 1
                    continue
                mass = mass / mass.sum()
                target = [float(x) for x in mass]

            item = {
                "id": f"{ROW_ID_PREFIX}-{i:06d}",
                "state": state,
                "question": question,
                "labels": [opt["id"] for opt in fmt.options(question)],
                "expected": None,
            }
            item["expected"] = item["labels"][int(np.argmax(target))]
            texts = [fmt.state_text(state), str(question["instructions"])]
            texts.extend(opt["description"] for opt in fmt.options(question))
            try:
                _check_text_vocab(texts, vocab)
                fmt.validate_a1_state_for_option_roles(item, k_max=K_MAX)
                ids, valid_len, _stats = fmt.format_a1_tokens_stats(
                    item, vocab, MAX_SEQ_LEN, truncate_state=False)
            except ValueError:
                resamples += 1
                continue  # resample (OOV / guard / overflow)
            if any(t == fmt.UNK_ID for t in ids[:valid_len]):
                resamples += 1
                continue
            key = tuple(int(t) for t in ids[:valid_len])
            if key in seen_token_seqs:
                resamples += 1
                continue  # resample exact duplicate
            seen_token_seqs.add(key)

            total = float(sum(target))
            if not np.isfinite(target).all() or total <= 0:
                resamples += 1
                continue
            target = [x / total for x in target]
            if not (2 <= k <= K_MAX) or len(target) != k:
                raise RuntimeError(f"row {i}: bad K/target width")
            u = float(rng.random())
            cum = np.cumsum(np.array(target + [0.0] * (K_MAX - k)))
            outcome = int(min((cum < u).sum(), k - 1))

            items.append(item)
            targets.append(target)
            outcomes.append(outcome)
            stats["formats"][fmt_name] += 1
            stats["difficulties"][r["difficulty"]] += 1
            stats["constrained_choice_rows"] += int(r["constrained"])
            stats["causal_noul_rows"] += int(
                fmt_name == "noul" and r["structure"] == "causal_consequence")
            stats["k_values"].add(k)
            stats["max_len"] = max(stats["max_len"], valid_len)
            stats["min_len"] = min(stats["min_len"], valid_len)
            break
        else:
            raise RuntimeError(f"row {i}: could not emit a valid row "
                               f"in {MAX_ATTEMPTS} attempts")

    stats["k_values"] = sorted(stats["k_values"])
    stats["rows"] = len(items)
    stats["resampled_draws"] = resamples
    return {"items": items, "targets": targets, "outcomes": outcomes,
            "stats": stats, "seed": seed, "component": COMPONENT}


def generator_identity() -> dict:
    """Aggregate identity of this generator module (no row content)."""
    code = Path(__file__).read_bytes()
    return {
        "component": COMPONENT,
        "code_sha256": hashlib.sha256(code).hexdigest(),
        "code_bytes": len(code),
        "seed": SEED,
        "n_rows": N_ROWS,
        "max_seq_len": MAX_SEQ_LEN,
        "k_max": K_MAX,
        "deterministic": True,
        "external_api_llm_network": False,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=N_ROWS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=None,
                        help="optional directory for items.jsonl inspection copy")
    args = parser.parse_args(argv)
    vocab = fmt.load_vocab_json(args.vocab)
    result = generate_rows(args.rows, args.seed, vocab)
    summary = {
        "status": "PASS",
        "rows": result["stats"]["rows"],
        "formats": result["stats"]["formats"],
        "difficulties": result["stats"]["difficulties"],
        "constrained_choice_rows": result["stats"]["constrained_choice_rows"],
        "causal_noul_rows": result["stats"]["causal_noul_rows"],
        "k_values": result["stats"]["k_values"],
        "len_range": [result["stats"]["min_len"], result["stats"]["max_len"]],
        "identity": generator_identity(),
    }
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "items.jsonl", "w", encoding="utf-8") as handle:
            for item, target, outcome in zip(result["items"], result["targets"],
                                             result["outcomes"]):
                handle.write(json.dumps({
                    "item": item, "target": target, "outcome": outcome,
                }, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
