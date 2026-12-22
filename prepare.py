#!/usr/bin/env python3
"""
prepare.py — synthetic exact-posterior decision-task generator.

FULL REWRITE for the Jev-style pivot. Interface contract:
docs/implementation-spec.md section 1 (dataset format). Rationale:
docs/pivot-jev-style.md. Owned by impl-data (prepare.py + data/ + vocab.json).

Generative process per example
------------------------------
- K options, K ~ Uniform{2..K_MAX}, K_MAX = 8.
- Latent quality z_k ~ Uniform(0,1) per option (never shown to the model).
- A attributes per option, A ~ Uniform{2..4} (same A and same attribute names
  for every option within an example; attribute names sampled from a pool).
- Noise level sigma ~ Uniform{0.05, 0.06, ..., 0.50} per example (0.01 steps).
  sigma is printed in the state text, so it is logged per example and is
  observable by the model.
- Observed attribute value x_{k,a} = round(z_k + Normal(0, sigma), 2).
  Observations are quantized to integer cents; the quantized value is what
  appears in the text AND what the posterior conditions on (text and target
  are exactly consistent).

Target distribution (calibrated ground truth)
---------------------------------------------
Exact Bayes posterior over "which option has the highest latent z":
  p(z_k | x_k) = Normal(mu_k = mean_a x_{k,a}, tau^2 = sigma^2 / A)
                 truncated to [0, 1]          (conjugate normal update)
  P(k best) = integral_0^1 f_k(z) * prod_{j!=k} F_j(z) dz
where f_k / F_j are the truncated-normal pdf / cdf. Computed by Simpson
quadrature on a uniform grid of QUAD_G intervals (batched, vectorized
numpy). The standard normal CDF is evaluated by linear interpolation on a
uniform table over [-16, 16] with h = 1e-5 (max abs error ~3e-12; clamped
outside, which only affects >=16-sigma events that cannot occur under this
generator; a degenerate-truncation fallback guards them anyway).
Verified against an independent adaptive-Simpson reference using math.erfc
(agreement ~1e-12) and against Monte Carlo sampling of the posteriors.

Also stored per example: the hard label (argmax of the target row —
derivable from train_target.bin, not stored separately) and one seeded
categorical draw from the target posterior (outcome) for ECE-style metrics.

Files written to data/ (per split prefix in {train, val, cal})
--------------------------------------------------------------
  vocab.json             token -> id (word-level tokenizer: lowercase,
                         punctuation split; special tokens included)
  {p}_tokens.bin         uint16 little-endian, flat [N * MAX_SEQ_LEN]
  {p}_len.bin            int32 LE [N] — valid sequence length; [DECIDE] is
                         the last valid token (decide position = len - 1)
  {p}_target.bin         float32 LE [N * K_MAX] row-major; zero-padded
                         beyond the example's K; rows sum to 1 over the
                         first K entries
  {p}_k.bin              int32 LE [N] — K per example
  {p}_outcome.bin        int32 LE [N] — one seeded draw from the target
                         posterior, value in [0, K)
  meta.json              vocab_size, max_seq_len, k_max, split sizes,
                         special token ids, sigma/A ranges, seeds, layout

Token layout per example (single sequence, MAX_SEQ_LEN = 256):
  [CLS] state_tokens [SEP] question_tokens [SEP]
  opt1_tokens [SEP] opt2_tokens [SEP] ... optK_tokens [SEP]
  [DECIDE] [PAD]*
The [DECIDE] position is the readout position. Option names are
"option 1" .. "option K" (two tokens each: "option", "<k>").

Splits: train 50,000 (seed 42), val 5,000 (seed 123), cal 5,000 (seed 456,
for temperature scaling / conformal). All randomness (parameters, template
choices, outcome draws) comes from one numpy Generator per split seeded with
the split seed, drawn in a fixed order — generation is fully deterministic.

Usage: python3 prepare.py   (no args; writes data/, prints split sizes and
a sample example)
"""

import json
import math
import os
import re
import time

import numpy as np

# ---------------------------------------------------------------------------
# Fixed constants (interface contract: docs/implementation-spec.md section 1)
# ---------------------------------------------------------------------------
# Probe override: M5_MAX_SEQ_LEN env var; default 256 preserves the contract.
MAX_SEQ_LEN = int(os.environ.get("M5_MAX_SEQ_LEN", "256"))
# Probe override: M5_TARGET_LEN pads each example's valid length up to this
# many tokens (filler inserted BEFORE [DECIDE], which stays the last valid
# token per the decide_position contract) so long-seq probes actually
# exercise T. Filler words outside the fixed vocab enumeration map to [UNK];
# build_vocab() is enumeration-based, so the vocab is unchanged.
TARGET_LEN = int(os.environ.get("M5_TARGET_LEN", "0"))
FILLER_TEXT = "additional supporting context for the decision analysis"
K_MIN, K_MAX = 2, 8
A_MIN, A_MAX = 2, 4
SIGMA_MIN_CENTS, SIGMA_MAX_CENTS = 5, 50     # sigma in [0.05, 0.50], 0.01 steps
NUM_TRAIN = int(os.environ.get("M5_NUM_TRAIN", "50000"))
NUM_VAL = int(os.environ.get("M5_NUM_VAL", "5000"))
NUM_CAL = int(os.environ.get("M5_NUM_CAL", "5000"))
SEED_TRAIN, SEED_VAL, SEED_CAL = 42, 123, 456
QUAD_G = 4096                                # Simpson intervals on [0, 1]
BATCH = 64                                   # examples per quadrature batch

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# Special tokens; ids fixed and recorded in meta.json.
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"]
PAD_ID, UNK_ID, CLS_ID, SEP_ID, DECIDE_ID = range(5)

ATTRIBUTES = ["speed", "reliability", "cost", "durability", "safety", "comfort",
              "power", "efficiency", "rating", "stability", "capacity", "precision"]
OPENERS = ["decision task .", "final assessment .", "choose one ."]
CORE_TEMPLATE = ("each option has a hidden quality between 0 and 1 . "
                 "attributes equal that quality plus independent gaussian noise "
                 "with std {sigma} . measurements :")
QUESTIONS = ["which option has the highest hidden quality ?",
             "which option is the best choice ?",
             "select the option with the highest quality ."]

TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def tokenize(text):
    """Word-level tokenizer: lowercase, punctuation split into single chars."""
    return TOKEN_RE.findall(text.lower())


def fmt_cents(c):
    """Integer cents -> decimal string: -13 -> '-0.13', 72 -> '0.72', 107 -> '1.07'."""
    c = int(c)
    sign = "-" if c < 0 else ""
    a = abs(c)
    return f"{sign}{a // 100}.{a % 100:02d}"


# ---------------------------------------------------------------------------
# Vocabulary (built deterministically from all template components)
# ---------------------------------------------------------------------------
def build_vocab():
    toks = set()
    for s in OPENERS + QUESTIONS:
        toks.update(tokenize(s))
    toks.update(tokenize(CORE_TEMPLATE.format(sigma=fmt_cents(23))))
    toks.update(tokenize("option 1 : speed 0.72 reliability 0.41"))  # option-line shape
    toks.update(ATTRIBUTES)
    for c in range(-999, 1000):        # any observation value in [-9.99, 9.99]
        toks.update(tokenize(fmt_cents(c)))
    for c in range(SIGMA_MIN_CENTS, SIGMA_MAX_CENTS + 1):
        toks.update(tokenize(fmt_cents(c)))
    for i in range(1, K_MAX + 1):
        toks.update(tokenize(str(i)))
    vocab = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
    for t in sorted(toks):
        if t not in vocab:
            vocab[t] = len(vocab)
    return vocab


# ---------------------------------------------------------------------------
# Standard normal CDF: uniform table + linear interpolation (no scipy available)
# ---------------------------------------------------------------------------
_PHI_X0, _PHI_X1, _PHI_H = -16.0, 16.0, 1e-5
_PHI_TAB = None


def _phi_table():
    global _PHI_TAB
    if _PHI_TAB is None:
        n = int(round((_PHI_X1 - _PHI_X0) / _PHI_H)) + 1
        xs = _PHI_X0 + _PHI_H * np.arange(n)
        phis = np.exp(-0.5 * xs * xs) / math.sqrt(2.0 * math.pi)
        d = 0.5 * (phis[:-1] + phis[1:]) * _PHI_H
        # blocked pairwise cumsum to limit float64 accumulation error
        orig = len(d)
        blk = 4096
        nb = (orig + blk - 1) // blk
        if nb * blk > orig:
            d = np.concatenate([d, np.zeros(nb * blk - orig)])
        within = np.cumsum(d.reshape(nb, blk), axis=1)
        offsets = np.concatenate([[0.0], np.cumsum(within[:, -1])[:-1]])
        flat = (within + offsets[:, None]).ravel()[:orig]
        tab = np.empty(n)
        tab[0] = 0.5 * math.erfc(-_PHI_X0 / math.sqrt(2.0))   # exact Phi(-16)
        tab[1:] = tab[0] + flat
        _PHI_TAB = tab
    return _PHI_TAB


def phi_cdf(x):
    """Vectorized standard normal CDF. Linear interpolation on a uniform table
    over [-16, 16] (h = 1e-5, max abs error ~3e-12 inside); clamped outside
    (only affects >=16-sigma arguments, impossible under this generator)."""
    tab = _phi_table()
    n = len(tab)
    u = (np.asarray(x, dtype=np.float64) - _PHI_X0) * (1.0 / _PHI_H)
    np.clip(u, 0.0, n - 1.0, out=u)
    idx = u.astype(np.int64)
    np.clip(idx, 0, n - 2, out=idx)
    frac = u - idx
    return tab[idx] * (1.0 - frac) + tab[idx + 1] * frac


# ---------------------------------------------------------------------------
# Exact Bayes posterior over "which option has the highest latent z"
# ---------------------------------------------------------------------------
def compute_targets(mu, tau, valid, G=QUAD_G, batch=BATCH):
    """Batched Simpson quadrature of P(k best) = ∫ f_k ∏_{j≠k} F_j dz on [0,1].

    mu, tau : [N, K_MAX] float64 — mean / std of each option's truncated-normal
              posterior p(z_k | observations) on [0, 1] (tau = sigma / sqrt(A)).
    valid   : [N, K_MAX] bool — True for k < K (padded entries ignored).
    Returns (target [N, K_MAX] float64, n_fallback); rows sum to 1 over valid.
    """
    _phi_table()
    N, K = mu.shape
    target = np.zeros((N, K))
    n_fallback = 0
    z = np.linspace(0.0, 1.0, G + 1)
    w = np.ones(G + 1)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    w *= (1.0 / G) / 3.0                       # Simpson weights, h = 1/G
    sqrt2pi = math.sqrt(2.0 * math.pi)
    for s in range(0, N, batch):
        e = min(s + batch, N)
        m = mu[s:e].copy()
        t = tau[s:e].copy()
        v = valid[s:e]
        a0 = (0.0 - m) / t
        a1 = (1.0 - m) / t
        Z = phi_cdf(a1) - phi_cdf(a0)
        # degenerate-truncation guard (>=16-sigma events; cannot occur under
        # this generator): collapse to clipped mu with floored tau
        bad = v & ((Z <= 0.0) | ~np.isfinite(Z))
        nb = int(bad.sum())
        if nb:
            n_fallback += nb
            m = np.where(bad, np.clip(m, 0.0, 1.0), m)
            t = np.where(bad, np.maximum(t, 0.02), t)
            a0 = (0.0 - m) / t
            a1 = (1.0 - m) / t
        Phi0 = phi_cdf(a0)
        Z = phi_cdf(a1) - Phi0
        Zs = np.where(v & (Z > 0.0), Z, 1.0)
        g = z[None, None, :] - m[:, :, None]
        g /= t[:, :, None]                     # g = (z - mu) / tau
        Phi_t = phi_cdf(g)
        np.square(g, out=g)
        g *= -0.5
        np.exp(g, out=g)
        g /= sqrt2pi                           # g = phi((z - mu) / tau)
        Phi_t -= Phi0[:, :, None]
        Phi_t /= Zs[:, :, None]                # Phi_t = F_j(z) on the grid
        g /= t[:, :, None] * Zs[:, :, None]     # g = f_k(z) on the grid
        np.copyto(Phi_t, 1.0, where=~v[:, :, None])   # padded options: F = 1
        np.copyto(g, 0.0, where=~v[:, :, None])       # padded options: f = 0
        prefix = np.cumprod(Phi_t, axis=1)
        suffix = np.cumprod(Phi_t[:, ::-1, :], axis=1)[:, ::-1, :]
        g[:, 1:, :] *= prefix[:, :-1, :]       # *= prod_{j<k} F_j
        g[:, :-1, :] *= suffix[:, 1:, :]       # *= prod_{j>k} F_j
        integral = np.einsum('bkg,g->bk', g, w)
        integral = np.where(v, integral, 0.0)
        rowsum = integral.sum(axis=1, keepdims=True)
        if (rowsum <= 0.0).any():
            raise RuntimeError("posterior row sum <= 0")
        target[s:e] = integral / rowsum
    if not np.isfinite(target).all():
        raise RuntimeError("non-finite target values")
    return target, n_fallback


# ---------------------------------------------------------------------------
# Split generation
# ---------------------------------------------------------------------------
def generate_split(name, n, seed, vocab):
    """Generate one split; write its binary files; return (stats, sample)."""
    rng = np.random.default_rng(seed)
    # fixed draw order -> fully deterministic given the seed
    K = rng.integers(K_MIN, K_MAX + 1, n)
    A = rng.integers(A_MIN, A_MAX + 1, n)
    sig_c = rng.integers(SIGMA_MIN_CENTS, SIGMA_MAX_CENTS + 1, n)
    z_latent = rng.random((n, K_MAX))
    noise = rng.standard_normal((n, K_MAX, A_MAX))
    opener_idx = rng.integers(0, len(OPENERS), n)
    question_idx = rng.integers(0, len(QUESTIONS), n)
    attr_order = rng.random((n, len(ATTRIBUTES))).argsort(axis=1, kind="stable")
    u_outcome = rng.random(n)

    sigma = sig_c / 100.0
    valid = np.arange(K_MAX)[None, :] < K[:, None]                  # [n, K_MAX]
    a_valid = np.arange(A_MAX)[None, None, :] < A[:, None, None]    # [n, 1, A_MAX]
    obs = z_latent[:, :, None] + noise * sigma[:, None, None]
    cents = np.rint(obs * 100.0).astype(np.int64)                   # [n, K_MAX, A_MAX]
    cents = np.where(a_valid & valid[:, :, None], cents, 0)
    mu = cents.sum(axis=2) / (100.0 * A[:, None])                   # [n, K_MAX]
    tau = np.broadcast_to(sigma[:, None] / np.sqrt(A[:, None]), (n, K_MAX)).copy()
    mu = np.where(valid, mu, 0.5)
    tau = np.where(valid, tau, 1.0)

    t0 = time.time()
    target, n_fallback = compute_targets(mu, tau, valid)
    t_quad = time.time() - t0

    # one seeded categorical draw from the target posterior (ECE metrics)
    cum = target.cumsum(axis=1)
    outcome = (cum < u_outcome[:, None]).sum(axis=1)
    outcome = np.minimum(outcome, K - 1).astype(np.int32)

    # ---- text + tokenization ----
    id_of = vocab.get
    name_ids = {k: [id_of("option"), id_of(str(k))] for k in range(1, K_MAX + 1)}
    tokens = np.full((n, MAX_SEQ_LEN), PAD_ID, dtype=np.uint16)
    lens = np.zeros(n, dtype=np.int32)
    unk = 0
    sample = None
    for i in range(n):
        k = int(K[i])
        a = int(A[i])
        attrs = [ATTRIBUTES[j] for j in attr_order[i, :a]]
        lines = []
        for kk in range(k):
            vals = " ".join(f"{attr} {fmt_cents(cents[i, kk, aa])}"
                            for aa, attr in enumerate(attrs))
            lines.append(f"option {kk + 1} : {vals}")
        state = (f"{OPENERS[opener_idx[i]]} "
                 f"{CORE_TEMPLATE.format(sigma=fmt_cents(sig_c[i]))} "
                 f"{' '.join(lines)}")
        question = QUESTIONS[question_idx[i]]
        seq = [CLS_ID]
        for tok in tokenize(state):
            tid = id_of(tok)
            if tid is None:
                tid = UNK_ID
                unk += 1
            seq.append(tid)
        seq.append(SEP_ID)
        for tok in tokenize(question):
            tid = id_of(tok)
            if tid is None:
                tid = UNK_ID
                unk += 1
            seq.append(tid)
        seq.append(SEP_ID)
        for kk in range(1, k + 1):
            seq.extend(name_ids[kk])
            seq.append(SEP_ID)
        seq.append(DECIDE_ID)
        if TARGET_LEN and len(seq) < TARGET_LEN:
            # probe-only padding before [DECIDE] (stays last valid token)
            fill = TARGET_LEN - len(seq)
            ftoks = []
            for t in tokenize(FILLER_TEXT):
                tid = id_of(t)
                ftoks.append(UNK_ID if tid is None else tid)
            seq = seq[:-1] + (ftoks * (fill // len(ftoks) + 1))[:fill] + seq[-1:]
        if len(seq) > MAX_SEQ_LEN:
            raise RuntimeError(f"example {i} exceeds MAX_SEQ_LEN: {len(seq)}")
        lens[i] = len(seq)
        tokens[i, :len(seq)] = seq
        if i == 0:
            sample = {
                "state": state, "question": question,
                "options": [f"option {kk + 1}" for kk in range(k)],
                "K": k, "A": a, "sigma": float(sigma[i]),
                "len": len(seq), "tokens": seq,
                "target": target[i, :k].tolist(),
                "argmax": int(np.argmax(target[i, :k])),
                "outcome": int(outcome[i]),
            }
    if unk:
        raise RuntimeError(f"{unk} tokens mapped to [UNK] — vocab incomplete")

    # ---- write files ----
    os.makedirs(DATA_DIR, exist_ok=True)
    tokens.astype("<u2").tofile(os.path.join(DATA_DIR, f"{name}_tokens.bin"))
    lens.astype("<i4").tofile(os.path.join(DATA_DIR, f"{name}_len.bin"))
    target.astype("<f4").tofile(os.path.join(DATA_DIR, f"{name}_target.bin"))
    K.astype("<i4").tofile(os.path.join(DATA_DIR, f"{name}_k.bin"))
    outcome.astype("<i4").tofile(os.path.join(DATA_DIR, f"{name}_outcome.bin"))

    rowsum_err = float(np.abs(target.sum(axis=1) - 1.0).max())
    stats = {
        "name": name, "n": n, "seed": seed,
        "avg_len": float(lens.mean()), "max_len": int(lens.max()),
        "avg_k": float(K.mean()), "n_fallback": n_fallback,
        "rowsum_err": rowsum_err, "quad_seconds": t_quad,
    }
    return stats, sample


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    os.makedirs(DATA_DIR, exist_ok=True)
    vocab = build_vocab()
    print(f"vocab size: {len(vocab)} (specials: {SPECIAL_TOKENS})")
    print(f"max seq len: {MAX_SEQ_LEN}, K_MAX: {K_MAX}, "
          f"A in [{A_MIN},{A_MAX}], sigma in [0.05,0.50], quadrature G={QUAD_G}")
    print()

    splits = [("train", NUM_TRAIN, SEED_TRAIN),
              ("val", NUM_VAL, SEED_VAL),
              ("cal", NUM_CAL, SEED_CAL)]
    all_stats = []
    sample = None
    for name, n, seed in splits:
        print(f"generating {name}: {n} examples (seed {seed}) ...")
        stats, s = generate_split(name, n, seed, vocab)
        all_stats.append(stats)
        if name == "train":
            sample = s
        print(f"  {name}: n={stats['n']} avg_len={stats['avg_len']:.1f} "
              f"max_len={stats['max_len']} avg_K={stats['avg_k']:.2f} "
              f"fallbacks={stats['n_fallback']} "
              f"rowsum_err={stats['rowsum_err']:.2e} "
              f"({stats['quad_seconds']:.1f}s quadrature)")

    with open(os.path.join(DATA_DIR, "vocab.json"), "w") as f:
        json.dump(vocab, f)

    meta = {
        "generator": "prepare.py — synthetic exact-posterior decision task "
                     "(docs/implementation-spec.md section 1)",
        "vocab_size": len(vocab),
        "max_seq_len": MAX_SEQ_LEN,
        "k_max": K_MAX,
        "num_train": NUM_TRAIN,
        "num_val": NUM_VAL,
        "num_cal": NUM_CAL,
        "pad_token": PAD_ID,
        "unk_token": UNK_ID,
        "cls_token": CLS_ID,
        "sep_token": SEP_ID,
        "decide_token": DECIDE_ID,
        "sigma_min": SIGMA_MIN_CENTS / 100.0,
        "sigma_max": SIGMA_MAX_CENTS / 100.0,
        "a_min": A_MIN,
        "a_max": A_MAX,
        "seed_train": SEED_TRAIN,
        "seed_val": SEED_VAL,
        "seed_cal": SEED_CAL,
        "token_layout": "[CLS] state [SEP] question [SEP] (option_name [SEP])* "
                        "[DECIDE] [PAD]*",
        "decide_position": "len - 1 (the [DECIDE] token is the last valid token)",
        "option_names": "option 1 .. option K (tokens: 'option', '<k>')",
        "hard_label": "argmax of the target row (derivable from {split}_target.bin; "
                      "not stored separately)",
        "sigma_in_text": "sigma is printed in the state text (logged per example)",
        "files": {
            "{split}_tokens.bin": "uint16 LE, flat [N * max_seq_len]",
            "{split}_len.bin": "int32 LE [N], valid length incl. [DECIDE]",
            "{split}_target.bin": "float32 LE [N * k_max] row-major, zero-padded "
                                  "beyond K, rows sum to 1 over first K",
            "{split}_k.bin": "int32 LE [N]",
            "{split}_outcome.bin": "int32 LE [N], one seeded draw from the target "
                                   "posterior, in [0, K)",
            "vocab.json": "token -> id",
        },
        "splits": ["train", "val", "cal"],
        "posterior": "exact Bayes: p(z_k|x) = Normal(mean(x_k), sigma^2/A) "
                     "truncated to [0,1]; P(k best) = ∫ f_k ∏_{j≠k} F_j dz by "
                     f"Simpson quadrature (G={QUAD_G})",
    }
    with open(os.path.join(DATA_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print()
    print("--- sample train example ---")
    print(f"state:    {sample['state']}")
    print(f"question: {sample['question']}")
    print(f"options:  {' | '.join(sample['options'])}")
    print(f"K={sample['K']} A={sample['A']} sigma={sample['sigma']:.2f} "
          f"len={sample['len']}")
    print(f"tokens:   {sample['tokens']}")
    tgt = " ".join(f"{v:.4f}" for v in sample["target"])
    print(f"target:   [{tgt}]  argmax={sample['argmax']} "
          f"outcome={sample['outcome']}")
    print()
    print(f"done in {time.time() - t0:.1f}s. data written to {DATA_DIR}")


if __name__ == "__main__":
    main()
