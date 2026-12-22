#!/usr/bin/env python3
"""
tasks/phase1/gen.py — phase-1 harder exact-posterior decision-task generator.

Additive next-stage benchmark for pod-data (seats/pod-data.md). Does NOT touch
prepare.py or data/. Candidate stage: training use needs lead approval.

Why: the phase-0 synthetic proxy is ~91% saturated (program.md). Phase 1 keeps
exact Bayes targets but adds the decision phenomena the toy lacks:
  1. heterogeneous attribute reliabilities (per-attribute sigma, printed)
  2. missing evidence ("unknown" entries; exact marginalization)
  3. declared-uninformative distractor attributes (must be ignored)
  4. correlated option clusters (shared latent factor; real IIA violations
     and decoy effects, so listwise option encoding actually matters)

Generative process (all linear-Gaussian, every parameter printed in text):
  f ~ N(0,1) global factor; e_k ~ N(0,1) iid.
  z_k = a_k f + b_k e_k with a_k = sqrt(rho) for cluster members else 0,
  b_k = sqrt(1 - a_k^2)          => z_k ~ N(0,1) marginally.
  informative observation x_{k,a} = z_k + sigma_a n, n ~ N(0,1), sigma_a printed.
  missing entries are unobserved (printed "unknown").
  distractor attribute d: x_{k,d} = sigma_d n (pure noise), declared
  uninformative in the state text.
  observations are quantized to integer cents; the quantized value is what
  appears in the text AND what the posterior conditions on (same convention
  as prepare.py).

Exact target: P(k best | x), "best" = highest latent z_k.
  f | x ~ N(m_f, s_f^2)                          (Gaussian conditioning)
  z_k | f, x ~ N(alpha_k f + beta_k, s_k^2)      (conjugate update; independent
                                                   across k given f)
  P(k best | x) = ∫ N(f; m_f, s_f^2) ∫ N(z; m_k(f), s_k^2)
                  ∏_{j≠k} Φ((z - m_j(f))/s_j) dz df
  nested Simpson quadrature: f grid on m_f ± H_F s_f with G_F intervals;
  per-example z grid with h <= s_min / H_RES (adaptive interval count).
  Verified in test_phase1.py against a high-resolution reference (< 1e-5)
  and Monte Carlo sampling of the exact posterior (< 2e-2 at 100k draws).

Output format: identical binary schema to prepare.py / docs/implementation-
spec.md section 1 (uint16 LE tokens, int32 LE len/k/outcome, float32 LE target
[N*K_MAX] zero-padded beyond K, vocab.json, meta.json) so the existing trainer
can consume this directory unchanged. New vocab and templates; generated K in
[2, K_GEN_MAX], target rows padded to K_MAX = 8.

Usage:
  python3 tasks/phase1/gen.py                     # full splits into tasks/phase1/data/
  python3 tasks/phase1/gen.py --train 64 --val 16 --cal 16 --out /tmp/p1smoke
  ablation flags: --no-clusters --no-missing --no-distractors --no-hetero
"""

import argparse
import json
import math
import os
import re
import time

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_SEQ_LEN = 256
K_MIN, K_GEN_MAX = 2, 6          # generated K range
K_MAX = 8                        # target-file padding (interface compatibility)
A_MIN, A_MAX = 2, 3              # informative attributes per example
SIGMA_MIN_CENTS, SIGMA_MAX_CENTS = 5, 50     # per-attribute noise std in [0.05, 0.50]
RHO_MIN_CENTS, RHO_MAX_CENTS = 30, 90        # cluster coupling rho in [0.30, 0.90]
MISS_MIN_CENTS, MISS_MAX_CENTS = 5, 30       # per-entry missing rate in [0.05, 0.30]
P_CLUSTER = 0.5                  # P(example has a correlated cluster)
P_DISTRACTOR = 0.5               # P(example has a distractor attribute)
CLUSTER_MAX = 4                  # max cluster size
NUM_TRAIN, NUM_VAL, NUM_CAL = 12000, 2000, 2000
SEED_TRAIN, SEED_VAL, SEED_CAL = 42, 123, 456

G_F = 128                        # Simpson intervals on the f grid
H_F = 10.0                       # f grid half-width in units of s_f
H_Z = 8.0                        # z grid half-width beyond mean range, in units of s_k
H_RES = 12.0                     # z grid resolution: h <= s_min / H_RES
G_Z_MIN, G_Z_MAX = 1024, 16384   # adaptive z-grid interval bounds (even)
BATCH_F = 8                      # f-chunk size inside the quadrature loop

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"]
PAD_ID, UNK_ID, CLS_ID, SEP_ID, DECIDE_ID = range(5)

INFORMATIVE_ATTRS = ["speed", "reliability", "cost", "durability", "safety",
                     "comfort", "power", "efficiency", "capacity", "precision",
                     "stability", "warranty"]
DISTRACTOR_ATTRS = ["color", "shape", "brand", "material", "size", "pattern",
                    "texture"]
OPENERS = ["decision task .", "final assessment .", "choose one ."]
CORE_TEMPLATE = ("hidden quality z per option , standard normal . cluster "
                 "options share factor f : z = coupling f + independent noise . "
                 "measurements = z + gaussian noise , per attribute std printed . "
                 "unknown = not observed .")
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
    templates = (OPENERS + QUESTIONS + [CORE_TEMPLATE]
                 + ["std : .", "cluster : coupling .",
                    "uninformative std .", "measurements : option 1 : unknown"])
    for s in templates:
        toks.update(tokenize(s))
    toks.update(INFORMATIVE_ATTRS)
    toks.update(DISTRACTOR_ATTRS)
    for c in range(-999, 1000):        # any observation value in [-9.99, 9.99]
        toks.update(tokenize(fmt_cents(c)))
    for i in range(1, K_MAX + 1):
        toks.update(tokenize(str(i)))
    vocab = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
    for t in sorted(toks):
        if t not in vocab:
            vocab[t] = len(vocab)
    return vocab


def _is_numeric_token(tok):
    """Numeric value token: '-', '.', or a digit string (e.g. '0', '00', '95').

    Per lead review e5070d96 and pod-model input 44c5590a: IDs 5='+' and 6=','
    are NOT numeric. The V=180 numeric set is exactly contiguous IDs 7..118.
    """
    if tok in ("-", "."):
        return True
    return bool(re.match(r"^\d+$", tok))


def build_option_roles(vocab):
    """Build the generator-owned option_roles contract from vocab.

    Emits separate machine-readable role tables with span-scoped semantics
    (per pod-model spec bb5a3a31): cross-table ID overlap is valid — the same
    token ID may be an option-number in a header span and a numeric value in
    a value span. Role is determined by span position, not disjoint IDs.

    Returns a dict suitable for embedding in meta.json.
    """
    import hashlib

    def _require(tok, role):
        if tok not in vocab:
            raise RuntimeError(f"option_roles: required token {tok!r} for role {role} missing from vocab")
        return vocab[tok]

    sep_id = _require("[SEP]", "sep")
    decide_id = _require("[DECIDE]", "decide")
    option_keyword_ids = [_require("option", "option_keyword")]
    colon_ids = [_require(":", "colon")]

    option_number_ids = {}
    option_number_values = {}
    for k in range(1, K_MAX + 1):
        tok = str(k)
        vid = _require(tok, f"option_number[{k}]")
        option_number_ids[tok] = vid
        option_number_values[str(vid)] = k

    numeric_value_ids = sorted(vid for tok, vid in vocab.items() if _is_numeric_token(tok))

    roles = {
        "version": 1,
        "vocab_size": len(vocab),
        "sep_id": sep_id,
        "decide_id": decide_id,
        "option_keyword_ids": option_keyword_ids,
        "colon_ids": colon_ids,
        "option_number_ids": option_number_ids,
        "option_number_values": option_number_values,
        "numeric_value_ids": numeric_value_ids,
    }
    # Role-image fingerprint: SHA-256 of canonical JSON (sorted keys, no whitespace)
    canonical = json.dumps(roles, sort_keys=True, separators=(",", ":"))
    roles["role_image_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return roles


def validate_option_roles(roles, vocab):
    """Fail-closed validation of option_roles against vocab.

    Rejects: missing roles, duplicate IDs within a table, wrong-type values,
    out-of-range IDs, inconsistent number->value mapping, non-numeric spellings
    in numeric table. Does NOT reject legitimate cross-table ID overlap
    (span-scoped semantics per bb5a3a31).
    """
    errors = []
    V = len(vocab)

    if roles.get("vocab_size") != V:
        errors.append(f"vocab_size mismatch: roles={roles.get('vocab_size')} vocab={V}")

    for field in ("sep_id", "decide_id"):
        vid = roles.get(field)
        if not isinstance(vid, int) or not (0 <= vid < V):
            errors.append(f"{field}={vid!r} missing/wrong-type/out-of-range")

    for field in ("option_keyword_ids", "colon_ids"):
        ids = roles.get(field)
        if not isinstance(ids, list) or len(ids) == 0:
            errors.append(f"{field} missing or empty")
        elif len(set(ids)) != len(ids):
            errors.append(f"{field} has duplicate IDs")
        elif any(not isinstance(i, int) or not (0 <= i < V) for i in ids):
            errors.append(f"{field} has wrong-type/out-of-range IDs")

    ono = roles.get("option_number_ids", {})
    onv = roles.get("option_number_values", {})
    if not isinstance(ono, dict) or not ono:
        errors.append("option_number_ids missing or empty")
    else:
        for tok, vid in ono.items():
            if not tok.isdigit() or not (1 <= int(tok) <= K_MAX):
                errors.append(f"option_number_ids key {tok!r} not canonical 1..{K_MAX}")
            if not isinstance(vid, int) or not (0 <= vid < V):
                errors.append(f"option_number_ids[{tok!r}]={vid!r} wrong-type/out-of-range")
            if vocab.get(tok) != vid:
                errors.append(f"option_number_ids[{tok!r}]={vid} != vocab[{tok!r}]={vocab.get(tok)}")
        for vid_s, k in onv.items():
            if str(ono.get(str(k))) != vid_s:
                errors.append(f"option_number_values[{vid_s!r}]={k} inconsistent with option_number_ids")

    nvi = roles.get("numeric_value_ids")
    if not isinstance(nvi, list) or not nvi:
        errors.append("numeric_value_ids missing or empty")
    else:
        if len(set(nvi)) != len(nvi):
            errors.append("numeric_value_ids has duplicate IDs")
        id_to_tok = {v: k for k, v in vocab.items()}
        for vid in nvi:
            if not isinstance(vid, int) or not (0 <= vid < V):
                errors.append(f"numeric_value_ids contains wrong-type/out-of-range ID {vid!r}")
            elif not _is_numeric_token(id_to_tok.get(vid, "")):
                errors.append(f"numeric_value_ids ID {vid} maps to non-numeric token {id_to_tok.get(vid)!r}")
        # Verify the table equals the generator-computed set (fail closed on mismatch)
        expected = sorted(v for t, v in vocab.items() if _is_numeric_token(t))
        if sorted(nvi) != expected:
            errors.append("numeric_value_ids does not equal generator-computed numeric set from vocab spellings")

    fp = roles.get("role_image_sha256")
    if not isinstance(fp, str) or len(fp) != 64:
        errors.append("role_image_sha256 missing or malformed")

    if errors:
        raise RuntimeError("option_roles validation failed (fail-closed):\n  " + "\n  ".join(errors))
    return True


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
    """Vectorized standard normal CDF via table interpolation on [-16, 16]
    (max abs error ~3e-12 inside; clamped outside, which only affects
    >=16-sigma arguments whose true cdf is 0/1 to within 1e-58)."""
    tab = _phi_table()
    n = len(tab)
    u = (np.asarray(x, dtype=np.float64) - _PHI_X0) * (1.0 / _PHI_H)
    np.clip(u, 0.0, n - 1.0, out=u)
    idx = u.astype(np.int64)
    np.clip(idx, 0, n - 2, out=idx)
    frac = u - idx
    return tab[idx] * (1.0 - frac) + tab[idx + 1] * frac


def simpson_weights(g):
    """Simpson weights for g intervals (g even), length g+1; multiply by h/3."""
    if g % 2:
        raise ValueError("Simpson needs an even interval count")
    w = np.ones(g + 1)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    return w


# ---------------------------------------------------------------------------
# Exact posterior P(k best | x) for one example (nested Simpson quadrature)
# ---------------------------------------------------------------------------
def compute_targets_phase1(obs, obs_option, obs_sigma, a, b2,
                           g_f=G_F, h_f=H_F, h_z=H_Z, h_res=H_RES,
                           g_z_min=G_Z_MIN, g_z_max=G_Z_MAX, batch_f=BATCH_F):
    """Exact P(k best | observations) for one example.

    obs         : [M] float64 observed informative values (quantized cents / 100)
    obs_option  : [M] int64 option index per observation
    obs_sigma   : [M] float64 noise std per observation
    a           : [K] float64 coupling a_k (0 for independent options)
    b2          : [K] float64 b_k^2 = 1 - a_k^2 (> 0)
    Returns (target [K] float64 summing to 1, info dict with posterior
    intermediates for tests: m_f, s_f, alpha, beta, s, s2, g_z, z_range).
    """
    a = np.asarray(a, dtype=np.float64)
    b2 = np.asarray(b2, dtype=np.float64)
    K = len(a)
    obs = np.asarray(obs, dtype=np.float64)
    obs_option = np.asarray(obs_option, dtype=np.int64)
    obs_sigma = np.asarray(obs_sigma, dtype=np.float64)
    M = len(obs)
    sqrt2pi = math.sqrt(2.0 * math.pi)

    # --- posterior over the global factor f (Gaussian conditioning) ---
    if M:
        ak = a[obs_option]                                   # [M]
        Sigma = np.outer(ak, ak)                             # a_ki a_kj
        same = obs_option[:, None] == obs_option[None, :]
        Sigma += same * b2[obs_option][:, None]              # shared e_k
        Sigma[np.diag_indices(M)] += obs_sigma ** 2
        c = ak.copy()                                        # Cov(f, x_i)
        m_f = float(c @ np.linalg.solve(Sigma, obs))
        s_f2 = max(1.0 - float(c @ np.linalg.solve(Sigma, c)), 1e-12)
    else:
        m_f, s_f2 = 0.0, 1.0
    s_f = math.sqrt(s_f2)

    # --- per-option posterior given f: z_k | f, x ~ N(alpha_k f + beta_k, s_k^2) ---
    P = np.zeros(K)
    S = np.zeros(K)
    if M:
        np.add.at(P, obs_option, 1.0 / obs_sigma ** 2)
        np.add.at(S, obs_option, obs / obs_sigma ** 2)
    s2 = 1.0 / (1.0 / b2 + P)
    alpha = s2 * a / b2
    beta = s2 * S
    s = np.sqrt(s2)

    # --- f grid ---
    f_lo, f_hi = m_f - h_f * s_f, m_f + h_f * s_f
    f_grid = np.linspace(f_lo, f_hi, g_f + 1)
    w_f = simpson_weights(g_f) * ((f_hi - f_lo) / g_f) / 3.0

    # --- per-example adaptive z grid ---
    m_lo = np.minimum(alpha * f_lo + beta, alpha * f_hi + beta)
    m_hi = np.maximum(alpha * f_lo + beta, alpha * f_hi + beta)
    z_lo = float((m_lo - h_z * s).min())
    z_hi = float((m_hi + h_z * s).max())
    s_min = float(s.min())
    g_z = int(math.ceil((z_hi - z_lo) * h_res / s_min))
    g_z = min(max(g_z, g_z_min), g_z_max)
    if g_z % 2:
        g_z += 1
    z_grid = np.linspace(z_lo, z_hi, g_z + 1)
    w_z = simpson_weights(g_z) * ((z_hi - z_lo) / g_z) / 3.0

    # --- nested quadrature ---
    target = np.zeros(K)
    for f0 in range(0, g_f + 1, batch_f):
        f_chunk = f_grid[f0:f0 + batch_f]                    # [fc]
        m = alpha[None, :] * f_chunk[:, None] + beta[None, :]   # [fc, K]
        g = (z_grid[None, None, :] - m[:, :, None]) / s[None, :, None]
        Phi = phi_cdf(g)
        pdf = np.exp(-0.5 * g * g) * (1.0 / sqrt2pi) / s[None, :, None]
        prefix = np.cumprod(Phi, axis=1)
        suffix = np.cumprod(Phi[:, ::-1, :], axis=1)[:, ::-1, :]
        integrand = pdf
        integrand[:, 1:, :] *= prefix[:, :-1, :]             # *= prod_{j<k} Phi_j
        integrand[:, :-1, :] *= suffix[:, 1:, :]             # *= prod_{j>k} Phi_j
        I = np.einsum('fkz,z->fk', integrand, w_z)          # I_k(f) per f point
        gf = (f_chunk - m_f) / s_f
        wf = np.exp(-0.5 * gf * gf) * (1.0 / sqrt2pi) / s_f * w_f[f0:f0 + batch_f]
        target += np.einsum('fk,f->k', I, wf)
    rowsum = target.sum()
    if not np.isfinite(target).all() or rowsum <= 0.0:
        raise RuntimeError("degenerate posterior quadrature")
    target /= rowsum
    info = {"m_f": m_f, "s_f": s_f, "alpha": alpha, "beta": beta, "s": s,
            "s2": s2, "g_z": g_z, "z_range": (z_lo, z_hi)}
    return target, info


# ---------------------------------------------------------------------------
# Per-example parameter sampling (fixed rng draw order -> deterministic)
# ---------------------------------------------------------------------------
class Flags:
    def __init__(self, clusters=True, missing=True, distractors=True, hetero=True):
        self.clusters = clusters
        self.missing = missing
        self.distractors = distractors
        self.hetero = hetero


def sample_params(rng, flags):
    """Draw one example's parameters and observations. Fixed draw order."""
    K = int(rng.integers(K_MIN, K_GEN_MAX + 1))
    A = int(rng.integers(A_MIN, A_MAX + 1))
    attr_idx = rng.permutation(len(INFORMATIVE_ATTRS))[:A]
    attrs = [INFORMATIVE_ATTRS[j] for j in attr_idx]
    if flags.hetero:
        sig_c = rng.integers(SIGMA_MIN_CENTS, SIGMA_MAX_CENTS + 1, A)
    else:
        sig_c = np.full(A, 25, dtype=np.int64)

    members, rho_c = None, 0
    if flags.clusters:
        if rng.random() < P_CLUSTER:
            C = int(rng.integers(2, min(K, CLUSTER_MAX) + 1))
            members = sorted(int(m) for m in rng.choice(K, C, replace=False))
            rho_c = int(rng.integers(RHO_MIN_CENTS, RHO_MAX_CENTS + 1))

    miss_rate_c = 0
    if flags.missing:
        miss_rate_c = int(rng.integers(MISS_MIN_CENTS, MISS_MAX_CENTS + 1))

    d_name, d_sig_c = None, 0
    if flags.distractors:
        if rng.random() < P_DISTRACTOR:
            d_name = DISTRACTOR_ATTRS[int(rng.integers(len(DISTRACTOR_ATTRS)))]
            d_sig_c = int(rng.integers(SIGMA_MIN_CENTS, SIGMA_MAX_CENTS + 1))

    f = float(rng.standard_normal())
    e = rng.standard_normal(K)
    noise = rng.standard_normal((K, A))

    miss = np.zeros((K, A), dtype=bool)
    if flags.missing and miss_rate_c > 0:
        miss = rng.random((K, A)) < (miss_rate_c / 100.0)
        for k in range(K):                       # guarantee >=1 observed per option
            if miss[k].all():
                miss[k, int(rng.integers(A))] = False

    d_noise = rng.standard_normal(K) if d_name is not None else None

    opener_idx = int(rng.integers(len(OPENERS)))
    question_idx = int(rng.integers(len(QUESTIONS)))
    u_outcome = float(rng.random())

    # latent quantities and quantized observations
    a = np.zeros(K)
    if members:
        a[members] = math.sqrt(rho_c / 100.0)
    b2 = 1.0 - a ** 2
    z = a * f + np.sqrt(b2) * e
    sigma = sig_c / 100.0
    x = z[:, None] + sigma[None, :] * noise
    cents = np.rint(x * 100.0).astype(np.int64)
    if np.abs(cents).max() > 999:
        raise RuntimeError("observation outside vocab cents range")
    d_cents = (np.rint((d_sig_c / 100.0) * d_noise * 100.0).astype(np.int64)
               if d_name is not None else None)

    return {"K": K, "A": A, "attrs": attrs, "sig_c": sig_c, "members": members,
            "rho_c": rho_c, "miss_rate_c": miss_rate_c, "miss": miss,
            "d_name": d_name, "d_sig_c": d_sig_c, "d_cents": d_cents,
            "a": a, "b2": b2, "cents": cents, "opener_idx": opener_idx,
            "question_idx": question_idx, "u_outcome": u_outcome}


def example_obs(params):
    """Informative observed entries (quantized) as arrays for the posterior."""
    K, A = params["K"], params["A"]
    obs, obs_option, obs_sigma = [], [], []
    for k in range(K):
        for ai in range(A):
            if not params["miss"][k, ai]:
                obs.append(params["cents"][k, ai] / 100.0)
                obs_option.append(k)
                obs_sigma.append(params["sig_c"][ai] / 100.0)
    return (np.array(obs), np.array(obs_option, dtype=np.int64),
            np.array(obs_sigma))


def example_target(params, **quad_kwargs):
    """Exact target row for one example (distractors never enter)."""
    obs, obs_option, obs_sigma = example_obs(params)
    return compute_targets_phase1(obs, obs_option, obs_sigma,
                                  params["a"], params["b2"], **quad_kwargs)


# ---------------------------------------------------------------------------
# Text rendering
# ---------------------------------------------------------------------------
def render_state(params):
    parts = [OPENERS[params["opener_idx"]], CORE_TEMPLATE]
    std_line = " ".join(f"{name} {fmt_cents(c)}"
                        for name, c in zip(params["attrs"], params["sig_c"]))
    parts.append(f"std : {std_line} .")
    if params["members"]:
        opts = " ".join(str(m + 1) for m in params["members"])
        parts.append(f"cluster : {opts} coupling {fmt_cents(params['rho_c'])} .")
    if params["d_name"] is not None:
        parts.append(f"{params['d_name']} uninformative std "
                     f"{fmt_cents(params['d_sig_c'])} .")
    lines = []
    for k in range(params["K"]):
        cells = []
        for ai, name in enumerate(params["attrs"]):
            if params["miss"][k, ai]:
                cells.append(f"{name} unknown")
            else:
                cells.append(f"{name} {fmt_cents(params['cents'][k, ai])}")
        if params["d_name"] is not None:
            cells.append(f"{params['d_name']} {fmt_cents(params['d_cents'][k])}")
        lines.append(f"option {k + 1} : {' '.join(cells)}")
    parts.append("measurements : " + " ".join(lines))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Split generation
# ---------------------------------------------------------------------------
def generate_split(name, n, seed, vocab, out_dir, flags):
    rng = np.random.default_rng(seed)
    tokens = np.full((n, MAX_SEQ_LEN), PAD_ID, dtype=np.uint16)
    lens = np.zeros(n, dtype=np.int32)
    targets = np.zeros((n, K_MAX), dtype=np.float64)
    Ks = np.zeros(n, dtype=np.int32)
    outcomes = np.zeros(n, dtype=np.int32)
    id_of = vocab.get
    name_ids = {k: [id_of("option"), id_of(str(k))] for k in range(1, K_MAX + 1)}
    t0 = time.time()
    max_len = 0
    for i in range(n):
        params = sample_params(rng, flags)
        target, _ = example_target(params)
        K = params["K"]
        cum = target.cumsum()
        outcome = int(min((cum < params["u_outcome"]).sum(), K - 1))

        state = render_state(params)
        question = QUESTIONS[params["question_idx"]]
        seq = [CLS_ID]
        for tok in tokenize(state):
            tid = id_of(tok)
            if tid is None:
                raise RuntimeError(f"token {tok!r} missing from vocab")
            seq.append(tid)
        seq.append(SEP_ID)
        for tok in tokenize(question):
            tid = id_of(tok)
            if tid is None:
                raise RuntimeError(f"token {tok!r} missing from vocab")
            seq.append(tid)
        seq.append(SEP_ID)
        for kk in range(1, K + 1):
            seq.extend(name_ids[kk])
            seq.append(SEP_ID)
        seq.append(DECIDE_ID)
        if len(seq) > MAX_SEQ_LEN:
            raise RuntimeError(f"example {i} exceeds MAX_SEQ_LEN: {len(seq)}")
        lens[i] = len(seq)
        max_len = max(max_len, len(seq))
        tokens[i, :len(seq)] = seq
        targets[i, :K] = target
        Ks[i] = K
        outcomes[i] = outcome
    quad_s = time.time() - t0

    os.makedirs(out_dir, exist_ok=True)
    tokens.astype("<u2").tofile(os.path.join(out_dir, f"{name}_tokens.bin"))
    lens.astype("<i4").tofile(os.path.join(out_dir, f"{name}_len.bin"))
    targets.astype("<f4").tofile(os.path.join(out_dir, f"{name}_target.bin"))
    Ks.astype("<i4").tofile(os.path.join(out_dir, f"{name}_k.bin"))
    outcomes.astype("<i4").tofile(os.path.join(out_dir, f"{name}_outcome.bin"))

    rowsum_err = (float(np.abs(targets.sum(axis=1) - 1.0).max()) if n
                  else 0.0)
    stats = {"name": name, "n": n, "seed": seed, "max_len": max_len,
             "avg_len": float(lens.mean()) if n else 0.0,
             "avg_k": float(Ks.mean()) if n else 0.0,
             "rowsum_err": rowsum_err, "seconds": quad_s}
    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def write_meta(out_dir, vocab, sizes, seeds, flags):
    """Write meta.json (superset of the fields the trainer reads)."""
    option_roles = build_option_roles(vocab)
    validate_option_roles(option_roles, vocab)
    meta = {
        "generator": "tasks/phase1/gen.py — phase-1 harder exact-posterior "
                     "decision task (pod-data candidate stage)",
        "vocab_size": len(vocab),
        "option_roles": option_roles,
        "max_seq_len": MAX_SEQ_LEN,
        "k_max": K_MAX,
        "k_gen_max": K_GEN_MAX,
        "num_train": sizes[0],
        "num_val": sizes[1],
        "num_cal": sizes[2],
        "pad_token": PAD_ID,
        "unk_token": UNK_ID,
        "cls_token": CLS_ID,
        "sep_token": SEP_ID,
        "decide_token": DECIDE_ID,
        "sigma_min": SIGMA_MIN_CENTS / 100.0,
        "sigma_max": SIGMA_MAX_CENTS / 100.0,
        "a_min": A_MIN,
        "a_max": A_MAX,
        "rho_min": RHO_MIN_CENTS / 100.0,
        "rho_max": RHO_MAX_CENTS / 100.0,
        "miss_min": MISS_MIN_CENTS / 100.0,
        "miss_max": MISS_MAX_CENTS / 100.0,
        "p_cluster": P_CLUSTER if flags.clusters else 0.0,
        "p_distractor": P_DISTRACTOR if flags.distractors else 0.0,
        "flags": {"clusters": flags.clusters, "missing": flags.missing,
                  "distractors": flags.distractors, "hetero": flags.hetero},
        "seed_train": seeds[0],
        "seed_val": seeds[1],
        "seed_cal": seeds[2],
        "token_layout": "[CLS] state [SEP] question [SEP] (option_name [SEP])* "
                        "[DECIDE] [PAD]*",
        "decide_position": "len - 1 (the [DECIDE] token is the last valid token)",
        "option_names": "option 1 .. option K (tokens: 'option', '<k>')",
        "hard_label": "argmax of the target row (derivable from {split}_target.bin; "
                      "not stored separately)",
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
        "posterior": "exact Bayes: f|x ~ N(m_f, s_f^2) by Gaussian conditioning; "
                     "z_k|f,x ~ N(alpha_k f + beta_k, s_k^2) independent across k; "
                     "P(k best|x) = nested Simpson quadrature over f and z "
                     f"(G_F={G_F}, adaptive z grid h <= s_min/{H_RES})",
        "quantization": "observations quantized to integer cents; text and target "
                        "condition on the quantized values (same convention as "
                        "prepare.py)",
        "features": "heterogeneous per-attribute sigma; missing entries "
                    "('unknown'); declared-uninformative distractor attribute; "
                    "correlated option clusters (shared factor f, coupling rho) "
                    "producing real IIA violations",
        "status": "candidate benchmark stage; existing data/ untouched; training "
                  "use requires lead approval",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as fhl:
        json.dump(meta, fhl, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=DATA_DIR)
    ap.add_argument("--train", type=int, default=NUM_TRAIN)
    ap.add_argument("--val", type=int, default=NUM_VAL)
    ap.add_argument("--cal", type=int, default=NUM_CAL)
    ap.add_argument("--seed-train", type=int, default=SEED_TRAIN)
    ap.add_argument("--seed-val", type=int, default=SEED_VAL)
    ap.add_argument("--seed-cal", type=int, default=SEED_CAL)
    ap.add_argument("--no-clusters", action="store_true")
    ap.add_argument("--no-missing", action="store_true")
    ap.add_argument("--no-distractors", action="store_true")
    ap.add_argument("--no-hetero", action="store_true")
    args = ap.parse_args()

    flags = Flags(clusters=not args.no_clusters, missing=not args.no_missing,
                  distractors=not args.no_distractors, hetero=not args.no_hetero)
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    vocab = build_vocab()
    print(f"vocab size: {len(vocab)} (specials: {SPECIAL_TOKENS})")
    print(f"max seq len: {MAX_SEQ_LEN}, K in [{K_MIN},{K_GEN_MAX}] (pad {K_MAX}), "
          f"A in [{A_MIN},{A_MAX}], sigma in [0.05,0.50], rho in [0.30,0.90]")
    print(f"flags: clusters={flags.clusters} missing={flags.missing} "
          f"distractors={flags.distractors} hetero={flags.hetero}")
    print(f"quadrature: G_F={G_F} on m_f +/- {H_F} s_f; adaptive z grid "
          f"h <= s_min/{H_RES} in [{G_Z_MIN},{G_Z_MAX}] intervals")
    print()

    splits = [("train", args.train, args.seed_train),
              ("val", args.val, args.seed_val),
              ("cal", args.cal, args.seed_cal)]
    all_stats = []
    for name, n, seed in splits:
        print(f"generating {name}: {n} examples (seed {seed}) ...")
        stats = generate_split(name, n, seed, vocab, args.out, flags)
        all_stats.append(stats)
        print(f"  {name}: n={stats['n']} avg_len={stats['avg_len']:.1f} "
              f"max_len={stats['max_len']} avg_K={stats['avg_k']:.2f} "
              f"rowsum_err={stats['rowsum_err']:.2e} ({stats['seconds']:.1f}s)")

    with open(os.path.join(args.out, "vocab.json"), "w") as fhl:
        json.dump(vocab, fhl)

    write_meta(args.out, vocab,
               (args.train, args.val, args.cal),
               (args.seed_train, args.seed_val, args.seed_cal), flags)

    print()
    print(f"done in {time.time() - t0:.1f}s. data written to {args.out}")


if __name__ == "__main__":
    main()
