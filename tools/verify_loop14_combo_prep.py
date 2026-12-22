#!/usr/bin/env python3
"""Prep for tools/verify_loop14_combo.cpp (loop14 combo CPU validation).

Parses the val split with the SAME detection/value-parsing logic as
tools/verify_gemA_detection.py (option_pool_kernel port) and extracts the
TRUE per-example sufficient statistics the generator used for its stored
targets (prepare.py generate_split):
    mu_k  = sum(cents values of line k) / (100 * A)
    tau   = sigma / sqrt(A)      (shared across k within an example)
    sigma parsed from the "with std X.XX" phrase in the state text
Writes a flat little-endian float64/int32 binary consumed by the C++ harness:
    int32 N, int32 K_MAX
    per example: int32 K, f64 mu[K_MAX], f64 tau[K_MAX], f64 target[K_MAX]
(target = stored val_target.bin cast to float64.)

This script only parses data; none of the math under test lives here.
"""
import json
import re
import struct
import sys

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/loop14_val_stats.bin"

vocab = json.load(open(f"{D}/vocab.json"))
PAD, UNK, CLS, SEP, DECIDE = 0, 1, 2, 3, 4
TOK_OPTION = vocab["option"]
TOK_COLON = vocab[":"]
TOK_STD = vocab["std"]

numeric = set()
for t in vocab:
    if t in ("-", ".") or re.fullmatch(r"[0-9]", t) or re.fullmatch(r"[0-9]{2}", t):
        numeric.add(t)
NUM = {vocab[t] for t in numeric}
DIGITS = {vocab[str(i)] for i in range(10)}
inv_vocab = {i: t for t, i in vocab.items()}


def detect(tokens, ln, K):
    """Port of option_pool_kernel detection (see verify_gemA_detection.py)."""
    sep = -1
    for t in range(1, ln):
        if tokens[t] == SEP:
            sep = t
            break
    if sep < 0:
        return None
    starts = []
    t = 1
    while t + 2 < sep:
        if tokens[t] == TOK_OPTION and tokens[t + 1] in DIGITS and tokens[t + 2] == TOK_COLON:
            starts.append(t)
        t += 1
    n = len(starts)
    if n != K or n > 8:
        return None
    spans = []
    for j, s in enumerate(starts):
        st = s + 3
        en = starts[j + 1] if j + 1 < n else sep
        spans.append((st, en))
    return sep, spans


def parse_run(run_tokens):
    s = "".join(run_tokens)
    m = re.fullmatch(r"(-?)([0-9])\.([0-9]{2})", s)
    if not m:
        return None
    sign = -1 if m.group(1) else 1
    return sign * (int(m.group(2)) * 100 + int(m.group(3)))


def line_values(tk, st, en):
    """Parse the cents values of one option line; None if any run invalid."""
    runs, cur = [], []
    for t in range(st, en):
        if tk[t] in NUM:
            cur.append(inv_vocab[tk[t]])
        else:
            if cur:
                runs.append(cur)
                cur = []
    if cur:
        runs.append(cur)
    vals = [parse_run(r) for r in runs]
    if any(v is None for v in vals) or not (2 <= len(vals) <= 4):
        return None
    return vals


def parse_sigma(tk, sep):
    """sigma cents from the 'with std X.XX' phrase inside the state span."""
    for t in range(1, sep - 3):
        if tk[t] == TOK_STD and tk[t + 1] in DIGITS and tk[t + 2] == vocab["."]:
            run = [inv_vocab[tk[t + 1]], inv_vocab[tk[t + 2]], inv_vocab[tk[t + 3]]]
            v = parse_run(run)
            if v is not None:
                return v
    return None


N = 5000
K_MAX = 8
tokens = np.fromfile(f"{D}/val_tokens.bin", dtype="<u2").reshape(N, 256)
lens = np.fromfile(f"{D}/val_len.bin", dtype="<i4")
ks = np.fromfile(f"{D}/val_k.bin", dtype="<i4")
targets = np.fromfile(f"{D}/val_target.bin", dtype="<f4").reshape(N, K_MAX)

out = open(OUT, "wb")
out.write(struct.pack("<ii", N, K_MAX))
bad = 0
for i in range(N):
    ln = int(lens[i])
    K = int(ks[i])
    tk = tokens[i, :ln].tolist()
    det = detect(tk, ln, K)
    if det is None:
        bad += 1
        continue
    sep, spans = det
    sig_c = parse_sigma(tk, sep)
    if sig_c is None:
        bad += 1
        continue
    sigma = sig_c / 100.0
    mu = [0.0] * K_MAX
    tau = [1.0] * K_MAX
    ok = True
    for k, (st, en) in enumerate(spans):
        vals = line_values(tk, st, en)
        if vals is None:
            ok = False
            break
        A = len(vals)
        mu[k] = sum(vals) / (100.0 * A)
        tau[k] = sigma / (A ** 0.5)
    if not ok:
        bad += 1
        continue
    for k in range(K, K_MAX):
        mu[k] = 0.5
        tau[k] = 1.0
    out.write(struct.pack("<i", K))
    out.write(struct.pack(f"<{K_MAX}d", *mu))
    out.write(struct.pack(f"<{K_MAX}d", *tau))
    out.write(struct.pack(f"<{K_MAX}d", *[float(x) for x in targets[i]]))
out.close()
print(f"wrote {OUT}: N={N} bad={bad}")
print("VERDICT:", "PARSE PERFECT" if bad == 0 else "PARSE FAILURES — do not run harness")
