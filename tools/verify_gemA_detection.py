#!/usr/bin/env python3
"""Offline verification of gem-choice#2 option-line detection + numeric bitmask.

Replicates the exact CUDA kernel logic in Python against all train/val/cal
examples to prove: detected lines == K for every example, every line has
value tokens, and value runs parse as valid cents-format numbers.
Also emits the numeric-token bitmask (3x uint64) to hardcode in model.cu.
"""
import json
import re
import numpy as np

D = "/home/carlid/dev/m5-flash-decision/m5-loop13/data"
vocab = json.load(open(f"{D}/vocab.json"))
V = len(vocab)
print("vocab_size", V)

PAD, UNK, CLS, SEP, DECIDE = 0, 1, 2, 3, 4
TOK_OPTION = vocab["option"]
TOK_COLON = vocab[":"]
print("TOK_OPTION", TOK_OPTION, "TOK_COLON", TOK_COLON, "SEP", SEP, "DECIDE", DECIDE)

# numeric set: '-', '.', single digits, two-digit strings
numeric = set()
for t in vocab:
    if t in ("-", ".") or re.fullmatch(r"[0-9]", t) or re.fullmatch(r"[0-9]{2}", t):
        numeric.add(t)
print("numeric token count:", len(numeric))
missing = [t for t in numeric if t not in vocab]
assert not missing, missing
# sanity: nothing else in vocab looks numeric
others = [t for t in vocab if t not in numeric and re.fullmatch(r"[-0-9.]+", t)]
print("non-numeric-set tokens matching [-0-9.]+:", others)

# bitmask over vocab ids, 3 x uint64
mask = [0, 0, 0]
for t in numeric:
    i = vocab[t]
    mask[i >> 6] |= 1 << (i & 63)
print("MASK WORDS:")
for w in mask:
    print(f"  0x{w:016x}ULL,")
# verify roundtrip
for t, i in vocab.items():
    bit = (mask[i >> 6] >> (i & 63)) & 1
    assert bit == (1 if t in numeric else 0), (t, i)
print("mask roundtrip OK")

# digit ids '0'..'9' and option-number ids '1'..'8'
digit_ids = [vocab[str(i)] for i in range(10)]
optnum_ids = [vocab[str(i)] for i in range(1, 9)]
print("digit ids '0'..'9':", digit_ids)
print("option-number ids '1'..'8':", optnum_ids)

NUM = {vocab[t] for t in numeric}
DIGITS = set(digit_ids)

def detect(tokens, ln, K):
    """Replicate option_pool_kernel detection. Returns (n_lines, spans, counts, ok)."""
    # first SEP at/after position 1
    sep = -1
    for t in range(1, ln):
        if tokens[t] == SEP:
            sep = t
            break
    if sep < 0:
        return 0, [], [], False
    starts = []
    t = 1
    while t + 2 < sep:  # header (option,digit,colon) must lie inside state span
        if tokens[t] == TOK_OPTION and tokens[t + 1] in DIGITS and tokens[t + 2] == TOK_COLON:
            starts.append(t)
        t += 1
    n = len(starts)
    spans = []
    counts = []
    ok = True
    for j, s in enumerate(starts):
        st = s + 3
        en = starts[j + 1] if j + 1 < n else sep
        c = sum(1 for t in range(st, en) if tokens[t] in NUM)
        spans.append((st, en))
        counts.append(c)
        if c == 0:
            ok = False
    if n != K or n > 8:
        ok = False
    return n, spans, counts, ok

def parse_run(run_tokens):
    """Parse a maximal numeric run back to a cents value; None if invalid."""
    s = "".join(run_tokens)
    m = re.fullmatch(r"(-?)([0-9])\.([0-9]{2})", s)
    if not m:
        return None
    sign = -1 if m.group(1) else 1
    return sign * (int(m.group(2)) * 100 + int(m.group(3)))

inv_vocab = {i: t for t, i in vocab.items()}

total_bad = 0
for split in ("train", "val", "cal"):
    N = {"train": 50000, "val": 5000, "cal": 5000}[split]
    tokens = np.fromfile(f"{D}/{split}_tokens.bin", dtype="<u2").reshape(N, 256)
    lens = np.fromfile(f"{D}/{split}_len.bin", dtype="<i4")
    ks = np.fromfile(f"{D}/{split}_k.bin", dtype="<i4")
    bad = 0
    val_counts = []
    nvals_per_line = []
    for i in range(N):
        ln = int(lens[i]); K = int(ks[i])
        tk = tokens[i, :ln].tolist()
        n, spans, counts, ok = detect(tk, ln, K)
        if not ok or n != K:
            bad += 1
            if bad <= 3:
                print(f"  BAD {split}[{i}]: n={n} K={K} ok={ok} len={ln}")
            continue
        # verify value runs parse and count values per line in [2,4]
        for (st, en), c in zip(spans, counts):
            runs = []
            cur = []
            for t in range(st, en):
                if tk[t] in NUM:
                    cur.append(inv_vocab[tk[t]])
                else:
                    if cur:
                        runs.append(cur); cur = []
            if cur:
                runs.append(cur)
            vals = [parse_run(r) for r in runs]
            if any(v is None for v in vals):
                bad += 1
                print(f"  UNPARSEABLE run {split}[{i}]: {runs}")
                break
            nvals_per_line.append(len(vals))
            if not (2 <= len(vals) <= 4):
                bad += 1
                print(f"  BAD A {split}[{i}]: {len(vals)} values in line")
                break
            val_counts.append(c)
    print(f"{split}: N={N} bad={bad} "
          f"value-tokens/line min={min(val_counts)} max={max(val_counts)} "
          f"values/line min={min(nvals_per_line)} max={max(nvals_per_line)}")
    total_bad += bad

print("TOTAL BAD:", total_bad)
print("VERDICT:", "DETECTION PERFECT — fallback never triggers" if total_bad == 0 else "DETECTION HAS FAILURES")