#!/usr/bin/env python3
"""Kernel-faithful CPU simulation of the Gem 4 causal selective SSM (rig/gem4-port).

Mirrors src/model.cu (ssm_scan_kernel + ssm_scan_backward_kernel +
ssm_ad_reduce_kernel + the matmul coefficient/grad chain) line-by-line and
checks, in float64:
  1. forward scan vs a direct recurrence reference (causal coverage)
  2. ALL gradients (d_x, d_A, d_D, d_W_down, d_U_D, d_U_B, d_U_C) vs central
     finite differences through the full forward (coefficients included)
  3. padding rows zeroed even when grad buffers start with garbage
  4. the two-stage A/D reduction (per-example partials + fixed-order
     single-writer reduce) reproduces the direct per-channel accumulation
     bit-exactly, and repeated runs are bit-identical (determinism)
Run: python3 tools/verify_ssm_sim.py
"""
import numpy as np

rng = np.random.default_rng(11)
B, T, d, r = 2, 5, 6, 3
lens = np.array([4, 3], dtype=np.int64)

x = rng.normal(size=(B, T, d))                       # ln1 input
W_down = rng.normal(size=(d, r)) * 0.3               # [d,r]
U_D = rng.normal(size=(r, d)) * 0.5                  # [r,d]
U_B = rng.normal(size=(r, d)) * 0.5
U_C = rng.normal(size=(r, d)) * 0.5
A = -np.exp(rng.uniform(0, np.log(16), size=d))      # ( -16, -1 ]
D = np.ones(d)
w_out = rng.normal(size=(B, T, d))                   # upstream d_y


def softplus(v):
    return np.maximum(v, 0.0) + np.log1p(np.exp(-np.abs(v)))


def forward(x, W_down, U_D, U_B, U_C, A, D, lens):
    """Exact mirror of the launch sequence: 4 matmuls + ssm_scan_kernel."""
    z = np.einsum('btd,dr->btr', x, W_down)          # [B,T,r]
    Dpre = np.einsum('btr,rd->btd', z, U_D)
    bcoef = np.einsum('btr,rd->btd', z, U_B)
    ccoef = np.einsum('btr,rd->btd', z, U_C)
    y = np.full((B, T, d), np.nan)
    hsave = np.full((B, T, d), np.nan)
    for b in range(B):
        for i in range(d):
            h = 0.0
            for t in range(lens[b]):
                s = softplus(Dpre[b, t, i])
                a = np.exp(s * A[i])
                h = a * h + bcoef[b, t, i] * x[b, t, i]
                y[b, t, i] = ccoef[b, t, i] * h + D[i] * x[b, t, i]
                hsave[b, t, i] = h
            for t in range(lens[b], T):
                y[b, t, i] = 0.0
    return y, hsave, z, Dpre, bcoef, ccoef


def backward(x, W_down, U_D, U_B, U_C, A, D, d_y, hsave, z, Dpre, bcoef, ccoef, lens):
    """Exact mirror of ssm_scan_backward_kernel (per-example partials) +
    ssm_ad_reduce_kernel (fixed-order single-writer reduce) + the matmul
    grad chain, in the ported launch order."""
    d_x = np.full((B, T, d), 999.0)     # garbage init (assigned by kernel)
    d_dpre = np.full((B, T, d), 999.0)
    d_b = np.full((B, T, d), 999.0)
    d_c = np.full((B, T, d), 999.0)
    d_Ap = np.full((B, d), 999.0)        # per-example partials [B, d]
    d_Dp = np.full((B, d), 999.0)
    for b in range(B):
        for i in range(d):
            carry = 0.0
            accA = 0.0
            accD = 0.0
            for t in range(lens[b] - 1, -1, -1):
                dpre = Dpre[b, t, i]
                s = softplus(dpre)
                a = np.exp(s * A[i])
                h_t = hsave[b, t, i]
                h_prev = hsave[b, t - 1, i] if t > 0 else 0.0
                dy = d_y[b, t, i]
                xi = x[b, t, i]
                g = dy * ccoef[b, t, i] + carry
                d_a = g * h_prev
                d_b[b, t, i] = g * xi
                d_c[b, t, i] = dy * h_t
                d_x[b, t, i] = g * bcoef[b, t, i] + dy * D[i]
                accD += dy * xi
                d_dpre[b, t, i] = d_a * (a * A[i]) / (1.0 + np.exp(-dpre))
                accA += d_a * s * a
                carry = g * a
            for t in range(lens[b], T):
                d_x[b, t, i] = 0.0
                d_dpre[b, t, i] = 0.0
                d_b[b, t, i] = 0.0
                d_c[b, t, i] = 0.0
            d_Ap[b, i] = accA   # unique writer per slot (race-free)
            d_Dp[b, i] = accD
    # ssm_ad_reduce_kernel: single writer per output slot, fixed ex order
    d_A = np.zeros(d)
    d_D = np.zeros(d)
    for i in range(d):
        acc = 0.0
        for e in range(B):
            acc += d_Ap[e, i]
        d_A[i] += acc
        acc = 0.0
        for e in range(B):
            acc += d_Dp[e, i]
        d_D[i] += acc
    # matmul grad chain (mirrors the launch sequence in backward()):
    d_z = (np.einsum('btd,rd->btr', d_dpre, U_D)
           + np.einsum('btd,rd->btr', d_b, U_B)
           + np.einsum('btd,rd->btr', d_c, U_C))
    d_U_D = np.einsum('btr,btd->rd', z, d_dpre)
    d_U_B = np.einsum('btr,btd->rd', z, d_b)
    d_U_C = np.einsum('btr,btd->rd', z, d_c)
    d_x = d_x + np.einsum('btr,dr->btd', d_z, W_down)
    d_W_down = np.einsum('btd,btr->dr', x, d_z)
    return d_x, d_A, d_D, d_W_down, d_U_D, d_U_B, d_U_C, d_dpre, d_b, d_c, d_Ap, d_Dp


def loss(x, W_down, U_D, U_B, U_C, A, D):
    y, *_ = forward(x, W_down, U_D, U_B, U_C, A, D, lens)
    return float(np.sum(w_out * y))


def fd_grad(fn, arr, eps=1e-6):
    g = np.zeros_like(arr)
    it = np.nditer(arr, flags=['multi_index'])
    for _ in it:
        idx = it.multi_index
        old = arr[idx]
        arr[idx] = old + eps
        lp = fn()
        arr[idx] = old - eps
        lm = fn()
        arr[idx] = old
        g[idx] = (lp - lm) / (2 * eps)
    return g


fails = 0
y, hsave, z, Dpre, bcoef, ccoef = forward(x, W_down, U_D, U_B, U_C, A, D, lens)

# [1] forward vs direct recurrence reference (independent re-derivation)
y_ref = np.zeros((B, T, d))
for b in range(B):
    for i in range(d):
        h = 0.0
        for t in range(lens[b]):
            zt = W_down.T @ x[b, t]
            s = softplus(zt @ U_D)[i]
            a = np.exp(s * A[i])
            h = a * h + (zt @ U_B)[i] * x[b, t, i]
            y_ref[b, t, i] = (zt @ U_C)[i] * h + D[i] * x[b, t, i]
err = np.max(np.abs(y - y_ref))
print(f"[1] forward vs direct recurrence: max|diff| = {err:.3e}")
if err > 1e-12:
    fails += 1
    print("    FAIL")
pad_ok = all(np.all(y[b, lens[b]:] == 0.0) for b in range(B))
print(f"[1b] padding rows zeroed: {pad_ok}")
if not pad_ok:
    fails += 1

# [2] all gradients vs central finite differences
d_x, d_A, d_D, d_W, d_UD, d_UB, d_UC, d_dpre, d_b, d_c, d_Ap, d_Dp = backward(
    x, W_down, U_D, U_B, U_C, A, D, w_out, hsave, z, Dpre, bcoef, ccoef, lens)
args = [x, W_down, U_D, U_B, U_C, A, D]
names = ["d_x", "d_W_down", "d_U_D", "d_U_B", "d_U_C", "d_A", "d_D"]
anas = [d_x, d_W, d_UD, d_UB, d_UC, d_A, d_D]
for name, arr, ana in zip(names, args, anas):
    num = fd_grad(lambda: loss(*args), arr)
    err = np.max(np.abs(ana - num))
    print(f"[2] {name}: max|ana-fd| = {err:.3e}")
    if err > 1e-5:
        fails += 1
        print("    FAIL")

# [3] padding grad rows exactly zero (garbage-init buffers)
pad_grad_ok = all(
    np.all(d_x[b, lens[b]:] == 0.0) and np.all(d_dpre[b, lens[b]:] == 0.0)
    and np.all(d_b[b, lens[b]:] == 0.0) and np.all(d_c[b, lens[b]:] == 0.0)
    for b in range(B))
print(f"[3] padding grad rows zeroed vs garbage buffers: {pad_grad_ok}")
if not pad_grad_ok:
    fails += 1

# [4] two-stage A/D reduction == direct per-channel accumulation, and
# repeated runs bit-identical (fixed-order single-writer determinism)
d_A_direct = np.zeros(d)
d_D_direct = np.zeros(d)
for b in range(B):
    for i in range(d):
        carry = 0.0
        accA = 0.0
        accD = 0.0
        for t in range(lens[b] - 1, -1, -1):
            dpre = Dpre[b, t, i]
            s = softplus(dpre)
            a = np.exp(s * A[i])
            h_prev = hsave[b, t - 1, i] if t > 0 else 0.0
            dy = w_out[b, t, i]
            g = dy * ccoef[b, t, i] + carry
            d_a = g * h_prev
            accD += dy * x[b, t, i]
            accA += d_a * s * a
            carry = g * a
        d_A_direct[i] += accA
        d_D_direct[i] += accD
red_ok = np.array_equal(d_A, d_A_direct) and np.array_equal(d_D, d_D_direct)
print(f"[4] partials+fixed-order-reduce == direct accumulation (bit-exact): {red_ok}")
if not red_ok:
    fails += 1
again = backward(x, W_down, U_D, U_B, U_C, A, D, w_out, hsave, z, Dpre, bcoef, ccoef, lens)
det_ok = all(np.array_equal(a, b) for a, b in zip(
    [d_x, d_A, d_D, d_W, d_UD, d_UB, d_UC], again[:7]))
print(f"[4b] repeated-run bit-identity (all grad sets): {det_ok}")
if not det_ok:
    fails += 1

print("RESULT:", "ALL PASS" if fails == 0 else f"{fails} FAILURES")
raise SystemExit(1 if fails else 0)
