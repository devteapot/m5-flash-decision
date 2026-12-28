# Fix 4 design — register-blocked bit-identical fp32 matmuls (trunk + Muon)

- Seat: pod-throughput. Date: 2026-12-28.
- Base: `cef509c7dc0a0f60868e3e74164728e45a0b92b7` (detached WT
  `/home/carlid/dev/m5-rig/wt/pod-throughput-fix4`, branch point NOT stacked on
  the v1 line `768dbc1`/`f3ee549`).
- Scope per lead ruling: **design + host proofs only**. No device code lands
  here; no GPU A/B (held pending reviewer-throughput's real-nvcc sm75/sm89
  replay of `768dbc1` and a pre-registered same-runtime interleaved method).
- Target: defect D4 from `private/pod-throughput-v1/analysis-01-bottleneck.md`
  — the naive TILE=16 matmul used by every trunk GEMM and by Muon
  Newton-Schulz, est. 250–600 ms of the measured 1435 ms/step (MODEL
  projection, not measured).

## 1. Incumbent kernels (cef509c7, src/model.cu) — the order contract

All four fp32 matmul-pattern kernels share one discipline: **per output
element, the reduction index ascends globally** (reduction tiles ascend;
within-tile index ascends 0..15), loads are guarded to `0.0f` out of range,
and the inner tile loop is **unbounded** (full 16 iterations even on partial
tiles, so out-of-range slots add `+0.0f` products). Any replacement must
reproduce that exact per-element product sequence.

| kernel | output | per-element reduction (ascending) | operands | store |
|---|---|---|---|---|
| `matmul_kernel` | C[m,n] | kk over k: `A[row*k+kk] * B[kk*n+col]` | (A,B) | assign, guarded |
| `matmul_backward_a_kernel` | dA[m,k] | nn over n: `dC[row*n+nn] * B[col*n+nn]` | (dC,B) | assign, guarded |
| `matmul_backward_b_accum_kernel` | dB[k,n] | mm over m: `A[mm*k+row] * dC[mm*n+col]`, sum from `0.0f` | (A,dC) | `+= sum`, guarded |
| `ns_gram_kernel` | A[r,r] | kk over c: `W[i*c+kk] * W[j*c+kk]` | (W,W) | assign, guarded |

Consumers: trunk fwd/bwd GEMMs via `launch_matmul_{forward,backward_a,backward_b}`
(fp32 path when `use_bf16=false`; the bf16 WMMA path is untouched by this
design), and Muon NS-5 which calls `matmul_kernel` directly
(`muon_step_matrix`: `[r,r]@[r,r]` and `[r,r]@[r,c]` per iteration, plus
`ns_gram_kernel` for the gram). Config shapes (lead jobs 12cbf791/b0a89a3b):
bt=4096, d=256, ff=1024, SSM_R=32; Muon r,c ∈ {256, 1024}.

## 2. Proposed design (not landed): register-blocked tiles, same order

Per kernel, replace the 16×16-output-per-block layout with:

- Block computes a **BM×BN = 64×64** output tile with 256 threads (16×16);
  each thread owns an **RM×RN = 4×4 register tile** (16 accumulators).
- Reduction loop in tiles of **TK = 16** (identical to incumbent TILE, so the
  per-element product sequence is *identical*, not merely equivalent):
  cooperative guarded load of the A-sub-tile [BM×TK] and B-sub-tile [TK×BN]
  into shared (same `0.0f` out-of-range semantics as the incumbent guards),
  then per thread, for kk = 0..TK-1 **ascending, unbounded full width**
  (replicating the incumbent's `+0.0f` out-of-range adds exactly): load the
  thread's RM A-values and RN B-values from shared into registers and issue
  RM×RN FMAs `acc[r][c] += a[r] * b[c]` — the same expression shape as the
  incumbent (`sum += x * y`), so FMA-contraction behavior matches under any
  build flags (the same caveat `lm_head.h` already predeclares).
- Store: guarded assign (fwd / bwd_a / gram) or guarded `+=` (bwd_b, sum
  starting from `0.0f` — the incumbent's subtotal pattern, required for
  gradient accumulation across `train_batch` calls between `zero_grad`).
- Shared per block: 64×16 + 16×64 floats = 8 KB (incumbent 2 KB) — fits easily.
- Registers: ~16 accumulators + 8 operands + indices ≈ 40 — fine for sm75/sm89.

Why this preserves bit-identity: for every in-range output element, the
sequence of (operand_a, operand_b) pairs and the accumulation order are
*the same sequence* as the incumbent (reduction index ascending, tile
ascending, within-tile ascending, same guards, same unbounded inner width,
same operand order). The only differences are *which thread* computes the
element and *where operands sit* (shared layout) — neither affects values.
Residual risk is codegen-level, not order-level: per-function FMA
contraction and x86/device NaN-payload propagation can differ between any
two kernels even with identical value sequences (demonstrated on host: the
same chain written as `sum += a*b` vs `p=a*b; sum+=p;` yields different
NaN payloads for inf+-inf cascades). This is the same caveat class
`lm_head.h` already predeclares ("modulo the build's float contraction
flags"); the host proof therefore verifies order identity via FINITE
bit-identity (32.6M checks, 0 diffs) plus NaN-ness matching (0
NaN-vs-finite mismatches), with NaN payloads explicitly inside the
predeclared tolerance.

Expected effect (MODEL projection, not measured — no GPU on this seat):
- Global traffic: each A element is re-read n/64 times instead of n/16
  (4× less A traffic); each B element m/64 instead of m/16 (4× less B
  traffic). For the trunk's [4096,256]@[256,1024] GEMMs this moves the
  kernel from ~2 FLOP/byte toward ~8 FLOP/byte.
- Shared traffic per FMA: incumbent 2 shared loads/FMA; proposed
  (RM+RN)/RM·RN = 8/16 = 0.5 loads/FMA (4× less).
- ILP: 16 independent FMA chains per thread per kk hide the 4-cycle FMA
  latency (incumbent: 1 chain per thread).
- Block count drops 16× (fewer block-scheduling overheads).
- Projected trunk+Muon GEMM time: est. 250–600 ms/step → ~80–200 ms/step
  at 2.5–4× effective efficiency (assumption-stated model; T4 fp32 peak
  8.1 TFLOPS, ~300 GB/s DRAM). Combined with v1 Fix 1–3 (separate line,
  under review) the step could reach ~500–900 ms; **not additive-guaranteed,
  not measured**.

## 3. Host proof plan (landed here)

`tools/pod_throughput_fix4_cpu_test.cpp` (host-only, g++): faithful
simulation of (a) the incumbent loop nests above and (b) the proposed
register-blocked nests (BM=BN=64, RM=RN=4, TK=16, 16×16 threads, guarded
shared loads, unbounded inner width, guarded stores), compared element-wise
in raw float bits on identical inputs:

- config shapes: (m,k,n) ∈ {(4096,256,256), (4096,256,1024), (4096,1024,256),
  (4096,256,32), (256,256,256), (256,256,1024)} + gram (r,c) ∈ {(256,256),
  (256,1024)};
- odd shapes (reduction dims not multiples of 16) to exercise the OOB
  guards: e.g. k=20, n=67, m=35;
- adversarial value pools: ±0.0, denormals, ±inf, NaN, mixed;
- predeclared tolerance (same as v1): finite values must be BIT-IDENTICAL;
  NaN inputs must yield NaN on both sides (payload may differ); signed-zero
  bit diffs counted and reported.
- run order interleaved control/treatment per rep; master seed printed.

## 4. What would land later (NOT in this WT)

Device kernels behind an opt-in flag (e.g. `--matmul-rb 1`, default 0),
real-nvcc sm75/sm89 compile, reviewer bit-replay, then a pre-registered
same-runtime interleaved GPU A/B (control cef509c7 vs treatment) requiring
bit-identical checkpoints. None of that is authorized yet.
