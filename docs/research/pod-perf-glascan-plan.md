# Gla-scan kernel frontier plan (Gem 3) — pod-perf new lane (directive lead 04:52:33Z)

Directive: user dropped the latency-credit wrapper track; new lane = REAL CUDA on
GPUs. Lean gates: compile + bit-identity + measurement. No shims.
Target: `gla_scan_kernel` per docs/research/gem-arch.md Gem 3, on merged main
d1ee891 (loop14 winner d9c70ed merge; model.cu blob 8b8b3e68…, 2361 lines).

## Phase 0 — compile + bit-identity of merged main (IN PROGRESS)

- Worktree `/home/carlid/dev/m5-rig/wt/pod-perf-d1ee891` @ d1ee891 (detached,
  clean exc. whitelisted `?? data` symlink).
- Pool job 6f888648 (Modal T4, fired 04:53Z): build + 200 steps seed 295059983
  --no-volume-save — EXACT same config as lead smoke e869e1f6.
- Bit-identity gate vs merged baseline smoke e869e1f6 (done JSON):
  val_nll=0.789038, val_brier=0.033696, val_kl=0.094989, val_ece=0.032778,
  val_acc=0.9032, num_steps=200, exit 0. All 5 val metrics must match exactly.
- Real measured latency: latency_ms + peak_vram_mb from the same run (direct
  GPU measurement, no shims/wrappers). Reference smoke: lat_ms=1.512,
  peak_vram_mb=745.8 (cross-job latency is descriptive only; the measurement
  gate is that a real number exists from a real GPU run of the merged main).

## Phase 1 — gla_scan_kernel surgery (Gem 3 mapping, grounded in d1ee891 code)

Architecture change in the 3 sliding-window layers (l = 0,1,3; layer_window(l)
= 128; layer 2 stays full attention, window = -1):

1. **Param layout** (init, model.cu:1615-1634): add per-layer gate params
   `off_gla_g_[l]` shape [d, H] = [128, 4] = 512 floats/layer, inserted after
   `off_out_[l]` in the offset walk → +1536 params total (num_params grows;
   new checkpoint layout — experiments train from scratch, no resume).
   Init: small normal (proj_std) like q/k/v projections (model.cu:1646-1648).
2. **Gate computation**: `g[b,t,h] = sigmoid(ln1[b,t,:] · W_g[:,h])` — new
   `gla_gate_kernel` (or fused into scan kernel): reads d_ln1_ (available at
   the attention site, model.cu:1925) + d_params_ + off_gla_g_[l], writes
   d_gla_g_ [B,T,H].
3. **New `gla_scan_kernel<<<B*H, dh>>>`** (dh=32 threads/block, one block per
   (b,h)): matrix state S ∈ R^{dh×dh} (1024 floats = 4 KB) in shared memory;
   loop t = 0..len-1 in FIXED ASCENDING order: `S ← g_t·S + k_t ⊗ v_t`
   (rank-1 write), `y_t = S·q_t`; writes y into d_attn_out_ for the ascending
   scan. Second launch with t DESCENDING (bidirectional, Vision-Mamba Bi-Scan
   pattern); output = sum of both scans → d_attn_out_ (add_kernel or fused).
   Reuses d_q_/d_k_/d_v_act_ (post-RoPE or pre-RoPE — sub-decision below).
4. **Launch-site change** (forward, model.cu:1925-1936): for layers with
   window != -1, replace attn_scores_kernel + softmax_forward_kernel +
   attn_out_kernel with gla_gate_kernel + gla_scan_kernel (asc) +
   gla_scan_kernel (desc) + add; layer 2 (window == -1) keeps the existing
   three attention kernels untouched. d_scores_/d_probs_ buffers become
   unused for scan layers (VRAM drop; keep allocated for layer 2).
5. **Backward** (model.cu:2073+ loop, attention backward at :2131-2138+): new
   `gla_scan_backward_kernel` — reverse-order scan accumulating dS in shared
   memory, writing dk/dv/dq/dg grads single-writer-per-element in stream
   order (same pattern as existing attn backward kernels); W_g grads via
   thread-per-element fixed-order loop. Layer 2 backward unchanged.
6. **Sub-decisions to log** (gem-arch.md 125): (a) RoPE in scan layers —
   plan: KEEP RoPE on q/k for all layers initially (single change principle:
   only the attention→scan replacement changes; RoPE drop is a separate arm);
   (b) scalar gate per head (plan) vs vector-gate [d,d] (arm B, +49k params);
   (c) plain gated write `S ← g·S + k⊗v` (plan) vs delta-rule
   `S ← S·(I − βkkᵀ) + βvkᵀ` (arm B).
7. **Determinism**: sequential fixed-order scan, one block per (b,h), shared-
   memory state, no atomics, no cross-block reductions except single-writer
   weight-grad += in stream order — matches existing kernel style exactly
   (gem-arch.md 134). Two `--max-steps 200 --seed 42` runs must be
   bit-identical (mandatory determinism check BEFORE any full run).

## Phase 2 — experiment protocol (gem-arch.md 132, canonical)

1. Determinism check: two 200-step seed-42 runs of the scan arch bit-identical
   (all 5 val metrics + num_steps). Gate: pass before anything else.
2. Compile gate: cmake build in-container clean (docker pre-check + Modal).
3. Quality panel: seeds 42+123, canonical length, paired vs d1ee891 merged
   baseline references (same seeds/config); verdict rule: keep only if paired
   mean nll gain ≥ ~0.01 (gem-arch simplicity criterion); discard + log if
   worse by >0.01. Predicted −0.010…−0.030 nll; main risk +0.02…+0.06 (loss
   of all-pairs comparison in 3 of 4 layers) — falsified cheaply at 200 steps
   first.
4. Measurement (real GPU, no shims): record latency_ms + peak_vram_mb from
   the runs; scan layers should be cheaper (O(B·H·T·dh²) ≈ 16.8M MACs vs
   134M + 4.2M-float scores/probs buffers eliminated for those layers).
5. Log to results-jev.tsv; branch never merged without reviewer GO + lead
   sign-off (architecture change).

## Execution order

1. Phase 0 job 6f888648 lands → verify 5/5 metrics vs e869e1f6 → report.
2. Implement surgery on a diagnostic branch off d1ee891 (worktree
   wt/pod-perf-d1ee891 or new branch pod-perf/gla-scan); docker compile
   pre-check (localhost/cuda-cmake) before any GPU spend.
3. Fire determinism pair (2× 200-step seed 42) on Modal; verify bit-identity.
4. Fire 200-step seed-42 quality probe vs d1ee891 200-step seed-42 reference
   (cheap falsification of the +0.02…+0.06 risk) — then decide on full panel.
5. Report each gate result to lead; full panel only on lead word.

## Appendix A — exact scan math (derived + example-verified 2026-12-22)

CORRECTION (commit d4fa24d had k⊗v orientation wrong): the state outer product
must be v⊗k so that y = S·q yields attention-form output
out[t1] = Σ_{t2} W(t1,t2)·(q_{t1}·k_{t2})·v_{t2}. Verified on len=2/3 hand
examples (see git history of this file).

Notation per (b,h): q_t,k_t,v_t ∈ R^dh (layout [(b*T+t)*d + h*dh + i]),
g_t ∈ (0,1) scalar gate = sigmoid(ln1[b,t,:]·W_g[:,h]) with W_g row-major [d,H],
len = lens[b]. Existing attention is BIDIRECTIONAL; the scan must cover each
ordered pair (t1,t2) exactly once.

FORWARD (one kernel per scan layer, block per (b,h), dh threads, thread i owns
row i of shared S[dh][dh] — no syncthreads needed in forward):
- Ascending (covers t2 <= t1, INCLUDING self): S ← 0; for t = 0..len-1:
  S[i][j] ← g_t·S[i][j] + v_t[i]·k_t[j] (update FIRST);
  y_asc[t][i] ← Σ_j S[i][j]·q_t[j] (read AFTER update); out[t][i] = y_asc.
  Unrolled: y_asc[t1] = Σ_{t2≤t1} (Π_{s=t2+1..t1} g_s)(q_{t1}·k_{t2}) v_{t2}.
- Descending (covers t2 > t1, EXCLUDING self): reset S ← 0; for t = len-1..0:
  y_desc[t][i] ← Σ_j S[i][j]·q_t[j] (read BEFORE update);
  S[i][j] ← g_t·S[i][j] + v_t[i]·k_t[j]; out[t][i] += y_desc[t][i].
  Unrolled: y_desc[t1] = Σ_{t2>t1} (Π_{s=t1+1..t2-1} g_s)(q_{t1}·k_{t2}) v_{t2}.
- Padding rows t ∈ [len,T): out[t][i] = 0 (buffer reused across layers).
- Example check (len=2 asc): y_0 = v_0(k_0·q_0) self; y_1 = g_1·v_0(k_0·q_1) +
  v_1(k_1·q_1). Desc len=3: y_2=0; y_1 = v_2(k_2·q_1); y_0 = g_1·v_2(k_2·q_0) +
  v_1(k_1·q_0). Each ordered pair exactly once, self once (asc).

BACKWARD (given d_out[t] = d_g_attn_out_ per (b,h)):
- Pass A (store states, block per (b,h)): recompute and store to global
  d_gla_S_asc[bh,t] = post-update S_t (asc loop) and d_gla_S_desc[bh,t] =
  read-time state R_t (desc loop, stored BEFORE update at t). Layout
  [((bh*T+t)*dh + a)*dh + b]. ~67MB each at canonical B=16,T=256 — fits T4.
- Pass B (block per (b,h), dh threads, shared dS[dh][dh], thread i owns row i):
  ASC part, t = len-1..0 (descending):
    gnext = (t+1<len) ? gates[t+1] : 0
    update own row IN PLACE: dS[i][j] = d_out[t][i]·q_t[j] + gnext·dS[i][j]
      (this is dS_t = outer(d_out[t],q_t) + g_{t+1}·dS_{t+1}; dS_len = 0)
    __syncthreads()
    d_q[t][i] += Σ_a S_asc[bh,t][a][i]·d_out[t][a]   (column read; d_q = S_t^T·d_out)
    d_v[t][i] += Σ_j dS[i][j]·k_t[j]                  (row read; d_v = dS_t·k_t)
    d_k[t][i] += Σ_j dS[j][i]·v_t[j]                  (column read; d_k = dS_t^T·v_t)
    d_g[t] += <dS_t, S_{t-1}>_F  (S_{-1}=0; row-partials + fixed-order reduce)
    __syncthreads() before next iteration's in-place update.
  DESC part, t = 0..len-1 (ascending), dS holds dR_{t-1} at entry (dR_{-1}=0):
    d_q[t][i] += Σ_a S_desc[bh,t][a][i]·d_out[t][a]   (R_t^T·d_out)
    d_v[t][i] += Σ_j dS[i][j]·k_t[j]                  (dR_{t-1}·k_t, row read)
    d_k[t][i] += Σ_j dS[j][i]·v_t[j]                  (dR_{t-1}^T·v_t, column read)
    d_g[t] += <dS, S_desc[bh,t]>_F                    (<dR_{t-1}, R_t>)
    __syncthreads(); update own row IN PLACE:
      dS[i][j] = d_out[t][i]·q_t[j] + g_t·dS[i][j]   (dR_t = outer + g_t·dR_{t-1})
    __syncthreads()
  d_q/d_k/d_v: asc part writes all elements (padding rows t≥len written 0),
  desc part adds (same block, sequential) — single writer per element per part.
  d_gla_dg[(b*T+t)*H+h] = asc_contrib + desc_contrib (shared dg_asc[T] array,
  thread 0 fixed-order reduce of row partials).
  Example-verified: len=2 asc d_k[0] = q_0(d_out[0]·v_0) + g_1·q_1(d_out[1]·v_0);
  desc len=3 d_g[1] = (d_out[0]·v_2)(q_0·k_2) — matches pair (0,2) gradient.
- Gate path: z_{b,t,h} = Σ_i ln1[b,t,i]·W_g[i·H+h]; g = sigmoid(z);
  d_z = d_gla_dg·g·(1−g); d_W_g[i·H+h] += Σ_{b,t} d_z·ln1[b,t,i] (ONE block per
  (i,h) tile, fixed-order loop over (b,t) inside — same single-writer pattern as
  matmul_backward_b_accum_kernel: each dB element owned by exactly one thread,
  += over internal fixed-order loop, NO atomics); d_ln1[b,t,i] += Σ_h d_z·W_g[i·H+h]
  (added to existing d_g_ln1_ in scan layers via add_kernel).
- RoPE backward (kept) applies to d_q/d_k after scan backward, as today.
- Optimizer: adamw_seg(off_gla_g_[l], d*H) per scan layer in step() (W_g →
  AdamW sub-decision; Muon list untouched; d_m_/d_v_ slots at off_gla_g_ are
  AdamW state, consistent with disjoint-segments design).
- Buffers: d_gla_g_ [B*T*H] gates, d_gla_S_asc_/d_gla_S_desc_ [B*H*T*dh*dh]
  state stores, d_gla_dg_ [B*T*H] gate grads; allocate in allocate_buffers
  (grown with max_B_/max_T_), free in free_all. d_scores_/d_probs_ stay
  allocated (layer 2 still uses them).
- num_params += 3×(d×H) = 1536 (scan layers only) → new checkpoint size;
  strict load rejects old ckpts (expected; train from scratch).
- Determinism: fixed-order loops everywhere; single-writer per element;
  weight grads via single-owner-thread fixed-order internal loops (same
  pattern as matmul_backward_b_accum_kernel). NO atomics anywhere.

## Status addendum (2026-12-22 05:00Z)
- origin/rig/main is now d1ee891 (loop14 winner merge pushed; reviewer post-merge
  audit PASS: P7+P8 119/119 lines preserved + comment-only drift, model.cu blob
  8b8b3e68… at origin, ledger 164 rows byte-preserved, smoke e869e1f6 PASS;
  full confirm ebb93cc9 pending, prefix exact through 1400). This branch bases
  exactly on origin main — no rebase needed. LAT v4/v3 review moot per track-drop.
- No reviewer merge GO exists for the loop14 land (lead/user authority); this
  branch likewise carries no merge claim — architecture change needs reviewer
  GO + lead sign-off before any merge.

## Status addendum 2 (2026-12-22 05:20Z) — forward implemented, param-placement amendment
- FORWARD IMPLEMENTED on this branch (uncommitted at note time): gla_gate_kernel
  (grid (T,B*H), 1 thread/block, z = sum_i ln1[b,t,i]*W_g[i*H+h], sigmoid) +
  gla_scan_kernel (ONE kernel, both directions; block per (b,h), dh threads,
  thread i owns shared row i, NO syncthreads; asc update-then-read, desc
  read-then-update adds into out, padding rows t>=len zeroed) + launch-site
  conditional at the old attention site (window != -1 -> gate+scan; else the
  existing 3 attention kernels untouched). No 1/sqrt(dh) score scale (GLA
  form) — architecture note, part of the change under test.
- PARAM-PLACEMENT AMENDMENT (supersedes Phase-1 item 1 "inserted after
  off_out_[l]"): W_g maps are APPENDED at the END of the param walk (after
  off_tau_), one [d,H] block per scan layer, drawn last in RNG order.
  Rationale: (a) every incumbent parameter keeps its bit-identical init draw
  vs the d1ee891 baseline at the same seed — the quality probe then isolates
  the architecture change (single-change principle) instead of confounding it
  with shifted init draws; (b) W_g rides the existing contiguous AdamW tail
  segment adamw_seg(off_ln_final_, num_params - off_ln_final_) — the W_g ->
  AdamW sub-decision holds with ZERO step() edits and d_m_/d_v_ slot
  consistency is automatic; (c) num_params still grows (+3*d*H = +1536) so the
  checkpoint layout is new and strict load rejects old ckpts, as expected.
- Added init guard: dh*dh*4 > 46KB fails (gla_scan dynamic shared state);
  canonical dh=32 -> 4KB. d_gla_g_ buffer [max_bt_*H] allocated/freed with the
  other activations. Backward buffers (S_asc/S_desc stores, d_gla_dg_,
  gate-path d_ln1 scratch) come with the backward implementation.
- Gates recomputed in backward from d_saved_ln1_[l] + W_g (same recompute
  pattern as probs from saved q/k) — no per-layer gate save needed.

## Status addendum 3 (2026-12-22 05:35Z) — backward implemented + CPU math verification PASS
- BACKWARD IMPLEMENTED (uncommitted at note time): gla_store_states_kernel
  (pass A: stores post-update A_t asc / read-time R_t desc to global layout
  [((bh*T+t)*dh+a)*dh+b]) + gla_backward_kernel (pass B: asc part t=len-1..0
  with in-place own-row dS update dA_t = outer(d_out[t],q_t)+g_{t+1}*dA_{t+1},
  then d_q=A_t^T d_out ASSIGN / d_v=dA_t k_t / d_k=dA_t^T v_t /
  d_g=<dA_t,A_{t-1}>_F via thread-0 fixed-order partial reduce; padding rows
  zeroed; desc part t=0..len-1 outputs FIRST from entry dS=dR_{t-1} + stored
  R_t, then in-place update dR_t = outer+g_t*dR_{t-1}) + gla_dwg_kernel
  (d_W_g[i*H+h] += sum_{b,t<len} d_z*ln1, one thread per element, fixed-order
  internal loop, lens-bounded) + gla_dln1_gate_kernel (scratch, padding 0,
  added into d_g_ln1_ after the projection matmul backward assigns it).
  Backward launch-site conditional mirrors the forward one; RoPE bwd, projection
  matmul bwd, RMSNorm1 bwd stay shared. New buffers: d_gla_S_asc_/d_gla_S_desc_
  ([B*H*T*dh*dh] each), d_gla_dg_ ([bt*H]), d_g_ln1_gate_ ([bt*d]).
- CPU MATH VERIFICATION PASS (tools/verify_glascan_sim.py, kernel-faithful
  float64 simulation, B=2/H=2/dh=3/T=5, lens=[4,3], garbage-initialized
  buffers): (1) forward scan vs direct pair-form reference max|diff| 8.9e-16;
  (2) d_q/d_k/d_v/d_g vs central finite differences max|diff| <= 3.9e-9;
  (3) gate-path d_W_g and d_ln1 vs finite differences through z=ln1.W_g,
  g=sigmoid(z): <= 3.4e-9; (4) padding rows exactly zero. ALL PASS.
- Docker compile pre-check PASS for forward+backward (cuda-cmake, RC=0).
  Zero GPU spend so far.

## Status addendum 4 (2026-12-22 05:10Z) — Phase 2 probe results IN (3 jobs, all exit 0)
- Jobs (all modal T4, 200 steps seed 42, --no-volume-save, budget 900):
  89ddaba5 = d1ee891 BASELINE (wt/pod-perf-d1ee891, modal-1, 52.7s);
  28bc0f1e + 86b0df60 = gla-scan DET pair @6bdc17a (wt/pod-perf-gscan-a/b,
  modal-3/modal-1, 60.6s/58.0s).
- DETERMINISM GATE PASS: pair bit-identical on all 5 val metrics + num_steps +
  exit_code across two independent runs on different workers (nll 0.804375,
  brier 0.042909, kl 0.110327, ece 0.0349, acc 0.8958, steps 200). Only
  wall-clock latency_ms (4.702/4.716) and peak_vram_mb (1005.6/1005.3) differ.
- QUALITY PROBE (scan vs baseline, same seed/config): val_nll 0.804375 vs
  0.773074 = +0.031301 WORSE; acc 0.8958 vs 0.9064 (-0.0106); brier +0.010886;
  kl +0.031301; ece +0.005113. The plan's predicted main risk (+0.02..+0.06 nll
  from losing all-pairs comparison in 3 of 4 layers) is CONFIRMED at 200 steps.
- MEASUREMENT (real GPU, batch-1 inference latency = 100 timed eval_probs):
  scan 4.702ms vs baseline 1.523ms = 3.1x WORSE. Root cause (structural, not a
  bug): gla_scan_kernel launches B*H blocks x dh threads = 128 threads total at
  B=1, and the T-loop is sequential — the naive scan is latency-bound despite
  ~8x fewer MACs than attention. peak_vram +260.5MB (S_asc/S_desc state stores,
  as predicted ~268MB at capacity 32).
- INTERIM VERDICT: compile PASS, determinism PASS, measurement recorded; quality
  and latency both negative at probe scale. Per plan keep-rule the formal
  keep/discard call belongs to the full panel (seeds 42+123 canonical length),
  which runs ONLY on lead word. Logged to results-jev.tsv (4 rows).
- Follow-up arms if lead wants to continue the frontier (not fired): (a) parallel
  prefix/chunked scan to fix the batch-1 latency structure; (b) longer probe
  (e.g. 2k steps) to see whether the quality gap closes with training; (c) arm B
  sub-decisions from the plan (vector gate, delta rule, RoPE drop).

## Status addendum 5 (2026-12-22 05:09Z) — lead NO-GO on full panel (board:111 05:06:31Z); Gem 3 arm DISCARDED per keep-rule; next pick = Gem 4
- LEAD RULING (05:06:31Z): NO-GO on the full panel — "probe answered cheaply:
  determinism PASS but 3.1x latency regression (structural at batch-1) + worse
  quality + VRAM +260MB. Negative result logged = lean pattern working. Next:
  same probe-first pattern (static -> 200-step -> panel only on green). Your pick."
- GEM 3 ARM DISCARDED per the archive's own rule (gem-arch.md Gem 3 (f): "If
  paired mean is worse by >0.01, discard and log — the scan infrastructure is
  then reusable for Gem 4"). Probe mean delta +0.031301 nll > 0.01 worse.
  All evidence preserved on this branch (aff568f/6bdc17a/3637f65) + results-jev.tsv.
- COMPUTE-SHARE ANALYSIS (analytic, from kernel launch configs at B=1/T=256/
  d=128/ff=512/H=4/dh=32; per-layer MACs): MLP (gate/up/down) 50.3M, q/k/v/out
  projections 16.8M, attention ~13-17M (scores windowed ~75% but attn_out loops
  all T2 regardless) => attention ≈ 17% of step MACs, MLP+projections ≈ 83%.
  Batch-1 measured 1.52ms is far above MAC-bound time (~0.1ms at FP32 peak) =>
  batch-1 latency is launch/occupancy-bound, not MAC-bound. Consequences:
  (a) any sequential-over-T scan is structurally red at batch-1 (Gem 3 measured
  3.1x); (b) attention-replacement gems can win at most ~17% of compute time;
  (c) the latency lane likely lives in the matmul/MLP path + kernel-launch
  count — a measured profile is needed before claiming where batch-1 time goes
  (analytic only so far; earlier infer-profile designs were NO-GO'd under the
  dropped wrapper track — any new instrumentation needs a fresh lean design).
- NEXT PICK (stated to lead 05:08:48Z): GEM 4 — causal selective diagonal SSM
  (Mamba-style) in layers 0,1,3, layer 2 full attention unchanged. Archive
  grounds: gem-arch.md Gem 4 (strongest structural argument: layout is causally
  ordered, [DECIDE] last; predicted -0.010..-0.040 nll, risk +0.02..+0.06 state
  bottleneck) + "scan infrastructure reusable for Gem 4" + "implement Gem 4
  first if doing both". VRAM fixed by construction (diagonal state: O(B*T*d)
  stores ≈ 2MB vs Gem 3's 260MB dh^2 stores). Latency risk stated honestly:
  sequential-over-T remains; probe measures it (latency_ms recorded).
- GEM 4 RESOLVED STATIC DESIGN (spec ambiguities in gem-arch.md resolved; all
  deviations logged here): input x_t = d_ln1_ (same input q/k/v consumed);
  scan layers DROP q/k/v projections + RoPE (params freed: 3*3*d*d = 147,456
  floats), KEEP off_out_ projection + residual (minimal-change pattern from
  Gem 3); recurrence per channel i: h_i(t) = a_i(t)*h_i(t-1) + b_i(t)*x_i(t),
  y_i(t) = c_i(t)*h_i(t) + D_i*x_i(t), a_i(t) = exp(Delta_i(t)*A_i) with A_i<0
  (log-init, Mamba-style), Delta_i(t) = softplus((U_Delta z_t)_i) > 0;
  low-rank wiring resolved as SHARED down-projection V in R^{r x d} (r=32)
  z_t = V x_t, plus shared up-projections U_Delta, U_B, U_C in R^{d x r}
  (b(t) = U_B z_t, c(t) = U_C z_t), all shared across the 3 scan layers;
  per-layer A_l, D_l in R^d. Param delta: +4*d*r + 2*d (shared) + 3*2*d
  (per-layer A,D) = +17,408, minus freed q/k/v = -147,456 => net -130,048
  (spec said +12.5k; deviation = the shared V matrix, needed to make the
  low-rank wiring type-check; logged). Kernel: ssm_scan_kernel<<<B,256>>>
  one block per example, threads over d=128 channels, state h in shared
  (d floats), loop t=0..len-1 fixed ascending (causal), per-t z_t matvec
  block-cooperative fixed-order; backward: reverse fixed-order scan with
  recomputed coefficients (deterministic), single-writer grads for A/D/U/V
  and d_x -> added into d_g_ln1_ in scan layers (replacing the q/k/v matmul
  backward path there). Buffers: per-layer h-stores O(B*T*d) ≈ 2MB total.
  RoPE kept in layer 2 only. Determinism: same fixed-order/no-atomic discipline
  as Gem 3; CPU sim (tools/verify_glascan_sim.py pattern) extended to the SSM
  recurrence + finite-difference grad check BEFORE any GPU fire; docker compile
  pre-check; then 200-step seed-42 det pair + quality probe vs baseline 89ddaba5
  (nll 0.773074). Panel only on green per lead's pattern.

## Status addendum 6 (2026-12-22 05:25Z) — Gem 4 IMPLEMENTED on branch pod-perf/ssm-gem4 (fresh off d1ee891)
- Implementation complete in wt/pod-perf-ssm (branch pod-perf/ssm-gem4):
  param walk (scan layers drop q/k/v with -1 sentinels; SSM params appended
  at end), init (consume-and-discard q/k/v draws in the same interleaved
  order => every incumbent param keeps its bit-identical d1ee891 init value;
  W_down at proj_std, U_* at 1/sqrt(r), A log-init -exp(u*log16), D=1),
  forward (4 coefficient matmuls + ssm_scan_kernel<<<B,128>>> per-thread
  register-state chain, no syncthreads), backward (coefficient recompute +
  ssm_scan_backward_kernel + full matmul grad chain for W_down/U_*/d_z/d_x),
  step() Muon guard for -1 sentinels (SSM params ride the AdamW tail segment).
  Buffers: z/dpre/b/c + ddpre/db/dc/dz/dzb scratches + per-layer h saves
  (~46MB at capacity 32 — vs Gem 3's 260MB state stores).
- GATES BEFORE GPU SPEND: (1) docker compile PASS (cuda-cmake, RC=0, after
  fixing a b/example-index name collision and a grid_matmul scoping issue);
  (2) CPU math verification ALL PASS (tools/verify_ssm_sim.py, kernel-
  faithful float64 sim, B=2/T=5/d=6/r=3, lens=[4,3], garbage-init buffers):
  forward vs direct recurrence 2.2e-16; ALL SEVEN gradient sets (d_x, d_A,
  d_D, d_W_down, d_U_D, d_U_B, d_U_C) vs central finite differences through
  the full forward <= 7.1e-10; padding grad rows exactly zero.
- Param arithmetic correction to addendum 5 (which said +17,408/-130,048):
  exact figures are +17,152 added (4*d*r shared = 16,384 + 3*2*d per-layer
  A/D = 768) and -147,456 freed (3 scan layers x 3 q/k/v matrices x d*d) =>
  net -130,304 vs d1ee891. New checkpoint layout; train from scratch.
- NEXT: fire the 200-step seed-42 det pair (2 worktrees) + quality probe vs
  baseline 89ddaba5 when a Modal slot frees (pod-data fulls occupy all 4
  slots as of 05:08Z; lead 05:08:17Z: "queue whenever ready; no lead
  round-trip needed for probes").
